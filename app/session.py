"""Shared session runner and transcript storage for the CLI and caption window."""
from dataclasses import asdict, dataclass, replace
from itertools import groupby
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Event
import time

import numpy as np

from app.audio import BLOCK, LiveAudio, load_wav
from app.capture_buffer import CapturePause
from app.models import RATE, Settings
from app.pipeline import LoadedModels, TranscriptEvent, Transcription, load_models
from app.tracking import UNKNOWN_SPEAKER


class Transcript:
    def __init__(self):
        self.final: list[TranscriptEvent] = []
        self.partial: dict[str, TranscriptEvent] = {}
        self.saved_count = 0
        self.speaker_seconds: dict[str, float] = {}
        self.saved_speaker_seconds: dict[str, float] = {}
        self.speaker_names: dict[str, str] = {}
        self.saved_speaker_names: dict[str, str] = {}
        self.edited_text: str | None = None
        self.saved_edited_text: str | None = None
        self.merged: list[TranscriptEvent] | None = None
        self.saved_merge = False

    @property
    def has_unsaved(self) -> bool:
        return (len(self.final) > self.saved_count
                or self.speaker_seconds != self.saved_speaker_seconds
                or self.speaker_names != self.saved_speaker_names
                or self.edited_text != self.saved_edited_text
                or (self.merged is not None and len(self.merged) < len(self.final) and not self.saved_merge))

    def update(self, event: TranscriptEvent) -> None:
        if event.final:
            self.partial.pop(event.speaker, None)
            if event.text:
                self.final.append(event)
        else:
            self.partial[event.speaker] = event

    def text(self) -> str:
        if self.edited_text is not None:
            return self.edited_text
        ordered = self.merged if self.merged is not None else sorted(self.final, key=lambda item: item.start)
        return "".join(f"{self.speaker_label(item.speaker)}: {item.text}\n" for item in ordered)

    def finish(self) -> None:
        self.partial.clear()
        ordered = sorted(self.final, key=lambda item: item.start)
        self.merged = []
        for speaker, group in groupby(ordered, key=lambda item: item.speaker):
            turns = list(group)
            if len(turns) == 1 or speaker == UNKNOWN_SPEAKER:
                self.merged.extend(turns)
            else:
                self.merged.append(replace(turns[0], text=" ".join(turn.text for turn in turns),
                                           end=max(turn.end for turn in turns)))

    def speaker_label(self, speaker: str) -> str:
        name = self.speaker_names.get(speaker)
        return f"{speaker} · {name}" if name else speaker

    def save(self, path: Path) -> None:
        temporary = None
        try:
            with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as file:
                temporary = Path(file.name)
                file.write(self.text())
                if self.speaker_seconds:
                    file.write("\n화자별 발언 시간\n")
                    file.writelines(f"{self.speaker_label(speaker)}: {format_duration(value)}\n"
                                    for speaker, value in self.speaker_seconds.items())
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        self.saved_count = len(self.final)
        self.saved_speaker_seconds = self.speaker_seconds.copy()
        self.saved_speaker_names = self.speaker_names.copy()
        self.saved_edited_text = self.edited_text
        self.saved_merge = self.merged is not None


def format_duration(seconds: float) -> str:
    minutes, seconds = divmod(round(seconds), 60)
    return f"{minutes}분 {seconds:02}초"


@dataclass(frozen=True)
class Metrics:
    elapsed: float
    audio_seconds: float
    processing_seconds: float
    overlap_seconds: float
    dropped_frames: int
    cpu_percent: float
    rss_mib: float
    gpu_percent: int | None
    vram_mib: float | None
    devices: dict[str, str]
    speaker_seconds: dict[str, float]
    pending_seconds: float = 0.0
    model_choices: tuple[str, ...] = ()

    @property
    def rtf(self) -> float:
        return self.processing_seconds / self.audio_seconds if self.audio_seconds else 0.0

    def save(self, path: Path) -> None:
        stats = {**asdict(self), "rtf": self.rtf}
        path.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def gpu_metrics() -> tuple[int | None, float | None]:
    # Windows WDDM can report utilization but omit per-process VRAM.
    try:
        import pynvml as nvml
    except ImportError:
        return None, None
    try:
        nvml.nvmlInit()
        try:
            device = nvml.nvmlDeviceGetHandleByIndex(0)
            utilization = nvml.nvmlDeviceGetUtilizationRates(device).gpu
            try:
                memory = next(
                    (p.usedGpuMemory / 2**20 for p in nvml.nvmlDeviceGetComputeRunningProcesses(device)
                     if p.pid == os.getpid() and isinstance(p.usedGpuMemory, int)
                     and 0 <= p.usedGpuMemory < 2**63), None,
                )
            except nvml.NVMLError:
                memory = None
            return utilization, memory
        finally:
            nvml.nvmlShutdown()
    except nvml.NVMLError:
        return None, None


def run_session(settings: Settings, stop: Event, emit, report, metrics,
                *, wav: Path | None = None, microphone: str | None = None,
                include_system: bool = True, use_default_microphone: bool = False,
                pause: CapturePause | None = None, audio_level=None, speaker_activity=None,
                models: LoadedModels | None = None, recording_path: Path | None = None) -> Metrics:
    import psutil

    if models is None:
        report("모델 불러오는 중…")
        models = load_models(settings, report)
    pipeline = Transcription(settings, models.segmenter, models.embedding, models.recognizer, emit, speaker_activity)
    report(" · ".join(f"{name} {device.upper()}" for name, device in pipeline.devices.items()))
    source = None
    if wav is None:
        source = LiveAudio(microphone, report, include_system=include_system,
                           use_default_microphone=use_default_microphone)
        blocks = source.blocks(stop, pause, recording_path=recording_path)
    else:
        audio = load_wav(wav)
        report(f"WAV 전사 중 · {wav.name}")
        blocks = (audio[i:i + BLOCK] for i in range(0, len(audio), BLOCK))

    process = psutil.Process()
    process.cpu_percent()
    started = time.perf_counter()
    update_at = started + 1.0
    audio_frames = 0
    capture_frames = 0
    inference, peak_rss = 0.0, 0.0
    peak_vram = None
    model_choices = settings.active_models()

    def snapshot():
        nonlocal peak_rss, peak_vram
        peak_rss = max(peak_rss, process.memory_info().rss / 2**20)
        devices = pipeline.devices
        utilization, vram = gpu_metrics() if "cuda" in devices.values() else (None, None)
        if vram is not None:
            peak_vram = max(peak_vram or 0, vram)
        return Metrics(
            time.perf_counter() - started, audio_frames / RATE, inference,
            pipeline.overlap_samples / RATE, source.dropped if source else 0,
            process.cpu_percent(), peak_rss, utilization, peak_vram, devices,
            {speaker: samples / RATE for speaker, samples in sorted(pipeline.speaker_samples.items())},
            source.buffer.frames / RATE if source else 0, model_choices,
        )

    try:
        for block in blocks:
            if wav is not None and stop.is_set():
                break
            start = time.perf_counter()
            if isinstance(block, int):
                pipeline.skip_gap(block)
                capture_frames += block
            else:
                pipeline.push(block)
                audio_frames += len(block)
                if audio_level is not None and len(block):
                    audio_level(capture_frames, float(np.abs(block).max()))
                capture_frames += len(block)
            inference += time.perf_counter() - start
            if time.perf_counter() >= update_at:
                metrics(snapshot())
                update_at = time.perf_counter() + 1.0
    finally:
        blocks.close()
        start = time.perf_counter()
        pipeline.finish()
        inference += time.perf_counter() - start
    result = snapshot()
    metrics(result)
    return result
