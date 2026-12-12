"""WASAPI capture and audio alignment for the live and WAV entry points."""
from collections import deque
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from itertools import chain
from math import gcd
from pathlib import Path
from threading import Event, Lock, Thread
import sys
import time
import wave

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, correlate, resample_poly, sosfilt

from app.capture_buffer import CaptureBuffer, CapturePause
from app.models import RATE

CAPTURE_RATE = 48_000
BLOCK = RATE * 80 // 1000
BLOCK_SECONDS = BLOCK / RATE
BUFFER_BLOCKS = 50
JITTER_SECONDS = 0.24


@dataclass(frozen=True)
class Device:
    id: str
    name: str
    loopback: bool


@contextmanager
def soundcard():
    if sys.platform != "win32":
        raise RuntimeError("시스템 오디오 캡처에는 Windows 11이 필요합니다. WAV 파일 모드를 사용할 수 있습니다.")
    import ctypes
    import soundcard as sc

    # SoundCard initializes COM on the importing thread only.
    ole32 = ctypes.windll.ole32
    result = ole32.CoInitialize(None)
    changed_mode = ctypes.c_long(0x80010106).value
    if result not in (0, 1, changed_mode):
        raise OSError(f"CoInitialize: 0x{result & 0xffffffff:08X}")
    try:
        yield sc
    finally:
        if result in (0, 1):
            ole32.CoUninitialize()


def list_devices() -> list[Device]:
    with soundcard() as sc:
        return [Device(d.id, d.name, d.isloopback) for d in sc.all_microphones(include_loopback=True)]


def default_microphone_id() -> str | None:
    with soundcard() as sc:
        try:
            return sc.default_microphone().id
        except (OSError, RuntimeError):
            return None


def load_wav(path: Path) -> np.ndarray:
    rate, samples = wavfile.read(path)
    if samples.dtype.kind == "u":
        midpoint = float(1 << (8 * samples.dtype.itemsize - 1))
        samples = (samples.astype(np.float32) - midpoint) / midpoint
    elif samples.dtype.kind == "i":
        samples = samples.astype(np.float32) / float(1 << (8 * samples.dtype.itemsize - 1))
    else:
        samples = samples.astype(np.float32)
    if samples.ndim == 2:
        samples = samples.mean(axis=1)
    factor = gcd(rate, RATE)
    return np.clip(resample_poly(samples, RATE // factor, rate // factor), -1, 1)


class Mixer:
    """Blend endpoint blocks and remove correlated render leakage from the microphone."""

    def __init__(self):
        self.history = np.zeros(round(RATE * 0.18), dtype=np.float32)

    def mix(self, render: np.ndarray, mic: np.ndarray | None) -> np.ndarray:
        reference = np.concatenate((self.history, render))
        self.history = reference[-len(self.history):].copy()
        if mic is None or not np.any(mic) or not np.any(reference):
            return np.clip(render if mic is None else render + mic, -1, 1)
        # An acoustic copy can arrive slightly after the corresponding loopback.
        correlation = correlate(reference, mic, mode="valid", method="fft")
        energy = np.concatenate(([0.0], np.cumsum(reference.astype(np.float64) ** 2)))
        energy = energy[len(mic):] - energy[:-len(mic)]
        norm = np.sqrt(energy * float(mic @ mic))
        similarity = np.divide(np.abs(correlation), norm, out=np.zeros_like(norm), where=norm > 1e-7)
        offset = int(np.argmax(similarity))
        if similarity[offset] >= 0.62:
            echo = reference[offset:offset + len(mic)]
            gain = float(np.clip(correlation[offset] / energy[offset], -2, 2))
            mic = mic - gain * echo
        return np.clip(render + mic, -1, 1)


class Endpoint:
    def __init__(self, device: Device, epoch: float, report):
        self.device = device
        self.epoch = epoch
        self.opened_at = round((time.perf_counter() - epoch) * RATE)
        self.report = report
        self.done = Event()
        self.lock = Lock()
        self.blocks: deque[tuple[int, np.ndarray]] = deque()
        self.dropped = 0
        self.thread = Thread(target=self.capture, daemon=True, name="WASAPI " + device.name)
        self.thread.start()

    def capture(self) -> None:
        try:
            with soundcard() as sc:
                device = next(d for d in sc.all_microphones(include_loopback=True)
                              if d.id == self.device.id and d.isloopback == self.device.loopback)
                channels = list(range(device.channels))
                # Stateful anti-aliasing keeps block boundaries continuous.
                filt = butter(6, 7000, fs=CAPTURE_RATE, output="sos")
                state = np.zeros((len(filt), 2))
                previous_end = None
                with device.recorder(samplerate=CAPTURE_RATE, channels=channels, blocksize=BLOCK * 3) as reader:
                    while not self.done.is_set():
                        data = reader.record(numframes=BLOCK * 3)
                        now = round((time.perf_counter() - self.epoch) * RATE)
                        mono = data.mean(axis=1)
                        filtered, state = sosfilt(filt, mono, zi=state)
                        samples = filtered[::3].astype(np.float32)
                        start = now - len(samples)
                        if previous_end is not None:
                            delta = start - previous_end
                            if delta < BLOCK:
                                # Adjust gradually for hardware clock drift and keep adjacent blocks contiguous.
                                count = len(samples) + max(-12, min(12, round(delta / 16)))
                                if count != len(samples):
                                    samples = np.interp(
                                        np.linspace(0, len(samples) - 1, count),
                                        np.arange(len(samples)), samples,
                                    ).astype(np.float32)
                                start = previous_end
                            else:
                                with self.lock:
                                    self.dropped += delta
                        previous_end = start + len(samples)
                        if start < self.opened_at:
                            samples = samples[self.opened_at - start:]
                            start = self.opened_at
                        if not len(samples):
                            continue
                        with self.lock:
                            self.blocks.append((start, samples))
        except Exception as exc:
            if not self.done.is_set():
                self.report(f"{self.device.name}: {exc}")

    def read(self, start: int, stop: int) -> np.ndarray:
        samples = np.zeros(stop - start, dtype=np.float32)
        with self.lock:
            for block_start, block in self.blocks:
                if block_start >= stop:
                    break
                left, right = max(start, block_start), min(stop, block_start + len(block))
                if right > left:
                    samples[left - start:right - start] = block[left - block_start:right - block_start]
            while self.blocks and self.blocks[0][0] + len(self.blocks[0][1]) <= stop:
                self.blocks.popleft()
        return samples

    def take_drops(self) -> int:
        with self.lock:
            dropped, self.dropped = self.dropped, 0
        return dropped


class LiveAudio:
    def __init__(self, microphone: str | None, report, *, include_system: bool = True,
                 use_default_microphone: bool = False):
        self.microphone = microphone
        self.use_default_microphone = use_default_microphone
        self.include_system = include_system
        self.report = report
        self.dropped = 0
        self.buffer = CaptureBuffer(BUFFER_BLOCKS)

    def blocks(self, stop: Event, pause: CapturePause | None = None, *, recording_path: Path | None = None):
        cancelled = Event()

        def collect():
            cursor = 0
            try:
                with ExitStack() as stack:
                    recording = None
                    if recording_path is not None:
                        recording_path.parent.mkdir(parents=True, exist_ok=True)
                        file = stack.enter_context(recording_path.open("xb"))
                        recording = stack.enter_context(wave.open(file, "wb"))
                        recording.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
                    epoch = time.perf_counter()
                    captured = stack.enter_context(closing(self.capture_blocks(stop, cancelled, epoch)))
                    for audio in captured:
                        for block in pause.keep(audio, cursor, epoch) if pause else (audio,):
                            if recording is not None and not isinstance(block, int):
                                pcm = np.clip(np.rint(block * 32768), -32768, 32767).astype("<i2")
                                recording.writeframes(pcm.tobytes())
                            self.buffer.put(block)
                        cursor += len(audio)
            except Exception as exc:
                self.buffer.finish(exc)
            else:
                self.buffer.finish()

        collector = Thread(target=collect, daemon=True, name="Audio capture buffer")
        collector.start()
        try:
            while (block := self.buffer.get()) is not None:
                yield block
        finally:
            cancelled.set()
            self.buffer.close()
            collector.join(timeout=1)

    def capture_blocks(self, stop: Event, cancelled: Event, epoch: float):
        cursor = 0
        next_scan = 0.0
        stop_at = None
        endpoints: dict[Device, Endpoint] = {}
        retired: list[tuple[Device, Endpoint, int]] = []
        mixer = Mixer()
        try:
            while not cancelled.is_set():
                now = time.perf_counter()
                if stop.is_set() and stop_at is None:
                    stop_at = round((now - epoch) * RATE)
                if stop_at is not None and cursor >= stop_at:
                    break
                if stop_at is None and now >= next_scan:
                    microphone = default_microphone_id() if self.use_default_microphone else self.microphone
                    devices = {
                        d for d in list_devices()
                        if (d.loopback and self.include_system) or (not d.loopback and d.id == microphone)
                    }
                    changed = next_scan == 0
                    for device in list(endpoints):
                        if device not in devices or not endpoints[device].thread.is_alive():
                            endpoint = endpoints.pop(device)
                            endpoint.done.set()
                            retired.append((device, endpoint, round((now - epoch) * RATE)))
                            changed = True
                    new_devices = devices - endpoints.keys()
                    for device in new_devices:
                        endpoints[device] = Endpoint(device, epoch, self.report)
                    if changed or new_devices:
                        output_count = sum(d.loopback for d in endpoints)
                        if self.include_system:
                            mic = " · 마이크 사용" if any(not d.loopback for d in endpoints) else ""
                            self.report(f"시스템 오디오 · 재생 장치 {output_count}개{mic}")
                        else:
                            self.report("마이크 입력" if endpoints else "마이크 연결 대기 중")
                    next_scan = now + 1.0

                available = round((now - epoch - JITTER_SECONDS) * RATE)
                if stop_at is not None:
                    available = min(available, stop_at)
                block_end = cursor + BLOCK if stop_at is None else min(cursor + BLOCK, stop_at)
                if available < block_end:
                    wait = min(BLOCK_SECONDS, (block_end - available) / RATE)
                    if stop_at is None:
                        stop.wait(wait)
                    else:
                        time.sleep(wait)
                    continue
                render = np.zeros(block_end - cursor, dtype=np.float32)
                mic = None
                active = ((device, endpoint, block_end) for device, endpoint in endpoints.items())
                for device, endpoint, cutoff in chain(retired, active):
                    end = min(cutoff, block_end)
                    if end <= cursor:
                        continue
                    self.dropped += endpoint.take_drops()
                    data = endpoint.read(cursor, end)
                    if device.loopback:
                        render[:len(data)] += data
                    else:
                        if mic is None:
                            mic = np.zeros_like(render)
                        mic[:len(data)] += data
                for _, endpoint, cutoff in retired:
                    if cutoff <= block_end:
                        self.dropped += endpoint.take_drops()
                retired = [entry for entry in retired if entry[2] > block_end]
                cursor = block_end
                yield mixer.mix(render, mic)
        finally:
            for endpoint in endpoints.values():
                endpoint.done.set()
            for endpoint in endpoints.values():
                endpoint.thread.join(timeout=0.6)
                self.dropped += endpoint.take_drops()
            for _, endpoint, _ in retired:
                endpoint.thread.join(timeout=0.6)
                self.dropped += endpoint.take_drops()
