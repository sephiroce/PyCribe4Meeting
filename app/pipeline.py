"""Bounded streaming transcription, independent of the source and frontend."""
from collections import Counter
from dataclasses import dataclass

import numpy as np

from app.inference import prepare_cuda
from app.models import (
    RATE, PyannoteSegmentation, Settings, SherpaEmbedding, SpeakerOnnxEmbedding, embedding_name, load_recognizer,
)
from app.tracking import UNKNOWN_SPEAKER, SpeakerTracker

MAX_UTTERANCE_SAMPLES = 45 * RATE


@dataclass(frozen=True)
class TranscriptEvent:
    speaker: str
    text: str
    start: int
    end: int
    final: bool
    possible_overlap: bool = False
    speaking: bool = True


@dataclass
class Utterance:
    stream: object
    start: int
    end: int
    possible_overlap: bool = False
    last_update: tuple[str, bool, bool] | None = None


@dataclass(frozen=True)
class LoadedModels:
    segmenter: PyannoteSegmentation
    embedding: SpeakerOnnxEmbedding | SherpaEmbedding
    recognizer: object


def load_models(settings: Settings, report=lambda _: None, *, notify=None) -> LoadedModels:
    settings.check_files(verify_checksum=True)
    cuda_available = {settings.segmentation_device, settings.embedding_device} != {"cpu"} and prepare_cuda(report)
    segmenter = PyannoteSegmentation(
        settings.models["segmentation"], settings.threads, settings.segmentation_device,
        cuda_available, report,
    )
    embedding_path = settings.models["embedding"]
    embedding = None
    if cuda_available and settings.embedding_device != "cpu":
        try:
            embedding = SpeakerOnnxEmbedding(
                embedding_path, settings.threads, settings.embedding_device, cuda_available, report,
            )
        except ValueError as exc:
            report(f"{embedding_name(embedding_path)}: Sherpa CPU 추출기를 사용합니다 · {exc}")
    if embedding is None or embedding.device == "cpu":
        embedding = SherpaEmbedding(embedding_path, settings.threads)
    if settings.adaptation_text.strip() and settings.lm_weight:
        report("입력한 텍스트로 Zipformer 언어 모델을 만드는 중…")
    return LoadedModels(segmenter, embedding, load_recognizer(settings, report, notify=notify))


class Transcription:
    def __init__(self, settings: Settings, segmenter, embedding, recognizer, emit, speaker_activity=None):
        self.segmenter = segmenter
        self.recognizer = recognizer
        self.embedding_name = embedding_name(settings.models.get("embedding"))
        self.emit = emit
        self.speaker_activity = speaker_activity
        self.tracker = SpeakerTracker(embedding, settings.speaker_threshold, settings.max_speakers)
        self.hop = round(settings.hop_seconds * RATE)
        self.lookahead = round(settings.lookahead_seconds * RATE)
        self.endpoint = round(settings.endpoint_seconds * RATE)
        if self.hop < 1 or self.hop + self.lookahead > self.segmenter.window:
            raise ValueError("The segmentation window cannot cover this hop and context.")
        self.position = 0
        self.buffer_start = 0
        self.buffer = np.empty(0, dtype=np.float32)
        self.active: dict[str, Utterance] = {}
        self.finished = False
        self.overlap_samples = 0
        self.speaker_samples: Counter[str] = Counter()
        self.last_speaker: str | None = None

    @property
    def devices(self) -> dict[str, str]:
        return {"Pyannote": self.segmenter.device,
                self.embedding_name: self.tracker.embedding.device, "Zipformer": "cpu"}

    def push(self, audio: np.ndarray) -> None:
        if self.finished:
            raise RuntimeError("Cannot add audio after finishing.")
        for offset in range(0, len(audio), self.hop):
            self.buffer = np.concatenate((self.buffer, audio[offset:offset + self.hop]))
            self.process(flush=False)

    def finish(self) -> None:
        if not self.finished:
            self.process(flush=True)
            for speaker in list(self.active):
                self.finish_speaker(speaker)
            self.finished = True

    def skip_gap(self, samples: int) -> None:
        self.process(flush=True)
        for speaker in list(self.active):
            self.finish_speaker(speaker)
        self.position += samples
        self.buffer_start = self.position
        self.buffer = np.empty(0, dtype=np.float32)
        self.tracker.previous = None
        self.last_speaker = None

    def process(self, flush: bool) -> None:
        end = self.buffer_start + len(self.buffer)
        while self.position < end and (flush or end - self.position >= self.hop + self.lookahead):
            commit_end = min(self.position + self.hop, end)
            window_end = commit_end + self.lookahead
            window_start = window_end - self.segmenter.window
            left = max(0, window_start, self.buffer_start)
            right = min(end, window_end)
            audio = np.zeros(self.segmenter.window, dtype=np.float32)
            audio[left - window_start:right - window_start] = (
                self.buffer[left - self.buffer_start:right - self.buffer_start]
            )
            region = slice(self.position - window_start, commit_end - window_start)
            self.commit(audio, window_start, region)
            self.position = commit_end
        keep_from = max(self.buffer_start, self.position - self.segmenter.window)
        self.buffer = self.buffer[keep_from - self.buffer_start:].copy()
        self.buffer_start = keep_from

    def commit(self, audio: np.ndarray, start: int, region: slice) -> None:
        # Skip pure silence, while keeping the timeline advancing for endpointing.
        if np.max(np.abs(audio[region])) >= 1e-5:
            activity = bridge_short_gaps(audio, self.segmenter.activity(audio))
            assignment = self.tracker.identify(audio, activity, start, region)
            committed = activity[region]
            boundaries = np.flatnonzero(np.any(committed[1:] != committed[:-1], axis=1)) + region.start + 1
            cuts = [region.start, *boundaries, region.stop]
            for first, last in zip(cuts, cuts[1:]):
                tracks = np.flatnonzero(activity[first])
                if not len(tracks):
                    self.last_speaker = None
                    continue
                speakers = [assignment[int(track)] for track in tracks]
                if self.speaker_activity is not None:
                    self.speaker_activity(start + first, start + last, tuple(speakers))
                speaker = speakers[0]
                possible_overlap = len(speakers) > 1
                if possible_overlap:
                    self.overlap_samples += last - first
                    if self.last_speaker in speakers and self.last_speaker != UNKNOWN_SPEAKER:
                        speaker = self.last_speaker
                    else:
                        lookahead = activity[last:last + self.lookahead]
                        solo = lookahead[lookahead.sum(axis=1) == 1]
                        evidence = solo[:, tracks].sum(axis=0)
                        known = [i for i, name in enumerate(speakers) if name != UNKNOWN_SPEAKER]
                        speaker = speakers[max(known, key=evidence.__getitem__)] if known else UNKNOWN_SPEAKER
                self.speaker_samples[speaker] += last - first
                self.feed(speaker, start + first, audio[first:last], possible_overlap)
                self.last_speaker = speaker
        else:
            self.last_speaker = None

        self.decode(list(self.active.values()))
        for speaker, item in list(self.active.items()):
            if start + region.stop - item.end >= self.endpoint or item.end - item.start >= MAX_UTTERANCE_SAMPLES:
                self.finish_speaker(speaker)
            else:
                text = self.recognizer.get_result(item.stream).strip()
                speaking = speaker == self.last_speaker
                update = (text, speaking, item.possible_overlap)
                if update != item.last_update:
                    item.last_update = update
                    self.emit(TranscriptEvent(speaker, text, item.start, item.end, final=False,
                                              possible_overlap=item.possible_overlap, speaking=speaking))

    def feed(self, speaker: str, start: int, audio: np.ndarray, possible_overlap: bool) -> None:
        # Each slice has one primary speaker. Finalize an intervening turn even
        # if the earlier speaker returns before the silence endpoint.
        for other in list(self.active):
            if other != speaker:
                self.finish_speaker(other)
        item = self.active.get(speaker)
        if item is not None and start - item.end >= self.endpoint:
            self.finish_speaker(speaker)
            item = None
        if item is None:
            item = Utterance(self.recognizer.create_stream(), start, start)
            self.active[speaker] = item
        if start > item.end:
            item.stream.accept_waveform(RATE, np.zeros(start - item.end, dtype=np.float32))
        item.stream.accept_waveform(RATE, np.ascontiguousarray(audio, dtype=np.float32))
        item.end = start + len(audio)
        item.possible_overlap |= possible_overlap

    def finish_speaker(self, speaker: str) -> None:
        item = self.active.pop(speaker)
        item.stream.accept_waveform(RATE, np.zeros(RATE, dtype=np.float32))
        item.stream.input_finished()
        self.decode([item])
        text = self.recognizer.get_result(item.stream).strip()
        if item.last_update and item.last_update[0].startswith(text):
            text = item.last_update[0]
        self.emit(TranscriptEvent(speaker, text, item.start, item.end, final=True,
                                  possible_overlap=item.possible_overlap, speaking=False))

    def decode(self, items: list[Utterance]) -> None:
        streams = [item.stream for item in items]
        while ready := [stream for stream in streams if self.recognizer.is_ready(stream)]:
            self.recognizer.decode_streams(ready)


def bridge_short_gaps(audio: np.ndarray, activity: np.ndarray) -> np.ndarray:
    """Reclaim brief, audible holes inside an otherwise continuous speaker turn."""
    voiced = activity.any(axis=1)
    edges = np.flatnonzero(voiced[1:] != voiced[:-1]) + 1
    for left, right in zip(edges, edges[1:]):
        if not voiced[left] and right - left <= RATE // 10:
            if np.max(np.abs(audio[left:right])) >= 1e-4:
                activity[left:right] = activity[left - 1] & activity[right]
    return activity
