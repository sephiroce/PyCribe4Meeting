"""Keep captured audio in order when transcription falls behind."""
from collections import deque
from dataclasses import dataclass
from struct import Struct
from tempfile import TemporaryFile
from threading import Condition, Lock
from time import perf_counter
from typing import BinaryIO

import numpy as np

from app.models import RATE

RECORD = Struct("<i")
FILE_LIMIT = 16 * 1024 * 1024


class CapturePause:
    def __init__(self):
        self.changes = deque()
        self.lock = Lock()
        self.paused = False

    def set(self, paused: bool) -> None:
        with self.lock:
            self.changes.append((perf_counter(), paused))

    def keep(self, audio: np.ndarray, start: int, epoch: float):
        end = start + len(audio)
        transitions = []
        with self.lock:
            while self.changes:
                stamp, paused = self.changes[0]
                sample = round((stamp - epoch) * RATE)
                if sample >= end:
                    break
                self.changes.popleft()
                transitions.append((max(start, sample), paused))
        cursor = start
        for sample, paused in transitions:
            if not self.paused:
                if cursor < sample:
                    yield audio[cursor - start:sample - start]
                if paused:
                    yield 0  # Flush the utterance without adding the paused time.
            self.paused = paused
            cursor = sample
        if not self.paused and cursor < end:
            yield audio[cursor - start:]


@dataclass
class Spool:
    file: BinaryIO
    read_at: int = 0
    end: int = 0


class CaptureBuffer:
    def __init__(self, memory_blocks: int):
        self.memory_blocks = memory_blocks
        self.memory = deque()
        self.files: deque[Spool] = deque()
        self.condition = Condition()
        self.frames = 0
        self.finished = False
        self.error: Exception | None = None

    def put(self, block: np.ndarray | int) -> None:
        is_audio = not isinstance(block, int)
        with self.condition:
            if self.finished:
                return
            if not self.files and len(self.memory) < self.memory_blocks:
                self.memory.append(block)
            else:
                if not self.files or self.files[-1].end >= FILE_LIMIT:
                    self.files.append(Spool(TemporaryFile("w+b", buffering=0)))
                spool = self.files[-1]
                spool.file.seek(spool.end)
                count = len(block) if is_audio else -block - 1
                contents = RECORD.pack(count) + (block.tobytes() if is_audio else b"")
                if spool.file.write(contents) != len(contents):
                    raise OSError("대기 중인 오디오를 임시 파일에 기록하지 못했습니다.")
                spool.end += len(contents)
            if is_audio:
                self.frames += len(block)
            self.condition.notify()

    def get(self) -> np.ndarray | int | None:
        with self.condition:
            self.condition.wait_for(lambda: self.memory or self.files or self.finished)
            if self.memory:
                block = self.memory.popleft()
            elif self.files:
                spool = self.files[0]
                spool.file.seek(spool.read_at)
                count, = RECORD.unpack(spool.file.read(RECORD.size))
                if count >= 0:
                    contents = spool.file.read(count * 4)
                    if len(contents) != count * 4:
                        raise OSError("임시 파일의 대기 오디오를 읽지 못했습니다.")
                    block = np.frombuffer(contents, dtype=np.float32)
                else:
                    block = -count - 1
                spool.read_at = spool.file.tell()
                if spool.read_at == spool.end:
                    self.files.popleft().file.close()
            elif self.error is not None:
                raise self.error
            else:
                return None
            if not isinstance(block, int):
                self.frames -= len(block)
            return block

    def finish(self, error: Exception | None = None) -> None:
        with self.condition:
            self.finished = True
            self.error = error
            while self.files and self.files[-1].read_at == self.files[-1].end:
                self.files.pop().file.close()
            self.condition.notify_all()

    def close(self) -> None:
        with self.condition:
            self.finished = True
            for spool in self.files:
                spool.file.close()
            self.files.clear()
            self.memory.clear()
            self.condition.notify_all()
