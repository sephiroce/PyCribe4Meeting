from threading import Event, Lock
from collections import deque
import wave

import numpy as np
import pytest
from scipy.io import wavfile

from app.audio import BLOCK, Endpoint, LiveAudio, Mixer, load_wav
from app.models import RATE


def test_delayed_system_echo_is_removed_from_mic_mix():
    render = np.random.default_rng(3).normal(0, 0.1, (3, BLOCK)).astype(np.float32)
    mixer = Mixer()
    mixer.mix(render[0], None)
    delay = BLOCK // 3
    echo = np.r_[render[0][-delay:], render[1][:-delay]] * 0.5
    mic_voice = np.random.default_rng(4).normal(0, 0.011, BLOCK).astype(np.float32)
    result = mixer.mix(render[1], echo + mic_voice)
    np.testing.assert_allclose(result, render[1] + mic_voice, atol=0.001)


def test_independent_mic_signal_is_preserved():
    render, mic = np.random.default_rng(5).normal(0, 0.1, (2, BLOCK))
    np.testing.assert_allclose(Mixer().mix(render, mic), render + mic)


def test_endpoint_alignment_keeps_tail_for_next_block():
    endpoint = Endpoint.__new__(Endpoint)
    endpoint.lock = Lock()
    endpoint.blocks = deque([(-2, np.arange(6)), (7, np.array([10, 20, 30, 40]))])
    np.testing.assert_array_equal(endpoint.read(0, 8), [2, 3, 4, 5, 0, 0, 0, 10])
    np.testing.assert_array_equal(endpoint.read(8, 12), [20, 30, 40, 0])
    assert not endpoint.blocks


def test_wav_unsigned_stereo_is_centered_and_resampled(tmp_path):
    path = tmp_path / "silent.wav"
    wavfile.write(path, 48_000, np.full((4800, 2), 128, dtype=np.uint8))
    output = load_wav(path)
    assert len(output) == RATE // 10
    assert output.dtype == np.float32
    assert not output.any()


def test_wav_signed_stereo_is_downmixed(tmp_path):
    path = tmp_path / "tone.wav"
    wavfile.write(path, RATE, np.tile([8192, 16384], (RATE // 10, 1)).astype(np.int16))
    np.testing.assert_allclose(load_wav(path), 0.375)


def test_live_mixes_endpoints_refreshes_inventory_and_drains_on_stop(monkeypatch):
    from app import audio

    first = audio.Device("1", "Speaker", True)
    second = audio.Device("2", "Headset", True)
    elapsed = 0.0

    def advance(seconds):
        nonlocal elapsed
        elapsed += seconds

    class Stop:
        stopped = False

        def is_set(self):
            return self.stopped

        def wait(self, seconds):
            advance(seconds)

    class FakeEndpoint:
        def __init__(self, device, epoch, report):
            self.device = device
            self.thread = self
            self.done = self
            self.closed = False

        def is_alive(self):
            return True

        def set(self):
            self.closed = True

        def join(self, timeout):
            assert self.closed

        def read(self, start, stop):
            return np.full(stop - start, 0.1 if self.device == first else 0.2, np.float32)

        def take_drops(self):
            return 0

    monkeypatch.setattr(audio.time, "perf_counter", lambda: elapsed)
    monkeypatch.setattr(audio.time, "sleep", advance)
    monkeypatch.setattr(audio, "Endpoint", FakeEndpoint)
    monkeypatch.setattr(audio, "list_devices", lambda: [first, second] if elapsed < 1 else [second])
    stop = Stop()
    messages = []
    live = audio.LiveAudio(None, messages.append)
    stream = live.capture_blocks(stop, Event(), 0.0)
    np.testing.assert_allclose(next(stream), 0.3)
    while elapsed < 1.1:
        block = next(stream)
    np.testing.assert_allclose(block, 0.3)  # The removed endpoint still has audio in the jitter buffer.
    while elapsed < 1.35:
        block = next(stream)
    np.testing.assert_allclose(block, 0.2)
    assert messages == ["시스템 오디오 · 재생 장치 2개", "시스템 오디오 · 재생 장치 1개"]
    stop.stopped = True
    tail = list(stream)
    assert sum(len(block) for block in tail) >= 2 * BLOCK
    assert live.dropped == 0


def test_capture_buffer_spools_and_replays_without_dropping_blocks(monkeypatch):
    from app import capture_buffer

    monkeypatch.setattr(capture_buffer, "FILE_LIMIT", BLOCK * 4 * 16)
    buffer = capture_buffer.CaptureBuffer(50)
    try:
        for index in range(160):
            buffer.put(np.full(BLOCK, index, dtype=np.float32))
        buffer.put(0)
        buffer.finish()
        assert buffer.frames == 160 * BLOCK
        assert len(buffer.files) > 1
        for index in range(160):
            np.testing.assert_array_equal(buffer.get(), np.full(BLOCK, index))
        assert buffer.get() == 0
        assert buffer.get() is None
        assert buffer.frames == 0
        assert not buffer.files
    finally:
        buffer.close()


def test_pause_excludes_only_audio_between_recording_timestamps(monkeypatch):
    from app import capture_buffer

    clock = iter((0.25, 0.5))
    monkeypatch.setattr(capture_buffer, "perf_counter", lambda: next(clock))
    pause = capture_buffer.CapturePause()
    pause.set(True)
    pause.set(False)
    samples = np.arange(RATE, dtype=np.float32)
    before, cut, after = list(pause.keep(samples, 0, 0.0))
    np.testing.assert_array_equal(before, samples[:RATE // 4])
    assert cut == 0
    np.testing.assert_array_equal(after, samples[RATE // 2:])


def test_recording_saves_captured_audio_while_transcription_backlog_drains(tmp_path, monkeypatch):
    from app.capture_buffer import CaptureBuffer, CapturePause

    live = LiveAudio(None, lambda _message: None)
    live.buffer = CaptureBuffer(1)
    pause = CapturePause()
    audio = np.array([-1, -0.5, 0, 0.5, 1, -1, 0.25, 0.5, 0.75, 1, 0, -0.25], np.float32)

    def capture(_stop, _cancelled, epoch):
        pause.changes.extend(((epoch + 3 / RATE, True), (epoch + 6 / RATE, False)))
        for start in range(0, len(audio), 4):
            yield audio[start:start + 4]

    monkeypatch.setattr(live, "capture_blocks", capture)
    path = tmp_path / "녹음" / "세션.wav"
    stream = live.blocks(Event(), pause, recording_path=path)
    try:
        first = next(stream)
        with live.buffer.condition:
            assert live.buffer.condition.wait_for(lambda: live.buffer.finished, timeout=2)
            assert live.buffer.frames == 6
        with wave.open(str(path), "rb") as wav:
            assert (wav.getnchannels(), wav.getsampwidth(), wav.getframerate(), wav.getnframes()) == (1, 2, RATE, 9)
            np.testing.assert_array_equal(np.frombuffer(wav.readframes(9), dtype="<i2"),
                                          [-32768, -16384, 0, 8192, 16384, 24576, 32767, 0, -8192])
        recorded = [first, *stream]
        assert [block for block in recorded if isinstance(block, int)] == [0]
        np.testing.assert_array_equal(np.concatenate([block for block in recorded if isinstance(block, np.ndarray)]),
                                      np.r_[audio[:3], audio[6:]])
    finally:
        stream.close()


def test_recording_refuses_to_replace_an_existing_file(tmp_path):
    path = tmp_path / "meeting.wav"
    path.write_bytes(b"existing recording")
    live = LiveAudio(None, lambda _message: None)
    with pytest.raises(FileExistsError):
        next(live.blocks(Event(), recording_path=path))
    assert path.read_bytes() == b"existing recording"
