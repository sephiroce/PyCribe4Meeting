import numpy as np
import pytest

from app.models import RATE, Settings
from app.pipeline import Transcription, bridge_short_gaps
from app.session import Transcript


class Segmenter:
    window = 2 * RATE

    def activity(self, audio):
        # Values encode speaker A (0.1), speaker B (0.2), or a mixture (0.3).
        a = np.isclose(audio, 0.1) | np.isclose(audio, 0.3)
        b = np.isclose(audio, 0.2) | np.isclose(audio, 0.3)
        columns = np.column_stack((a, b))
        return columns[:, ::-1] if np.isclose(audio[-1], 0.2) else columns


def embedding(audio):
    if len(audio) < 64 or not audio.any():
        return None
    return np.array([1.0, 0.0]) if np.isclose(audio.mean(), 0.1) else np.array([0.0, 1.0])


class FakeStream:
    def __init__(self):
        self.audio = []
        self.ready = False
        self.finished = False
        self.result = ""

    def accept_waveform(self, rate, audio):
        assert rate == RATE
        assert not self.finished
        self.audio.append(audio.copy())
        self.ready = True

    def input_finished(self):
        self.finished = True


class Recognizer:
    def __init__(self):
        self.streams = []
        self.batch_sizes = []

    def create_stream(self):
        self.streams.append(FakeStream())
        return self.streams[-1]

    def decode_streams(self, streams):
        self.batch_sizes.append(len(streams))
        for stream in streams:
            stream.result = "안녕하세요"
            stream.ready = False

    def get_result(self, stream):
        return stream.result

    def is_ready(self, stream):
        return stream.ready


def constant(value, seconds):
    return np.full(round(seconds * RATE), value, dtype=np.float32)


def pipeline(lookahead=0.25):
    events = []
    recognizer = Recognizer()
    settings = Settings(
        {}, hop_seconds=0.25, lookahead_seconds=lookahead,
        endpoint_seconds=0.20,
    )
    transcription = Transcription(settings, Segmenter(), embedding, recognizer, events.append)
    return transcription, recognizer, events


def test_single_speaker_partial_and_final_and_exact_sample_count():
    session, recognizer, events = pipeline()
    session.push(constant(0.1, 0.58))
    assert any(not event.final for event in events)
    session.finish()
    session.finish()
    assert [(e.speaker, e.start, e.end) for e in events if e.final] == [("A", 0, round(0.58 * RATE))]
    assert len(recognizer.streams) == 1
    audio = np.concatenate(recognizer.streams[0].audio)
    assert np.allclose(audio[:round(0.58 * RATE)], 0.1)
    assert np.count_nonzero(audio) == round(0.58 * RATE)
    with pytest.raises(RuntimeError):
        session.push(constant(0.1, 0.1))


def test_speech_without_recognized_words_is_visible_only_while_pending(monkeypatch):
    session, recognizer, events = pipeline()
    monkeypatch.setattr(recognizer, "get_result", lambda stream: "")
    transcript = Transcript()
    session.push(constant(0.1, 0.85))
    assert len(events) == 1
    transcript.update(events[0])
    assert transcript.partial["A"].speaking
    assert transcript.partial["A"].text == ""

    session.finish()
    transcript.update(events[-1])
    assert not transcript.partial
    assert not transcript.final


def test_backchannel_and_turn_boundary_count_each_voiced_sample_once():
    session, recognizer, events = pipeline(lookahead=0.75)
    signal = np.concatenate([
        constant(0.1, 0.50), constant(0.3, 0.12), constant(0.1, 0.13),
        constant(0.3, 0.08), constant(0.2, 0.65), constant(0, 0.25),
    ])
    for start in range(0, len(signal), 1317):
        session.push(signal[start:start + 1317])
    session.finish()
    assert session.overlap_samples == round(0.20 * RATE)
    assert session.speaker_samples == {"A": round(0.83 * RATE), "B": round(0.65 * RATE)}
    assert sum(np.count_nonzero(np.concatenate(stream.audio)) for stream in recognizer.streams) == round(1.48 * RATE)
    assert {event.speaker: event.possible_overlap for event in events if event.final} == {
        "A": True, "B": False,
    }


def test_overlap_without_known_solo_stays_available_as_unconfirmed_speech():
    session, _, _ = pipeline()
    session.push(constant(0.3, 0.60))
    session.finish()
    assert session.speaker_samples == {"미확정": round(0.60 * RATE)}


def test_bridge_recovers_audible_hole_without_covering_silence_or_speaker_switch():
    activity = np.array([[1, 0], [0, 0], [1, 0], [0, 0], [1, 0], [0, 0], [0, 1]], bool)
    fixed = bridge_short_gaps(np.array([1, 1, 1, 0, 1, 1, 1], np.float32), activity)
    np.testing.assert_array_equal(fixed, [
        [True, False], [True, False], [True, False], [False, False],
        [True, False], [False, False], [False, True],
    ])


def test_speaker_reappears_after_window_and_tail_is_not_lost():
    session, _, events = pipeline(lookahead=0.75)
    session.push(np.concatenate([
        constant(0.1, 0.55), constant(0, 4), constant(0.2, 0.65),
        constant(0, 4), constant(0.1, 0.10),
    ]))
    assert len(session.buffer) <= session.segmenter.window + session.hop + session.lookahead
    session.finish()
    assert [event.speaker for event in events if event.final] == ["A", "B", "A"]
    assert session.position == round(9.3 * RATE)


def test_quick_speaker_switch_keeps_all_turns_in_order():
    session, recognizer, events = pipeline(lookahead=0.75)
    session.push(np.concatenate([
        constant(0.1, 0.40), constant(0.2, 0.65), constant(0.1, 0.38),
    ]))
    session.finish()
    transcript = Transcript()
    for event in events:
        transcript.update(event)
    transcript.finish()
    assert [(event.speaker, event.start, event.end) for event in transcript.merged] == [
        ("A", 0, 6400), ("B", 6400, 16800), ("A", 16800, 22880),
    ]
    assert sum(np.count_nonzero(np.concatenate(stream.audio)) for stream in recognizer.streams) == 22880


def test_capture_gap_preserves_sample_time_and_flushes_prior_speech():
    session, _, events = pipeline()
    session.push(constant(0.1, 0.15))
    session.skip_gap(2 * RATE)
    session.push(constant(0.1, 0.15))
    session.finish()
    final = [e for e in events if e.final]
    assert [(e.speaker, e.start, e.end) for e in final] == [
        ("A", 0, 2400), ("A", 34400, 36800),
    ]


def test_long_speaker_rollover_keeps_every_sample_and_the_speaker_id():
    session, recognizer, events = pipeline()
    audio = constant(0.1, 100.3)
    for offset in range(0, len(audio), RATE):
        session.push(audio[offset:offset + RATE])
    session.finish()
    finals = [event for event in events if event.final]
    assert len(finals) == 3
    assert {event.speaker for event in finals} == {"A"}
    assert [event.start for event in finals] == [0, *(event.end for event in finals[:-1])]
    assert finals[-1].end == len(audio)
    assert sum(np.count_nonzero(np.concatenate(stream.audio)) for stream in recognizer.streams) == len(audio)


def test_existing_draft_survives_when_endpoint_result_is_truncated(monkeypatch):
    session, recognizer, events = pipeline()
    monkeypatch.setattr(recognizer, "get_result", lambda stream: "안녕" if stream.finished else "안녕하세요")
    session.push(constant(0.1, 0.6))
    session.finish()
    assert events[-1].text == "안녕하세요"
