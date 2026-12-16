import numpy as np

from app.models import RATE
from app.tracking import UNKNOWN_SPEAKER, SpeakerTracker


def embedding(audio):
    if not len(audio) or not audio.any():
        return None
    return np.eye(3)[round(audio.mean()) - 1]


def test_overlapping_windows_stabilize_ids_without_clean_embeddings():
    tracker = SpeakerTracker(embedding, 0.65, 8)
    audio = np.repeat([1, 2], RATE)
    activity = np.column_stack((audio == 1, audio == 2))
    assert tracker.identify(audio, activity, 0, slice(0, len(audio))) == {0: "A", 1: "B"}
    tracker.embedding = lambda _: None
    assert tracker.identify(audio, activity[:, ::-1], 1, slice(0, len(audio))) == {1: "A", 0: "B"}


def test_session_limit_keeps_additional_speaker_unconfirmed():
    tracker = SpeakerTracker(embedding, 0.65, 1)
    audio = np.repeat([1, 2], RATE)
    activity = np.column_stack((audio == 1, audio == 2))
    assert tracker.identify(audio, activity, 0, slice(0, len(audio))) == {0: "A", 1: UNKNOWN_SPEAKER}


def test_brief_fragment_does_not_add_a_speaker_or_cut_the_surrounding_voice():
    tracker = SpeakerTracker(embedding, 0.65, 8)
    audio = np.repeat([1, 3, 1, 2], [RATE, RATE // 10, RATE, RATE])
    activity = np.column_stack([audio == voice for voice in (1, 2, 3)])
    assert tracker.identify(audio, activity, 0, slice(0, len(audio))) == {0: "A", 2: "A", 1: "B"}
    assert set(tracker.profiles) == {"A", "B"}


def test_missing_embedding_never_spends_a_speaker_id():
    tracker = SpeakerTracker(lambda _: None, 0.65, 8)
    activity = np.ones((RATE, 1), dtype=bool)
    assert tracker.identify(np.zeros(RATE), activity, 0, slice(0, RATE)) == {0: UNKNOWN_SPEAKER}
    assert tracker.count == 0
