import numpy as np

from app.models import RATE
from app.tracking import SpeakerTracker


def test_overlapping_windows_stabilize_ids_without_clean_embeddings():
    tracker = SpeakerTracker(lambda _: None, 0.65, 8)
    audio = np.zeros(RATE, dtype=np.float32)
    activity = np.zeros((RATE, 2), dtype=bool)
    activity[:RATE // 2, 0] = True
    activity[RATE // 2:, 1] = True
    assert tracker.identify(audio, activity, 0, slice(0, RATE)) == {0: "A", 1: "B"}
    assert tracker.identify(audio, activity[:, ::-1], 1, slice(0, RATE)) == {1: "A", 0: "B"}


def test_session_limit_keeps_additional_speaker_unconfirmed():
    tracker = SpeakerTracker(lambda _: None, 0.65, 1)
    activity = np.zeros((RATE, 2), dtype=bool)
    activity[:RATE // 2, 0] = True
    activity[RATE // 2:, 1] = True
    assert tracker.identify(np.zeros(RATE), activity, 0, slice(0, RATE)) == {0: "A", 1: "미확정"}
