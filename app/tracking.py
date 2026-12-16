"""Match rolling-window speaker labels to persistent session IDs."""
import numpy as np
from scipy.optimize import linear_sum_assignment

from app.models import RATE

UNKNOWN_SPEAKER = "미확정"
NEW_SPEAKER_SOLO = 3 * RATE // 5
BRIEF_GAP = RATE // 4


class SpeakerTracker:
    def __init__(self, embedding, threshold: float, limit: int):
        self.embedding = embedding
        self.threshold = threshold
        self.limit = limit
        self.count = 0
        self.profiles: dict[str, np.ndarray] = {}
        self.previous: tuple[int, dict[str, np.ndarray]] | None = None

    def identify(self, audio: np.ndarray, activity: np.ndarray, start: int,
                 region: slice) -> dict[int, str]:
        tracks = np.flatnonzero(activity[region].any(axis=0))
        if not len(tracks):
            return {}
        old_ids = [chr(ord("A") + i) for i in range(self.count)]
        scores = np.zeros((len(tracks), len(old_ids) + len(tracks)))
        profiles = {}
        solo = activity.sum(axis=1) == 1
        for row, track in enumerate(tracks):
            mask = activity[:, track]
            exclusive = mask & solo
            clean = audio[exclusive]
            vector = self.embedding(clean[-3 * RATE:])
            profiles[track] = vector, exclusive
            for col, name in enumerate(old_ids):
                similarity = self.similarity(vector, self.profiles.get(name))
                if similarity >= self.threshold:
                    scores[row, col] = similarity
                continuity = self.continuity(mask, name, start)
                if continuity >= 0.45:
                    scores[row, col] += min(continuity, 1.0)

        assignment = {}
        current = {}
        rows, cols = linear_sum_assignment(scores, maximize=True)
        # Label speakers based on their first activity in the committed span.
        order = sorted(zip(rows, cols), key=lambda pair: np.argmax(activity[region, tracks[pair[0]]]))
        for row, col in order:
            track = int(tracks[row])
            vector, exclusive = profiles[track]
            if col < len(old_ids) and scores[row, col] > 0:
                name = old_ids[col]
            elif (vector is not None and self.count < self.limit
                  and (self.count == 0 or contiguous_solo(exclusive) >= NEW_SPEAKER_SOLO)):
                name = chr(ord("A") + self.count)
                self.count += 1
            else:
                name = UNKNOWN_SPEAKER
            if vector is not None and name != UNKNOWN_SPEAKER:
                old = self.profiles.get(name)
                # Update only from clean single-speaker audio.
                if old is None or self.similarity(vector, old) >= self.threshold:
                    profile = vector if old is None else 0.85 * old + 0.15 * vector
                    self.profiles[name] = profile / np.linalg.norm(profile)
            assignment[track] = name
            if name != UNKNOWN_SPEAKER:
                current[name] = activity[:, track].copy()
        self.previous = start, current
        return {track: bracketed_speaker(activity, track, assignment) if name == UNKNOWN_SPEAKER else name
                for track, name in assignment.items()}

    def continuity(self, mask: np.ndarray, name: str, start: int) -> float:
        if self.previous is None or name not in self.previous[1]:
            return 0.0
        previous_start, tracks = self.previous
        old, new = common_span(previous_start, tracks[name], start, mask)
        active = np.count_nonzero(old | new)
        if active < RATE * 0.08:
            return 0.0
        return np.count_nonzero(old & new) / active

    @staticmethod
    def similarity(first, second) -> float:
        return 0.0 if first is None or second is None else float(first @ second)


def contiguous_solo(exclusive: np.ndarray) -> int:
    edges = np.flatnonzero(np.diff(exclusive, prepend=False, append=False))
    return int(np.max(edges[1::2] - edges[::2], initial=0))


def bracketed_speaker(activity: np.ndarray, track: int, assignment: dict[int, str]) -> str:
    frames = np.flatnonzero(activity[:, track])
    first, last = frames[0], frames[-1]
    if (len(frames) > BRIEF_GAP or last - first + 1 != len(frames)
            or first == 0 or last + 1 == len(activity)
            or np.any(activity[frames].sum(axis=1) != 1)):
        return UNKNOWN_SPEAKER
    before = np.flatnonzero(activity[first - 1])
    after = np.flatnonzero(activity[last + 1])
    if len(before) == len(after) == 1 and before[0] == after[0]:
        return assignment.get(int(before[0]), UNKNOWN_SPEAKER)
    return UNKNOWN_SPEAKER


def common_span(a_start: int, a: np.ndarray, b_start: int, b: np.ndarray):
    start = max(a_start, b_start)
    end = min(a_start + len(a), b_start + len(b))
    if end <= start:
        return a[:0], b[:0]
    return a[start - a_start:end - a_start], b[start - b_start:end - b_start]
