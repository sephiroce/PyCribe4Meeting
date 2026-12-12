from app.pipeline import TranscriptEvent
from app.session import Transcript


def test_export_sorts_final_transcripts_and_ignores_partial(tmp_path):
    transcript = Transcript()
    transcript.update(TranscriptEvent("A", "초안", 0, 2, False))
    transcript.update(TranscriptEvent("B", "두 번째", 2, 5, True))
    transcript.update(TranscriptEvent("A", "첫 번째", 0, 6, True))
    transcript.update(TranscriptEvent("C", "미확정", 6, 8, False))
    assert set(transcript.partial) == {"C"}
    output = tmp_path / "회의록.txt"
    transcript.save(output)
    assert output.read_text(encoding="utf-8") == "A: 첫 번째\nB: 두 번째\n"


def test_failed_save_keeps_transcript_dirty_and_existing_destination(tmp_path):
    import pytest

    transcript = Transcript()
    transcript.update(TranscriptEvent("A", "확정", 0, 1, True))
    assert transcript.has_unsaved
    with pytest.raises(OSError):
        transcript.save(tmp_path)
    assert transcript.has_unsaved
    assert list(tmp_path.iterdir()) == []
    transcript.save(tmp_path / "output.txt")
    assert not transcript.has_unsaved


def test_speaking_times_are_saved_without_per_utterance_timestamps(tmp_path):
    transcript = Transcript()
    transcript.speaker_seconds = {"A": 65.4, "B": 12.8}
    assert transcript.has_unsaved
    output = tmp_path / "회의록.txt"
    transcript.save(output)
    assert output.read_text(encoding="utf-8").splitlines()[-3:] == [
        "화자별 발언 시간", "A: 1분 05초", "B: 0분 13초",
    ]
    assert not transcript.has_unsaved
