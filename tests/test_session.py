from app.pipeline import TranscriptEvent
from app.session import Transcript


def test_finished_session_merges_adjacent_cards_and_preserves_raw_timeline(tmp_path):
    transcript = Transcript()
    transcript.update(TranscriptEvent("A", "첫 카드", 0, 1, True))
    transcript.update(TranscriptEvent("A", "둘째 카드", 4, 5, True))
    transcript.update(TranscriptEvent("B", "교대", 5, 6, True))
    transcript.update(TranscriptEvent("A", "다시 발언", 6, 7, True))
    transcript.save(tmp_path / "live.txt")
    assert not transcript.has_unsaved
    transcript.finish()
    assert transcript.has_unsaved
    assert len(transcript.final) == 4
    assert transcript.text() == "A: 첫 카드 둘째 카드\nB: 교대\nA: 다시 발언\n"
    assert transcript.merged[0].end == 5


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



def test_xrt_is_saved_with_model_and_processing_details(tmp_path):
    import json

    from app.session import Metrics

    result = Metrics(5, 4, 1, 0, 0, 18, 90, 42, None,
                     {"ERes2NetV2": "cuda"}, {"A": 2.5},
                     model_choices=("zipformer", "pyannote", "eres2netv2"))
    path = tmp_path / "recording.metrics.json"
    result.save(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["rtf"] == 0.25
    assert data["devices"] == {"ERes2NetV2": "cuda"}
    assert data["model_choices"][-1] == "eres2netv2"
