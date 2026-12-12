import time

import pytest

from app.audio import Device
from app.models import RATE, Settings
from app.pipeline import TranscriptEvent


def widgets(parent):
    for child in parent.winfo_children():
        yield child
        yield from widgets(child)


def wait_until(root, condition):
    deadline = time.monotonic() + 2
    while not condition():
        root.update()
        if time.monotonic() >= deadline:
            pytest.fail("Tk did not observe the worker event")
        time.sleep(0.01)


def test_caption_window_records_saves_and_preserves_transcript_when_restart_cancelled(monkeypatch, tmp_path):
    pytest.importorskip("tkinter")
    from app import ui

    try:
        root = ui.tk.Tk()
    except ui.tk.TclError:
        pytest.skip("This Tk unit test requires a display server such as Xvfb.")

    export = tmp_path / "회의록.txt"
    selected = []
    monkeypatch.setattr(Settings, "check_files", lambda self: None)
    monkeypatch.setattr(ui, "list_devices", lambda: [Device("mic", "Desk Mic", False)])
    monkeypatch.setattr(ui.filedialog, "asksaveasfilename", lambda **_: str(export))
    monkeypatch.setattr(ui.messagebox, "askyesnocancel", lambda *_, **__: None)

    def transcribe(settings, stop, emit, report, metrics, *, microphone, include_system):
        selected.append((microphone, include_system))
        emit(TranscriptEvent("A", "초안", 0, RATE, False))
        assert stop.wait(2)
        emit(TranscriptEvent("A", "저장할 문장", 0, 2 * RATE, True, possible_overlap=True))

    monkeypatch.setattr(ui, "run_session", transcribe)
    try:
        ui.configure_window(root, Settings({}))
        controls = {widget.cget("text"): widget for widget in widgets(root)
                    if isinstance(widget, ui.ttk.Button)}
        input_mode, selector = [widget for widget in widgets(root) if isinstance(widget, ui.ttk.Combobox)]
        caption = next(widget for widget in widgets(root) if isinstance(widget, ui.tk.Text))
        contents = lambda: caption.get("1.0", "end")
        root.update_idletasks()
        assert caption.winfo_rootx() > input_mode.winfo_rootx() + input_mode.winfo_width()
        input_mode.current(1)
        controls["장치 새로 고침"].invoke()
        assert selector.current() == 0

        controls["시작"].invoke()
        wait_until(root, lambda: "[화자A 발성중] 초안" in contents())
        assert controls["전사 편집"].instate(["disabled"])
        assert selected == [("mic", False)]
        controls["시작"].invoke()
        wait_until(root, lambda: "[화자A 00:00 - 00:02] 저장할 문장 (겹침 가능)" in contents())
        assert "발성중" not in contents()
        assert controls["시작"].cget("text") == "시작"

        controls["시작"].invoke()
        assert "저장할 문장" in contents()
        assert selected == [("mic", False)]
        controls["전사 편집"].invoke()
        dialog = next(w for w in root.winfo_children() if isinstance(w, ui.tk.Toplevel))
        editor = next(w for w in widgets(dialog) if isinstance(w, ui.tk.Text))
        assert editor.get("1.0", "end-1c") == "A: 저장할 문장\n"
        editor.delete("1.0", "end")
        editor.insert("1.0", "A: 수정한 문장")
        apply = next(w for w in widgets(dialog) if isinstance(w, ui.ttk.Button) and w.cget("text") == "적용")
        apply.invoke()
        assert "수정한 문장" in contents()
        controls["TXT 저장"].invoke()
        assert export.read_text(encoding="utf-8") == "A: 수정한 문장\n"
    finally:
        root.destroy()


def test_caption_format_handles_active_speech_without_text_and_long_sessions():
    pytest.importorskip("tkinter")
    from app.ui import caption_line

    assert caption_line(TranscriptEvent("C", "", 0, 1, False)) == "[화자C 발성중]"
    assert caption_line(TranscriptEvent("미확정", "초안", 0, 1, False, speaking=False)) == (
        "[화자 미확정 확정 중] 초안"
    )
    assert caption_line(TranscriptEvent("B", "긴 회의", 3601 * RATE, 3603 * RATE, True)) == (
        "[화자B 01:00:01 - 01:00:03] 긴 회의"
    )


def test_model_review_requires_confirmation_before_downloading(monkeypatch):
    pytest.importorskip("tkinter")
    from app import ui

    try:
        root = ui.tk.Tk()
    except ui.tk.TclError:
        pytest.skip("This Tk unit test requires a display server such as Xvfb.")

    accepted = False
    downloaded = []
    monkeypatch.setattr(ui, "list_devices", lambda: [])
    monkeypatch.setattr(ui.messagebox, "askokcancel", lambda *_a, **_kw: accepted)

    def check_files(self):
        if not downloaded:
            raise FileNotFoundError

    monkeypatch.setattr(Settings, "check_files", check_files)
    monkeypatch.setattr(ui, "install_approved_models", lambda report: downloaded.append(True))
    try:
        ui.configure_window(root, Settings({}))
        controls = {w.cget("text"): w for w in widgets(root) if isinstance(w, ui.ttk.Button)}
        assert controls["시작"].instate(["disabled"])
        assert not downloaded
        controls["모델 출처"].invoke()
        dialog = next(w for w in root.winfo_children() if isinstance(w, ui.tk.Toplevel))
        download = next(w for w in widgets(dialog)
                        if isinstance(w, ui.ttk.Button) and w.cget("text") == "모델 다운로드")
        download.invoke()
        assert not downloaded
        accepted = True
        download.invoke()
        wait_until(root, lambda: controls["시작"].instate(["!disabled"]))
        assert downloaded == [True]
    finally:
        root.destroy()
