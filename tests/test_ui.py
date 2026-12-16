import time
from threading import Event

import pytest

from app.models import RATE, Settings
from app.pipeline import TranscriptEvent
from app.session import Metrics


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
    recordings = []
    loaded = object()
    monkeypatch.setattr(ui, "RECORDINGS_DIR", tmp_path / "녹음")
    monkeypatch.setattr(Settings, "check_files", lambda self, **_: None)
    monkeypatch.setattr(ui.filedialog, "asksaveasfilename", lambda **_: str(export))
    prompts = []
    answers = iter((None, False))
    monkeypatch.setattr(ui.messagebox, "askyesnocancel", lambda _title, text, **_: (prompts.append(text), next(answers))[1])
    monkeypatch.setattr(ui, "check_models", lambda *_, **__: [])
    monkeypatch.setattr(ui, "load_models", lambda *_, **__: loaded)
    from app.audio import Device

    monkeypatch.setattr(ui, "list_devices", lambda: [Device("out", "Speaker", True), Device("in", "Mic", False)])
    monkeypatch.setattr(ui, "default_microphone_id", lambda: "in")

    def transcribe(settings, stop, emit, report, metrics, *, use_default_microphone, include_system,
                   pause, audio_level, speaker_activity, models, recording_path):
        assert models is loaded
        recording_path.parent.mkdir(parents=True, exist_ok=True)
        recordings.append(recording_path)
        selected.append((use_default_microphone, include_system, settings.max_speakers, pause))
        audio_level(0, 0.5)
        speaker_activity(0, RATE, ("A",))
        if len(selected) == 1:
            emit(TranscriptEvent("A", "초안", 0, RATE, False))
        else:
            emit(TranscriptEvent("B", "다음 세션", 0, RATE, False))
        assert stop.wait(5)
        if len(selected) == 1:
            emit(TranscriptEvent("A", "저장할", 0, RATE, True))
            emit(TranscriptEvent("A", "문장", RATE, 2 * RATE, True))
        return Metrics(2, 2, 0.5, 0, 0, 0, 0, None, None, {}, {})

    monkeypatch.setattr(ui, "run_session", transcribe)
    try:
        ui.configure_window(root, Settings({}))
        controls = {widget.cget("text"): widget for widget in widgets(root)
                    if isinstance(widget, ui.ttk.Button)}
        input_mode, speakers = [widget for widget in widgets(root) if isinstance(widget, ui.ttk.Combobox)]
        caption = next(widget for widget in widgets(root) if isinstance(widget, ui.tk.Text))
        contents = lambda: caption.get("1.0", "end")
        assert controls["시작"].instate(["disabled"])
        wait_until(root, lambda: caption.winfo_width() > 1 and input_mode.winfo_width() > 1)
        assert caption.winfo_rootx() > input_mode.winfo_rootx() + input_mode.winfo_width()
        save_button = controls["TXT 저장"]
        actions = save_button.master
        assert save_button.winfo_height() >= save_button.winfo_reqheight()
        assert save_button.winfo_rooty() + save_button.winfo_height() <= actions.winfo_rooty() + actions.winfo_height()
        assert actions.winfo_rooty() + actions.winfo_height() <= actions.master.winfo_rooty() + actions.master.winfo_height()
        assert not int(root.attributes("-topmost"))
        assert controls["자료 첨부"].instate(["disabled"])
        wait_until(root, lambda: controls["시작"].instate(["!disabled"]))
        assert controls["예상 용어 입력"].instate(["!disabled"])
        device_label = next(widget for widget in widgets(root) if isinstance(widget, ui.ttk.Label)
                            and widget.cget("text") == "Windows 기본 마이크 사용")
        controls["장치 새로 고침"].invoke()
        wait_until(root, lambda: device_label.cget("text") == "재생 장치 1개 · 기본 마이크 사용 가능")
        assert speakers.get() == "자동"
        speakers.current(3)
        input_mode.current(1)

        controls["시작"].invoke()
        wait_until(root, lambda: "화자 A   발성 중\n초안" in contents())
        assert controls["전사 편집"].instate(["disabled"])
        assert speakers.instate(["disabled"])
        assert selected[0][:3] == (True, False, 3)
        controls["일시 정지"].invoke()
        assert controls["일시 정지"].cget("text") == "재개"
        assert "일시 정지 중" in contents()
        controls["일시 정지"].invoke()
        assert [paused for _, paused in selected[0][3].changes] == [True, False]
        controls["화자 이름"].invoke()
        name_dialog = next(w for w in root.winfo_children() if isinstance(w, ui.tk.Toplevel))
        entry = next(w for w in widgets(name_dialog) if isinstance(w, ui.ttk.Entry)
                     and not isinstance(w, ui.ttk.Combobox))
        entry.insert(0, "김민수")
        apply = next(w for w in widgets(name_dialog) if isinstance(w, ui.ttk.Button) and w.cget("text") == "적용")
        apply.invoke()
        assert "화자 A · 김민수   발성 중" in contents()
        assert controls["시작"].cget("text") == "종료"
        controls["시작"].invoke()
        wait_until(root, lambda: "화자 A · 김민수   00:00 - 00:02\n저장할 문장" in contents())
        stats = recordings[0].with_suffix(".metrics.json")
        assert stats.is_file() and '"rtf": 0.25' in stats.read_text(encoding="utf-8")
        assert "발성 중" not in contents()
        assert "겹침 가능" not in contents()
        assert controls["시작"].cget("text") == "시작"
        controls["TXT 저장"].invoke()
        assert export.read_text(encoding="utf-8") == "A · 김민수: 저장할 문장\n"

        controls["전사 편집"].invoke()
        dialog = next(w for w in root.winfo_children() if isinstance(w, ui.tk.Toplevel))
        editor = next(w for w in widgets(dialog) if isinstance(w, ui.tk.Text))
        assert editor.get("1.0", "end-1c") == "A · 김민수: 저장할 문장\n"
        editor.delete("1.0", "end")
        editor.insert("1.0", "A: 수정한 문장")
        apply = next(w for w in widgets(dialog) if isinstance(w, ui.ttk.Button) and w.cget("text") == "적용")
        apply.invoke()
        assert "수정한 문장" in contents()
        controls["시작"].invoke()
        assert "수정한 문장" in contents()
        assert len(selected) == 1
        assert "지워집니다" in prompts[-1]
        controls["TXT 저장"].invoke()
        assert export.read_text(encoding="utf-8") == "A: 수정한 문장\n"
        controls["시작"].invoke()
        wait_until(root, lambda: "다음 세션" in contents())
        assert len(set(recordings)) == 2
        assert all(path.parent == ui.RECORDINGS_DIR and path.suffix == ".wav" for path in recordings)
        assert "수정한 문장" not in contents()
        assert controls["모델 로딩"].instate(["disabled"])
        controls["시작"].invoke()
        wait_until(root, lambda: controls["시작"].cget("text") == "시작")
    finally:
        root.destroy()


def test_caption_format_handles_active_speech_without_text_and_long_sessions():
    pytest.importorskip("tkinter")
    from app.session import Transcript
    from app.ui import caption_heading

    transcript = Transcript()
    assert caption_heading(TranscriptEvent("C", "", 0, 1, False), transcript) == "화자 C   발성 중"
    assert caption_heading(TranscriptEvent("미확정", "초안", 0, 1, False, speaking=False), transcript) == (
        "화자 미확정   확정 중"
    )
    assert caption_heading(TranscriptEvent("B", "긴 회의", 3601 * RATE, 3603 * RATE, True), transcript) == (
        "화자 B   01:00:01 - 01:00:03"
    )


def test_adaptation_reloads_only_recognition_and_streams_new_speaker_on_own_line(monkeypatch, tmp_path):
    pytest.importorskip("tkinter")
    from app import ui
    from app.pipeline import LoadedModels

    try:
        root = ui.tk.Tk()
    except ui.tk.TclError:
        pytest.skip("This Tk unit test requires a display server such as Xvfb.")

    corpus = '["회의 일정"]'
    loaded = LoadedModels(object(), object(), object())
    adapted = object()
    base_loads = []
    changes = []
    inputs = []
    next_speaker = Event()
    training = Event()
    allow_finish = Event()
    notices = []

    def load_base(settings, *_args, **_kwargs):
        base_loads.append((settings.adaptation_text, settings.lm_weight, settings.lm_order))
        return loaded

    def reload_recognizer(settings, report, *, notify):
        changes.append((settings.adaptation_text, settings.lm_weight, settings.lm_order))
        if settings.lm_order == 5:
            training.set()
            notify("Witten–Bell 방식으로 5-gram을 학습했습니다.")
            assert allow_finish.wait(4)
        report(f"KenLM {settings.lm_order}-gram 적용")
        return adapted

    def run(settings, stop, emit, *_args, models, recording_path, **_kwargs):
        inputs.append(models)
        emit(TranscriptEvent("B", "할 거야?", 0, RATE, True))
        if next_speaker.wait(4):
            emit(TranscriptEvent("A", "다음 안건", RATE, 2 * RATE, False))
        stop.wait(4)
        recording_path.parent.mkdir(parents=True, exist_ok=True)
        return Metrics(2, 2, 0.5, 0, 0, 0, 0, None, None, {}, {})

    monkeypatch.setattr(ui, "RECORDINGS_DIR", tmp_path / "녹음")
    monkeypatch.setattr(Settings, "check_files", lambda self, **_: None)
    monkeypatch.setattr(ui, "check_models", lambda *_, **__: [])
    monkeypatch.setattr(ui, "load_models", load_base)
    monkeypatch.setattr(ui, "load_recognizer", reload_recognizer)
    monkeypatch.setattr(ui, "run_session", run)
    monkeypatch.setattr(ui.messagebox, "showwarning", lambda title, message, **_: notices.append((title, message)))
    monkeypatch.setattr(ui.messagebox, "askyesnocancel", lambda *_, **__: False)
    try:
        ui.configure_window(root, Settings({}))
        controls = {w.cget("text"): w for w in widgets(root) if isinstance(w, ui.ttk.Button)}
        caption = next(w for w in widgets(root) if isinstance(w, ui.tk.Text))
        lm_button = controls["모델 로딩"]
        wait_until(root, lambda: controls["시작"].instate(["!disabled"]))
        assert base_loads == [("", 0.15, 3)] and not changes

        controls["예상 용어 입력"].invoke()
        dialog = next(w for w in root.winfo_children() if isinstance(w, ui.tk.Toplevel))
        next(w for w in widgets(dialog) if isinstance(w, ui.tk.Text)).insert("1.0", corpus)
        next(w for w in widgets(dialog) if isinstance(w, ui.ttk.Button) and w.cget("text") == "적용").invoke()
        assert controls["시작"].instate(["disabled"])
        assert lm_button.cget("text") == "LM 적용"
        lm_button.invoke()
        wait_until(root, lambda: controls["시작"].instate(["!disabled"]))
        assert changes == [(corpus, 0.15, 3)]

        input_file = tmp_path / "용어.json"
        input_file.write_text(corpus, encoding="utf-8-sig")
        monkeypatch.setattr(ui.filedialog, "askopenfilename", lambda **_: str(input_file))
        controls["예상 용어 입력"].invoke()
        dialog = next(w for w in root.winfo_children() if isinstance(w, ui.tk.Toplevel))
        buttons = {w.cget("text"): w for w in widgets(dialog) if isinstance(w, ui.ttk.Button)}
        editor = next(w for w in widgets(dialog) if isinstance(w, ui.tk.Text))
        editor.delete("1.0", "end")
        buttons["TXT·JSON 파일 불러오기"].invoke()
        assert editor.get("1.0", "end-1c") == corpus
        weight = next(w for w in widgets(dialog) if isinstance(w, ui.ttk.Spinbox))
        weight.delete(0, "end")
        weight.insert(0, "0.35")
        next(w for w in widgets(dialog) if isinstance(w, ui.ttk.Combobox)).set("5")
        buttons["적용"].invoke()
        assert controls["시작"].instate(["disabled"])
        lm_button.invoke()
        wait_until(root, training.is_set)
        assert controls["시작"].instate(["disabled"]) and not notices
        controls["시작"].invoke()
        assert not inputs
        allow_finish.set()
        wait_until(root, lambda: controls["시작"].instate(["!disabled"]))
        assert changes[-1] == (corpus, 0.35, 5)
        assert notices == [("언어 모델 학습 알림", "Witten–Bell 방식으로 5-gram을 학습했습니다.")]

        controls["시작"].invoke()
        wait_until(root, lambda: "할 거야?" in caption.get("1.0", "end"))
        assert inputs == [LoadedModels(loaded.segmenter, loaded.embedding, adapted)]
        next_speaker.set()
        wait_until(root, lambda: "다음 안건" in caption.get("1.0", "end"))
        assert "할 거야?\n\n화자 A" in caption.get("1.0", "end")
        controls["시작"].invoke()
        wait_until(root, lambda: controls["시작"].cget("text") == "시작")

        controls["시작"].invoke()
        wait_until(root, lambda: len(inputs) == 2)
        assert inputs[1] is inputs[0] and len(changes) == 2 and len(base_loads) == 1
        controls["시작"].invoke()
        wait_until(root, lambda: controls["시작"].cget("text") == "시작")

        menu = root.nametowidget(str(root.cget("menu")))
        model_menu = root.nametowidget(str(menu.entrycget("모델", "menu")))
        model_menu.invoke("모델 다시 로딩")
        assert controls["시작"].instate(["disabled"])
        wait_until(root, lambda: controls["시작"].instate(["!disabled"]))
        assert base_loads == [("", 0.15, 3)] * 2 and len(changes) == 2
        controls["예상 용어 입력"].invoke()
        editor = next(w for w in widgets(root) if isinstance(w, ui.tk.Text) and w != caption)
        assert editor.get("1.0", "end-1c") == ""
        assert input_file.read_text(encoding="utf-8-sig") == corpus
    finally:
        allow_finish.set()
        next_speaker.set()
        root.destroy()


def test_waveform_condenses_long_sessions_and_preserves_capture_gaps():
    pytest.importorskip("tkinter")
    from app.ui_timeline import AudioPeaks, waveform_color

    peaks = AudioPeaks()
    peaks.update(0, 0.3)
    peaks.activity(0, RATE // 10, ("A",))
    peaks.update(RATE // 10, 0.8)
    peaks.activity(RATE // 10, RATE // 5, ("B",))
    peaks.update(3600 * RATE, 0.5)
    assert len(peaks.values) <= 1200
    assert peaks.values[:2] == [0.8, 0.0]
    assert peaks.values[-1] == 0.5
    assert peaks.speakers[:2] == [3, 0]
    assert waveform_color(3) not in (waveform_color(1), waveform_color(2))


def test_speaker_intervals_come_from_detected_audio_even_without_transcript():
    from app.ui_timeline import AudioPeaks

    peaks = AudioPeaks()
    peaks.activity(0, RATE // 10, ("A",))
    peaks.activity(RATE // 5, 3 * RATE // 10, ("A", "B"))
    peaks.activity(3 * RATE // 10, 3 * RATE // 10 + 1, ("미확정",))
    assert list(peaks.speaker_intervals()) == [
        ("A", 0, 1600), ("A", 3200, 4800), ("B", 3200, 4800), ("미확정", 4800, 4801),
    ]


def test_panels_detach_reorder_and_reattach_without_losing_widgets():
    tk = pytest.importorskip("tkinter")
    from app.docking import DockPanels

    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("This Tk unit test requires a display server such as Xvfb.")
    try:
        root.geometry("1100x650")
        docks = DockPanels(root, tk.Menu(root))
        captions = docks.add("실시간 전사", 150)
        timeline = docks.add("화자별 발언 구간", 150)
        root.update()
        first, second = captions.master, timeline.master
        assert docks.panes() == (str(first), str(second))
        docks.move(second, -1)
        assert docks.panes() == (str(second), str(first))
        docks.toggle(second)
        root.update()
        assert docks.panes() == (str(first),)
        assert timeline.winfo_toplevel() == second
        docks.toggle(second)
        root.update()
        assert docks.panes() == (str(first), str(second))
        assert timeline.winfo_toplevel() == root
        docks.attach(second, "left")
        assert docks.panes("left") == (str(second),)
        assert docks.panes("center") == (str(first),)
        assert docks.panes("right") == ()
        root.update()
        right = docks.columns["right"]
        assert right.winfo_rootx() > docks.columns["center"].winfo_rootx()
        docks.drop(second, right.winfo_rootx() + right.winfo_width() // 2, right.winfo_rooty() + 50)
        assert docks.panes("left") == ()
        assert docks.panes("right") == (str(second),)
        docks.panel_menus[first].invoke("오른쪽에 배치")
        assert docks.panes("center") == ()
        assert docks.panes("right") == (str(second), str(first))
        docks.move(first, -1)
        assert docks.panes("right") == (str(first), str(second))
        docks.reset()
        assert docks.panes("left") == ()
        assert docks.panes("center") == (str(first), str(second))
        assert docks.panes("right") == ()
    finally:
        root.destroy()


def test_startup_batches_one_model_per_role_and_applies_device(monkeypatch, tmp_path):
    pytest.importorskip("tkinter")
    from app import ui
    from scripts import download

    try:
        root = ui.tk.Tk()
    except ui.tk.TclError:
        pytest.skip("This Tk unit test requires a display server.")

    monkeypatch.setattr(download, "ROOT", tmp_path)
    monkeypatch.setattr(ui, "MODEL_ROOT", tmp_path)
    monkeypatch.setattr(ui, "list_devices", lambda: [])
    monkeypatch.setattr(ui, "default_microphone_id", lambda: None)
    available = {"pyannote"}
    approved = []
    prompts = []
    transfers = []
    attempts = []
    release_download = Event()

    def approve(_title, text, **_):
        prompts.append(text)
        return bool(approved)

    def install(_, *, root, model, progress, overwrite):
        assert root == tmp_path and overwrite and approved
        transfers.append(model)
        progress(download.TransferProgress("weights.onnx", 1, 1, 512, 1024))
        if len(transfers) == 1:
            assert release_download.wait(4)
        available.add(model)

    def load(settings, *_, **__):
        attempts.append(settings)
        if len(attempts) == 1:
            raise ValueError("Simulated load failure")
        return object()

    monkeypatch.setattr(ui, "check_models",
                        lambda _, *, model: [] if model in available else list(download.MODELS[model].files))
    monkeypatch.setattr(ui, "load_models", load)
    monkeypatch.setattr(ui, "install_approved_models", install)
    monkeypatch.setattr(ui.messagebox, "askokcancel", approve)
    settings = Settings({})
    for key in download.DEFAULT_MODELS:
        settings = settings.with_model(key)

    def active_dialog():
        return next(w for w in root.winfo_children() if isinstance(w, ui.tk.Toplevel))

    def controls(dialog):
        return {w.cget("text"): w for w in widgets(dialog) if isinstance(w, ui.ttk.Button)}

    try:
        ui.configure_window(root, settings)
        main_controls = controls(root)
        wait_until(root, lambda: any(isinstance(w, ui.ttk.Checkbutton) for w in widgets(root)))
        dialog = active_dialog()
        dialog_controls = controls(dialog)
        checks = {w.cget("onvalue"): w for w in widgets(dialog) if isinstance(w, ui.ttk.Checkbutton)}
        assert {key for key, button in checks.items() if button.instate(["selected"])} == set(download.DEFAULT_MODELS)
        checks["zipformer-fp32"].invoke()
        checks["eres2netv2"].invoke()
        chosen = ("zipformer-fp32", "pyannote", "eres2netv2")
        assert {key for key, button in checks.items() if button.instate(["selected"])} == set(chosen)
        addresses = next(w for w in widgets(dialog) if isinstance(w, ui.tk.Text))
        assert addresses.get("1.0", "end-1c") == download.model_sources(chosen, show_size=True)
        assert dialog_controls["선택 구성 사용"].instate(["disabled"])
        cpu = next(w for w in widgets(dialog) if isinstance(w, ui.ttk.Radiobutton) and w.cget("value") == "cpu")
        cpu.invoke()
        button = dialog_controls["선택 모델 일괄 다운로드"]
        button.invoke()
        assert not transfers and len(prompts) == 1
        assert "Korean Streaming Zipformer FP32" in prompts[0] and "ERes2NetV2" in prompts[0]
        approved.append(True)
        button.invoke()
        bar = next(w for w in widgets(dialog) if isinstance(w, ui.ttk.Progressbar))
        wait_until(root, lambda: str(bar["mode"]) == "determinate")
        assert abs(float(bar["value"]) - 100 / 6) < 0.1
        assert dialog_controls["닫기"].instate(["disabled"])
        release_download.set()

        wait_until(root, lambda: main_controls["모델 로딩"].instate(["!disabled"]))
        assert transfers == ["zipformer-fp32", "eres2netv2"] and len(prompts) == 2
        assert main_controls["시작"].instate(["disabled"])
        assert attempts[0].active_models() == chosen
        assert {attempts[0].segmentation_device, attempts[0].embedding_device} == {"cpu"}
        assert settings.with_saved_models() == attempts[0]

        main_controls["모델 로딩"].invoke()
        wait_until(root, lambda: main_controls["시작"].instate(["!disabled"]))
        main_controls["모델 출처"].invoke()
        dialog = active_dialog()
        gpu = next(w for w in widgets(dialog) if isinstance(w, ui.ttk.Radiobutton) and w.cget("value") == "cuda")
        gpu.invoke()
        controls(dialog)["선택 구성 사용"].invoke()
        wait_until(root, lambda: main_controls["시작"].instate(["!disabled"]))
        assert len(transfers) == 2
        assert attempts[-1].active_models() == chosen
        assert {attempts[-1].segmentation_device, attempts[-1].embedding_device} == {"cuda"}
    finally:
        release_download.set()
        root.destroy()
