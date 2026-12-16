"""Windows live transcription and session controls."""
from dataclasses import replace
from datetime import datetime
import os
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, Thread
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import webbrowser

from app import APP_NAME, ui_theme as theme
from app.audio import default_microphone_id, list_devices
from app.capture_buffer import CapturePause
from app.kenlm import LM_ORDERS
from app.docking import DockPanels
from app.language_model import corpus_lines, read_corpus_file
from app.models import ASR_MODEL_KEYS, RATE, load_recognizer
from app.pipeline import LoadedModels, TranscriptEvent, load_models
from app.session import Transcript, run_session
from app.tracking import UNKNOWN_SPEAKER
from app.ui_timeline import AudioPeaks, caption_time, draw_timeline, speaker_color
from scripts.download import (
    CHECKSUMS, MODELS, MODEL_GROUPS, ROOT as MODEL_ROOT, check_models,
    install_approved_models, model_sources,
)

RECORDINGS_DIR = Path.home() / "Documents" / APP_NAME / "녹음"


def launch(settings) -> None:
    root = tk.Tk()
    configure_window(root, settings)
    root.mainloop()


def review_model_sources(root, task_started, task_finished, use_models, checks, *, active, device, required=()) -> None:
    dialog = tk.Toplevel(root)
    dialog.title("필요한 모델 다운로드" if required else "모델 출처")
    dialog.transient(root)
    dialog.minsize(610, 500)
    body = ttk.Frame(dialog, padding=16)
    body.pack(expand=True, fill="both")
    ttk.Label(body, text="항목마다 모델 하나를 고르고, 아래 주소를 확인해 주세요.").pack(anchor="w")
    ttk.Label(body, text=f"저장 위치  {MODEL_ROOT}", style="Muted.TLabel", wraplength=570).pack(anchor="w", pady=(3, 8))

    checks = dict(checks)
    selected = []
    buttons = []
    file_status = {}
    choices = ttk.Frame(body)
    choices.pack(fill="x")
    choices.columnconfigure((1, 2), weight=1)
    for row, (label, options) in enumerate(MODEL_GROUPS):
        variable = tk.StringVar(value=next((key for key in options if key in active), options[0]))
        selected.append(variable)
        ttk.Label(choices, text=label).grid(row=row, column=0, sticky="nw", padx=(0, 10), pady=(4, 0))
        for column, key in enumerate(options, 1):
            model = ttk.Frame(choices)
            model.grid(row=row, column=column, sticky="ew", pady=(0, 5))
            other = options[2 - column]
            title = MODELS[key].title
            title = title.removeprefix("Korean Streaming ").replace("Pyannote Segmentation ", "Pyannote ")
            button = ttk.Checkbutton(model, text=title, variable=variable, onvalue=key, offvalue=other)
            button.pack(anchor="w")
            buttons.append(button)
            file_status[key] = tk.StringVar()
            ttk.Label(model, textvariable=file_status[key], style="Muted.TLabel").pack(anchor="w", padx=20)
        ttk.Button(choices, text="배포 페이지",
                   command=lambda variable=variable: webbrowser.open(MODELS[variable.get()].page)).grid(
                       row=row, column=3, sticky="ne", padx=(8, 0))

    compute = ttk.Frame(body, padding=(0, 6))
    compute.pack(fill="x")
    device_choice = tk.StringVar(value=device)
    ttk.Label(compute, text="화자 분석 장치").pack(side="left", padx=(0, 10))
    for value, title in (("cpu", "CPU"), ("cuda", "GPU 우선 (CUDA)")):
        button = ttk.Radiobutton(compute, text=title, variable=device_choice, value=value)
        button.pack(side="left", padx=(0, 10))
        buttons.append(button)
    ttk.Label(compute, text="Zipformer는 CPU에서 실행", style="Muted.TLabel").pack(side="left")

    contents = ttk.Frame(body)
    contents.pack(expand=True, fill="both")
    scroll = ttk.Scrollbar(contents)
    scroll.pack(side="right", fill="y")
    addresses = tk.Text(contents, width=78, height=8, wrap="char", yscrollcommand=scroll.set,
                        padx=10, pady=10, **theme.EDITOR)
    addresses.pack(side="left", expand=True, fill="both")
    scroll.configure(command=addresses.yview)
    task_status = tk.StringVar()
    ttk.Label(body, textvariable=task_status, wraplength=570).pack(anchor="w", fill="x", pady=(10, 4))
    progressbar = ttk.Progressbar(body, maximum=100, mode="determinate")
    progressbar.pack(fill="x")
    tasks = SimpleQueue()
    busy = False

    def selected_keys():
        return tuple(variable.get() for variable in selected)

    def update_controls():
        for key, label in file_status.items():
            result = checks.get(key)
            detail = "미확인" if result is None else "다운로드 필요" if result else "확인 완료"
            label.set(f"사용 중 · {detail}" if key in active else detail)
        ready = all(checks.get(key) == [] for key in selected_keys())
        use_button.configure(state="normal" if not busy and ready else "disabled")
        download_button.configure(state="normal" if not busy and not ready else "disabled")

    def show_sources(*_):
        addresses.configure(state="normal")
        addresses.delete("1.0", "end")
        addresses.insert("1.0", model_sources(selected_keys(), show_size=True))
        addresses.configure(state="disabled")
        task_status.set("")
        progressbar.configure(value=0)
        update_controls()

    def close_dialog():
        if not busy:
            dialog.destroy()

    def start_task(download_keys=()):
        nonlocal busy
        keys = selected_keys()
        device = device_choice.get()
        busy = True
        task_started(bool(download_keys))
        for widget in (*buttons, check_button, close_button):
            widget.state(["disabled"])
        update_controls()
        progressbar.configure(mode="indeterminate", value=0)
        progressbar.start(65)

        def work():
            checked = {}
            replaced = []
            error = None
            try:
                for index, key in enumerate(keys):
                    title = MODELS[key].title
                    tasks.put(("status", f"{title} · SHA-256 확인 중…"))
                    invalid = check_models(MODEL_ROOT, model=key)
                    checked[key] = invalid
                    if key in download_keys and invalid:
                        install_approved_models(
                            lambda message: tasks.put(("status", f"{title} · {message}")),
                            root=MODEL_ROOT, model=key, overwrite=True,
                            progress=lambda update: tasks.put(("progress", (index, title, update))),
                        )
                        checked[key] = []
                        replaced.append(key)
                    tasks.put(("complete", index + 1))
            except Exception as exc:
                error = str(exc)
            tasks.put(("done", (checked, tuple(replaced), error)))

        def poll_task():
            nonlocal busy
            while True:
                try:
                    kind, item = tasks.get_nowait()
                except Empty:
                    dialog.after(60, poll_task)
                    return
                if kind == "status":
                    task_status.set(item)
                elif kind == "progress":
                    index, title, update = item
                    task_status.set(f"{title} · 다운로드 중…")
                    if update.total:
                        fraction = min(1, update.received / update.total)
                        completed = (update.number - 1 + fraction) / update.count
                        progressbar.stop()
                        progressbar.configure(mode="determinate", value=100 * (index + completed) / len(keys))
                elif kind == "complete":
                    progressbar.stop()
                    progressbar.configure(mode="determinate", value=100 * item / len(keys))
                else:
                    checked, replaced, error = item
                    checks.update(checked)
                    ready = all(checks.get(key) == [] for key in keys)
                    progressbar.stop()
                    progressbar.configure(mode="determinate", value=100 if ready and error is None else 0)
                    task_status.set(error or ("선택 모델 확인 완료" if ready else "누락 또는 SHA-256 불일치"))
                    busy = False
                    for widget in (*buttons, check_button, close_button):
                        widget.state(["!disabled"])
                    update_controls()
                    if task_finished(checked, replaced, error, close_dialog) and download_keys and ready:
                        use_models(keys, device, close_dialog)
                    return

        Thread(target=work, name="ModelDownload" if download_keys else "ModelCheck", daemon=True).start()
        dialog.after(60, poll_task)

    def approve():
        missing = [key for key in selected_keys() if checks.get(key) != []]
        summary = "\n".join(f"{MODELS[key].title} · {MODELS[key].size_summary}" for key in missing)
        if messagebox.askokcancel("모델 다운로드",
                                  f"확인한 주소에서 필요한 모델을 일괄 다운로드하고 사용할까요?\n\n{summary}",
                                  parent=dialog):
            start_task(tuple(missing))

    actions = ttk.Frame(body, padding=(0, 8, 0, 0))
    actions.pack(fill="x")
    close_button = ttk.Button(actions, text="닫기", command=close_dialog)
    close_button.pack(side="right")
    download_button = ttk.Button(actions, text="선택 모델 일괄 다운로드", command=approve, style="Primary.TButton")
    download_button.pack(side="right", padx=6)
    use_button = ttk.Button(actions, text="선택 구성 사용",
                            command=lambda: use_models(selected_keys(), device_choice.get(), close_dialog))
    use_button.pack(side="right")
    check_button = ttk.Button(actions, text="선택 모델 확인", command=start_task)
    check_button.pack(side="left")

    traces = [(variable, variable.trace_add("write", show_sources)) for variable in selected]

    def release_source_traces(event):
        if event.widget == dialog:
            for variable, trace in traces:
                variable.trace_remove("write", trace)

    dialog.bind("<Destroy>", release_source_traces, add="+")
    show_sources()
    dialog.protocol("WM_DELETE_WINDOW", close_dialog)
    dialog.grab_set()
    dialog.focus_set()

def caption_heading(event: TranscriptEvent, transcript: Transcript) -> str:
    speaker = f"화자 {transcript.speaker_label(event.speaker)}"
    if event.final:
        timing = f"{caption_time(event.start)} - {caption_time(event.end)}"
    else:
        timing = "발성 중" if event.speaking else "확정 중"
    return f"{speaker}   {timing}"


def edit_adaptation_text(root, current: str, weight: float, order: int, apply) -> None:
    dialog = tk.Toplevel(root)
    dialog.title("예상 용어 입력")
    dialog.transient(root)
    dialog.geometry("650x440")
    dialog.minsize(470, 360)
    frame = ttk.Frame(dialog, padding=14)
    frame.pack(fill="both", expand=True)
    ttk.Label(frame, text="회의에서 나올 용어나 문장을 입력하거나 UTF-8 TXT·JSON 파일을 불러오세요.",
              wraplength=580).pack(anchor="w")
    ttk.Label(frame, text='JSON 예시  ["팀 이름", "회의에서 자주 나올 문장"]',
              style="Muted.TLabel").pack(anchor="w", pady=(4, 8))
    body = ttk.Frame(frame)
    body.pack(fill="both", expand=True)
    scroll = ttk.Scrollbar(body)
    scroll.pack(side="right", fill="y")
    editor = tk.Text(body, wrap="word", undo=True, yscrollcommand=scroll.set,
                     padx=9, pady=8, font=(theme.FONT, 11), **theme.EDITOR)
    editor.pack(fill="both", expand=True)
    editor.insert("1.0", current)
    scroll.configure(command=editor.yview)

    def import_file():
        selected = filedialog.askopenfilename(title="예상 용어 파일 불러오기", parent=dialog,
                                               filetypes=[("텍스트 파일", "*.txt"), ("JSON 파일", "*.json")])
        if selected:
            try:
                text = read_corpus_file(Path(selected))
            except (OSError, ValueError) as exc:
                messagebox.showerror("예상 용어 파일 오류", str(exc), parent=dialog)
                return
            editor.delete("1.0", "end")
            editor.insert("1.0", text)

    options = ttk.Frame(frame, padding=(0, 8, 0, 0))
    options.pack(fill="x")
    ttk.Button(options, text="TXT·JSON 파일 불러오기", command=import_file).pack(side="left")
    weight_value = tk.StringVar(value=str(weight))
    ttk.Spinbox(options, from_=0, to=1, increment=0.05, textvariable=weight_value, width=7).pack(side="right")
    ttk.Label(options, text="LM 가중치 (0~1)").pack(side="right", padx=8)
    order_choice = ttk.Combobox(options, values=tuple(LM_ORDERS), width=3, state="readonly")
    order_choice.set(str(order))
    order_choice.pack(side="right", padx=(0, 8))
    ttk.Label(options, text="N-gram 차수").pack(side="right", padx=(0, 4))

    def confirm():
        text = editor.get("1.0", "end-1c").strip()
        try:
            corpus_lines(text)
        except ValueError as exc:
            messagebox.showerror("예상 용어 입력 오류", str(exc), parent=dialog)
            return
        try:
            value = float(weight_value.get())
        except ValueError:
            value = -1
        if not 0 <= value <= 1:
            messagebox.showerror("가중치 입력 오류", "LM 가중치는 0~1 사이 숫자를 입력하세요.", parent=dialog)
            return
        apply(text, value, int(order_choice.get()))
        dialog.destroy()

    buttons = ttk.Frame(frame, padding=(0, 8, 0, 0))
    buttons.pack(fill="x")
    ttk.Button(buttons, text="취소", command=dialog.destroy).pack(side="right")
    ttk.Button(buttons, text="적용", command=confirm, style="Primary.TButton").pack(side="right", padx=6)
    dialog.grab_set()
    editor.focus_set()


def configure_window(root: tk.Tk, settings) -> None:
    empty_adaptation = ("", settings.lm_weight, settings.lm_order)
    adaptation = (settings.adaptation_text.strip(), settings.lm_weight, settings.lm_order)
    settings = replace(settings, adaptation_text="")
    root.title(f"{APP_NAME} · 회의록 속기")
    theme.window_icon(root, default=True)
    width = min(1320, root.winfo_screenwidth() - 48)
    height = min(800, root.winfo_screenheight() - 90)
    root.geometry(f"{width}x{height}+{max(0, (root.winfo_screenwidth() - width) // 2)}+24")
    root.minsize(820, 570)
    theme.apply_theme(root)
    root.after_idle(theme.dark_title, root)

    menu = tk.Menu(root)
    file_menu = tk.Menu(menu, tearoff=False)
    model_menu = tk.Menu(menu, tearoff=False)
    layout_menu = tk.Menu(menu, tearoff=False)
    menu.add_cascade(label="파일", menu=file_menu)
    menu.add_cascade(label="모델", menu=model_menu)
    menu.add_cascade(label="작업 공간", menu=layout_menu)
    root.configure(menu=menu)
    docks = DockPanels(root, layout_menu)

    header = docks.add("세션", 220, side="right")
    status = tk.StringVar()
    clock = tk.StringVar(value="00:00:00")
    indicator = ttk.Frame(header, padding=(10, 0))
    indicator.pack(fill="x")
    ttk.Label(indicator, textvariable=clock, style="Clock.TLabel", width=9).pack(side="left")
    recording = ttk.Label(indicator, text="준비", style="Status.TLabel")
    recording.pack(side="left", padx=(6, 10))
    actions = ttk.Frame(header, padding=(10, 2))
    actions.pack(side="bottom", fill="x")
    status_label = ttk.Label(header, textvariable=status, wraplength=250, style="Muted.TLabel")
    status_label.pack(fill="both", expand=True, padx=10, pady=(0, 4))
    status_label.bind("<Configure>", lambda event: status_label.configure(wraplength=max(80, event.width)))

    panel = docks.add("입력 및 모델", 268, side="left")
    ttk.Label(panel, text="입력 소스").pack(anchor="w", padx=12, pady=(10, 4))
    input_box = ttk.Combobox(panel, state="readonly", width=17,
                            values=("시스템 소리", "마이크", "시스템 소리 + 마이크"))
    input_box.current(0)
    input_box.pack(fill="x", padx=12)
    device_status = tk.StringVar(value="Windows 기본 마이크 사용")
    ttk.Label(panel, textvariable=device_status, style="Muted.TLabel", wraplength=210).pack(
        anchor="w", padx=12, pady=(3, 4))
    refresh_button = ttk.Button(panel, text="장치 새로 고침", command=lambda: refresh_devices())
    refresh_button.pack(anchor="w", padx=12, pady=(0, 8))
    ttk.Label(panel, text="화자 수 · 최대 인원").pack(anchor="w", padx=12, pady=(0, 4))
    speaker_box = ttk.Combobox(panel, state="readonly", width=10,
                              values=("자동", *(f"{count}명" for count in range(1, 27))))
    speaker_box.current(0)
    speaker_box.pack(fill="x", padx=12)
    model_buttons = ttk.Frame(panel, padding=(12, 10))
    model_buttons.pack(fill="x")

    materials = docks.add("회의 자료", 145, side="left", expand=True)
    corpus_status = tk.StringVar(value="텍스트 입력됨" if adaptation[0] else "예상 용어 미입력")
    ttk.Label(materials, textvariable=corpus_status, style="Muted.TLabel").pack(anchor="w", padx=12, pady=(8, 5))
    ttk.Button(materials, text="자료 첨부", state="disabled").pack(fill="x", padx=12, pady=(0, 3))
    adaptation_button = ttk.Button(materials, text="예상 용어 입력", command=lambda: edit_adaptation_text(
        root, *adaptation, set_adaptation_text))
    adaptation_button.pack(fill="x", padx=12, pady=(0, 3))
    usage = tk.StringVar()

    captions = docks.add("실시간 전사", 235, expand=True)
    footer = docks.add("화자별 발언 구간", 207)
    timeline_header = ttk.Frame(footer)
    timeline_header.pack(fill="x", pady=(0, 4))
    ttk.Label(timeline_header, textvariable=usage, style="Muted.TLabel").pack(side="right", padx=8)
    waveform = tk.Canvas(footer, height=53, bg=theme.PANEL, borderwidth=0, highlightthickness=0)
    waveform.pack(fill="x")
    track_area = ttk.Frame(footer)
    track_area.pack(fill="both", expand=True)
    timeline = tk.Canvas(track_area, height=85, bg=theme.PANEL, borderwidth=0, highlightthickness=0,
                         yscrollincrement=22)
    track_scroll = ttk.Scrollbar(track_area, command=timeline.yview)
    track_scroll.pack(side="right", fill="y")
    timeline.configure(yscrollcommand=track_scroll.set)
    timeline.pack(fill="both", expand=True)

    scroll = ttk.Scrollbar(captions)
    scroll.pack(side="right", fill="y")
    view = tk.Text(
        captions, wrap="word", width=1, height=5, font=(theme.FONT, 14),
        padx=6, state="disabled", yscrollcommand=scroll.set, **theme.EDITOR,
    )
    view.pack(expand=True, fill="both", padx=(8, 3), pady=7)
    scroll.configure(command=view.yview)
    view.tag_config("empty", foreground=theme.MUTED, lmargin1=16, spacing1=10)
    view.tag_config("gap", font=(theme.FONT, 8))
    for index, (accent, surface) in enumerate((*theme.PALETTE, (theme.ORANGE, "#392b26"),
                                               (theme.MUTED, theme.PANEL))):
        view.tag_config(f"card{index}", background=surface, lmargin1=20, lmargin2=20, rmargin=20)
        view.tag_config(f"title{index}", foreground=accent, font=(theme.FONT, 11, "bold"), spacing1=10, spacing3=5)
    view.tag_config("body", spacing3=12)

    transcript = Transcript()
    events = SimpleQueue()
    stop = Event()
    running = False
    model_task_active = False
    loading_models = False
    model_checks = None
    activity = None
    loaded_models: LoadedModels | None = None
    loaded_adaptation: tuple[str, float, int] | None = None
    closing = False
    detected_speakers = set()
    elapsed = 0
    peaks = AudioPeaks()
    pause = CapturePause()
    paused = False
    last_render = None
    render_format = None
    rendered_count = 0
    last_final_start = -1
    poll_id = None

    def redraw_timeline(_event=None):
        draw_timeline(waveform, timeline, transcript, elapsed, peaks)

    def insert_card(event):
        index = speaker_color(event.speaker)
        if not event.final:
            index = len(theme.PALETTE)
        elif event.speaker == UNKNOWN_SPEAKER:
            index = len(theme.PALETTE) + 1
        card = f"card{index}"
        if not view.compare("end-1c", "==", "end-1c linestart"):
            view.insert("end-1c", "\n", "gap")
        view.insert("end-1c", caption_heading(event, transcript) + "\n", (card, f"title{index}"))
        view.insert("end-1c", (event.text or "전사 중…") + "\n", (card, "body"))
        view.insert("end-1c", "\n", "gap")

    def render():
        nonlocal last_render, render_format, rendered_count, last_final_start
        final = transcript.merged if transcript.merged is not None else transcript.final
        partial = sorted(transcript.partial.values(), key=lambda event: event.start)
        display = (transcript, transcript.merged is not None, transcript.edited_text, dict(transcript.speaker_names))
        current = (display, len(final), partial, running, paused)
        if current == last_render:
            return
        last_render = current
        at_bottom = view.yview()[1] >= 0.995
        old_line = view.index("@0,0")
        view.configure(state="normal")
        new_final = final[rendered_count:]
        if display != render_format or any(event.start < last_final_start for event in new_final):
            view.delete("1.0", "end-1c")
            render_format = display
            new_final = final
            last_final_start = -1
        else:
            view.delete("pending", "end-1c")
        if transcript.edited_text is not None:
            view.insert("end-1c", transcript.edited_text, "body")
        else:
            for event in sorted(new_final, key=lambda event: event.start):
                insert_card(event)
                last_final_start = event.start
        rendered_count = len(final)
        view.mark_set("pending", "end-1c")
        view.mark_gravity("pending", tk.LEFT)
        if transcript.edited_text is None:
            for event in partial:
                insert_card(event)
            if paused:
                view.insert("end-1c", "일시 정지 중", "empty")
            elif running and not partial:
                view.insert("end-1c", "다음 발화 대기 중…", "empty")
            elif not final and not partial:
                view.insert("end-1c", "입력을 선택하고 시작하세요.", "empty")
        view.configure(state="disabled")
        if at_bottom:
            view.see("end")
        else:
            view.yview(old_line)

    def toggle_pause():
        nonlocal paused
        paused = not paused
        pause.set(paused)
        pause_button.configure(text="재개" if paused else "일시 정지")
        recording.configure(text="일시 정지" if paused else "● 녹음·속기 중",
                            style="Status.TLabel" if paused else "Recording.TLabel")
        render()

    def refresh_devices():
        refresh_button.configure(state="disabled")
        device_status.set("오디오 장치를 확인하는 중…")

        def work():
            try:
                devices = list_devices()
                microphone = default_microphone_id()
                count = sum(device.loopback for device in devices)
                mic_status = "기본 마이크 사용 가능" if any(
                    not device.loopback and device.id == microphone for device in devices) else "기본 마이크 없음"
                message = f"재생 장치 {count}개 · {mic_status}"
            except (OSError, RuntimeError) as exc:
                message = f"장치 확인 오류 · {exc}"
            events.put(("devices", message))

        Thread(target=work, name="AudioDeviceList", daemon=True).start()

    def control():
        nonlocal running, transcript, elapsed, peaks, pause, paused
        if running:
            stop.set()
            start.configure(state="disabled")
            pause_button.configure(state="disabled")
            recording.configure(text="종료 중", style="Status.TLabel")
            status.set("대기 중인 오디오를 처리하고 있습니다…")
            return
        models = loaded_models
        if loading_models or model_task_active or models is None or loaded_adaptation != adaptation:
            return
        mode = input_box.current()
        if not confirm_save(new_session=True):
            return
        count = speaker_box.current()
        session_settings = replace(settings, max_speakers=count) if count > 0 else settings
        recording_path = RECORDINGS_DIR / datetime.now().strftime("%Y-%m-%d_%H-%M-%S_%f.wav")
        transcript = Transcript()
        detected_speakers.clear()
        save_button.configure(state="disabled")
        edit_button.configure(state="disabled")
        rename_button.configure(state="disabled")
        usage.set("")
        elapsed = 0
        peaks = AudioPeaks()
        pause = CapturePause()
        paused = False
        timeline.yview_moveto(0)
        view.yview_moveto(0)
        clock.set(caption_time(elapsed, clock=True))
        stop.clear()
        running = True
        render()
        redraw_timeline()
        status.set("오디오 입력 준비 중…")
        recording.configure(text="시작 중", style="Status.TLabel")
        start.configure(text="종료", style="Stop.TButton")
        pause_button.configure(text="일시 정지", state="normal")
        input_box.configure(state="disabled")
        speaker_box.configure(state="disabled")
        update_model_controls()

        def work():
            try:
                result = run_session(
                    session_settings, stop, lambda event: events.put(("text", event)),
                    lambda msg: events.put(("status", msg)),
                    lambda data: events.put(("metrics", data)),
                    include_system=mode != 1, use_default_microphone=mode != 0, pause=pause,
                    audio_level=lambda sample, peak: events.put(("level", (sample, peak))),
                    speaker_activity=lambda start, end, speakers: events.put(("activity", (start, end, speakers))),
                    models=models, recording_path=recording_path,
                )
                try:
                    result.save(recording_path.with_suffix(".metrics.json"))
                    message = f"녹음과 xRT 저장 · {recording_path.name}"
                except OSError as exc:
                    message = f"녹음 저장 · {recording_path.name} · xRT 저장 오류: {exc}"
                events.put(("done", message))
            except Exception as exc:
                events.put(("done", f"세션 오류 · {exc}"))

        Thread(target=work, name="Transcription", daemon=True).start()

    def required_model_paths():
        paths = set(settings.models.values())
        tokens = settings.models.get("tokens")
        if tokens is not None and tokens.is_relative_to(MODEL_ROOT):
            tokenizer = tokens.with_name("bpe.model")
            if tokenizer.relative_to(MODEL_ROOT).as_posix() in CHECKSUMS:
                paths.add(tokenizer)
        return paths

    def required_downloads():
        paths = required_model_paths()
        return tuple(key for key, invalid in (model_checks or {}).items()
                     if any(MODEL_ROOT / file in paths for file in invalid))

    def show_model_activity(title, message):
        nonlocal activity
        if activity is None:
            dialog = tk.Toplevel(root)
            dialog.transient(root)
            dialog.minsize(420, 108)
            dialog.protocol("WM_DELETE_WINDOW", lambda: None)
            frame = ttk.Frame(dialog, padding=16)
            frame.pack(fill="both", expand=True)
            title_label = ttk.Label(frame, style="Section.TLabel")
            title_label.pack(anchor="w")
            detail_label = ttk.Label(frame, wraplength=380, style="Muted.TLabel")
            detail_label.pack(anchor="w", pady=(4, 12))
            bar = ttk.Progressbar(frame, mode="indeterminate")
            bar.pack(fill="x")
            bar.start(65)
            activity = dialog, title_label, detail_label, bar
        dialog, title_label, detail_label, _ = activity
        dialog.title(title)
        title_label.configure(text=title)
        detail_label.configure(text=message)
        status.set(message)

    def dismiss_model_activity():
        nonlocal activity
        dialog, _, _, bar = activity
        bar.stop()
        dialog.destroy()
        activity = None

    def show_model_sources(*, required=()):
        device = "cpu" if {settings.segmentation_device, settings.embedding_device} == {"cpu"} else "cuda"
        review_model_sources(root, begin_model_task, finish_model_task, use_selected_models, model_checks or {},
                             active=settings.active_models(), device=device, required=required)

    def update_model_controls():
        idle = not (running or model_task_active or loading_models)
        needs_load = loaded_models is None or loaded_adaptation != adaptation
        if not running:
            start.configure(state="normal" if idle and not needs_load else "disabled")
        can_load = model_checks is not None and not required_downloads()
        load_button.configure(text="모델 로딩" if loaded_models is None else "LM 적용",
                              state="normal" if idle and can_load and needs_load else "disabled")
        source_button.configure(state="normal" if idle else "disabled")
        adaptation_button.configure(state="normal" if idle else "disabled")
        for item in ("모델 다운로드 및 확인", "모델 다시 로딩"):
            model_menu.entryconfigure(item, state="normal" if idle else "disabled")

    def set_adaptation_text(text: str, weight: float, order: int):
        nonlocal adaptation
        updated = (text, weight, order)
        if updated == adaptation:
            return
        adaptation = updated
        corpus_status.set(f"{order}-gram · 가중치 {weight:g}" if text else "예상 용어 미입력")
        if loaded_models is not None:
            status.set("모델 로딩 완료 · 시작을 누르세요" if loaded_adaptation == updated else
                       "LM 적용을 눌러 예상 용어 설정을 반영하세요")
        update_model_controls()

    def begin_model_load():
        nonlocal loading_models
        loading_models = True
        requested = adaptation
        requested_settings = replace(settings, adaptation_text=requested[0], lm_weight=requested[1], lm_order=requested[2])
        previous_models = loaded_models
        update_model_controls()
        show_model_activity("모델 로딩 중", "음성 인식과 화자 구분 모델을 준비하고 있습니다…" if previous_models is None else
                            "Zipformer 언어 모델 설정을 적용하는 중…")

        def work():
            message = ""
            notices = []

            def report(text):
                nonlocal message
                message = text
                events.put(("model_status", text))

            try:
                if previous_models is None:
                    models = load_models(requested_settings, report, notify=notices.append)
                else:
                    report("Zipformer 언어 모델 설정을 적용하는 중…")
                    requested_settings.check_files(verify_checksum=True, keys=ASR_MODEL_KEYS)
                    models = replace(previous_models, recognizer=load_recognizer(requested_settings, report,
                                                                                notify=notices.append))
            except Exception as exc:
                events.put(("loaded", (None, str(exc), requested, message, [])))
            else:
                events.put(("loaded", (models, None, requested, message, notices)))

        Thread(target=work, name="ModelLoad", daemon=True).start()

    def begin_model_check(*, reset_lm: bool = True):
        nonlocal model_task_active, model_checks, loaded_models, loaded_adaptation, adaptation
        model_task_active = True
        model_checks = None
        loaded_models = None
        loaded_adaptation = None
        if reset_lm:
            adaptation = empty_adaptation
            corpus_status.set("예상 용어 미입력")
        update_model_controls()
        show_model_activity("모델 확인 중", "저장된 모델의 SHA-256을 확인하고 있습니다…")

        def work():
            try:
                checks = {key: check_models(MODEL_ROOT, model=key) for key in MODELS}
            except (OSError, ValueError) as exc:
                events.put(("models_checked", (None, str(exc))))
            else:
                events.put(("models_checked", (checks, None)))

        Thread(target=work, name="ModelCheck", daemon=True).start()

    def use_selected_models(keys, device, close_dialog):
        nonlocal settings
        updated = replace(settings, segmentation_device=device, embedding_device=device)
        for key in keys:
            updated = updated.with_model(key)
        try:
            updated.save_model_selection()
        except OSError as exc:
            messagebox.showerror("모델 선택 저장 오류", str(exc), parent=root)
            return
        settings = updated
        close_dialog()
        begin_model_check()

    def load_or_apply_lm():
        if loaded_models is None:
            begin_model_check()
        else:
            begin_model_load()

    def begin_model_task(transfer: bool):
        nonlocal model_task_active
        model_task_active = True
        update_model_controls()
        status.set("모델 다운로드 중…" if transfer else "모델 파일 확인 중…")

    def finish_model_task(checked, replaced, error, close_dialog):
        nonlocal model_task_active, model_checks, loaded_models
        model_task_active = False
        if model_checks is None:
            model_checks = {}
        model_checks.update(checked)
        paths = required_model_paths()
        if any(MODEL_ROOT / file in paths for key, invalid in checked.items()
               for file in (MODELS[key].files if key in replaced else invalid)):
            loaded_models = None
        if closing:
            close_dialog()
        elif error is not None:
            status.set("모델 파일 확인 또는 다운로드 오류")
        elif any(checked.values()):
            status.set("선택한 모델 중 다운로드가 필요한 항목이 있습니다")
        else:
            status.set("선택 모델 확인 완료")
        update_model_controls()
        return not closing and error is None

    def save():
        if not (transcript.final or transcript.speaker_seconds):
            return False
        documents = Path.home() / "Documents"
        path = filedialog.asksaveasfilename(
            title="전사 저장", defaultextension=".txt", filetypes=[("텍스트 파일", "*.txt")],
            initialdir=documents if documents.is_dir() else Path.home(),
            initialfile=f"{APP_NAME}.txt", parent=root,
        )
        if not path:
            return False
        try:
            transcript.save(Path(path))
        except OSError as exc:
            messagebox.showerror("저장 오류", str(exc), parent=root)
            return False
        return True

    def open_recordings():
        try:
            RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
            if hasattr(os, "startfile"):
                os.startfile(RECORDINGS_DIR)
            else:
                webbrowser.open(RECORDINGS_DIR.as_uri())
        except OSError as exc:
            messagebox.showerror("녹음 폴더 열기 오류", str(exc), parent=root)

    def confirm_save(*, new_session=False):
        has_previous = bool(transcript.final or transcript.speaker_seconds)
        if not transcript.has_unsaved and not (new_session and has_previous):
            return True
        prompt = (
            "새 세션을 시작하면 화면의 이전 전사가 지워집니다. 지우기 전에 TXT로 저장할까요?"
            if new_session else "현재 전사를 TXT 파일로 저장할까요?"
        )
        answer = messagebox.askyesnocancel("전사 저장", prompt, parent=root)
        return answer is False or (answer is True and save())

    def rename_speaker():
        speakers = sorted(detected_speakers)
        dialog = tk.Toplevel(root)
        dialog.title("화자 이름")
        dialog.transient(root)
        dialog.resizable(False, False)
        frame = ttk.Frame(dialog, padding=18)
        frame.pack(fill="both", expand=True)
        ttk.Label(frame, text="화자").pack(anchor="w")
        choices = ttk.Combobox(frame, values=[f"화자 {speaker}" for speaker in speakers], state="readonly")
        choices.current(0)
        choices.pack(fill="x", pady=(3, 10))
        ttk.Label(frame, text="표시 이름").pack(anchor="w")
        name = tk.StringVar()
        entry = ttk.Entry(frame, textvariable=name, width=34)
        entry.pack(fill="x", pady=(3, 12))

        def select(_event=None):
            name.set(transcript.speaker_names.get(speakers[choices.current()], ""))

        def apply(_event=None):
            speaker = speakers[choices.current()]
            display = " ".join(name.get().split())
            if display:
                transcript.speaker_names[speaker] = display
            else:
                transcript.speaker_names.pop(speaker, None)
            render()
            redraw_timeline()
            dialog.destroy()

        buttons = ttk.Frame(frame)
        buttons.pack(fill="x")
        ttk.Button(buttons, text="적용", command=apply).pack(side="right")
        ttk.Button(buttons, text="취소", command=dialog.destroy).pack(side="right", padx=6)
        choices.bind("<<ComboboxSelected>>", select)
        dialog.bind("<Return>", apply)
        dialog.bind("<Escape>", lambda _: dialog.destroy())
        select()
        dialog.grab_set()
        entry.focus_set()

    def edit_transcript():
        dialog = tk.Toplevel(root)
        dialog.title("전사 편집")
        dialog.transient(root)
        dialog.geometry("760x475")
        frame = ttk.Frame(dialog, padding=12)
        frame.pack(expand=True, fill="both")
        scroll = ttk.Scrollbar(frame)
        scroll.pack(side="right", fill="y")
        editor = tk.Text(frame, undo=True, wrap="word", font=(theme.FONT, 12),
                         yscrollcommand=scroll.set, padx=12, pady=10, **theme.EDITOR)
        editor.pack(expand=True, fill="both")
        scroll.configure(command=editor.yview)
        editor.insert("1.0", transcript.text())
        editor.edit_reset()

        def apply():
            edited = editor.get("1.0", "end-1c").rstrip()
            transcript.edited_text = edited + "\n" if edited else ""
            rename_button.configure(state="disabled")
            render()
            dialog.destroy()

        actions = ttk.Frame(dialog, padding=(12, 0, 12, 12))
        actions.pack(fill="x")
        ttk.Button(actions, text="취소", command=dialog.destroy).pack(side="right")
        ttk.Button(actions, text="적용", command=apply).pack(side="right", padx=6)
        dialog.grab_set()
        editor.focus_set()

    def poll():
        nonlocal running, closing, loading_models, loaded_models, loaded_adaptation, model_task_active, model_checks
        nonlocal elapsed, paused, poll_id
        poll_id = None
        changed = False
        while True:
            try:
                kind, item = events.get_nowait()
            except Empty:
                break
            if kind == "text":
                transcript.update(item)
                if item.speaker != UNKNOWN_SPEAKER:
                    detected_speakers.add(item.speaker)
                changed = True
            elif kind == "level":
                peaks.update(*item)
            elif kind == "activity":
                peaks.activity(*item)
            elif kind == "devices":
                device_status.set(item)
                refresh_button.configure(state="normal")
            elif kind == "metrics":
                devices = " · ".join(f"{name} {device.upper()}" for name, device in item.devices.items())
                gpu = ""
                if item.vram_mib is not None:
                    gpu = f" · VRAM {item.vram_mib:.0f} MiB"
                if item.gpu_percent is not None:
                    gpu = f" · GPU {item.gpu_percent}%{gpu}"
                dropped = f" · 유실 {item.dropped_frames:,} 샘플" if item.dropped_frames else ""
                pending = f" · 처리 대기 {item.pending_seconds:.1f}초" if item.pending_seconds >= 1 else ""
                speed = f"xRT {item.rtf:.2f} · " if item.audio_seconds else ""
                usage.set(f"{speed}{devices}{gpu}{dropped}{pending}")
                transcript.speaker_seconds = item.speaker_seconds
                elapsed = round((item.audio_seconds + item.pending_seconds) * RATE)
                clock.set(caption_time(elapsed, clock=True))
                if running and not paused and not stop.is_set():
                    recording.configure(text="● 녹음·속기 중", style="Recording.TLabel")
                changed = True
            elif kind == "done":
                status.set(item)
                running = False
                paused = False
                transcript.finish()
                recording.configure(text="세션 종료", style="Status.TLabel")
                start.configure(text="시작", style="Primary.TButton")
                pause_button.configure(text="일시 정지", state="disabled")
                input_box.configure(state="readonly")
                speaker_box.configure(state="readonly")
                update_model_controls()
                edit_button.configure(state="normal" if transcript.final else "disabled")
                changed = True
            elif kind == "models_checked":
                model_checks, error = item
                model_task_active = False
                required = required_downloads()
                if closing or error is not None or required:
                    dismiss_model_activity()
                    update_model_controls()
                    if error is not None:
                        status.set(f"모델 확인 오류 · {error}")
                    elif not closing:
                        status.set("모델 다운로드가 필요합니다")
                        show_model_sources(required=required)
                else:
                    begin_model_load()
            elif kind == "model_status":
                status.set(item)
                _, _, detail_label, _ = activity
                detail_label.configure(text=item)
            elif kind == "loaded":
                models, error, requested, message, notices = item
                loading_models = False
                dismiss_model_activity()
                if error is not None:
                    status.set(f"모델 로딩 오류 · {error}")
                else:
                    loaded_models = models
                    loaded_adaptation = requested
                    if requested[0] and requested[1] and message:
                        status.set(f"{message} · 시작을 누르세요")
                    else:
                        status.set("모델 로딩 완료 · 시작을 누르세요")
                    if notices and not closing:
                        messagebox.showwarning("언어 모델 학습 알림", "\n\n".join(notices), parent=root)
                update_model_controls()
            else:
                status.set(item)
        if changed:
            render()
            redraw_timeline()
            rename_button.configure(state="normal" if detected_speakers and transcript.edited_text is None else "disabled")
            save_button.configure(state="normal" if transcript.final or transcript.speaker_seconds else "disabled")
        if closing and not (running or model_task_active or loading_models):
            closing = False
            if confirm_save():
                root.destroy()
                return
        poll_id = root.after(60, poll)

    def close():
        nonlocal closing
        if running:
            closing = True
            control()
        elif model_task_active or loading_models:
            closing = True
        elif confirm_save():
            root.destroy()

    def cancel_poll(event):
        nonlocal poll, adaptation, loaded_adaptation, loaded_models
        if event.widget == root:
            if poll_id is not None:
                root.after_cancel(poll_id)
            poll = None
            adaptation = empty_adaptation
            loaded_adaptation = None
            loaded_models = None

    source_button = ttk.Button(model_buttons, text="모델 출처", command=show_model_sources)
    source_button.pack(side="left", fill="x", expand=True, padx=(0, 6))
    load_button = ttk.Button(model_buttons, text="모델 로딩", command=load_or_apply_lm, state="disabled")
    load_button.pack(side="left", fill="x", expand=True)
    start = ttk.Button(actions, text="시작", command=control, style="Primary.TButton", width=8)
    pause_button = ttk.Button(actions, text="일시 정지", command=toggle_pause, state="disabled")
    edit_button = ttk.Button(actions, text="전사 편집", command=edit_transcript, state="disabled")
    save_button = ttk.Button(actions, text="TXT 저장", command=save, state="disabled")

    def arrange_transport(_event=None):
        columns = 4 if actions.winfo_width() >= 455 else 2
        for index, button in enumerate((start, pause_button, edit_button, save_button)):
            button.grid(row=index // columns, column=index % columns, sticky="ew", padx=(0, 5), pady=(0, 2))

    actions.bind("<Configure>", arrange_transport)
    arrange_transport()
    rename_button = ttk.Button(timeline_header, text="화자 이름", command=rename_speaker, state="disabled")
    rename_button.pack(side="left", padx=10)
    model_menu.add_command(label="모델 다운로드 및 확인", command=show_model_sources)
    model_menu.add_command(label="모델 다시 로딩", command=begin_model_check)
    begin_model_check(reset_lm=False)
    waveform.bind("<Configure>", redraw_timeline)
    timeline.bind("<Configure>", redraw_timeline)
    timeline.bind("<MouseWheel>", lambda event: timeline.yview_scroll(-1 if event.delta > 0 else 1, "units"))
    file_menu.add_command(label="TXT 저장", command=save_button.invoke, accelerator="Ctrl+S")
    file_menu.add_command(label="녹음 폴더 열기", command=open_recordings)
    file_menu.add_command(label="앱 닫기", command=close)
    root.bind("<Control-s>", lambda _: save_button.invoke())
    root.bind("<Destroy>", cancel_poll, add="+")
    root.protocol("WM_DELETE_WINDOW", close)
    render()
    poll_id = root.after(60, poll)
