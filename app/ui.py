"""Windows live transcription and session controls."""
from dataclasses import replace
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, Thread
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import webbrowser

from app import APP_NAME, ui_theme as theme
from app.capture_buffer import CapturePause
from app.docking import DockPanels
from app.models import RATE
from app.pipeline import LoadedModels, TranscriptEvent, load_models
from app.session import Transcript, run_session
from app.tracking import UNKNOWN_SPEAKER
from app.ui_timeline import AudioPeaks, caption_time, draw_timeline, speaker_color
from scripts.download import MODELS, ROOT as MODEL_ROOT, install_approved_models, source_text


def launch(settings) -> None:
    root = tk.Tk()
    configure_window(root, settings)
    root.mainloop()


def review_model_sources(root, approved) -> None:
    dialog = tk.Toplevel(root)
    dialog.title("모델 출처")
    dialog.transient(root)
    dialog.minsize(520, 395)
    body = ttk.Frame(dialog, padding=12)
    body.pack(expand=True, fill="both")
    ttk.Label(body, text="모델을 선택하고 다운로드 주소를 확인하세요.").pack(anchor="w")
    selected = tk.StringVar(value=next(iter(MODELS)))
    choices = ttk.Frame(body, padding=(0, 6))
    choices.pack(fill="x")
    choices.columnconfigure(0, weight=1)
    for row, (key, spec) in enumerate(MODELS.items()):
        ttk.Radiobutton(choices, text=spec.title, variable=selected, value=key).grid(row=row, column=0, sticky="w")
        try:
            has_files = all((MODEL_ROOT / file).is_file() for file in spec.files)
        except OSError:
            has_files = False
        ttk.Label(choices, text="파일 있음" if has_files else "다운로드 필요",
                  style="Muted.TLabel").grid(row=row, column=1, sticky="e", padx=(12, 0))

    details = ttk.Frame(body, padding=(0, 0, 0, 6))
    details.pack(fill="x")
    size = tk.StringVar()
    ttk.Label(details, textvariable=size).pack(side="left")
    ttk.Button(details, text="배포 페이지", command=lambda: webbrowser.open(MODELS[selected.get()].page)).pack(
        side="right"
    )

    contents = ttk.Frame(body)
    contents.pack(expand=True, fill="both")
    scroll = ttk.Scrollbar(contents)
    scroll.pack(side="right", fill="y")
    addresses = tk.Text(contents, width=80, height=12, wrap="char", yscrollcommand=scroll.set,
                        padx=10, pady=10, **theme.EDITOR)
    addresses.pack(side="left", expand=True, fill="both")
    scroll.configure(command=addresses.yview)

    def show_source(*_):
        key = selected.get()
        size.set(MODELS[key].size_summary)
        addresses.configure(state="normal")
        addresses.delete("1.0", "end")
        addresses.insert("1.0", source_text(key))
        addresses.configure(state="disabled")

    def approve():
        key = selected.get()
        spec = MODELS[key]
        if messagebox.askokcancel(
            "모델 다운로드",
            f"확인한 배포처에서 {spec.title} 모델을 다운로드할까요?\n\n{spec.size_summary}",
            parent=dialog,
        ):
            dialog.destroy()
            approved(key)

    actions = ttk.Frame(body, padding=(0, 8, 0, 0))
    actions.pack(fill="x")
    ttk.Button(actions, text="닫기", command=dialog.destroy).pack(side="right")
    ttk.Button(actions, text="선택 모델 다운로드", command=approve).pack(side="right", padx=6)
    selected.trace_add("write", show_source)
    show_source()
    dialog.grab_set()
    dialog.focus_set()


def caption_heading(event: TranscriptEvent, transcript: Transcript) -> str:
    speaker = f"화자 {transcript.speaker_label(event.speaker)}"
    if event.final:
        timing = f"{caption_time(event.start)} - {caption_time(event.end)}"
    else:
        timing = "발성 중" if event.speaking else "확정 중"
    return f"{speaker}   {timing}"


def configure_window(root: tk.Tk, settings) -> None:
    root.title(f"{APP_NAME} · 회의록 속기")
    theme.window_icon(root, default=True)
    width = min(1320, root.winfo_screenwidth() - 48)
    height = min(800, root.winfo_screenheight() - 90)
    root.geometry(f"{width}x{height}+{max(0, (root.winfo_screenwidth() - width) // 2)}+24")
    root.minsize(820, 570)
    root.attributes("-topmost", True)
    theme.apply_theme(root)
    root.after_idle(theme.dark_title, root)

    menu = tk.Menu(root)
    file_menu = tk.Menu(menu, tearoff=False)
    layout_menu = tk.Menu(menu, tearoff=False)
    menu.add_cascade(label="파일", menu=file_menu)
    menu.add_cascade(label="패널", menu=layout_menu)
    root.configure(menu=menu)
    docks = DockPanels(root, layout_menu)

    header = docks.add("세션", 106)
    status = tk.StringVar()
    clock = tk.StringVar(value="00:00:00")
    indicator = ttk.Frame(header)
    indicator.pack(side="left", anchor="n", padx=12)
    recording = ttk.Label(indicator, text="준비", style="Status.TLabel")
    recording.pack(anchor="w")
    ttk.Label(indicator, textvariable=clock, style="Clock.TLabel", width=9).pack(anchor="w")
    ttk.Label(header, textvariable=status, wraplength=240, style="Muted.TLabel").pack(side="left", anchor="n", pady=8)
    actions = ttk.Frame(header)
    actions.pack(side="right", anchor="ne", padx=10, pady=5)

    materials = docks.add("회의 자료", 66)
    for label in ("자료 첨부", "예상 용어 입력"):
        ttk.Button(materials, text=label, state="disabled").pack(side="left", padx=6)
    ttk.Label(materials, text="준비 중", style="Muted.TLabel").pack(side="left")

    panel = docks.add("입력 및 모델", 104)
    ttk.Label(panel, text="입력").grid(row=0, column=0, sticky="w", padx=10)
    input_box = ttk.Combobox(panel, state="readonly", width=17,
                            values=("시스템 소리", "마이크", "시스템 소리 + 마이크"))
    input_box.current(0)
    input_box.grid(row=1, column=0, sticky="ew", padx=10)
    ttk.Label(panel, text="화자 수 · 최대 인원").grid(row=0, column=1, sticky="w", pady=(0, 4))
    speaker_box = ttk.Combobox(panel, state="readonly", width=10,
                              values=("자동", *(f"{count}명" for count in range(1, 27))))
    speaker_box.current(0)
    speaker_box.grid(row=1, column=1, sticky="ew", padx=(0, 12))
    ttk.Label(panel, text="마이크는 Windows 기본 입력 사용", style="Muted.TLabel").grid(
        row=2, column=0, columnspan=4, sticky="w", padx=10, pady=(2, 0))
    usage = tk.StringVar()

    captions = docks.add("실시간 전사", 235, expand=True)
    footer = docks.add("화자별 발언 구간", 190)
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
        captions, wrap="word", width=1, height=5, font=(theme.FONT, 15),
        padx=6, state="disabled", yscrollcommand=scroll.set, **theme.EDITOR,
    )
    view.pack(expand=True, fill="both")
    scroll.configure(command=view.yview)
    view.tag_config("empty", foreground=theme.MUTED, lmargin1=16, spacing1=10)
    view.tag_config("gap", font=(theme.FONT, 8))
    for index, (accent, surface) in enumerate((*theme.PALETTE, (theme.ORANGE, "#392b26"),
                                               (theme.MUTED, theme.PANEL))):
        view.tag_config(f"card{index}", background=surface, lmargin1=20, lmargin2=20, rmargin=20)
        view.tag_config(f"title{index}", foreground=accent, font=(theme.FONT, 12, "bold"), spacing1=15, spacing3=8)
    view.tag_config("body", spacing3=17)

    transcript = Transcript()
    events = SimpleQueue()
    stop = Event()
    running = False
    downloading = False
    loading_models = False
    model_files_ready = False
    loaded_models: LoadedModels | None = None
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
            view.delete("1.0", "end")
            render_format = display
            new_final = final
            last_final_start = -1
        else:
            view.delete("pending", "end")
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
        recording.configure(text="일시 정지" if paused else "● 실시간 속기 중",
                            style="Status.TLabel" if paused else "Recording.TLabel")
        render()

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
        if models is None:
            return
        mode = input_box.current()
        if not confirm_save(new_session=True):
            return
        count = speaker_box.current()
        session_settings = replace(settings, max_speakers=count) if count > 0 else settings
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
                run_session(
                    session_settings, stop, lambda event: events.put(("text", event)),
                    lambda msg: events.put(("status", msg)),
                    lambda data: events.put(("metrics", data)),
                    include_system=mode != 1, use_default_microphone=mode != 0, pause=pause,
                    audio_level=lambda sample, peak: events.put(("level", (sample, peak))),
                    speaker_activity=lambda start, end, speakers: events.put(("activity", (start, end, speakers))),
                    models=models,
                )
                events.put(("done", "세션 종료됨"))
            except Exception as exc:
                events.put(("done", str(exc)))

        Thread(target=work, name="Transcription", daemon=True).start()

    def check_model_files():
        nonlocal model_files_ready
        try:
            settings.check_files()
        except (OSError, ValueError):
            model_files_ready = False
        else:
            model_files_ready = True

    def update_model_controls():
        idle = not (running or downloading or loading_models)
        if not running:
            start.configure(state="normal" if idle and loaded_models is not None else "disabled")
        load_button.configure(state="normal" if idle and model_files_ready and loaded_models is None else "disabled")
        source_button.configure(state="normal" if idle else "disabled")

    def begin_model_load():
        nonlocal loading_models
        loading_models = True
        update_model_controls()
        status.set("모델 불러오는 중…")

        def work():
            try:
                models = load_models(settings, lambda msg: events.put(("status", msg)))
            except Exception as exc:
                events.put(("loaded", (None, str(exc))))
            else:
                events.put(("loaded", (models, None)))

        Thread(target=work, name="ModelLoad", daemon=True).start()

    def begin_download(model: str):
        nonlocal downloading, loaded_models
        downloading = True
        loaded_models = None
        update_model_controls()
        status.set(f"{MODELS[model].title} 확인 중…")

        def work():
            try:
                install_approved_models(lambda msg: events.put(("status", msg)), model=model)
            except Exception as exc:
                events.put(("downloaded", (model, str(exc))))
            else:
                events.put(("downloaded", (model, None)))

        Thread(target=work, name="ModelDownload", daemon=True).start()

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
        nonlocal running, closing, downloading, loading_models, loaded_models, elapsed, paused, poll_id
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
            elif kind == "metrics":
                devices = " · ".join(f"{name} {device.upper()}" for name, device in item.devices.items())
                gpu = ""
                if item.vram_mib is not None:
                    gpu = f" · VRAM {item.vram_mib:.0f} MiB"
                if item.gpu_percent is not None:
                    gpu = f" · GPU {item.gpu_percent}%{gpu}"
                dropped = f" · 유실 {item.dropped_frames:,} 샘플" if item.dropped_frames else ""
                pending = f" · 처리 대기 {item.pending_seconds:.1f}초" if item.pending_seconds >= 1 else ""
                usage.set(f"{devices}{gpu}{dropped}{pending}")
                transcript.speaker_seconds = item.speaker_seconds
                elapsed = round((item.audio_seconds + item.pending_seconds) * RATE)
                clock.set(caption_time(elapsed, clock=True))
                if running and not paused and not stop.is_set():
                    recording.configure(text="● 실시간 속기 중", style="Recording.TLabel")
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
            elif kind == "downloaded":
                downloading = False
                model, error = item
                check_model_files()
                update_model_controls()
                title = MODELS[model].title
                if error is not None:
                    status.set(f"{title} 다운로드 오류 · {error}")
                elif model_files_ready:
                    status.set("모델 파일 준비 완료 · 모델 로딩을 누르세요")
                else:
                    status.set(f"{title} 준비 완료 · 모델 출처에서 나머지 모델을 받으세요")
            elif kind == "loaded":
                loaded_models, error = item
                loading_models = False
                if error is not None:
                    check_model_files()
                    status.set(f"모델 로딩 오류 · {error}")
                else:
                    status.set("모델 로딩 완료 · 시작을 누르세요")
                update_model_controls()
            else:
                status.set(item)
        if changed:
            render()
            redraw_timeline()
            rename_button.configure(state="normal" if detected_speakers and transcript.edited_text is None else "disabled")
            save_button.configure(state="normal" if transcript.final or transcript.speaker_seconds else "disabled")
        if closing and not (running or downloading or loading_models):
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
        elif downloading or loading_models:
            closing = True
        elif confirm_save():
            root.destroy()

    def cancel_poll(event):
        if event.widget == root and poll_id is not None:
            root.after_cancel(poll_id)

    source_button = ttk.Button(
        panel, text="모델 출처", command=lambda: review_model_sources(root, begin_download)
    )
    source_button.grid(row=1, column=2, sticky="ew")
    load_button = ttk.Button(panel, text="모델 로딩", command=begin_model_load, state="disabled")
    load_button.grid(row=1, column=3, sticky="ew", padx=(8, 0))
    start = ttk.Button(actions, text="시작", command=control, style="Primary.TButton", width=8)
    start.pack(side="left", padx=(0, 6))
    pause_button = ttk.Button(actions, text="일시 정지", command=toggle_pause, state="disabled")
    pause_button.pack(side="left", padx=(0, 6))
    edit_button = ttk.Button(actions, text="전사 편집", command=edit_transcript, state="disabled")
    edit_button.pack(side="left", padx=(0, 6))
    save_button = ttk.Button(actions, text="TXT 저장", command=save, state="disabled")
    save_button.pack(side="left")
    rename_button = ttk.Button(timeline_header, text="화자 이름", command=rename_speaker, state="disabled")
    rename_button.pack(side="left", padx=10)
    pinned = tk.BooleanVar(value=True)
    ttk.Checkbutton(
        panel, text="항상 위", variable=pinned,
        command=lambda: docks.set_pinned(pinned.get()),
    ).grid(row=0, column=3, sticky="e")
    check_model_files()
    update_model_controls()
    status.set("모델 로딩을 누르세요" if model_files_ready else "모델 필요 · 모델 출처를 확인하세요")
    waveform.bind("<Configure>", redraw_timeline)
    timeline.bind("<Configure>", redraw_timeline)
    timeline.bind("<MouseWheel>", lambda event: timeline.yview_scroll(-1 if event.delta > 0 else 1, "units"))
    captions.bind("<Configure>", lambda event: view.pack_configure(padx=max(0, (event.width - 900) // 7)))
    file_menu.add_command(label="TXT 저장", command=save_button.invoke, accelerator="Ctrl+S")
    file_menu.add_command(label="앱 닫기", command=close)
    root.bind("<Control-s>", lambda _: save_button.invoke())
    root.bind("<Destroy>", cancel_poll, add="+")
    root.protocol("WM_DELETE_WINDOW", close)
    render()
    poll_id = root.after(60, poll)
