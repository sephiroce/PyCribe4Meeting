"""Windows live transcription and session controls."""
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, Thread
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import webbrowser

from app import ui_theme as theme
from app.audio import list_devices
from app.models import RATE
from app.pipeline import TranscriptEvent
from app.session import Transcript, run_session
from app.tracking import UNKNOWN_SPEAKER
from scripts.download import MODEL_SIZE_SUMMARY, SOURCES, install_approved_models, source_text


def launch(settings) -> None:
    root = tk.Tk()
    configure_window(root, settings)
    root.mainloop()


def review_model_sources(root, approved) -> None:
    dialog = tk.Toplevel(root)
    dialog.title("모델 출처")
    dialog.transient(root)
    dialog.minsize(480, 360)
    body = ttk.Frame(dialog, padding=12)
    body.pack(expand=True, fill="both")
    ttk.Label(body, text="배포처와 다운로드 주소를 확인한 뒤 승인하세요.").pack(anchor="w")
    ttk.Label(body, text=MODEL_SIZE_SUMMARY).pack(anchor="w", pady=(4, 0))
    links = ttk.Frame(body, padding=(0, 6))
    links.pack(fill="x")
    for title, url, _ in SOURCES:
        ttk.Button(links, text=title, command=lambda page=url: webbrowser.open(page)).pack(
            anchor="w", pady=2
        )

    contents = ttk.Frame(body)
    contents.pack(expand=True, fill="both")
    scroll = ttk.Scrollbar(contents)
    scroll.pack(side="right", fill="y")
    addresses = tk.Text(contents, width=80, height=12, wrap="char", yscrollcommand=scroll.set,
                        padx=10, pady=10, **theme.EDITOR)
    addresses.insert("1.0", source_text())
    addresses.configure(state="disabled")
    addresses.pack(side="left", expand=True, fill="both")
    scroll.configure(command=addresses.yview)

    def approve():
        if messagebox.askokcancel(
            "모델 다운로드",
            f"확인한 배포처에서 기본 모델을 다운로드할까요?\n\n{MODEL_SIZE_SUMMARY}",
            parent=dialog,
        ):
            dialog.destroy()
            approved()

    actions = ttk.Frame(body, padding=(0, 8, 0, 0))
    actions.pack(fill="x")
    ttk.Button(actions, text="닫기", command=dialog.destroy).pack(side="right")
    ttk.Button(actions, text="모델 다운로드", command=approve).pack(side="right", padx=6)
    dialog.grab_set()
    dialog.focus_set()


def caption_time(sample: int, *, clock: bool = False) -> str:
    minutes, seconds = divmod(sample // RATE, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}" if hours or clock else f"{minutes:02}:{seconds:02}"


def caption_heading(event: TranscriptEvent, transcript: Transcript) -> str:
    speaker = f"화자 {transcript.speaker_label(event.speaker)}"
    if event.final:
        timing = f"{caption_time(event.start)} - {caption_time(event.end)}"
    else:
        timing = "발성 중" if event.speaking else "확정 중"
    return f"{speaker}   {timing}"


def speaker_color(speaker: str) -> int:
    return (ord(speaker) - ord("A")) % len(theme.PALETTE) if speaker != UNKNOWN_SPEAKER else 0


class AudioPeaks:
    """Bounded peak levels for drawing a waveform without storing audio."""

    def __init__(self):
        self.samples_per_peak = RATE // 10
        self.values: list[float] = []

    def update(self, sample: int, peak: float) -> None:
        while sample // self.samples_per_peak >= 1200:
            self.values = [max(self.values[index:index + 2]) for index in range(0, len(self.values), 2)]
            self.samples_per_peak *= 2
        index = sample // self.samples_per_peak
        self.values.extend([0.0] * (index + 1 - len(self.values)))
        self.values[index] = max(self.values[index], peak)


def draw_timeline(canvas: tk.Canvas, transcript: Transcript, elapsed: int, peaks: AudioPeaks) -> None:
    canvas.delete("all")
    width = canvas.winfo_width()
    if width < 240:
        return
    events = sorted([*transcript.final, *transcript.partial.values()], key=lambda event: event.start)
    end = max(elapsed, max((event.end for event in events), default=0), 1)
    left, right = 184, width - 22
    track_width = right - left
    for step in range(5):
        x = left + track_width * step / 4
        anchor = "w" if step == 0 else "e" if step == 4 else "center"
        canvas.create_text(x, 12, text=caption_time(end * step // 4), anchor=anchor,
                           fill=theme.MUTED, font=(theme.FONT, 9))
    canvas.create_line(left, 38, right, 38, fill=theme.BORDER)
    for index, peak in enumerate(peaks.values):
        if peak > 0:
            x = left + track_width * min(1, index * peaks.samples_per_peak / end)
            height = 12 * min(1, peak ** 0.5)
            canvas.create_line(x, 38 - height, x, 38 + height, fill="#66839e")

    tracks = defaultdict(list)
    for event in events:
        start_x = left + int(track_width * event.start / end)
        end_x = min(right, max(start_x + 2, left + round(track_width * event.end / end)))
        segments = tracks[event.speaker]
        if segments and start_x <= segments[-1][1] + 1:
            segments[-1] = (segments[-1][0], max(segments[-1][1], end_x))
        else:
            segments.append((start_x, end_x))
    speakers = sorted(tracks.keys() | transcript.speaker_seconds.keys())
    for row, speaker in enumerate(speakers):
        y = 56 + row * 22
        color, _ = theme.PALETTE[speaker_color(speaker)]
        label = f"화자 {transcript.speaker_label(speaker)}"
        total = transcript.speaker_seconds.get(speaker, 0)
        canvas.create_text(10, y + 5, text=(label[:11] + "…") if len(label) > 12 else label,
                           anchor="w", fill=color, font=(theme.FONT, 9, "bold"))
        canvas.create_text(left - 10, y + 5, text=caption_time(round(total * RATE)), anchor="e",
                           fill=theme.MUTED, font=(theme.FONT, 9))
        canvas.create_rectangle(left, y, right, y + 10, fill=theme.CONTROL, width=0)
        for start_x, end_x in tracks.get(speaker, ()):
            canvas.create_rectangle(start_x, y, end_x, y + 10, fill=color, width=0)
    canvas.configure(scrollregion=(0, 0, width, 57 + 22 * len(speakers)))


def configure_window(root: tk.Tk, settings) -> None:
    root.title("회의록 속기")
    width = min(1320, root.winfo_screenwidth() - 48)
    height = min(800, root.winfo_screenheight() - 90)
    root.geometry(f"{width}x{height}+{max(0, (root.winfo_screenwidth() - width) // 2)}+24")
    root.minsize(820, 570)
    root.attributes("-topmost", True)
    theme.apply_theme(root)
    root.after_idle(theme.dark_title, root)

    header = ttk.Frame(root, padding=(22, 16))
    header.pack(fill="x")
    header.columnconfigure(1, weight=1)
    status = tk.StringVar()
    clock = tk.StringVar(value="00:00:00")
    indicator = ttk.Frame(header)
    indicator.grid(row=0, column=0, sticky="nw", padx=(0, 24))
    recording = ttk.Label(indicator, text="준비", style="Status.TLabel")
    recording.pack(anchor="w")
    ttk.Label(indicator, textvariable=clock, style="Clock.TLabel", width=9).pack(anchor="w")
    ttk.Label(indicator, textvariable=status, wraplength=210, style="Muted.TLabel").pack(anchor="w")
    materials = ttk.Frame(header, padding=(20, 1, 10, 0))
    materials.grid(row=0, column=1, sticky="nw")
    ttk.Label(materials, text="회의 자료", style="Section.TLabel").grid(row=0, column=0, sticky="w")
    ttk.Label(materials, text="준비 중", style="Muted.TLabel").grid(row=0, column=1, sticky="w", padx=8)
    for column, label in enumerate(("자료 첨부", "예상 용어 입력")):
        ttk.Button(materials, text=label, state="disabled").grid(row=1, column=column, sticky="w", padx=(0, 8), pady=8)
    actions = ttk.Frame(header)
    actions.grid(row=0, column=2, sticky="ne")

    tk.Frame(root, bg=theme.BORDER, height=1).pack(fill="x")
    panel = ttk.Frame(root, padding=(22, 10))
    panel.pack(fill="x")
    panel.columnconfigure(1, weight=1)
    panel.columnconfigure(2, weight=1)
    ttk.Label(panel, text="입력").grid(row=0, column=0, sticky="w", pady=(0, 4))
    input_box = ttk.Combobox(panel, state="readonly", width=19,
                            values=("시스템 소리", "마이크", "시스템 소리 + 마이크"))
    input_box.current(0)
    input_box.grid(row=1, column=0, sticky="ew", padx=(0, 12))
    ttk.Label(panel, text="마이크 장치").grid(row=0, column=1, sticky="w", pady=(0, 4))
    mic_box = ttk.Combobox(panel, state="disabled", width=16)
    mic_box.grid(row=1, column=1, sticky="ew", padx=(0, 12))
    ttk.Label(panel, text="화자 수 · 최대 인원").grid(row=0, column=2, sticky="w", pady=(0, 4))
    speaker_box = ttk.Combobox(panel, state="readonly", width=10,
                              values=("자동", *(f"{count}명" for count in range(1, 27))))
    speaker_box.current(0)
    speaker_box.grid(row=1, column=2, sticky="ew", padx=(0, 12))
    usage = tk.StringVar()

    footer = ttk.Frame(root, padding=(22, 9, 22, 6))
    footer.pack(side="bottom", fill="x")
    timeline_header = ttk.Frame(footer)
    timeline_header.pack(fill="x", pady=(0, 4))
    ttk.Label(timeline_header, text="화자별 발언 구간", style="Section.TLabel").pack(side="left")
    ttk.Label(timeline_header, textvariable=usage, style="Muted.TLabel").pack(side="right")
    timeline = tk.Canvas(footer, height=125, bg=theme.PANEL, borderwidth=0, highlightthickness=0,
                         yscrollincrement=22)
    track_scroll = ttk.Scrollbar(footer, command=timeline.yview)
    track_scroll.pack(side="right", fill="y")
    timeline.configure(yscrollcommand=track_scroll.set)
    timeline.pack(fill="x", expand=True)

    captions = ttk.Frame(root, padding=(22, 18, 22, 18), style="Base.TFrame")
    captions.pack(expand=True, fill="both")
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
    closing = False
    microphones = []
    detected_speakers = set()
    elapsed = 0
    peaks = AudioPeaks()
    last_render = None

    def refresh_mics():
        nonlocal microphones
        selected = mic_box.current()
        previous = microphones[selected].id if 0 <= selected < len(microphones) else None
        try:
            microphones = [d for d in list_devices() if not d.loopback]
            mic_box["values"] = [d.name for d in microphones]
        except Exception as exc:
            microphones = []
            mic_box["values"] = []
            status.set(str(exc))
        if microphones:
            restored = next((i for i, d in enumerate(microphones) if d.id == previous), 0)
            mic_box.current(restored)
        else:
            mic_box.set("")
        update_inputs()

    def update_inputs(_event=None):
        mic_box.configure(state="readonly" if input_box.current() != 0 and microphones else "disabled")

    def render():
        nonlocal last_render
        final = sorted(transcript.final[-120:], key=lambda event: event.start)
        partial = sorted(transcript.partial.values(), key=lambda event: event.start)
        current = (final, partial, transcript.edited_text, dict(transcript.speaker_names), running)
        if current == last_render:
            return
        last_render = current
        at_bottom = view.yview()[1] >= 0.995
        old_scroll = view.yview()[0]
        view.configure(state="normal")
        view.delete("1.0", "end")
        if transcript.edited_text is not None:
            view.insert("end", transcript.edited_text, "body")
        elif not final and not partial:
            hint = "발화를 기다리는 중…" if running else "입력을 선택하고 시작하세요."
            view.insert("end", hint, "empty")
        else:
            for event in sorted(final + partial, key=lambda event: event.start):
                index = speaker_color(event.speaker)
                if not event.final:
                    index = len(theme.PALETTE)
                elif event.speaker == UNKNOWN_SPEAKER:
                    index = len(theme.PALETTE) + 1
                card = f"card{index}"
                view.insert("end", caption_heading(event, transcript) + "\n", (card, f"title{index}"))
                view.insert("end", (event.text or "전사 중…") + "\n", (card, "body"))
                view.insert("end", "\n", "gap")
            if running and not partial:
                view.insert("end", "다음 발화 대기 중…", "empty")
        view.configure(state="disabled")
        if at_bottom:
            view.see("end")
        else:
            view.yview_moveto(old_scroll)

    def control():
        nonlocal running, transcript, elapsed, peaks
        if running:
            stop.set()
            start.configure(state="disabled")
            status.set("마지막 발화 처리 중…")
            return
        mode = input_box.current()
        selected = mic_box.current()
        if mode != 0 and not 0 <= selected < len(microphones):
            status.set("마이크를 연결하고 장치를 새로 고침하세요")
            return
        if not confirm_save():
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
        clock.set(caption_time(elapsed, clock=True))
        stop.clear()
        running = True
        render()
        draw_timeline(timeline, transcript, elapsed, peaks)
        microphone = microphones[selected].id if mode != 0 else None
        status.set("모델 불러오는 중…")
        recording.configure(text="시작 중", style="Status.TLabel")
        start.configure(text="중지", style="Stop.TButton")
        input_box.configure(state="disabled")
        mic_box.configure(state="disabled")
        speaker_box.configure(state="disabled")
        refresh.configure(state="disabled")
        source_button.configure(state="disabled")

        def work():
            try:
                run_session(
                    session_settings, stop, lambda event: events.put(("text", event)),
                    lambda msg: events.put(("status", msg)),
                    lambda data: events.put(("metrics", data)), microphone=microphone,
                    include_system=mode != 1,
                    audio_level=lambda sample, peak: events.put(("level", (sample, peak))),
                )
                events.put(("done", "중지됨"))
            except Exception as exc:
                events.put(("done", str(exc)))

        Thread(target=work, name="Transcription", daemon=True).start()

    def update_model_state():
        try:
            settings.check_files()
        except (OSError, ValueError):
            start.configure(state="disabled")
            status.set("모델 필요 · 모델 출처를 확인하세요")
        else:
            start.configure(state="normal")

    def begin_download():
        nonlocal downloading
        downloading = True
        start.configure(state="disabled")
        source_button.configure(state="disabled")
        status.set("모델 파일 확인 중…")

        def work():
            try:
                install_approved_models(lambda msg: events.put(("status", msg)))
            except Exception as exc:
                events.put(("downloaded", f"모델 오류 · {exc}"))
            else:
                events.put(("downloaded", "모델 준비 완료"))

        Thread(target=work, name="ModelDownload", daemon=True).start()

    def save():
        if not (transcript.final or transcript.speaker_seconds):
            return False
        documents = Path.home() / "Documents"
        path = filedialog.asksaveasfilename(
            title="전사 저장", defaultextension=".txt", filetypes=[("텍스트 파일", "*.txt")],
            initialdir=documents if documents.is_dir() else Path.home(),
            initialfile="회의록 속기.txt", parent=root,
        )
        if not path:
            return False
        try:
            transcript.save(Path(path))
        except OSError as exc:
            messagebox.showerror("저장 오류", str(exc), parent=root)
            return False
        return True

    def confirm_save():
        if not transcript.has_unsaved:
            return True
        answer = messagebox.askyesnocancel("전사 저장", "현재 전사를 TXT 파일로 저장할까요?", parent=root)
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
            draw_timeline(timeline, transcript, elapsed, peaks)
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
        nonlocal running, closing, downloading, elapsed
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
            elif kind == "metrics":
                devices = " · ".join(f"{name} {device.upper()}" for name, device in item.devices.items())
                gpu = ""
                if item.vram_mib is not None:
                    gpu = f" · VRAM {item.vram_mib:.0f} MiB"
                if item.gpu_percent is not None:
                    gpu = f" · GPU {item.gpu_percent}%{gpu}"
                dropped = f" · 유실 {item.dropped_frames:,} 샘플" if item.dropped_frames else ""
                usage.set(f"{devices}{gpu}{dropped}")
                transcript.speaker_seconds = item.speaker_seconds
                elapsed = round(item.elapsed * RATE)
                clock.set(caption_time(elapsed, clock=True))
                if running and not stop.is_set():
                    recording.configure(text="● 실시간 속기 중", style="Recording.TLabel")
                changed = True
            else:
                status.set(item)
                if kind == "done":
                    running = False
                    recording.configure(text="세션 종료", style="Status.TLabel")
                    start.configure(text="시작", state="normal", style="Primary.TButton")
                    input_box.configure(state="readonly")
                    speaker_box.configure(state="readonly")
                    update_inputs()
                    refresh.configure(state="normal")
                    source_button.configure(state="normal")
                    edit_button.configure(state="normal" if transcript.final else "disabled")
                    changed = True
                elif kind == "downloaded":
                    downloading = False
                    source_button.configure(state="normal")
                    update_model_state()
                    if item.startswith("모델 오류"):
                        status.set(item)
        if changed:
            render()
            draw_timeline(timeline, transcript, elapsed, peaks)
            rename_button.configure(state="normal" if detected_speakers and transcript.edited_text is None else "disabled")
            save_button.configure(state="normal" if transcript.final or transcript.speaker_seconds else "disabled")
        if closing and not (running or downloading):
            closing = False
            if confirm_save():
                root.destroy()
                return
        root.after(60, poll)

    def close():
        nonlocal closing
        if running:
            closing = True
            stop.set()
            start.configure(state="disabled")
        elif downloading:
            closing = True
        elif confirm_save():
            root.destroy()

    refresh = ttk.Button(panel, text="장치 새로 고침", command=refresh_mics)
    refresh.grid(row=1, column=3, sticky="ew", padx=(0, 8))
    source_button = ttk.Button(
        panel, text="모델 출처", command=lambda: review_model_sources(root, begin_download)
    )
    source_button.grid(row=1, column=4, sticky="ew")
    start = ttk.Button(actions, text="시작", command=control, style="Primary.TButton", width=8)
    start.pack(side="left", ipadx=5, ipady=11, padx=(0, 8))
    edit_button = ttk.Button(actions, text="전사 편집", command=edit_transcript, state="disabled")
    edit_button.pack(side="left", ipady=11, padx=(0, 8))
    save_button = ttk.Button(actions, text="TXT 저장", command=save, state="disabled")
    save_button.pack(side="left", ipady=11)
    rename_button = ttk.Button(timeline_header, text="화자 이름", command=rename_speaker, state="disabled")
    rename_button.pack(side="left", padx=10)
    pinned = tk.BooleanVar(value=True)
    ttk.Checkbutton(
        panel, text="항상 위", variable=pinned,
        command=lambda: root.attributes("-topmost", pinned.get()),
    ).grid(row=0, column=4, sticky="e")
    refresh_mics()
    update_model_state()
    input_box.bind("<<ComboboxSelected>>", update_inputs)
    timeline.bind("<Configure>", lambda _: draw_timeline(timeline, transcript, elapsed, peaks))
    captions.bind("<Configure>", lambda event: view.pack_configure(padx=max(0, (event.width - 900) // 7)))
    root.bind("<Control-s>", lambda _: save())
    root.protocol("WM_DELETE_WINDOW", close)
    render()
    root.after(60, poll)
