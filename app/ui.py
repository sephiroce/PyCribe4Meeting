"""Windows live transcription and session controls."""
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, Thread
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import webbrowser

from app.audio import list_devices
from app.models import RATE
from app.pipeline import TranscriptEvent
from app.session import Transcript, format_duration, run_session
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
    addresses = tk.Text(contents, width=80, height=12, wrap="char", yscrollcommand=scroll.set)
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


def caption_time(sample: int) -> str:
    minutes, seconds = divmod(sample // RATE, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}" if hours else f"{minutes:02}:{seconds:02}"


def caption_line(event: TranscriptEvent) -> str:
    speaker = "화자 미확정" if event.speaker == UNKNOWN_SPEAKER else f"화자{event.speaker}"
    if event.final:
        timing = f"{caption_time(event.start)} - {caption_time(event.end)}"
    else:
        timing = "발성중" if event.speaking else "확정 중"
    text = f" {event.text}" if event.text else ""
    overlap = " (겹침 가능)" if event.possible_overlap else ""
    return f"[{speaker} {timing}]{text}{overlap}"


def configure_window(root: tk.Tk, settings) -> None:
    root.title("회의록 속기")
    root.geometry(f"1000x540+{max(0, (root.winfo_screenwidth() - 1000) // 2)}+32")
    root.minsize(720, 490)
    root.attributes("-topmost", True)
    root.configure(bg="#111827")
    ttk.Style(root).theme_use("clam")

    panel = ttk.Frame(root, padding=12)
    panel.pack(side="left", fill="y")
    heading = ("Malgun Gothic", 11, "bold")
    ttk.Label(panel, text="설정", font=heading).pack(anchor="w", pady=(0, 10))
    ttk.Label(panel, text="입력").pack(anchor="w")
    input_box = ttk.Combobox(panel, state="readonly", width=23,
                             values=("시스템 소리", "마이크", "시스템 소리 + 마이크"))
    input_box.current(0)
    input_box.pack(fill="x", pady=(2, 8))
    ttk.Label(panel, text="마이크 장치").pack(anchor="w")
    mic_box = ttk.Combobox(panel, state="disabled", width=23)
    mic_box.pack(fill="x", pady=(2, 6))
    status = tk.StringVar(value="준비")
    usage = tk.StringVar()
    speaking = tk.StringVar()

    captions = ttk.Frame(root, padding=12)
    captions.pack(side="right", expand=True, fill="both")
    ttk.Label(captions, text="실시간 전사", font=heading).pack(anchor="w", pady=(0, 10))
    transcript_view = ttk.Frame(captions)
    transcript_view.pack(expand=True, fill="both")
    scroll = ttk.Scrollbar(transcript_view)
    scroll.pack(side="right", fill="y")
    view = tk.Text(
        transcript_view, wrap="word", width=1, height=5, bg="#111827", fg="#f8fafc", spacing3=5,
        font=("Malgun Gothic", 16), padx=16, pady=8, relief="flat", state="disabled",
        yscrollcommand=scroll.set,
    )
    view.pack(expand=True, fill="both")
    scroll.configure(command=view.yview)
    view.tag_config("partial", foreground="#a5b4fc")

    transcript = Transcript()
    events = SimpleQueue()
    stop = Event()
    running = False
    downloading = False
    closing = False
    microphones = []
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
        current = (final, partial, transcript.edited_text)
        if current == last_render:
            return
        last_render = current
        at_bottom = view.yview()[1] >= 0.995
        old_scroll = view.yview()[0]
        view.configure(state="normal")
        view.delete("1.0", "end")
        if transcript.edited_text is not None:
            view.insert("end", transcript.edited_text)
        else:
            for event in sorted(final + partial, key=lambda event: event.start):
                view.insert("end", caption_line(event) + "\n", "" if event.final else "partial")
        view.configure(state="disabled")
        if at_bottom:
            view.see("end")
        else:
            view.yview_moveto(old_scroll)

    def control():
        nonlocal running, transcript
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
        transcript = Transcript()
        render()
        save_button.configure(state="disabled")
        edit_button.configure(state="disabled")
        usage.set("")
        speaking.set("")
        stop.clear()
        running = True
        microphone = microphones[selected].id if mode != 0 else None
        status.set("모델 불러오는 중…")
        start.configure(text="중지")
        input_box.configure(state="disabled")
        mic_box.configure(state="disabled")
        refresh.configure(state="disabled")
        source_button.configure(state="disabled")

        def work():
            try:
                run_session(
                    settings, stop, lambda event: events.put(("text", event)),
                    lambda msg: events.put(("status", msg)),
                    lambda data: events.put(("metrics", data)), microphone=microphone,
                    include_system=mode != 1,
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

    def edit_transcript():
        dialog = tk.Toplevel(root)
        dialog.title("전사 편집")
        dialog.transient(root)
        dialog.geometry("760x475")
        frame = ttk.Frame(dialog, padding=12)
        frame.pack(expand=True, fill="both")
        scroll = ttk.Scrollbar(frame)
        scroll.pack(side="right", fill="y")
        editor = tk.Text(frame, undo=True, wrap="word", font=("Malgun Gothic", 12),
                         yscrollcommand=scroll.set)
        editor.pack(expand=True, fill="both")
        scroll.configure(command=editor.yview)
        editor.insert("1.0", transcript.text())
        editor.edit_reset()

        def apply():
            edited = editor.get("1.0", "end-1c").rstrip()
            transcript.edited_text = edited + "\n" if edited else ""
            render()
            dialog.destroy()

        actions = ttk.Frame(dialog, padding=(12, 0, 12, 12))
        actions.pack(fill="x")
        ttk.Button(actions, text="취소", command=dialog.destroy).pack(side="right")
        ttk.Button(actions, text="적용", command=apply).pack(side="right", padx=6)
        dialog.grab_set()
        editor.focus_set()

    def poll():
        nonlocal running, closing, downloading
        changed = False
        while True:
            try:
                kind, item = events.get_nowait()
            except Empty:
                break
            if kind == "text":
                transcript.update(item)
                changed = True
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
                speaking.set(" · ".join(f"{speaker} {format_duration(seconds)}"
                                        for speaker, seconds in item.speaker_seconds.items()))
                changed = True
            else:
                status.set(item)
                if kind == "done":
                    running = False
                    start.configure(text="시작", state="normal")
                    input_box.configure(state="readonly")
                    update_inputs()
                    refresh.configure(state="normal")
                    source_button.configure(state="normal")
                    edit_button.configure(state="normal" if transcript.final else "disabled")
                elif kind == "downloaded":
                    downloading = False
                    source_button.configure(state="normal")
                    update_model_state()
                    if item.startswith("모델 오류"):
                        status.set(item)
        if changed:
            render()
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
    refresh.pack(fill="x", pady=(0, 4))
    source_button = ttk.Button(
        panel, text="모델 출처", command=lambda: review_model_sources(root, begin_download)
    )
    source_button.pack(fill="x", pady=(0, 12))
    start = ttk.Button(panel, text="시작", command=control)
    start.pack(fill="x", pady=(0, 4))
    edit_button = ttk.Button(panel, text="전사 편집", command=edit_transcript, state="disabled")
    edit_button.pack(fill="x", pady=(0, 4))
    save_button = ttk.Button(panel, text="TXT 저장", command=save, state="disabled")
    save_button.pack(fill="x")
    pinned = tk.BooleanVar(value=True)
    ttk.Checkbutton(
        panel, text="항상 위", variable=pinned,
        command=lambda: root.attributes("-topmost", pinned.get()),
    ).pack(anchor="w", pady=8)
    for label in (status, usage, speaking):
        ttk.Label(panel, textvariable=label, wraplength=210).pack(anchor="w", pady=(0, 4))
    refresh_mics()
    update_model_state()
    input_box.bind("<<ComboboxSelected>>", update_inputs)
    root.bind("<Control-s>", lambda _: save())
    root.protocol("WM_DELETE_WINDOW", close)
    root.after(60, poll)
