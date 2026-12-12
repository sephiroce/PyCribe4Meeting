"""A compact, always-on-top caption window for Windows."""
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, Thread
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import webbrowser

from app.audio import list_devices
from app.session import Transcript, run_session
from scripts.download import SOURCES, install_approved_models, source_text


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
            "모델 다운로드", "확인한 배포처에서 기본 모델을 다운로드할까요?", parent=dialog,
        ):
            dialog.destroy()
            approved()

    actions = ttk.Frame(body, padding=(0, 8, 0, 0))
    actions.pack(fill="x")
    ttk.Button(actions, text="닫기", command=dialog.destroy).pack(side="right")
    ttk.Button(actions, text="모델 다운로드", command=approve).pack(side="right", padx=6)
    dialog.grab_set()
    dialog.focus_set()


def configure_window(root: tk.Tk, settings) -> None:
    root.title("회의록 속기")
    root.geometry(f"860x245+{max(0, (root.winfo_screenwidth() - 860) // 2)}+32")
    root.minsize(470, 180)
    root.attributes("-topmost", True)
    root.configure(bg="#111827")
    ttk.Style(root).theme_use("clam")

    toolbar = ttk.Frame(root, padding=(12, 8))
    toolbar.pack(fill="x")
    ttk.Label(toolbar, text="마이크").pack(side="left", padx=(0, 6))
    mic_box = ttk.Combobox(toolbar, state="readonly", width=25)
    mic_box.pack(side="left", padx=(0, 6))
    status = tk.StringVar(value="준비")
    usage = tk.StringVar()

    panel = ttk.Frame(root, padding=(12, 8))
    panel.pack(fill="x", side="bottom")
    ttk.Label(panel, textvariable=status).pack(side="left")
    ttk.Label(panel, textvariable=usage).pack(side="right")

    captions = ttk.Frame(root)
    captions.pack(expand=True, fill="both")
    scroll = ttk.Scrollbar(captions)
    scroll.pack(side="right", fill="y")
    view = tk.Text(
        captions, wrap="word", height=5, bg="#111827", fg="#f8fafc",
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
        previous = microphones[selected - 1].id if selected > 0 else None
        try:
            microphones = [d for d in list_devices() if not d.loopback]
            mic_box["values"] = ["마이크 끔", *(d.name for d in microphones)]
        except Exception as exc:
            microphones = []
            mic_box["values"] = ["마이크 끔"]
            status.set(str(exc))
        restored = next((i for i, d in enumerate(microphones, 1) if d.id == previous), 0)
        mic_box.current(restored)

    def render():
        nonlocal last_render
        final = sorted(transcript.final[-120:], key=lambda event: event.start)
        partial = sorted(transcript.partial.values(), key=lambda event: event.start)
        current = (final, partial)
        if current == last_render:
            return
        last_render = current
        at_bottom = view.yview()[1] >= 0.995
        old_scroll = view.yview()[0]
        view.configure(state="normal")
        view.delete("1.0", "end")
        for event in sorted(final + partial, key=lambda event: event.start):
            view.insert("end", f"{event.speaker}: {event.text}\n", "" if event.final else "partial")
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
        if not confirm_save():
            return
        transcript = Transcript()
        render()
        save_button.configure(state="disabled")
        usage.set("")
        stop.clear()
        running = True
        selected = mic_box.current()
        microphone = microphones[selected - 1].id if selected > 0 else None
        status.set("모델 불러오는 중…")
        start.configure(text="중지")
        mic_box.configure(state="disabled")
        refresh.configure(state="disabled")
        source_button.configure(state="disabled")

        def work():
            try:
                run_session(
                    settings, stop, lambda event: events.put(("text", event)),
                    lambda msg: events.put(("status", msg)),
                    lambda data: events.put(("metrics", data)), microphone=microphone,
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
        if not transcript.final:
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
                gpu = "CPU 분리" if item.device == "cpu" else f"VRAM {item.vram_mib:.0f} MB"
                if item.gpu_percent is not None:
                    gpu = f"GPU {item.gpu_percent}% · {gpu}"
                dropped = f" · 유실 {item.dropped_frames:,} 샘플" if item.dropped_frames else ""
                usage.set(f"CPU {item.cpu_percent:.0f}% · {gpu}{dropped}")
            else:
                status.set(item)
                if kind == "done":
                    running = False
                    start.configure(text="시작", state="normal")
                    mic_box.configure(state="readonly")
                    refresh.configure(state="normal")
                    source_button.configure(state="normal")
                elif kind == "downloaded":
                    downloading = False
                    source_button.configure(state="normal")
                    update_model_state()
                    if item.startswith("모델 오류"):
                        status.set(item)
        if changed:
            render()
            save_button.configure(state="normal" if transcript.final else "disabled")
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

    refresh = ttk.Button(toolbar, text="장치 새로 고침", command=refresh_mics)
    refresh.pack(side="left")
    source_button = ttk.Button(
        toolbar, text="모델 출처", command=lambda: review_model_sources(root, begin_download)
    )
    source_button.pack(side="left", padx=6)
    save_button = ttk.Button(toolbar, text="TXT 저장", command=save, state="disabled")
    save_button.pack(side="right")
    start = ttk.Button(toolbar, text="시작", command=control)
    start.pack(side="right", padx=(0, 8))
    pinned = tk.BooleanVar(value=True)
    ttk.Checkbutton(
        panel, text="항상 위", variable=pinned,
        command=lambda: root.attributes("-topmost", pinned.get()),
    ).pack(side="left", padx=(12, 0))
    refresh_mics()
    update_model_state()
    root.bind("<Control-s>", lambda _: save())
    root.protocol("WM_DELETE_WINDOW", close)
    root.after(60, poll)
