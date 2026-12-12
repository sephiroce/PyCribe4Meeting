"""Resize, reorder and detach the desktop panels without recreating widgets."""
import tkinter as tk
from tkinter import ttk

from app import APP_NAME, ui_theme as theme


class DockPanels:
    def __init__(self, root: tk.Tk, menu: tk.Menu):
        self.root = root
        self.menu = menu
        self.area = tk.PanedWindow(root, orient="vertical", background=theme.BORDER,
                                  borderwidth=0, sashwidth=6, sashrelief="flat")
        self.area.pack(fill="both", expand=True)
        self.panels: dict[tk.Frame, tuple[str, int, bool]] = {}
        self.buttons: dict[tk.Frame, ttk.Button] = {}
        menu.add_command(label="위아래 배치", command=lambda: self.area.configure(orient="vertical"))
        menu.add_command(label="나란히 배치", command=lambda: self.area.configure(orient="horizontal"))
        menu.add_separator()

    def add(self, title: str, height: int, *, expand: bool = False) -> ttk.Frame:
        panel = tk.Frame(self.area, background=theme.PANEL)
        self.panels[panel] = (title, height, expand)
        self.attach(panel)
        header = ttk.Frame(panel, padding=(10, 2))
        header.pack(fill="x")
        handle = ttk.Label(header, text=title, style="Section.TLabel", cursor="fleur")
        handle.pack(side="left", fill="x", expand=True)
        handle.bind("<ButtonRelease-1>", lambda event: self.drop(panel, event.x_root, event.y_root))
        panel_menu = tk.Menu(self.menu, tearoff=False)
        self.menu.add_cascade(label=title, menu=panel_menu)
        panel_menu.add_command(label="앞으로 이동", command=lambda: self.move(panel, -1))
        panel_menu.add_command(label="뒤로 이동", command=lambda: self.move(panel, 1))
        panel_menu.add_command(label="창 분리 / 다시 붙이기", command=lambda: self.toggle(panel))
        button = ttk.Button(header, text="분리", width=7, style="Panel.TButton", command=lambda: self.toggle(panel))
        button.pack(side="right")
        self.buttons[panel] = button
        body = ttk.Frame(panel)
        body.pack(fill="both", expand=True)
        return body

    def attach(self, panel: tk.Frame) -> None:
        _, height, expand = self.panels[panel]
        self.area.add(panel, minsize=40, height=height, width=300, stretch="always" if expand else "never")

    def panes(self) -> tuple[str, ...]:
        return tuple(map(str, self.area.panes()))

    def toggle(self, panel: tk.Frame) -> None:
        if str(panel) in self.panes():
            title, height, _ = self.panels[panel]
            x, y = panel.winfo_rootx(), panel.winfo_rooty()
            width = min(max(panel.winfo_width(), 380), 980)
            height = max(panel.winfo_height(), height, 180)
            self.area.forget(panel)
            self.root.tk.call("wm", "manage", panel)
            self.root.tk.call("wm", "title", panel, f"{APP_NAME} · {title}")
            theme.window_icon(panel)
            self.root.tk.call("wm", "geometry", panel, f"{width}x{height}+{max(x, 0)}+{max(y, 0)}")
            self.root.tk.call("wm", "attributes", panel, "-topmost", self.root.attributes("-topmost"))
            self.root.tk.call("wm", "protocol", panel, "WM_DELETE_WINDOW", self.root.register(lambda: self.toggle(panel)))
            self.buttons[panel].configure(text="붙이기")
        else:
            callback = self.root.tk.call("wm", "protocol", panel, "WM_DELETE_WINDOW")
            self.root.tk.call("wm", "forget", panel)
            if callback:
                self.root.deletecommand(callback)
            self.attach(panel)
            self.buttons[panel].configure(text="분리")

    def move(self, panel: tk.Frame, direction: int) -> None:
        panes = self.panes()
        if str(panel) in panes:
            destination = panes.index(str(panel)) + direction
            if 0 <= destination < len(panes):
                option = "before" if direction < 0 else "after"
                self.area.paneconfigure(panel, **{option: panes[destination]})

    def drop(self, panel: tk.Frame, x: int, y: int) -> None:
        panes = self.panes()
        if str(panel) not in panes:
            return
        for target in self.panels:
            if target == panel or str(target) not in panes:
                continue
            left, top = target.winfo_rootx(), target.winfo_rooty()
            if left <= x < left + target.winfo_width() and top <= y < top + target.winfo_height():
                option = "before" if panes.index(str(target)) < panes.index(str(panel)) else "after"
                self.area.paneconfigure(panel, **{option: target})
                break

    def set_pinned(self, enabled: bool) -> None:
        self.root.attributes("-topmost", enabled)
        panes = self.panes()
        for panel in self.panels:
            if str(panel) not in panes:
                self.root.tk.call("wm", "attributes", panel, "-topmost", enabled)
