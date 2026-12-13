"""Resize, reorder and detach the desktop panels without recreating widgets."""
import tkinter as tk
from tkinter import ttk

from app import APP_NAME, ui_theme as theme

SIDE_WIDTHS = {"left": 254, "right": 298}
ZONE_LABELS = {"left": "왼쪽", "center": "가운데", "right": "오른쪽"}


class DockPanels:
    def __init__(self, root: tk.Tk, menu: tk.Menu):
        self.root = root
        self.menu = menu
        self.area = tk.PanedWindow(root, orient="horizontal", background=theme.BACKGROUND,
                                  borderwidth=0, sashwidth=6, sashrelief="flat")
        self.area.pack(fill="both", expand=True)
        self.columns = {
            zone: tk.PanedWindow(self.area, orient="vertical", background=theme.BACKGROUND,
                                 borderwidth=0, sashwidth=5, sashrelief="flat")
            for zone in ZONE_LABELS
        }
        self.area.add(self.columns["left"], width=SIDE_WIDTHS["left"], minsize=205, stretch="never")
        self.area.add(self.columns["center"], minsize=285, stretch="always")
        self.area.add(self.columns["right"], width=SIDE_WIDTHS["right"], minsize=225, stretch="never")
        self.panels: dict[tk.Frame, tuple[str, int, bool, str]] = {}
        self.locations: dict[tk.Frame, str] = {}
        self.panel_menus: dict[tk.Frame, tk.Menu] = {}
        menu.add_command(label="기본 배치 복원", command=self.reset)
        menu.add_separator()

    def add(self, title: str, height: int, *, expand: bool = False, side: str = "center") -> ttk.Frame:
        panel = tk.Frame(self.area, background=theme.PANEL)
        self.panels[panel] = (title, height, expand, side)
        self.locations[panel] = side
        self.attach(panel)
        header = ttk.Frame(panel, padding=(10, 1), style="PanelHeader.TFrame")
        header.pack(fill="x")
        handle = ttk.Label(header, text=title, style="PanelTitle.TLabel", cursor="fleur")
        handle.pack(side="left", fill="x", expand=True)
        handle.bind("<ButtonRelease-1>", lambda event: self.drop(panel, event.x_root, event.y_root))
        panel_menu = tk.Menu(header, tearoff=False)
        self.menu.add_cascade(label=title, menu=panel_menu)
        panel_menu.add_command(label="별도 창으로 분리", command=lambda: self.toggle(panel))
        panel_menu.add_separator()
        for zone, label in ZONE_LABELS.items():
            panel_menu.add_command(label=f"{label}에 배치", command=lambda side=zone: self.attach(panel, side))
        panel_menu.add_command(label="위로 이동", command=lambda: self.move(panel, -1))
        panel_menu.add_command(label="아래로 이동", command=lambda: self.move(panel, 1))
        self.panel_menus[panel] = panel_menu
        ttk.Menubutton(header, text="⋯", width=3, menu=panel_menu, style="Panel.TMenubutton").pack(side="right")
        body = ttk.Frame(panel)
        body.pack(fill="both", expand=True)
        return body

    def attach(self, panel: tk.Frame, side: str | None = None, **relative) -> None:
        _, height, expand, _ = self.panels[panel]
        previous = self.locations[panel]
        side = side or previous
        if str(panel) in self.panes(previous):
            self.columns[previous].forget(panel)
        elif panel.winfo_toplevel() == panel:
            callback = self.root.tk.call("wm", "protocol", panel, "WM_DELETE_WINDOW")
            self.root.tk.call("wm", "forget", panel)
            if callback:
                self.root.deletecommand(callback)
        self.locations[panel] = side
        self.columns[side].add(panel, minsize=48, height=height, stretch="always" if expand else "never", **relative)
        if panel in self.panel_menus:
            self.panel_menus[panel].entryconfigure(0, label="별도 창으로 분리")

    def panes(self, side: str | None = None) -> tuple[str, ...]:
        return tuple(str(panel) for zone in ((side,) if side else self.columns) for panel in self.columns[zone].panes())

    def toggle(self, panel: tk.Frame) -> None:
        side = self.locations[panel]
        if str(panel) in self.panes(side):
            title, height, _, _ = self.panels[panel]
            x, y = panel.winfo_rootx(), panel.winfo_rooty()
            width = min(max(panel.winfo_width(), 380), 980)
            height = max(panel.winfo_height(), height, 180)
            self.columns[side].forget(panel)
            self.root.tk.call("wm", "manage", panel)
            self.root.tk.call("wm", "title", panel, f"{APP_NAME} · {title}")
            theme.window_icon(panel)
            self.root.tk.call("wm", "geometry", panel, f"{width}x{height}+{max(x, 0)}+{max(y, 0)}")
            theme.dark_title(panel)
            self.root.tk.call("wm", "protocol", panel, "WM_DELETE_WINDOW", self.root.register(lambda: self.toggle(panel)))
            self.panel_menus[panel].entryconfigure(0, label="작업 공간에 붙이기")
        else:
            self.attach(panel)

    def move(self, panel: tk.Frame, direction: int) -> None:
        side = self.locations[panel]
        panes = self.panes(side)
        if str(panel) in panes:
            destination = panes.index(str(panel)) + direction
            if 0 <= destination < len(panes):
                option = "before" if direction < 0 else "after"
                self.columns[side].paneconfigure(panel, **{option: panes[destination]})

    def drop(self, panel: tk.Frame, x: int, y: int) -> None:
        panes = self.panes()
        if str(panel) not in panes:
            return
        for target in self.panels:
            if target == panel or str(target) not in panes:
                continue
            left, top = target.winfo_rootx(), target.winfo_rooty()
            if left <= x < left + target.winfo_width() and top <= y < top + target.winfo_height():
                side = self.locations[target]
                option = "before" if y < top + target.winfo_height() / 2 else "after"
                if side == self.locations[panel]:
                    self.columns[side].paneconfigure(panel, **{option: target})
                else:
                    self.attach(panel, side, **{option: target})
                return
        for side, column in self.columns.items():
            left, top = column.winfo_rootx(), column.winfo_rooty()
            if left <= x < left + column.winfo_width() and top <= y < top + column.winfo_height():
                if side != self.locations[panel]:
                    self.attach(panel, side)
                return

    def reset(self) -> None:
        for panel, (_, _, _, side) in self.panels.items():
            self.attach(panel, side)
        right = self.area.winfo_width() - SIDE_WIDTHS["right"] - int(self.area.cget("sashwidth"))
        self.area.sash_place(1, right, 0)
        self.area.sash_place(0, SIDE_WIDTHS["left"], 0)
