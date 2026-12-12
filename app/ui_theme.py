"""Dark colors and widget styles shared by the desktop screens."""
from pathlib import Path
import sys
from tkinter import PhotoImage, ttk


BACKGROUND = "#101923"
PANEL = "#182430"
CONTROL = "#233241"
BORDER = "#334657"
TEXT = "#edf3fa"
MUTED = "#a6b6c7"
BLUE = "#8ac6ff"
ORANGE = "#ffb27b"
RED = "#ff8a84"
GREEN = "#8fe0c3"
FONT = "Malgun Gothic"
PALETTE = (
    (BLUE, "#1b3045"), ("#d6a9ff", "#302842"), ("#ffb787", "#3a2d27"),
    (GREEN, "#183937"), ("#efacd7", "#392638"), ("#a3dadf", "#20383f"),
    ("#e1d491", "#383429"), ("#b5befe", "#292f49"),
)
EDITOR = dict(bg=BACKGROUND, fg=TEXT, selectbackground="#37597d", selectforeground=TEXT,
              insertbackground=TEXT, highlightthickness=0, relief="flat", borderwidth=0)

ICON_DIR = Path(__file__).resolve().parents[1] / "img"


def window_icon(window, *, default: bool = False) -> None:
    scope = ("-default",) if default else ()
    if sys.platform == "win32":
        window.tk.call("wm", "iconbitmap", window, *scope, str(ICON_DIR / "pycribe4meeting.ico"))
    else:
        picture = PhotoImage(master=window, file=ICON_DIR / "pycribe4meeting-icon.png")
        window.tk.call("wm", "iconphoto", window, *scope, picture)


def apply_theme(root) -> None:
    root.configure(bg=BACKGROUND)
    root.option_add("*TCombobox*Listbox.background", CONTROL)
    root.option_add("*TCombobox*Listbox.foreground", TEXT)
    root.option_add("*TCombobox*Listbox.selectBackground", "#37597d")
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", background=PANEL, foreground=TEXT, font=(FONT, 10),
                    bordercolor=BORDER, lightcolor=PANEL, darkcolor=PANEL)
    style.configure("Base.TFrame", background=BACKGROUND)
    style.configure("TFrame", background=PANEL)
    style.configure("TLabel", foreground=TEXT, background=PANEL)
    style.configure("Muted.TLabel", foreground=MUTED)
    style.configure("Section.TLabel", foreground=TEXT, font=(FONT, 11, "bold"))
    style.configure("Status.TLabel", foreground=BLUE, font=(FONT, 11, "bold"))
    style.configure("Recording.TLabel", foreground=RED, font=(FONT, 11, "bold"))
    style.configure("Clock.TLabel", font=("Segoe UI", 28, "bold"))
    style.configure("TButton", background=CONTROL, padding=(10, 6), anchor="center")
    style.configure("Panel.TButton", padding=(4, 2), font=(FONT, 9))
    style.configure("Primary.TButton", background="#245483", foreground=TEXT, font=(FONT, 11, "bold"))
    style.configure("Stop.TButton", background="#724039", foreground=TEXT, font=(FONT, 11, "bold"))
    style.map("TButton", background=[("disabled", PANEL), ("pressed", PANEL), ("active", BORDER)],
              foreground=[("disabled", "#8b9aab")])
    style.map("Primary.TButton", background=[("disabled", CONTROL), ("active", "#32699d")])
    style.map("Stop.TButton", background=[("disabled", CONTROL), ("active", "#894b43")])
    style.configure("TCombobox", background=CONTROL, fieldbackground=CONTROL, arrowcolor=TEXT, padding=4)
    style.map("TCombobox", fieldbackground=[("disabled", PANEL), ("readonly", CONTROL)],
              foreground=[("disabled", MUTED)], selectbackground=[("readonly", CONTROL)],
              selectforeground=[("readonly", TEXT)])
    style.configure("TEntry", fieldbackground=CONTROL, insertcolor=TEXT, padding=5)
    for choice in ("TCheckbutton", "TRadiobutton"):
        style.configure(choice, background=PANEL, indicatorbackground=CONTROL, indicatorforeground=BLUE)
        style.map(choice, background=[("active", CONTROL)])
    style.layout("Vertical.TScrollbar", [("Vertical.Scrollbar.trough", {
        "sticky": "ns", "children": [("Vertical.Scrollbar.thumb", {"sticky": "nswe"})],
    })])
    style.configure("Vertical.TScrollbar", background=BORDER, troughcolor=BACKGROUND,
                    bordercolor=BACKGROUND, arrowsize=9, gripcount=0)
    style.map("Vertical.TScrollbar", background=[("disabled", BACKGROUND), ("active", "#5c7691")])


def dark_title(window) -> None:
    if sys.platform == "win32":
        # Windows 11 DWM caption and caption text colors use COLORREF (BGR).
        from ctypes import byref, c_uint, c_void_p, windll

        handle = c_void_p(int(window.wm_frame(), 16))
        for attribute, color in ((35, 0x302418), (36, 0xfaf3ed)):
            value = c_uint(color)
            windll.dwmapi.DwmSetWindowAttribute(handle, attribute, byref(value), 4)
