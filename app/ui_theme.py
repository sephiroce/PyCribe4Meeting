"""Dark colors and widget styles shared by the desktop screens."""
from pathlib import Path
import sys
from tkinter import PhotoImage, ttk


BACKGROUND = "#17191d"
PANEL = "#222429"
PANEL_HEADER = "#2c2f35"
CONTROL = "#30343b"
BORDER = "#404650"
TEXT = "#eef0f4"
MUTED = "#b0b5bf"
BLUE = "#8cbcff"
ORANGE = "#ffb27b"
RED = "#ff8a84"
GREEN = "#8fe0c3"
FONT = "Malgun Gothic"
PALETTE = (
    (BLUE, "#263549"), ("#d6a9ff", "#342d40"), ("#ffb787", "#40312b"),
    (GREEN, "#253b36"), ("#efacd7", "#3d2c38"), ("#a3dadf", "#29383c"),
    ("#e1d491", "#3d382d"), ("#b5befe", "#323449"),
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
    root.option_add("*Menu.background", PANEL_HEADER)
    root.option_add("*Menu.foreground", TEXT)
    root.option_add("*Menu.activeBackground", "#38577a")
    root.option_add("*Menu.activeForeground", TEXT)
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", background=PANEL, foreground=TEXT, font=(FONT, 10),
                    bordercolor=BORDER, lightcolor=PANEL, darkcolor=PANEL)
    style.configure("Base.TFrame", background=BACKGROUND)
    style.configure("TFrame", background=PANEL)
    style.configure("PanelHeader.TFrame", background=PANEL_HEADER)
    style.configure("TLabel", foreground=TEXT, background=PANEL)
    style.configure("PanelTitle.TLabel", background=PANEL_HEADER, foreground=TEXT, font=(FONT, 10, "bold"))
    style.configure("Muted.TLabel", foreground=MUTED)
    style.configure("Section.TLabel", foreground=TEXT, font=(FONT, 11, "bold"))
    style.configure("Status.TLabel", foreground=BLUE, font=(FONT, 11, "bold"))
    style.configure("Recording.TLabel", foreground=RED, font=(FONT, 11, "bold"))
    style.configure("Clock.TLabel", font=("Segoe UI", 23, "bold"))
    style.configure("TButton", background=CONTROL, padding=(10, 6), anchor="center")
    style.layout("Panel.TMenubutton", [("Menubutton.border", {"sticky": "nswe", "children": [
        ("Menubutton.padding", {"sticky": "nswe", "children": [("Menubutton.label", {"sticky": "nswe"})]})
    ]})])
    style.configure("Panel.TMenubutton", background=PANEL_HEADER, padding=(4, 1), anchor="center", font=(FONT, 11, "bold"))
    style.map("Panel.TMenubutton", background=[("active", CONTROL)])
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
    style.configure("Horizontal.TProgressbar", background="#508dcf", troughcolor=BACKGROUND,
                    bordercolor=BACKGROUND, lightcolor="#508dcf", darkcolor="#508dcf")


def dark_title(window) -> None:
    if sys.platform == "win32":
        # Windows 11 DWM caption and caption text colors use COLORREF (BGR).
        from ctypes import byref, c_uint, c_void_p, windll

        handle = c_void_p(int(window.tk.call("wm", "frame", window), 16))
        for attribute, color in ((35, PANEL_HEADER), (36, TEXT)):
            value = c_uint(int.from_bytes(bytes.fromhex(color[1:]), "little"))
            windll.dwmapi.DwmSetWindowAttribute(handle, attribute, byref(value), 4)
