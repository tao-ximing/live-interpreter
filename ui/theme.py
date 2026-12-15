"""Colours, fonts and ttk styling shared by every window of the GUI."""
import tkinter as tk
from tkinter import ttk

FAMILY = "Microsoft YaHei UI"   # CJK and Latin in one face: no per-glyph fallback jumps

BG = "#121418"          # window
SURFACE = "#191c22"     # reading surfaces (timeline, answer panel)
RAISED = "#22262e"      # chips, inputs, hovered buttons
BORDER = "#2b303a"
TEXT = "#e8eaef"
DIM = "#9aa1ad"
FAINT = "#626976"

ACCENT = "#8ab4ff"      # translations: the line the user reads
OTHER = "#6cb6ff"       # the other side
ME = "#c3a6ff"          # the user
GREEN = "#4ade80"
RED = "#f87171"
AMBER = "#fbbf24"


def tint(color: str, amount: float, base: str = BG) -> str:
    """`color` mixed into `base`: amount 0 is base, 1 is color."""
    c = [int(color[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(base[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(bb + (cc - bb) * amount):02x}" for cc, bb in zip(c, b))


def font(size: int = 10, weight: str = "normal", slant: str = "roman") -> tuple:
    return (FAMILY, size, weight) if slant == "roman" else (FAMILY, size, weight, slant)


def dark_title_bar(window: tk.Misc) -> None:
    """Ask Windows 11 for a dark caption bar (DWMWA_USE_IMMERSIVE_DARK_MODE); no-op elsewhere."""
    try:
        import ctypes

        window.update_idletasks()
        hwnd = ctypes.windll.user32.GetParent(window.winfo_id())
        on = ctypes.c_int(1)
        ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(on), ctypes.sizeof(on))
    except Exception:  # noqa: BLE001 - cosmetic only
        pass


def apply(root: tk.Tk) -> None:
    """Dark ttk theme for the few ttk widgets we use (combobox, scrollbar, notebook-less)."""
    root.configure(bg=BG)
    style = ttk.Style(root)
    style.theme_use("clam")
    style.configure(".", background=BG, foreground=TEXT, font=font(10))
    style.configure("TFrame", background=BG)
    style.configure("TLabel", background=BG, foreground=DIM)
    style.configure(
        "TCombobox", fieldbackground=RAISED, background=RAISED, foreground=TEXT,
        arrowcolor=DIM, bordercolor=BORDER, lightcolor=RAISED, darkcolor=RAISED,
        selectbackground=RAISED, selectforeground=TEXT, padding=(8, 5),
    )
    style.map(
        "TCombobox",
        fieldbackground=[("disabled", SURFACE), ("readonly", RAISED)],
        foreground=[("disabled", FAINT)],
        arrowcolor=[("disabled", FAINT)],
    )
    style.configure(
        "Vertical.TScrollbar", background=SURFACE, troughcolor=SURFACE, bordercolor=SURFACE,
        lightcolor=SURFACE, darkcolor=SURFACE, arrowcolor=SURFACE, gripcount=0, arrowsize=10,
    )
    style.map("Vertical.TScrollbar", background=[("active", BORDER), ("!active", RAISED)])
    # Thumb only: no arrow buttons.
    style.layout("Vertical.TScrollbar", [("Vertical.Scrollbar.trough", {
        "sticky": "ns", "children": [("Vertical.Scrollbar.thumb", {"expand": "1", "sticky": "nswe"})]})])
    # Dropdown lists of comboboxes are plain Tk listboxes.
    root.option_add("*TCombobox*Listbox.background", RAISED)
    root.option_add("*TCombobox*Listbox.foreground", TEXT)
    root.option_add("*TCombobox*Listbox.selectBackground", BORDER)
    root.option_add("*TCombobox*Listbox.selectForeground", TEXT)
    root.option_add("*TCombobox*Listbox.font", font(10))
    root.option_add("*TCombobox*Listbox.borderWidth", 0)
