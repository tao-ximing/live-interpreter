"""Small flat widgets: buttons, toggle chips and a scrolled text surface."""
import tkinter as tk
from tkinter import ttk
from typing import Callable

from . import theme

BUTTON_KINDS = {
    # kind: (background, foreground, hover background)
    "primary": (theme.GREEN, "#0b1a10", "#7ef0a7"),
    "danger": (theme.RED, "#1f0b0b", "#fca5a5"),
    "ghost": (theme.BG, theme.DIM, theme.RAISED),
    "raised": (theme.RAISED, theme.TEXT, theme.BORDER),
}


class FlatButton(tk.Label):
    """A borderless button. Labels, not tk.Button: Windows draws tk.Button's
    own relief and focus ring whatever the colours say."""

    def __init__(self, parent: tk.Widget, text: str, command: Callable[[], None], kind: str = "raised",
                 size: int = 10, bold: bool = False, padx: int = 14, pady: int = 6):
        super().__init__(parent, text=text, font=theme.font(size, "bold" if bold else "normal"),
                         padx=padx, pady=pady, cursor="hand2")
        self._command = command
        self._enabled = True
        self.set_kind(kind)
        self.bind("<Button-1>", lambda _e: self._enabled and self._command())
        self.bind("<Enter>", lambda _e: self._enabled and self.configure(bg=self._hover))
        self.bind("<Leave>", lambda _e: self.configure(bg=self._bg))

    def set_kind(self, kind: str) -> None:
        self._bg, self._fg, self._hover = BUTTON_KINDS[kind]
        self.configure(bg=self._bg, fg=self._fg)

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = enabled
        self.configure(fg=self._fg if enabled else theme.FAINT, cursor="hand2" if enabled else "arrow")


class Tooltip:
    """A one-line explanation that appears under `widget` while the mouse rests on it."""

    DELAY_MS = 400

    def __init__(self, widget: tk.Widget, text: str):
        self._widget, self._text = widget, text
        self._tip: tk.Toplevel | None = None
        self._pending: str | None = None
        widget.bind("<Enter>", self._schedule, add="+")
        widget.bind("<Leave>", self._hide, add="+")
        widget.bind("<Button-1>", self._hide, add="+")

    def _schedule(self, _event=None) -> None:
        self._cancel()
        self._pending = self._widget.after(self.DELAY_MS, self._show)

    def _cancel(self) -> None:
        if self._pending is not None:
            self._widget.after_cancel(self._pending)
            self._pending = None

    def _show(self) -> None:
        self._pending = None
        w = self._widget
        tip = tk.Toplevel(w)
        tip.wm_overrideredirect(True)
        tip.wm_geometry(f"+{w.winfo_rootx()}+{w.winfo_rooty() + w.winfo_height() + 6}")
        tk.Label(tip, text=self._text, bg=theme.RAISED, fg=theme.TEXT, font=theme.font(9),
                 padx=10, pady=5, highlightthickness=1, highlightbackground=theme.BORDER).pack()
        self._tip = tip

    def _hide(self, _event=None) -> None:
        self._cancel()
        if self._tip is not None:
            self._tip.destroy()
            self._tip = None


class Toggle(tk.Label):
    """An on/off switch bound to a BooleanVar. On: a filled chip in its colour
    with '●'. Off: only a grey outline and '○', so the two never look alike."""

    def __init__(self, parent: tk.Widget, text: str, var: tk.BooleanVar,
                 on_change: Callable[[], None] = lambda: None, color: str = theme.ACCENT,
                 tip: str = ""):
        super().__init__(parent, font=theme.font(10), padx=11, pady=4, cursor="hand2",
                         highlightthickness=1)
        self._text, self._var, self._on_change, self._color = text, var, on_change, color
        self._enabled = True
        self._hover = False
        self.bind("<Button-1>", self._click)
        self.bind("<Enter>", lambda _e: self._set_hover(True))
        self.bind("<Leave>", lambda _e: self._set_hover(False))
        var.trace_add("write", lambda *_: self._paint())
        if tip:
            Tooltip(self, tip)
        self._paint()

    def _click(self, _event) -> None:
        if self._enabled:
            self._var.set(not self._var.get())
            self._on_change()

    def _set_hover(self, hover: bool) -> None:
        self._hover = hover and self._enabled
        self._paint()

    def _paint(self) -> None:
        # Locked while a session runs, but a lit switch keeps its colour: the
        # user must still see which modes this session is running with.
        on = self._var.get()
        if on:
            bg = theme.tint(self._color, 0.30 if self._hover else 0.22)
            fg, edge = self._color, theme.tint(self._color, 0.55)
        else:
            bg = theme.RAISED if self._hover else theme.BG
            fg, edge = (theme.DIM if self._enabled else theme.FAINT), theme.BORDER
        self.configure(text=f"{'●' if on else '○'}  {self._text}", fg=fg, bg=bg,
                       highlightbackground=edge, highlightcolor=edge)

    def set_enabled(self, enabled: bool) -> None:
        self._enabled = enabled
        self.configure(cursor="hand2" if enabled else "arrow")
        self._paint()


class Surface(tk.Frame):
    """A read-only Text on the reading surface colour with a slim scrollbar.
    `self.text` is the Text; write through `editing()`."""

    def __init__(self, parent: tk.Widget, padx: int = 22, pady: int = 16):
        super().__init__(parent, bg=theme.SURFACE)
        self.text = tk.Text(
            self, bg=theme.SURFACE, fg=theme.TEXT, wrap="word", relief="flat", borderwidth=0,
            highlightthickness=0, padx=padx, pady=pady, font=theme.font(11), cursor="arrow",
            insertbackground=theme.SURFACE, selectbackground=theme.BORDER, state="disabled",
        )
        bar = ttk.Scrollbar(self, orient="vertical", command=self.text.yview)
        self.text.configure(yscrollcommand=bar.set)
        bar.pack(side="right", fill="y")
        self.text.pack(side="left", fill="both", expand=True)

    def editing(self) -> "_Editing":
        return _Editing(self.text)

    def at_bottom(self) -> bool:
        return self.text.yview()[1] >= 0.999


class _Editing:
    """`with surface.editing():` unlocks the Text and re-locks it, even on error."""

    def __init__(self, text: tk.Text):
        self._text = text

    def __enter__(self) -> tk.Text:
        self._text.configure(state="normal")
        return self._text

    def __exit__(self, *exc) -> None:
        self._text.configure(state="disabled")
