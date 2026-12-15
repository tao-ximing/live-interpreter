"""The conversation timeline: both lanes in one column, in the order spoken.

Each sentence is a block:

    对方 · 10:31:15                 speaker and wall-clock time
    Are you in Australia?          source (the recognizer's final)
      原: Are you you in Australia? raw recognizer text, only when the interpreter corrected it
    你在澳大利亚吗？  0.4s           translation, the line the user reads

The user's own lines are indented and coloured differently. Unfinished speech
shows at the bottom as a dim live block per lane, revised in place.

Translations attach by segment id, not position: a translation that arrives
after the NEXT final still lands in its own block (segment ids are unique
across both lanes).
"""
import collections
import time
import tkinter as tk

from interpreter.dialogue import is_changed

from . import theme
from .widgets import Surface

OTHER, ME = "other", "me"
SPEAKER = {OTHER: "对方", ME: "我"}
MAX_LINES = 800           # trim the oldest third beyond this
MAX_SEGMENT_MARKS = 300   # Tk marks kept for late translations
ME_INDENT = 56


class Timeline(Surface):
    def __init__(self, parent: tk.Widget):
        super().__init__(parent)
        t = self.text
        for lane, color, indent in ((OTHER, theme.OTHER, 0), (ME, theme.ME, ME_INDENT)):
            margin = {"lmargin1": indent, "lmargin2": indent}
            t.tag_configure(f"who_{lane}", foreground=color, font=theme.font(9, "bold"), spacing1=18, **margin)
            t.tag_configure(f"src_{lane}", foreground=theme.TEXT, font=theme.font(11), spacing1=4, **margin)
            t.tag_configure(f"dst_{lane}", foreground=theme.ACCENT if lane == OTHER else "#d9ccff",
                            font=theme.font(14), spacing1=4, spacing3=2, **margin)
            t.tag_configure(f"audit_{lane}", foreground=theme.FAINT, font=theme.font(9), spacing1=2, **margin)
            t.tag_configure(f"live_{lane}", foreground=theme.DIM, font=theme.font(11, slant="italic"),
                            spacing1=4, **margin)
            t.tag_configure(f"live_dst_{lane}", foreground="#6f8fbf", font=theme.font(13, slant="italic"),
                            spacing1=2, **margin)
        t.tag_configure("when", foreground=theme.FAINT, font=theme.font(9))
        t.tag_configure("meta", foreground=theme.FAINT, font=theme.font(9))
        self._live: dict[str, list[str]] = {OTHER: ["", ""], ME: ["", ""]}  # [source, provisional translation]
        self._live_shown = False
        self._lane_of: dict[int, str] = {}
        self._segments: collections.deque[int] = collections.deque()

    # -- events ---------------------------------------------------------------

    def partial(self, lane: str, text: str) -> None:
        self._live[lane][0] = text
        self._render_live()

    def provisional(self, lane: str, text: str) -> None:
        self._live[lane][1] = text
        self._render_live()

    def final(self, lane: str, text: str, seg_id: int, when: str | None = None) -> None:
        """A finalized sentence opens its block; its translation follows."""
        self._live[lane] = ["", ""]
        follow = self.at_bottom()
        with self.editing() as t:
            self._trim(t)
            self._remove_live(t)
            t.insert("end", f"{SPEAKER[lane]}  ", f"who_{lane}")
            t.insert("end", f"{when or time.strftime('%H:%M:%S')}\n", ("when", f"who_{lane}"))
            at = t.index("end-1c")
            t.insert("end", f"{text}\n", f"src_{lane}")
            t.mark_set(self._start(seg_id), at)
            t.mark_gravity(self._start(seg_id), "right")
            t.mark_set(self._end(seg_id), "end-1c")
            t.mark_gravity(self._end(seg_id), "left")
        self._lane_of[seg_id] = lane
        self._segments.append(seg_id)
        while len(self._segments) > MAX_SEGMENT_MARKS:
            self._forget(self._segments.popleft())
        self._render_live(follow)

    def translation(self, seg_id: int, text: str, latency_s: float, corrected: str = "", raw: str = "",
                    lane: str = OTHER) -> None:
        follow = self.at_bottom()
        if seg_id not in self._segments:
            # Its block was trimmed away or never shown: append on its own.
            with self.editing() as t:
                self._remove_live(t)
                self._insert_translation(t, "end", text, latency_s, lane)
            self._render_live(follow)
            return
        lane = self._lane_of.get(seg_id, lane)
        with self.editing() as t:
            self._remove_live(t)
            if raw and is_changed(raw, corrected):
                # The interpreter fixed the source from context: promote the
                # corrected line, keep what the recognizer heard as a dim note.
                start = self._start(seg_id)
                at = t.index(start)  # right gravity would ride the insert
                t.delete(at, f"{at} lineend")
                t.insert(at, corrected, f"src_{lane}")
                t.mark_set(start, at)
                self._insert_at(t, seg_id, f"原: {raw}\n", f"audit_{lane}")
            self._insert_translation(t, self._end(seg_id), text, latency_s, lane, seg_id)
        self._render_live(follow)

    def clear(self) -> None:
        with self.editing() as t:
            t.delete("1.0", "end")
        for seg_id in list(self._segments):
            self._forget(seg_id)
        self._segments.clear()
        self._live = {OTHER: ["", ""], ME: ["", ""]}
        self._live_shown = False

    def plain(self) -> str:
        """The visible text, for tests."""
        return self.text.get("1.0", "end-1c")

    # -- internals ------------------------------------------------------------

    @staticmethod
    def _start(seg_id: int) -> str:
        return f"seg{seg_id}_start"

    @staticmethod
    def _end(seg_id: int) -> str:
        return f"seg{seg_id}_end"

    def _forget(self, seg_id: int) -> None:
        self.text.mark_unset(self._start(seg_id), self._end(seg_id))
        self._lane_of.pop(seg_id, None)

    def _insert_translation(self, t: tk.Text, where: str, text: str, latency_s: float, lane: str,
                            seg_id: int | None = None) -> None:
        pieces = [(text, f"dst_{lane}"), (f"   {latency_s:.1f}s\n", ("meta", f"dst_{lane}"))]
        for piece, tags in pieces:
            if seg_id is None:
                t.insert(where, piece, tags)
            else:
                self._insert_at(t, seg_id, piece, tags)

    def _insert_at(self, t: tk.Text, seg_id: int, text: str, tags) -> None:
        """Insert at the end of a block and move its (left-gravity) end mark past it."""
        end = self._end(seg_id)
        t.insert(end, text, tags)
        t.mark_set(end, f"{end} + {len(text)} chars")

    def _trim(self, t: tk.Text) -> None:
        if int(t.index("end-1c").split(".")[0]) <= MAX_LINES:
            return
        t.delete("1.0", f"{MAX_LINES // 3}.0")
        # Marks of trimmed blocks collapsed onto 1.0: forget them so a very
        # late translation appends at the end instead.
        while self._segments and t.compare(self._end(self._segments[0]), "<=", "1.0"):
            self._forget(self._segments.popleft())

    def _remove_live(self, t: tk.Text) -> None:
        if self._live_shown:
            # "end-1c", not "end": deleting through "end" also eats the newline
            # before Tk's implicit trailing one and glues blocks together.
            t.delete("live_start", "end-1c")
            self._live_shown = False

    def _render_live(self, follow: bool | None = None) -> None:
        """Redraw the live blocks (unfinished speech) under the finished ones."""
        follow = self.at_bottom() if follow is None else follow
        with self.editing() as t:
            self._remove_live(t)
            lanes = [(lane, src, dst) for lane, (src, dst) in self._live.items() if src or dst]
            if lanes:
                t.mark_set("live_start", "end-1c")
                t.mark_gravity("live_start", "left")
                for lane, src, dst in lanes:
                    t.insert("end", f"{SPEAKER[lane]}  正在说\n", ("when", f"who_{lane}"))
                    if src:
                        t.insert("end", f"{src}\n", f"live_{lane}")
                    if dst:
                        t.insert("end", f"{dst}\n", f"live_dst_{lane}")
                self._live_shown = True
        if follow:
            self.text.see("end")
