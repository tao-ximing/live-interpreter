"""Right-hand panel: interview answers and meeting-assistant analyses.

Two pages behind a two-chip switch, so a speaking outline never interleaves
with intent notes. When a question is accepted the panel switches to the
answer page and its header turns amber ("对方在问你") until the outline is done.
"""
import tkinter as tk

from . import theme
from .widgets import Surface

MAX_LINES = 600
ANSWER, ANALYSIS = "answer", "analysis"


class AnswerPanel(tk.Frame):
    def __init__(self, parent: tk.Widget):
        super().__init__(parent, bg=theme.SURFACE)
        head = tk.Frame(self, bg=theme.SURFACE)
        head.pack(fill="x", padx=18, pady=(14, 6))
        self._tabs: dict[str, tk.Label] = {}
        for page, label in ((ANSWER, "回答"), (ANALYSIS, "分析")):
            tab = tk.Label(head, text=label, font=theme.font(10, "bold"), padx=12, pady=4, cursor="hand2")
            tab.bind("<Button-1>", lambda _e, p=page: self.show(p))
            self._tabs[page] = tab
        self.cue = tk.Label(head, text="", bg=theme.SURFACE, fg=theme.AMBER, font=theme.font(10, "bold"))
        self.cue.pack(side="right")

        self._pages = {ANSWER: Surface(self, padx=20), ANALYSIS: Surface(self, padx=20)}
        a = self._pages[ANSWER].text
        a.tag_configure("question", foreground=theme.AMBER, font=theme.font(11, "bold"), spacing1=18, spacing3=6)
        a.tag_configure("body", foreground=theme.TEXT, font=theme.font(14), spacing1=3, spacing2=3, spacing3=3)
        a.tag_configure("note", foreground=theme.AMBER, font=theme.font(10), spacing1=6)
        a.tag_configure("meta", foreground=theme.FAINT, font=theme.font(9), spacing1=6)
        s = self._pages[ANALYSIS].text
        s.tag_configure("intent", foreground=theme.TEXT, font=theme.font(11, "bold"), spacing1=16)
        s.tag_configure("quiet", foreground=theme.FAINT, font=theme.font(10, slant="italic"), spacing1=16)
        s.tag_configure("hint", foreground=theme.GREEN, font=theme.font(11), spacing1=3)
        s.tag_configure("body", foreground=theme.TEXT, font=theme.font(11), spacing1=3)
        s.tag_configure("meta", foreground=theme.FAINT, font=theme.font(9), spacing1=4)
        s.tag_configure("live", foreground="#6f8fbf", font=theme.font(10, slant="italic"), spacing1=16)
        self._streaming = False
        self._live_shown = False
        self._page = ""
        self.set_pages([ANSWER, ANALYSIS])

    # -- pages ----------------------------------------------------------------

    def set_pages(self, pages: list[str]) -> None:
        """Which pages exist this session (interview -> answer, assistant -> analysis)."""
        for tab in self._tabs.values():
            tab.pack_forget()
        titles = {ANSWER: "回答", ANALYSIS: "分析"} if len(pages) > 1 else {ANSWER: "面试回答", ANALYSIS: "会议助手"}
        for page in pages:
            self._tabs[page].configure(text=titles[page])
            self._tabs[page].pack(side="left", padx=(0, 4))
        if self._page not in pages:
            self.show(pages[0])
        self._paint_tabs()

    def show(self, page: str) -> None:
        if self._page:
            self._pages[self._page].pack_forget()
        self._page = page
        self._pages[page].pack(fill="both", expand=True)
        self._paint_tabs()

    def _paint_tabs(self) -> None:
        for page, tab in self._tabs.items():
            on = page == self._page
            tab.configure(bg=theme.RAISED if on else theme.SURFACE, fg=theme.TEXT if on else theme.FAINT)

    # -- interview answers ----------------------------------------------------

    def answer_start(self, question: str) -> None:
        page = self._pages[ANSWER]
        follow = page.at_bottom()
        with page.editing() as t:
            self._trim(t)
            t.insert("end", f"问  {question}\n", "question")
            t.mark_set("answer_start", "end-1c")
            t.mark_gravity("answer_start", "left")
        self._streaming = True
        self.cue.configure(text="●  对方在问你")
        self.show(ANSWER)
        if follow:
            page.text.see("end")

    def answer_delta(self, text: str) -> None:
        if not self._streaming:
            return
        page = self._pages[ANSWER]
        with page.editing() as t:
            t.insert("end", text, "body")
        page.text.see("end")

    def answer(self, reply) -> None:
        """The outline is complete: replace the streamed text with the final one."""
        page = self._pages[ANSWER]
        with page.editing() as t:
            if self._streaming:
                t.delete("answer_start", "end-1c")
            else:
                t.insert("end", f"问  {reply.question}\n", "question")
            t.insert("end", reply.answer.strip() + "\n", "body")
            if reply.notes:
                t.insert("end", f"注意  {reply.notes}\n", "note")
            t.insert("end", f"{reply.model} · 首词 {reply.ttft:.1f}s · 完成 {reply.seconds:.1f}s\n", "meta")
        self._streaming = False
        self.cue.configure(text="")
        page.text.see("end")

    # -- assistant analyses ---------------------------------------------------

    def assist(self, text: str, latency_s: float, is_final: bool) -> None:
        """A final analysis appends; a provisional one revises in place below it."""
        page = self._pages[ANALYSIS]
        with page.editing() as t:
            if self._live_shown:
                t.delete("assist_live", "end-1c")
                self._live_shown = False
            if is_final:
                self._trim(t)
                for line in (ln.strip() for ln in text.splitlines()):
                    if line:
                        t.insert("end", line + "\n", _analysis_tag(line))
                t.insert("end", f"{latency_s:.1f}s\n", "meta")
            else:
                t.mark_set("assist_live", "end-1c")
                t.mark_gravity("assist_live", "left")
                t.insert("end", f"{text}\n", "live")
                self._live_shown = True
        page.text.see("end")

    def clear(self) -> None:
        for page in self._pages.values():
            with page.editing() as t:
                t.delete("1.0", "end")
        self._streaming = self._live_shown = False
        self.cue.configure(text="")

    @staticmethod
    def _trim(t: tk.Text) -> None:
        if int(t.index("end-1c").split(".")[0]) > MAX_LINES:
            t.delete("1.0", f"{MAX_LINES // 3}.0")


def _analysis_tag(line: str) -> str:
    if line.startswith(("【意图】", "【题")):
        return "intent"
    if line.startswith("【无需回应】"):
        return "quiet"
    if line.startswith(("【提示】", "-", "•")):
        return "hint"
    return "body"
