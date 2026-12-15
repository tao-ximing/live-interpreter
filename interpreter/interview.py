"""Interview lane: decide whether a finalized utterance is a question for the participant,
then answer it directly from the experience files (ekb/runtime/direct): the whole corpus plus
the recent dialogue goes to the model, which picks the relevant story itself. The answer is
streamed so the panel shows the first lines as soon as they exist.

Who decides "is this my turn": normally the meeting assistant (its per-utterance analysis carries
【无需回应】 or not; the pipeline forwards only the latter, already_judged=True). Without the
assistant, a single-token judgement by the local LLM is used instead. Either way two
cheap deterministic gates run first: my own voice leaking into the other-side capture is dropped,
and an unfinished fragment is held and glued onto the next segment instead of being answered."""
from __future__ import annotations

import re
import threading
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

from .config import InterviewConfig, TranslatorConfig
from .llm import LocalLlm

_JUDGE_SYSTEM = (
    "你是坐在面试候选人身边的听者。输入是面试现场的实时转写（ASR 生成，没有说话人标注，"
    "可能有识别错误、口头语或没说完的半句），最后标出的是最新一段。以“[我]”开头的行是候选人本人"
    "的发言（麦克风采集）。\n{who}\n"
    "只判断一件事：最新这段话之后，下一个该开口的人是不是候选人？\n"
    "- 向候选人提问、要他讲经历、要他给方案或看法、点他的名等他表态 → YES。\n"
    "- 面试官在陈述、介绍、总结或复述候选人刚说的话、表示认可（“that's clear”“I like that”“exactly”）、"
    "闲聊寒暄、自问自答、把问题交给另一个被点名的人 → NO。\n"
    "- 半句没说完、看不出在问什么的碎片（“But you ultimately”“So what I hear is”）→ NO。\n"
    "- 最新这段听起来是候选人自己在回答（第一人称讲自己会怎么做、自己的经历），那是麦克风串进了对方那一路 → NO。\n"
    "- 反问式的收尾（“…right?”“Fair enough?”）只需要点头，不需要展开 → NO。\n"
    "只输出 YES 或 NO，不要输出任何其他内容。"
)
_WHO_NAMED = "候选人在面试里被称为“{name}”。点名“{name}”就是在问他；点名其他人名就是在问别人。"
_WHO_ANON = "你不知道候选人的名字：泛泛提问按问他处理；明确点名某个具体人名时按问别人处理。"
_ENDS_CLEAN = re.compile(r"[.?!。？！]\s*$")
_QUESTION_CUE = re.compile(
    r"\?|\b(what|how|why|when|where|which|who)\b|\b(tell|give|walk|talk|show)\s+(me|us)\b|"
    r"\b(describe|explain|say more|elaborate)\b|\b(can|could|would|will|do|did|have|are|is|were|was)\s+you\b|"
    r"\bis there\b|\bany (examples?|thoughts?|ideas?)\b",
    re.I,
)
MIN_WORDS = 7                  # shorter than this and without a question cue: a filler, an ack or a fragment
PENDING_JOIN_S = 6.0           # a held fragment is glued onto the next utterance if it arrives within this
OWN_SPEECH_SIMILARITY = 0.6    # other-side text this close to a recent mic line is my own voice leaking
HISTORY_TURNS = 6              # question/answer pairs kept; the prompt shows this many (direct_common)


@dataclass(frozen=True)
class _Exchange:
    """One answered question: what the model suggested and what I actually said after it."""
    question: str
    suggested: str
    spoken: tuple[str, ...] = ()

    def said(self) -> str:
        """My real answer when the mic heard one, else the suggestion (mic off)."""
        return " ".join(self.spoken) or self.suggested


@dataclass(frozen=True)
class InterviewReply:
    question: str
    answer: str
    notes: str               # Chinese hint for the human reading the panel; never spoken
    model: str
    ttft: float              # seconds until the first streamed word
    seconds: float           # seconds until the answer was complete (question detection included)
    question_p: float
    cached_tokens: int = 0
    prompt_tokens: int = 0


def looks_complete_question(text: str) -> bool:
    """Deterministic fragment gate: enough words and either a question cue or a clean sentence end.
    Fragments like "Okay, so high level" or "Yeah? Different?" fail; "What would you do first if
    you were to join" (no punctuation, has a cue) passes."""
    words = len(text.split())
    if _QUESTION_CUE.search(text):
        return words >= 3
    return words >= MIN_WORDS and bool(_ENDS_CLEAN.search(text))


class InterviewAnswerer:
    def __init__(self, cfg: InterviewConfig, translator_cfg: TranslatorConfig, user_name: str = ""):
        self._cfg = cfg
        self._judge_llm = LocalLlm(cfg.judge_model or translator_cfg.model)
        who = _WHO_NAMED.format(name=user_name.strip()) if user_name.strip() else _WHO_ANON
        self._system = _JUDGE_SYSTEM.format(who=who)
        self._lock = threading.Lock()
        self._recent: deque[str] = deque(maxlen=cfg.context_segments * 2)   # other side and "[我]" lines
        self._exchanges: tuple[_Exchange, ...] = ()   # the dialogue the model sees, oldest first
        self._pending: tuple[str, float] | None = None   # held fragment waiting for its continuation
        self._direct = None
        self._ready = threading.Event()
        self._error: str | None = None

    # ------------------------------------------------------------ lifecycle
    def warm_up(self, judge: bool = True) -> None:
        """Open the provider (Gemini caches the prefix here) and, when this lane judges questions
        itself (judge=True: no meeting assistant), pull the judge model into memory."""
        try:
            from ekb.runtime.direct import make_answerer

            ctx = ""
            if self._cfg.session_file:
                ctx = Path(self._cfg.session_file).read_text(encoding="utf-8")
            self._direct = make_answerer(self._cfg.model, session_context=ctx)
            if judge:
                self._judge("Nice to meet you, thanks for joining us today.", [])   # loads the model
        except Exception as e:  # noqa: BLE001 - surfaced through status, lane stays off
            self._error = f"面试模式不可用: {e}"
        finally:
            self._ready.set()

    def close(self) -> None:
        if self._direct is not None:
            self._direct.close()

    @property
    def error(self) -> str | None:
        self._ready.wait()
        return self._error

    def record_own(self, text: str) -> None:
        """The participant's own finalized mic line: context for the judge, never a question."""
        if text.strip():
            with self._lock:
                self._recent.append(f"[我] {text.strip()}")
                if self._exchanges:   # what I said after the last question is my answer to it
                    last = self._exchanges[-1]
                    self._exchanges = (*self._exchanges[:-1],
                                       _Exchange(last.question, last.suggested, (*last.spoken, text.strip())))

    # ------------------------------------------------------------ gates
    def _is_own_speech(self, text: str) -> bool:
        """True when this other-side utterance is really my own voice leaking into the capture:
        it closely matches something the mic lane heard me say recently."""
        with self._lock:
            mine = [c[4:] for c in self._recent if c.startswith("[我] ")]
        if not mine or len(text) < self._cfg.min_chars:
            return False
        probe = text.lower()
        return any(SequenceMatcher(None, probe, m.lower()).ratio() >= OWN_SPEECH_SIMILARITY for m in mine[-6:])

    def accept(self, text: str) -> str | None:
        """Deterministic gates shared by both judging paths. Returns the utterance to judge/answer
        (a held fragment glued in front when one is pending), or None when the text is my own voice
        or an unfinished fragment that is now held for the next segment."""
        own = self._is_own_speech(text)      # takes the lock itself; must not be called while holding it
        with self._lock:
            self._recent.append(text)
            if own:
                return None
            joined = text
            if self._pending and time.monotonic() - self._pending[1] <= PENDING_JOIN_S:
                joined = f"{self._pending[0]} {text}"
            if not looks_complete_question(joined):
                # Hold it only if it was cut off mid-sentence; a short complete utterance
                # ("Yeah? Different?") is a filler, not the head of a split question.
                self._pending = None if _ENDS_CLEAN.search(text) else (joined, time.monotonic())
                return None
            self._pending = None
            return joined

    # ------------------------------------------------------------ local judge (no assistant)
    def _judge(self, text: str, context: list[str]) -> float:
        """1.0 when the local model says the participant should speak next, else 0.0."""
        lines = "\n".join(f"- {c}" for c in context) or "（无）"
        user = f"最近的转写（旧→新）：\n{lines}\n\n最新一段：\n{text}"
        out = self._judge_llm.chat(
            [{"role": "system", "content": self._system}, {"role": "user", "content": user}],
            max_tokens=4, temperature=0.0, timeout_s=30, allow_cut=True,
        ).upper()
        return 1.0 if out.startswith("Y") else 0.0

    # ------------------------------------------------------------ per utterance
    def handle(self, text: str, on_start: Callable[[str], None] | None = None,
               on_delta: Callable[[str], None] | None = None, already_judged: bool = False) -> InterviewReply | None:
        """None when the utterance is not (yet) a question for the participant.
        already_judged=True means the meeting assistant has already decided the participant
        should respond (its analysis carried no 【无需回应】), so the local judge is skipped;
        the deterministic gates (own voice, fragments) still apply.
        on_start(question) fires once the utterance is accepted; on_delta(text) streams the
        answer as it is generated (never the Chinese note)."""
        if self._error or not self._ready.is_set():
            return None
        t0 = time.perf_counter()
        with self._lock:
            context = list(self._recent)
        question = self.accept(text)
        if question is None:
            return None
        p = 1.0 if already_judged else self._judge(question, context)
        if p < self._cfg.question_min_p:
            return None
        if on_start:
            on_start(question)
        from ekb.runtime.direct import Turn

        with self._lock:
            history = [Turn(e.question, e.said()) for e in self._exchanges]
            # Opened before the answer is generated: I may start talking while it streams.
            pending = _Exchange(question, "")
            self._exchanges = (*self._exchanges, pending)[-HISTORY_TURNS:]
        try:
            r = self._direct.answer(question, history, on_text=on_delta)
        except Exception:
            with self._lock:   # no suggestion: keep the exchange only if I answered anyway
                self._exchanges = tuple(e for e in self._exchanges if e is not pending or e.spoken)
            raise
        with self._lock:
            self._exchanges = tuple(
                _Exchange(e.question, r.answer, e.spoken) if e.question is question and not e.suggested else e
                for e in self._exchanges
            )
        return InterviewReply(
            question=question, answer=r.answer, notes=r.notes, model=r.model, ttft=r.ttft,
            seconds=time.perf_counter() - t0, question_p=p,
            cached_tokens=r.cached_tokens, prompt_tokens=r.prompt_tokens,
        )
