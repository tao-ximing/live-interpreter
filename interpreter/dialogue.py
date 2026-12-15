"""Dialogue-level interpreter: one shared context for both sides of a meeting.

Replaces two independent sentence translators (one per audio lane) with a
single conversation-aware model call. Every finalized utterance — the other
side's from system audio, mine from the microphone — is appended to one
speaker-labelled history, and each new utterance is interpreted *against
that dialogue*:

    [OTHER] How would you handle an out-of-date SWMS?
    [ME]    For the swims I would first...        <- raw ASR

The model returns the utterance as it was actually said (ASR errors fixed
from context — "swims" -> "SWMS" is only recoverable because the other side
said it a turn ago) plus its translation, in one inference, as strict JSON.
Whether a correction happened is decided in code, not by the model.

The meeting assistant keeps its own independent context: different job,
different prompt.
"""
import json
import re
import threading
from dataclasses import dataclass

from .background import Background
from .config import TranslatorConfig
from .glossary import Glossary
from .lang import detect_lang
from .llm import LocalLlm, strip_think

BACKGROUND_CHARS = 1500  # domain context is worth a lot; keep it bounded
# Fillers are removed in code — small models keep them despite instructions,
# and a regex is deterministic where the model is not.
_FILLER_RE = re.compile(r"(?<![\w-])(?:um+|uh+|erm+|hmm+|uh-huh)(?![\w-])[,.]?\s*", re.I)

# Longest useful speculative request: by then a newer partial has replaced it.
SPEC_TIMEOUT_S = 10.0

OTHER = "OTHER"
ME = "ME"

_SYSTEM_PROMPT = (
    "You are a real-time dialogue interpreter sitting beside a Chinese "
    "participant (labelled ME) in an English-speaking meeting. You are given "
    "the conversation so far with speaker labels, then the NEWEST utterance "
    "as raw ASR output — it may contain recognition errors, fillers, or an "
    "unfinished trailing clause.\n"
    "For the newest utterance produce:\n"
    '1. "corrected": the utterance as it was actually said. Fix obvious ASR '
    "errors: (a) mishearings of names, acronyms, product and technical terms "
    "that appeared earlier in the conversation or in the meeting background — "
    "e.g. if OTHER said \"SWMS\" and ME's ASR reads \"swims\", it is \"SWMS\"; "
    "(b) word salad that no English speaker would say — e.g. \"year of year\" "
    "is \"year over year\", \"clod code\" is \"Claude Code\". Do NOT paraphrase, "
    "polish grammar, translate, or add/remove content; if nothing is wrong, "
    "copy it verbatim.\n"
    '"corrected" stays in the SAME language the utterance was spoken in '
    "(an English utterance stays English, a Chinese one stays Chinese).\n"
    '2. "translation": a faithful translation of "corrected" into the stated '
    "target language. Read ambiguous words in the sense of the meeting's "
    "domain (see the background). Keep product names, company names and "
    "untranslatable tech terms in their original form (Claude, GitHub, SWMS).\n"
    'Output strictly one JSON object: {"corrected": "...", "translation": "..."} '
    "and nothing else."
)

_NORM_RE = re.compile(r"[\W_]+", re.UNICODE)


@dataclass(frozen=True)
class Interpreted:
    corrected: str
    translation: str
    target_lang: str
    changed: bool  # corrected differs from raw ASR beyond case/punctuation


def is_changed(raw: str, corrected: str) -> bool:
    """True when the correction is more than case/punctuation/whitespace."""
    norm = lambda s: _NORM_RE.sub("", s).lower()  # noqa: E731
    return bool(corrected.strip()) and norm(raw) != norm(corrected)


class DialogueInterpreter:
    """Shared, speaker-aware interpreter for both audio lanes (thread-safe)."""

    def __init__(self, cfg: TranslatorConfig):
        self._cfg = cfg
        self._history: list[tuple[str, str]] = []  # (speaker, corrected text)
        self._lock = threading.Lock()
        # Turns enter the history in lock order, which is finalize order per
        # lane but not necessarily speaking order across lanes. Reordering the
        # history after the fact would not help: the later turn has already
        # been interpreted without the earlier one. So this only counts how
        # often it happens; a merge queue is worth building when it is often.
        self._last_t: float | None = None
        self.out_of_order = 0
        self._llm = LocalLlm(cfg.model)
        self._spec_llm = LocalLlm(cfg.spec_model) if cfg.spec_model else self._llm
        self._glossary = Glossary()
        # Same hot-reloaded background.txt the assistant reads: knowing the
        # meeting is about construction is what makes "live site" a 工地,
        # not a production server.
        self._background = Background(max_chars=BACKGROUND_CHARS)

    def warm_up(self) -> None:
        """Load the model(s) into memory so the first segment isn't slow."""
        self._llm.warm_up()
        if self._spec_llm is not self._llm:
            self._spec_llm.warm_up()

    # -- interpretation -----------------------------------------------------------

    def interpret(self, raw: str, speaker: str, t_final: float | None = None) -> Interpreted:
        """Correct + translate one finalized utterance and record it.

        The lock covers prompt building, inference and the history append so
        turns land in order; callers do their UI work outside it. `t_final`
        (monotonic time the utterance was finalized) only feeds the
        out-of-order counter.
        """
        target_lang = "en" if detect_lang(raw) == "zh" else "zh"
        if _is_dedicated_mt(self._llm.model):
            # MT-only models can't do JSON or context-aware correction.
            translation = self._mt_translate(raw, target_lang, self._llm)
            with self._lock:
                self._note_order(t_final)
                self._record(speaker, raw)
            return Interpreted(raw, translation, target_lang, changed=False)

        with self._lock:
            self._note_order(t_final)
            messages = [
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": self._user_prompt(raw, speaker, target_lang)},
            ]
            content = self._post(
                self._llm, messages, final_tokens(raw), self._cfg.timeout_s, json_mode=True
            )
            corrected, translation = _parse(content, raw)
            if detect_lang(corrected) == target_lang != detect_lang(translation):
                # Small models sometimes fill the two fields the wrong way
                # round on Chinese input; the languages tell us which is which.
                corrected, translation = translation, corrected
            if detect_lang(corrected) != detect_lang(raw):
                # "corrected" came back translated instead of corrected (both
                # fields in the target language): keep the raw source.
                corrected = raw
            corrected = _FILLER_RE.sub("", corrected).strip() or corrected
            self._record(speaker, corrected)
        return Interpreted(
            corrected, translation, target_lang, changed=is_changed(raw, corrected)
        )

    def translate_partial(self, text: str, speaker: str) -> str:
        """Provisional translation of an unfinished utterance (not recorded).

        Reads a history snapshot under the lock, then infers outside it so
        speculative calls never delay a finalized turn.
        """
        target_lang = "en" if detect_lang(text) == "zh" else "zh"
        if _is_dedicated_mt(self._spec_llm.model):
            return self._mt_translate(text, target_lang, self._spec_llm, SPEC_TIMEOUT_S)
        with self._lock:
            context = self._background_block() + self._context_block()
        target = "English" if target_lang == "en" else "Chinese"
        aliases = self._glossary.alias_matches(text)
        if aliases:
            ref = "; ".join(f'"{h}" means "{c}"' for h, c in aliases.items())
            context += f"Likely ASR mishearings: {ref}\n"
        prompt = (
            f"{context}"
            f"Newest utterance ([{speaker}], raw ASR, UNFINISHED — translate only "
            f"what is there, never invent an ending):\n{text}\n"
            f"Target language: {target}\n"
            "Output ONLY the translation, no JSON, no labels."
        )
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]
        return self._post(self._spec_llm, messages, plain_tokens(text), SPEC_TIMEOUT_S)

    # -- internals ----------------------------------------------------------------

    def _user_prompt(self, raw: str, speaker: str, target_lang: str) -> str:
        target = "English" if target_lang == "en" else "Chinese"
        parts = [self._background_block(), self._context_block()]
        aliases = self._glossary.alias_matches(raw)
        if aliases:
            ref = "; ".join(f'"{h}" -> "{c}"' for h, c in aliases.items())
            parts.append(
                "Known ASR mishearings in this domain. Apply to \"corrected\" "
                "ONLY where the heard form makes no sense in context; if it "
                "does make sense (a server rack is a rack), leave the sentence "
                f"exactly as it is — never drop other words: {ref}\n"
            )
        # Match glossary terms against the canonical forms too, so a segment
        # heard as "steak holders" still gets the "stakeholders" translation.
        terms = self._glossary.matches(" ".join([raw, *aliases.values()]))
        if terms:
            ref = "; ".join(f"{s} -> {d}" for s, d in terms.items())
            parts.append(f"Glossary (must follow in the translation): {ref}\n")
        parts.append(f"Newest utterance ([{speaker}], raw ASR):\n{raw}\n")
        parts.append(f"Target language: {target}")
        return "".join(parts)

    def _background_block(self) -> str:
        """Meeting background first: a constant prefix llama-server can cache."""
        background = self._background.text()
        if not background:
            return ""
        return f"Meeting background (from the participant, may be in Chinese):\n{background}\n\n"

    def _context_block(self) -> str:
        if not self._history:
            return "Conversation so far: (start of meeting)\n\n"
        lines = "\n".join(f"[{spk}] {txt}" for spk, txt in self._history)
        return f"Conversation so far:\n{lines}\n\n"

    def _note_order(self, t_final: float | None) -> None:
        if t_final is None:
            return
        if self._last_t is not None and t_final < self._last_t:
            self.out_of_order += 1
        self._last_t = max(self._last_t or t_final, t_final)

    def _record(self, speaker: str, text: str) -> None:
        """Append a turn; keep the window bounded by turns AND characters."""
        history = self._history + [(speaker, text.strip())]
        history = history[-self._cfg.history_turns:]
        while len(history) > 1 and sum(len(t) for _, t in history) > self._cfg.history_chars:
            history = history[1:]
        self._history = history

    def _mt_translate(
        self, text: str, target_lang: str, llm: LocalLlm, timeout_s: float | None = None
    ) -> str:
        target_cn = "中文" if target_lang == "zh" else "英文"
        prompt = f"将以下文本翻译为{target_cn}，注意只需要输出翻译后的结果，不要额外解释：\n{text}"
        terms = self._glossary.matches(text)
        if terms:
            ref = "\n".join(f"{s} 翻译成 {d}" for s, d in terms.items())
            prompt = f"参考下面的翻译：\n{ref}\n\n{prompt}"
        return self._post(
            llm, [{"role": "user", "content": prompt}], plain_tokens(text),
            timeout_s or self._cfg.timeout_s,
        )

    def _post(
        self, llm: LocalLlm, messages: list[dict], max_tokens: int, timeout_s: float,
        json_mode: bool = False,
    ) -> str:
        return llm.chat(
            messages, max_tokens=max_tokens, temperature=self._cfg.temperature,
            timeout_s=timeout_s, json_mode=json_mode,
        )


def plain_tokens(text: str) -> int:
    """Output cap for a bare translation: far above any real one (at most about
    a token per character), low enough to stop a repetition loop quickly."""
    return 128 + len(text)


def final_tokens(text: str) -> int:
    """Output cap for the JSON answer: the corrected source plus its translation."""
    return 2 * plain_tokens(text)


def _is_dedicated_mt(model: str) -> bool:
    """Translation-specialized models that need their own prompt format."""
    name = model.lower()
    return "hunyuan-mt" in name or "hy-mt" in name


def _parse(content: str, raw: str) -> tuple[str, str]:
    """(corrected, translation) from the model's JSON; degrade gracefully."""
    try:
        obj = json.loads(strip_think(content))
        corrected = str(obj.get("corrected", "")).strip() or raw
        translation = str(obj.get("translation", "")).strip()
        if translation:
            return corrected, translation
    except (json.JSONDecodeError, AttributeError, TypeError):
        pass
    # Not JSON (or empty translation): treat the whole output as translation.
    return raw, strip_think(content)
