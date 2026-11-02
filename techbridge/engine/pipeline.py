"""Real-time TechBridge engine: system audio (candidate) + mic (recruiter, context only) ->
ASR -> explainer, delivered as JSON-ready event dicts.

Built from the outer project's blocks (capture, AGC, ASR engines, SeqTracker, put_newest) with
the same real-time policies: drop-oldest queues, ASR reset across a capture gap, and a
session token so a worker stuck in a model call from a stopped session cannot emit into the
next one. The explain worker coalesces: when the model is slower than the candidate talks,
the finals that piled up are explained together as one turn instead of queueing behind.

Events (all have "type"):
  status   {text}                                  engine state, shown in the status bar
  partial  {speaker, text}                         live caption, replaced as it grows
  final    {speaker, id, text}                     a finished utterance
  cards    {id, cards}                             layer-1 cards for a candidate final, instant
  explained{ids, raw, corrected, plain, cards, new_terms, signal, follow_up, ...}
  summary  {markdown} / error {text}
"""
from __future__ import annotations

import itertools
import queue
import re
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np

from interpreter.audio_capture import AutoGain, LoopbackCapture, MicCapture
from interpreter.pipeline import SeqTracker, put_newest

from ..asr_models import make_asr
from ..explainer import Explainer, summarize

CANDIDATE, RECRUITER = "CANDIDATE", "RECRUITER"
HISTORY_KEEP = 40
STOP_JOIN_S = 3.0

Emit = Callable[[dict], None]
SENTENCE_END = re.compile(r"[.?!][\"')\]]*\s*$")


def transcript_lines(event: dict) -> list[str]:
    """An explained turn as indented transcript lines: plain version, terms, signal, question."""
    plain = event.get("plain")
    if plain:
        lines = [f"    plain: {plain}"]
    elif event.get("faithfulness") and not event["faithfulness"].get("ok", True):
        lines = ["    plain: (held back: the rewrite added something the candidate did not say)"]
    else:
        lines = ["    plain: (none for this turn)"]
    terms = [f"{c['concept']} = {c['definition']}" for c in event.get("cards") or []]
    terms += [f"{t} = {d} (AI explanation)" for t, d in event.get("new_terms") or []]
    if terms:
        lines.append("    terms: " + " | ".join(terms))
    if event.get("signal"):
        lines.append(f"    signal: {event['signal']}")
    if event.get("follow_up"):
        lines.append(f"    ask: {event['follow_up']}")
    return lines


@dataclass(frozen=True)
class EngineConfig:
    asr_model: str = "parakeet-semi"      # finals engine, interpreter.config.EN_ASR_MODELS key
    preview_model: str | None = "nemo-80ms"   # fast partials for the live caption; None = off
    enable_mic: bool = True
    loopback_device: int | None = None
    mic_device: int | None = None
    min_chars: int = 6                    # shorter finals ("yeah", "ok") are not explained
    min_words: int = 4                    # nor small talk ("You too.") unless it names a technical term
    join_wait_s: float = 1.2              # an ASR final cut mid-sentence waits this long for its ending
    audio_queue_s: float = 3.0
    max_pending: int = 8                  # candidate finals waiting for the model
    transcript_path: Path | None = None   # None = do not save (default, PLAN §8)


class _Session:
    def __init__(self) -> None:
        self.stop = threading.Event()


class Engine:
    def __init__(self, cfg: EngineConfig, explainer: Explainer, emit: Emit,
                 capture_factory: Callable[[], Any] | None = None,
                 mic_factory: Callable[[], Any] | None = None,
                 asr_factory: Callable[[str], Any] | None = None):
        self.cfg = cfg
        self.explainer = explainer
        self._emit_raw = emit
        self._capture_factory = capture_factory or (lambda: LoopbackCapture(cfg.loopback_device,
                                                                            queue_s=cfg.audio_queue_s))
        self._mic_factory = mic_factory or (lambda: MicCapture(cfg.mic_device, queue_s=cfg.audio_queue_s))
        self._asr_factory = asr_factory or make_asr
        self._session: _Session | None = None
        self._threads: list[threading.Thread] = []
        self._captures: list = []
        self._ids = itertools.count(1)
        self._pending: queue.Queue[tuple[int, str, bool]] = queue.Queue(maxsize=cfg.max_pending)
        self._open_sentence = False             # last candidate final ended mid-sentence
        self._history: list[tuple[str, str]] = []
        self._tokens = {"prompt": 0, "output": 0}      # this call's model usage (PLAN §8)
        self._lock = threading.Lock()
        self._start_lock = threading.Lock()
        self.running = False
        # The explain worker lives as long as the engine (typed input works without audio);
        # only the audio lanes are per start()/stop() session.
        self._alive = threading.Event()
        self._alive.set()
        self._worker = threading.Thread(target=self._explain_worker, daemon=True)
        self._worker.start()

    def close(self) -> None:
        self.stop()
        self._alive.clear()
        self._worker.join(timeout=STOP_JOIN_S)

    # -- plumbing ---------------------------------------------------------------------

    def _emit(self, sess: _Session | None, event: dict) -> None:
        if sess is not None and (sess is not self._session or sess.stop.is_set()):
            return            # a worker of a stopped session: drop
        self._emit_raw(event)
        path = self.cfg.transcript_path
        if path and event["type"] in ("final", "explained"):
            with path.open("a", encoding="utf-8") as f:
                lines = ([f"[{event['speaker']}] {event['text']}"] if event["type"] == "final"
                         else transcript_lines(event))
                f.write("".join(line + "\n" for line in lines))

    def _remember(self, speaker: str, text: str) -> None:
        with self._lock:
            self._history.append((speaker, text))
            del self._history[:-HISTORY_KEEP]

    def history(self) -> list[tuple[str, str]]:
        with self._lock:
            return list(self._history)

    # -- lifecycle --------------------------------------------------------------------

    def start(self) -> None:
        """Open devices, load ASR, start workers. Raises on a fatal setup error. Idempotent."""
        with self._start_lock:
            if not self.running:
                self._start()

    def _start(self) -> None:
        sess = _Session()
        self._session = sess
        with self._lock:
            self._tokens = {"prompt": 0, "output": 0}
        self._emit(None, {"type": "status", "text": "Loading speech recognition..."})
        capture = self._capture_factory()
        finals_asr = self._asr_factory(self.cfg.asr_model)
        preview = self._asr_factory(self.cfg.preview_model) if self.cfg.preview_model else None
        self._captures = [capture]
        loops = [lambda: self._candidate_loop(sess, capture, finals_asr, preview)]
        if self.cfg.enable_mic:
            try:
                mic = self._mic_factory()
                mic_asr = self._asr_factory(self.cfg.asr_model)
                self._captures.append(mic)
                loops.append(lambda: self._mic_loop(sess, mic, mic_asr))
            except Exception as e:  # noqa: BLE001 - mic is optional context
                self._emit(None, {"type": "status", "text": f"Microphone unavailable, listening to the call only: {e}"})
        self._threads = [threading.Thread(target=fn, daemon=True) for fn in loops]
        for c in self._captures:
            c.start()
        for t in self._threads:
            t.start()
        self.running = True
        self._emit(None, {"type": "status", "text": f"Listening — {capture.device_name}"})

    def stop(self) -> None:
        if not self.running:
            return
        if self._session is not None:
            self._session.stop.set()
        for c in self._captures:
            try:
                c.stop()
            except Exception:  # noqa: BLE001 - device already gone
                pass
        for t in self._threads:
            t.join(timeout=STOP_JOIN_S)
        self._threads, self._captures, self.running = [], [], False
        self._emit(None, {"type": "status", "text": "Stopped"})

    def submit_text(self, text: str, speaker: str = CANDIDATE) -> tuple[int, bool]:
        """Typed input: treated like a finished utterance from `speaker` (works without audio).
        Returns (id, explaining): False when the line is only kept as context."""
        seg = next(self._ids)
        return seg, self._final(None, speaker, seg, text.strip(), typed=True)

    def summary(self) -> dict:
        backend = self.explainer.backend
        if backend is None:
            return {"type": "error", "text": "No model backend for the summary."}
        md, err = summarize(backend, self.history(), self.explainer.job_description)
        return {"type": "summary", "markdown": md} if md else {"type": "error", "text": err}

    # -- workers ----------------------------------------------------------------------

    def _final(self, sess: _Session | None, speaker: str, seg: int, text: str, typed: bool = False) -> bool:
        """Emit a finished utterance; True when it was queued for an explanation."""
        self._emit(sess, {"type": "final", "speaker": speaker, "id": seg, "text": text})
        if speaker == RECRUITER:
            self._remember(RECRUITER, text)
            return False
        cards = [asdict(c) for c in self.explainer.cards_only(text)]
        self._emit(sess, {"type": "cards", "id": seg, "cards": cards})
        continues = self._open_sentence          # the end of a sentence the ASR cut: never small talk
        self._open_sentence = not typed and not SENTENCE_END.search(text)
        if len(text) >= self.cfg.min_chars and (len(text.split()) >= self.cfg.min_words or cards or continues):
            behind = {"type": "status", "text": "Explanations falling behind; skipped the oldest."}
            put_newest(self._pending, (seg, text, typed), lambda: self._emit(sess, behind))
            return True
        self._remember(CANDIDATE, text)
        return False

    def _asr_lane(self, sess: _Session, capture, asr, preview, speaker: str) -> None:
        agc = AutoGain()
        seq = SeqTracker(capture.chunk_s)
        silence = np.zeros(int(capture.sample_rate * 0.2), dtype=np.float32)   # loopback is silent when idle
        while not sess.stop.is_set():
            item = capture.read()
            if item is None:
                chunk = silence
            else:
                if seq.gap_s(item) > 0:      # audio was dropped: never splice a sentence across the hole
                    asr.reset()
                    if preview is not None:
                        preview.reset()
                    self._emit(sess, {"type": "partial", "speaker": speaker, "text": ""})
                chunk = agc.apply(item.samples)
            if preview is not None:
                for ev in preview.accept(chunk, capture.sample_rate):
                    if not ev.is_final:
                        self._emit(sess, {"type": "partial", "speaker": speaker, "text": ev.text})
            for ev in asr.accept(chunk, capture.sample_rate):
                if ev.is_final:
                    self._emit(sess, {"type": "partial", "speaker": speaker, "text": ""})
                    self._final(sess, speaker, next(self._ids), ev.text)
                elif preview is None:
                    self._emit(sess, {"type": "partial", "speaker": speaker, "text": ev.text})

    def _candidate_loop(self, sess: _Session, capture, asr, preview) -> None:
        self._guarded(sess, lambda: self._asr_lane(sess, capture, asr, preview, CANDIDATE))

    def _mic_loop(self, sess: _Session, capture, asr) -> None:
        self._guarded(sess, lambda: self._asr_lane(sess, capture, asr, None, RECRUITER))

    def _guarded(self, sess: _Session, fn: Callable[[], None]) -> None:
        try:
            fn()
        except Exception as e:  # noqa: BLE001 - surface, don't die silently
            self._emit(sess, {"type": "error", "text": f"Audio lane stopped: {e}"})

    def _explain_worker(self) -> None:
        while self._alive.is_set():
            try:
                first = self._pending.get(timeout=0.2)
            except queue.Empty:
                continue
            batch = [first]
            while True:                     # coalesce whatever piled up while the model was busy
                try:
                    batch.append(self._pending.get_nowait())
                except queue.Empty:
                    break
            self._await_sentence_end(batch)
            ids = [seg for seg, _, _ in batch]
            try:
                self._explain_batch(ids, " ".join(t for _, t, _ in batch))
            except Exception as e:  # noqa: BLE001 - one bad turn must not stop all later explanations
                self._emit(None, {"type": "error", "text": f"Could not explain that turn: {e}"})

    def _await_sentence_end(self, batch: list[tuple[int, str, bool]]) -> None:
        """The ASR sometimes cuts a final mid-sentence ("...I led the engineering effort on").
        Explaining that fragment alone gives odd text, so wait briefly for the rest."""
        deadline = time.monotonic() + self.cfg.join_wait_s
        while not batch[-1][2] and not SENTENCE_END.search(batch[-1][1]):
            left = deadline - time.monotonic()
            if left <= 0:
                return
            try:
                batch.append(self._pending.get(timeout=left))
            except queue.Empty:
                return

    def _explain_batch(self, ids: list[int], text: str) -> None:
        t0 = time.monotonic()
        out = self.explainer.explain(text, self.history())
        self._remember(CANDIDATE, out.corrected)
        with self._lock:
            self._tokens["prompt"] += int(out.usage.get("prompt_tokens", 0) or 0)
            self._tokens["output"] += int(out.usage.get("completion_tokens", 0) or 0)
            tokens = dict(self._tokens)
        event = {"type": "explained", "ids": ids, **asdict(out), "queue_s": round(time.monotonic() - t0, 2),
                 "session_tokens": tokens}
        self._emit(None, event)    # still valid after a stop: it explains what was said
