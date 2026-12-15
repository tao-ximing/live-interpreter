"""Cohere Transcribe 2 (any transcribe.cpp model) as a finals engine.

The endpointing, hard cap and re-decoded partials are SemiStreamingAsr's; this
class only decodes a window. The model runs in a worker process
(transcribe_worker.py): transcribe.cpp does not give all GPU memory back when a
model is closed, ending the process does. One worker per weight file is shared
by both lanes and decodes one window at a time (tens of ms; in a meeting one
side talks at a time). It is owned like the llama-servers: the last recognizer
to close ends it (InterpreterPipeline.stop), owned_procs.stop_owned() and the
job object end it in every other case.

Bench 2026-12-15 (docs/experiments/2026-12-15-new-models.md): Cohere 2B Q8_0
7.8 % WER on 320 human-transcribed clips vs Confucius 9.6 %, 0.014 s compute per
second of audio, no output on non-speech.
"""
import json
import logging
import queue
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np

from . import owned_procs
from .asr import looks_like_loop
from .asr_confucius import _to_model_rate
from .asr_semi import SemiStreamingAsr
from .bootstrap import model_path

log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
LOAD_TIMEOUT_S = 120.0    # load + warm-up: 1.4 s + 3.6 s measured, cold disk is slower
REQUEST_TIMEOUT_S = 15.0  # an 18 s window takes ~0.3 s; anything near this means trouble


EOF: dict = {"error": "worker exited"}  # queued by the reader when the process's output ends


class WorkerError(RuntimeError):
    pass


class WorkerTimeout(WorkerError):
    """No reply in time: the worker was ended. Not retried (like Confucius):
    sending the same audio again would only wait again."""


class _Worker:
    """Client end of one transcribe_worker process."""

    def __init__(self, path: str):
        flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "interpreter.transcribe_worker", path],
            cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            creationflags=flags,
        )
        owned_procs.own(self.proc)
        self.lock = threading.Lock()
        self._lines: "queue.Queue[dict]" = queue.Queue()
        self._eof = threading.Event()
        threading.Thread(target=self._read, daemon=True).start()
        first = self._next(LOAD_TIMEOUT_S)
        if first is None or not first.get("ready"):
            if first is None:
                self.proc.kill()
            self.close()
            reason = (first or {}).get("error") or "worker exited or timed out while loading"
            raise WorkerError(f"transcribe.cpp: {reason}")

    def _read(self) -> None:
        for line in self.proc.stdout:
            try:
                self._lines.put(json.loads(line))
            except ValueError:
                log.warning("transcribe worker: unreadable line %r", line[:200])
        self._eof.set()
        self._lines.put(EOF)  # the process is gone

    def _next(self, timeout_s: float) -> dict | None:
        """The next reply, EOF when the process has exited, None on timeout."""
        try:
            return self._lines.get(timeout=timeout_s)
        except queue.Empty:
            return None

    def alive(self) -> bool:
        return self.proc.poll() is None and not self._eof.is_set()

    def decode(self, audio16k: np.ndarray, language: str) -> dict:
        """The worker's reply. Raises WorkerError when the process is gone,
        WorkerTimeout when it does not answer in time (it is then ended: a late
        reply would be read as the answer to the next request)."""
        data = np.ascontiguousarray(audio16k, dtype="<f4")
        with self.lock:
            if not self.alive():
                raise WorkerError("worker not running")
            try:
                self.proc.stdin.write(json.dumps({"n": int(data.size), "language": language}).encode() + b"\n")
                self.proc.stdin.write(data.tobytes())
                self.proc.stdin.flush()
            except OSError as e:
                raise WorkerError(f"worker gone: {e}") from e
            reply = self._next(REQUEST_TIMEOUT_S)
            if reply is EOF:
                raise WorkerError("worker exited")
            if reply is None:
                self.proc.kill()
                raise WorkerTimeout(f"no reply in {REQUEST_TIMEOUT_S:.0f} s")
            return reply

    def close(self) -> None:
        try:
            self.proc.stdin.close()  # the worker exits on EOF
            self.proc.wait(timeout=3)
        except (OSError, subprocess.TimeoutExpired):
            self.proc.kill()


# path -> [worker, users]
_models: dict[str, list] = {}
_models_lock = threading.Lock()


def _acquire(path: str, gen: int) -> None:
    with _models_lock:  # held while loading: the second lane waits for the first load
        entry = _models.get(path)
        if entry is None or not entry[0].alive():
            if not owned_procs.may_start(gen):
                raise WorkerError("session stopped")
            worker = _Worker(path)
            if entry is None:
                entry = _models[path] = [worker, 0]
            else:
                entry[0] = worker  # a dead one (crashed, or ended by stop_owned)
        entry[1] += 1


def _worker(path: str) -> "_Worker | None":
    with _models_lock:
        entry = _models.get(path)
        return entry[0] if entry else None


def _restart(path: str, dead: _Worker, gen: int) -> "_Worker | None":
    """Replace a worker that died (once per caller), unless the session is over."""
    with _models_lock:
        entry = _models.get(path)
        if entry is None or not owned_procs.may_start(gen):
            return None
        if entry[0] is dead:
            entry[0] = _Worker(path)
        return entry[0]


def _release(path: str) -> None:
    with _models_lock:
        entry = _models.get(path)
        if entry is None:
            return
        entry[1] -= 1
        if entry[1] > 0:
            return
        del _models[path]
    entry[0].close()


def loaded_models() -> list[str]:
    """Weight files with a worker (for tests and diagnostics)."""
    with _models_lock:
        return list(_models)


class TranscribeCppAsr(SemiStreamingAsr):
    def _load(self) -> None:
        self._path = str(model_path(self._cfg.model_key))
        self._language = self._cfg.language or "en"
        self._gen = owned_procs.generation()  # the session this recognizer belongs to
        self._open = False
        self.request_errors = 0
        _acquire(self._path, self._gen)
        self._open = True

    def _run(self, audio16k: np.ndarray) -> str:
        if not self._open:  # closed: a worker of a stopped session
            return ""
        worker = _worker(self._path)
        for attempt in range(2):
            if worker is None:
                break
            try:
                reply = worker.decode(audio16k, self._language)
            except WorkerTimeout as e:
                log.warning("transcribe.cpp: %s", e)
                break
            except WorkerError as e:
                log.warning("transcribe.cpp request failed (%s), attempt %d", e, attempt + 1)
                worker = _restart(self._path, worker, self._gen) if attempt == 0 else None
                continue
            if "error" in reply:
                log.warning("transcribe.cpp decode failed: %s", reply["error"])
                break
            text = reply.get("text", "")
            if reply.get("truncated"):
                # The decoder hit its length cap: usually a loop (seen on Nano).
                log.warning("transcribe.cpp output truncated (%d chars)", len(text))
                if looks_like_loop(text):
                    return ""
            return text
        self.request_errors += 1
        return ""

    def _decode_samples(self, samples: np.ndarray, rate: int) -> str:
        return self._run(_to_model_rate(samples, rate))

    def close(self) -> None:
        if self._open:
            self._open = False
            _release(self._path)
