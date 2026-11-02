"""Engine process for the desktop UI: a WebSocket JSON server on 127.0.0.1.

    python -m techbridge.engine.server            (the packaged engine.exe runs this)

Startup prints one line, `TECHBRIDGE_READY {"port": N, "token": "..."}`, which the Tauri shell
reads to connect to ws://127.0.0.1:N/?token=.... The port is random and the token is per launch
(or $TECHBRIDGE_TOKEN when the shell passes one). The same {port, token, pid} goes to
%LOCALAPPDATA%\\TechBridge\\engine.json so the CLI (techbridge/cli.py, docs: CLI.md) can drive the running
app; that folder is the user's own, so only programs running as this user can read it.
TECHBRIDGE_DISCOVERY=0 skips the file (engines the CLI starts for itself); TECHBRIDGE_BACKEND=gemini|local
overrides the saved backend without saving it.

Client -> engine (JSON, "cmd"):
  get_state | start | stop | submit_text {text, speaker?} | reverse_text {text} | summary | list_devices
  (submit_text replies submitted {id, speaker, explaining}; explaining=false: kept as context only)
  download {group} | import_models {group, path}   (path: a folder, a zip or one file on this PC)
  set_settings {backend?, loopback_device?, mic_device?, enable_mic?, save_transcript?, job_description?}
  set_local_model {path}   (a .gguf file; "" = back to the default model)
  set_api_key {key} | clear_api_key | feedback {target, vote, note?} | shutdown
Engine -> client: every engine event (engine/pipeline.py); a state reply also goes to the other
clients, so the window follows a command the CLI sent. Plus
  state {running, backend, has_key, key_source (saved|GEMINI_API_KEY|GOOGLE_API_KEY|null), key_hint (dots +
         last 4; the key itself never reaches the UI), local_available, local_model {name, file, bytes,
         custom} | null, gpu, asr_model, settings}
  devices {loopback: [[i, name]], input: [[i, name]]} | error {text}
  download {group, state: running|done|error, done, total, file, text}
  imported {group, imported: [path], missing: [path], rejected: [path], error}
  reversed {said, need, directions: [[term, why]], questions, cards, error}
"""
from __future__ import annotations

import asyncio
import datetime as dt
import json
import os
import secrets
import sys
import threading
import time
from dataclasses import asdict
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import websockets
from websockets.asyncio.server import ServerConnection, serve

from .. import downloads
from ..asr_models import finals_model, frozen
from ..backends import BACKENDS, DEFAULT_API, ChatBackend
from ..explainer import Explainer
from ..gpu import local_plan, nvidia_gpu
from ..kb import ConceptKB, app_cards_path
from ..local_llm import find_gguf, find_server, local_backend, model_info, use_gguf
from ..reverse import translate
from ..settings import (
    Settings,
    clear_api_key,
    get_api_key,
    key_hint,
    key_source,
    load_settings,
    save_settings,
    set_api_key,
    settings_dir,
)
from .pipeline import CANDIDATE, RECRUITER, Engine, EngineConfig

SETTABLE = {"backend", "loopback_device", "mic_device", "enable_mic", "save_transcript", "job_description"}
MAX_TEXT = 4000        # one typed utterance
JD_MAX = 20000         # stored job description (the prompt uses the first 1500 chars)


class App:
    def __init__(self, loop: asyncio.AbstractEventLoop, kb: ConceptKB | None = None,
                 engine_factory=None):
        self.loop = loop
        self.kb = kb or ConceptKB.load(app_cards_path())
        self.settings: Settings = load_settings()
        override = os.environ.get("TECHBRIDGE_BACKEND")    # CLI test engines: not saved to settings.json
        if override in ("gemini", "local"):
            self.settings = self.settings.with_(backend=override)
        if use_gguf(self.settings.local_gguf):     # the picked file is gone or broken: use the default
            use_gguf(None)
        self.clients: set[ServerConnection] = set()
        self.gpu = nvidia_gpu()
        self.plan = local_plan(self.gpu)
        self._engine_factory = engine_factory or self._make_engine
        self.engine: Engine | None = None
        self._downloading: set[str] = set()
        self._engine_lock = threading.Lock()
        self._start_lock = asyncio.Lock()

    # -- model / engine wiring ---------------------------------------------------------

    def asr_model(self) -> str:
        return finals_model(self.plan)

    def speech_ready(self) -> bool:
        return not frozen() or downloads.installed("speech")

    def _make_backend(self) -> tuple[ChatBackend | None, str | None]:
        if self.settings.backend == "local":
            if self.plan == "none":
                return None, "No suitable NVIDIA GPU: use the online version."
            return local_backend()
        key = get_api_key()
        if not key:
            return None, "No Gemini API key yet: add one in Settings."
        return ChatBackend(BACKENDS[DEFAULT_API], key), None

    def _make_engine(self) -> Engine:
        backend, err = self._make_backend()
        if err:
            self.broadcast({"type": "error", "text": err})
        explainer = Explainer(self.kb, backend, self.settings.job_description,
                              show_signal=self.settings.backend != "local")
        transcript = None
        if self.settings.save_transcript:
            folder = settings_dir() / "transcripts"
            folder.mkdir(parents=True, exist_ok=True)
            transcript = folder / f"session-{dt.datetime.now():%Y%m%d-%H%M%S}.txt"
        cfg = EngineConfig(asr_model=self.asr_model(), enable_mic=self.settings.enable_mic,
                           loopback_device=self.settings.loopback_device, mic_device=self.settings.mic_device,
                           transcript_path=transcript)
        return Engine(cfg, explainer, self.emit_threadsafe)

    def engine_(self) -> Engine:
        """The engine, built on first use. Blocking (the local model can take a minute to load):
        call it through `await self.engine_async()` from the event loop."""
        with self._engine_lock:
            if self.engine is None:
                self.engine = self._engine_factory()
            return self.engine

    async def engine_async(self) -> Engine:
        return await asyncio.to_thread(self.engine_)

    def reset_engine(self) -> None:
        """Settings that change the model or devices take effect on a fresh engine. Blocking."""
        with self._engine_lock:
            engine, self.engine = self.engine, None
        if engine is not None:
            engine.close()

    # -- events ------------------------------------------------------------------------

    def emit_threadsafe(self, event: dict) -> None:
        self.loop.call_soon_threadsafe(self.broadcast, event)

    def broadcast(self, event: dict, exclude: ServerConnection | None = None) -> None:
        msg = json.dumps(event, ensure_ascii=False, default=str)
        for ws in list(self.clients):
            if ws is not exclude:
                asyncio.ensure_future(self._send(ws, msg))

    @staticmethod
    async def _send(ws: ServerConnection, msg: str) -> None:
        try:
            await ws.send(msg)
        except websockets.ConnectionClosed:
            pass

    def _download(self, group: str) -> None:
        last = [0.0]

        def progress(done: int, total: int, name: str) -> None:
            now = time.monotonic()
            if now - last[0] >= 0.5 or done >= total:
                last[0] = now
                self.emit_threadsafe({"type": "download", "group": group, "done": done, "total": total,
                                      "file": name, "state": "running"})
        try:
            downloads.download(group, progress)
            event = {"type": "download", "group": group, "state": "done"}
        except RuntimeError as e:
            event = {"type": "download", "group": group, "state": "error", "text": str(e)}
        finally:
            self._downloading.discard(group)
        self.emit_threadsafe(event)
        self.loop.call_soon_threadsafe(lambda: self.broadcast(self.state()))

    def _import(self, group: str, path: str) -> dict:
        try:
            r = downloads.import_from(group, Path(path))
            out = {"type": "imported", "group": group, "imported": list(r.imported), "missing": list(r.missing),
                   "rejected": list(r.rejected), "error": None}
        except RuntimeError as e:
            out = {"type": "imported", "group": group, "imported": [], "missing": [], "rejected": [], "error": str(e)}
        finally:
            self._downloading.discard(group)
        return out

    def state(self) -> dict:
        found = key_source()
        return {"type": "state", "running": bool(self.engine and self.engine.running),
                "backend": self.settings.backend, "has_key": found is not None,
                "key_source": found[0] if found else None, "key_hint": key_hint(found[1]) if found else "",
                "local_available": self.plan != "none" and find_gguf() is not None and find_server() is not None,
                "local_model": model_info(),
                "speech_ready": self.speech_ready(), "downloads": downloads.status(),
                "downloading": sorted(self._downloading),
                "local_plan": self.plan, "gpu": asdict(self.gpu) if self.gpu else None,
                "asr_model": self.asr_model(),
                "settings": {k: v for k, v in asdict(self.settings).items()}}

    # -- commands ----------------------------------------------------------------------

    async def handle(self, msg: dict) -> dict | None:
        cmd = msg.get("cmd")
        if cmd == "get_state":
            return self.state()
        if cmd == "start":
            if not self.speech_ready():
                return {"type": "error", "text": "Download the speech recognition model first (Settings)."}
            async with self._start_lock:          # a double click must not open two sessions
                engine = await self.engine_async()
                if not engine.running:
                    await asyncio.to_thread(engine.start)
            return self.state()
        if cmd == "download":
            group = str(msg.get("group", ""))
            if group not in downloads.groups():
                return {"type": "error", "text": f"unknown download {group!r}"}
            if group not in self._downloading:
                self._downloading.add(group)
                asyncio.get_running_loop().run_in_executor(None, self._download, group)
            return self.state()
        if cmd == "import_models":
            group, path = str(msg.get("group", "")), str(msg.get("path", "")).strip().strip('"')
            if group not in downloads.groups():
                return {"type": "error", "text": f"unknown download {group!r}"}
            if not path:
                return {"type": "error", "text": "Choose the folder or zip that holds the model files."}
            if group in self._downloading:
                return {"type": "error", "text": "That model is already being downloaded or imported."}
            self._downloading.add(group)
            out = await asyncio.to_thread(self._import, group, path)
            if self.engine is not None and not self.engine.running:
                await asyncio.to_thread(self.reset_engine)
            self.broadcast(self.state())
            return out
        if cmd == "stop":
            if self.engine is not None:
                await asyncio.to_thread(self.engine.stop)
            return self.state()
        if cmd == "submit_text":
            text = str(msg.get("text", "")).strip()
            if not text:
                return {"type": "error", "text": "Nothing to explain."}
            speaker = msg.get("speaker", CANDIDATE)
            if speaker not in (CANDIDATE, RECRUITER):
                return {"type": "error", "text": "speaker must be CANDIDATE or RECRUITER"}
            seg, explaining = (await self.engine_async()).submit_text(text[:MAX_TEXT], speaker)
            return {"type": "submitted", "id": seg, "speaker": speaker, "explaining": explaining}
        if cmd == "reverse_text":
            text = str(msg.get("text", "")).strip()[:MAX_TEXT]
            engine = await self.engine_async()
            if not text or engine.explainer.backend is None:
                return {"type": "error", "text": "Nothing to translate." if not text else "No model backend yet."}
            out = await asyncio.to_thread(translate, engine.explainer.backend, self.kb, text, engine.history())
            return {"type": "reversed", **asdict(out)}
        if cmd == "summary":
            engine = await self.engine_async()
            return await asyncio.to_thread(engine.summary)
        if cmd == "list_devices":
            return await asyncio.to_thread(list_devices)
        if cmd == "set_settings":
            changes, err = coerce_settings(msg)
            if err:
                return {"type": "error", "text": err}
            self.settings = self.settings.with_(**changes)
            save_settings(self.settings)
            if self.engine is not None and not self.engine.running:
                await asyncio.to_thread(self.reset_engine)
            return self.state()
        if cmd in ("set_api_key", "clear_api_key"):
            if self.engine is not None and self.engine.running:
                return {"type": "error", "text": "Stop listening before changing the API key."}
            if cmd == "set_api_key":
                key = str(msg.get("key", "")).strip()
                if len(key) < 20:
                    return {"type": "error", "text": "That does not look like an API key."}
                await asyncio.to_thread(set_api_key, key)
            else:
                await asyncio.to_thread(clear_api_key)
            await asyncio.to_thread(self.reset_engine)
            return self.state()
        if cmd == "set_local_model":
            if self.engine is not None and self.engine.running:
                return {"type": "error", "text": "Stop listening before changing the model."}
            path = str(msg.get("path", "")).strip().strip('"')
            err = use_gguf(path or None)
            if err:
                return {"type": "error", "text": err}
            self.settings = self.settings.with_(local_gguf=path)
            save_settings(self.settings)
            await asyncio.to_thread(self.reset_engine)
            return self.state()
        if cmd == "feedback":
            record_feedback(msg)
            return None
        if cmd == "shutdown":
            await asyncio.to_thread(self.reset_engine)
            asyncio.get_running_loop().call_later(0.1, sys.exit, 0)
            return None
        return {"type": "error", "text": f"unknown command {cmd!r}"}


def coerce_settings(msg: dict) -> tuple[dict, str | None]:
    """Typed, bounded settings from a UI message; (changes, error)."""
    changes: dict = {}
    for key in SETTABLE & msg.keys():
        value = msg[key]
        if key == "backend":
            if value not in ("gemini", "local"):
                return {}, "backend must be 'gemini' or 'local'"
        elif key in ("loopback_device", "mic_device"):
            if value is not None and (isinstance(value, bool) or not isinstance(value, int) or value < 0):
                return {}, f"{key} must be a device number or null"
        elif key in ("enable_mic", "save_transcript"):
            if not isinstance(value, bool):
                return {}, f"{key} must be true or false"
        elif key == "job_description":
            value = str(value)[:JD_MAX]
        changes[key] = value
    return changes, None


def list_devices() -> dict:
    from interpreter.audio_capture import get_input_devices, get_loopback_devices  # noqa: PLC0415
    return {"type": "devices", "loopback": get_loopback_devices(), "input": get_input_devices()}


def record_feedback(msg: dict) -> None:
    """Thumbs up/down from the UI, kept locally for the HR feedback round (PLAN §7)."""
    path = settings_dir() / "feedback.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = {"at": dt.datetime.now().isoformat(timespec="seconds"),
           **{k: msg.get(k) for k in ("target", "vote", "note")}}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


async def serve_app(app: App, token: str, port: int = 0, ready=print) -> None:
    async def handler(ws: ServerConnection) -> None:
        query = parse_qs(urlparse(ws.request.path).query)
        if not secrets.compare_digest(query.get("token", [""])[0], token):
            await ws.close(code=4001, reason="bad token")
            return
        app.clients.add(ws)
        try:
            await ws.send(json.dumps(app.state()))
            async for raw in ws:
                try:
                    msg = json.loads(raw)
                    reply = await app.handle(msg if isinstance(msg, dict) else {})
                except Exception as e:  # noqa: BLE001 - report to the UI, keep serving
                    reply = {"type": "error", "text": str(e)}
                if reply is not None:
                    await ws.send(json.dumps(reply, ensure_ascii=False, default=str))
                    if reply.get("type") == "state":     # a CLI started or stopped it: the window follows
                        app.broadcast(reply, exclude=ws)
        finally:
            app.clients.discard(ws)

    async with serve(handler, "127.0.0.1", port, max_size=2**20) as server:
        bound = next(iter(server.sockets)).getsockname()[1]
        ready("TECHBRIDGE_READY " + json.dumps({"port": bound, "token": token}))
        await asyncio.Future()


def discovery_path() -> Path:
    """Where the app's engine leaves {port, token, pid} for the CLI (the user's own folder)."""
    return settings_dir() / "engine.json"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)  # type: ignore[union-attr]
    token = os.environ.get("TECHBRIDGE_TOKEN") or secrets.token_urlsafe(24)
    port = int(os.environ.get("TECHBRIDGE_PORT", "0"))
    discoverable = os.environ.get("TECHBRIDGE_DISCOVERY", "1") != "0"   # CLI-started engines stay private
    path = discovery_path()

    def ready(line: str) -> None:
        print(line)
        if discoverable:
            info = json.loads(line.split(" ", 1)[1])
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({**info, "pid": os.getpid()}), encoding="utf-8")

    async def run() -> None:
        await serve_app(App(asyncio.get_running_loop()), token, port, ready=ready)

    try:
        asyncio.run(run())
    finally:
        if discoverable:
            try:
                if json.loads(path.read_text(encoding="utf-8")).get("pid") == os.getpid():
                    path.unlink()
            except (OSError, ValueError):
                pass


if __name__ == "__main__":
    main()
