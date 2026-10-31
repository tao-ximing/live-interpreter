"""Engine process for the desktop UI: a WebSocket JSON server on 127.0.0.1.

    python -m techbridge.engine.server            (the packaged engine.exe runs this)

Startup prints one line, `TECHBRIDGE_READY {"port": N, "token": "..."}`, which the Tauri shell
reads to connect to ws://127.0.0.1:N/?token=.... The port is random and the token is per launch
(or $TECHBRIDGE_TOKEN when the shell passes one), so no other local program can drive the engine.

Client -> engine (JSON, "cmd"):
  get_state | start | stop | submit_text {text, speaker?} | reverse_text {text} | summary | list_devices
  download {group}
  set_settings {backend?, loopback_device?, mic_device?, enable_mic?, save_transcript?, job_description?}
  set_api_key {key} | clear_api_key | feedback {target, vote, note?} | shutdown
Engine -> client: every engine event (engine/pipeline.py) plus
  state {running, backend, has_key, local_available, gpu, asr_model, settings}
  devices {loopback: [[i, name]], input: [[i, name]]} | error {text}
  download {group, state: running|done|error, done, total, file, text}
  reversed {said, need, directions: [[term, why]], questions, cards, error}
"""
from __future__ import annotations

import asyncio
import datetime as dt
import json
import os
import secrets
import sys
import time
from dataclasses import asdict
from urllib.parse import parse_qs, urlparse

import websockets
from websockets.asyncio.server import ServerConnection, serve

from .. import downloads
from ..asr_models import finals_model, frozen
from ..backends import BACKENDS, DEFAULT_API, LOCAL, ChatBackend
from ..explainer import Explainer
from ..gpu import local_plan, nvidia_gpu
from ..kb import ConceptKB, app_cards_path
from ..local_llm import ensure_local_llm, find_gguf, find_server
from ..reverse import translate
from ..settings import Settings, clear_api_key, get_api_key, load_settings, save_settings, set_api_key, settings_dir
from .pipeline import CANDIDATE, Engine, EngineConfig

SETTABLE = {"backend", "loopback_device", "mic_device", "enable_mic", "save_transcript", "job_description"}


class App:
    def __init__(self, loop: asyncio.AbstractEventLoop, kb: ConceptKB | None = None,
                 engine_factory=None):
        self.loop = loop
        self.kb = kb or ConceptKB.load(app_cards_path())
        self.settings: Settings = load_settings()
        self.clients: set[ServerConnection] = set()
        self.gpu = nvidia_gpu()
        self.plan = local_plan(self.gpu)
        self._engine_factory = engine_factory or self._make_engine
        self.engine: Engine | None = None
        self._downloading: set[str] = set()

    # -- model / engine wiring ---------------------------------------------------------

    def asr_model(self) -> str:
        return finals_model(self.plan)

    def speech_ready(self) -> bool:
        return not frozen() or downloads.installed("speech")

    def _make_backend(self) -> tuple[ChatBackend | None, str | None]:
        if self.settings.backend == "local":
            if self.plan == "none":
                return None, "No suitable NVIDIA GPU: use the online version."
            err = ensure_local_llm()
            return (None, err) if err else (ChatBackend(LOCAL), None)
        key = get_api_key()
        if not key:
            return None, "No Gemini API key yet: add one in Settings."
        return ChatBackend(BACKENDS[DEFAULT_API], key), None

    def _make_engine(self) -> Engine:
        backend, err = self._make_backend()
        if err:
            self.broadcast({"type": "error", "text": err})
        explainer = Explainer(self.kb, backend, self.settings.job_description)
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
        if self.engine is None:
            self.engine = self._engine_factory()
        return self.engine

    def reset_engine(self) -> None:
        """Settings that change the model or devices take effect on a fresh engine."""
        if self.engine is not None:
            self.engine.close()
            self.engine = None

    # -- events ------------------------------------------------------------------------

    def emit_threadsafe(self, event: dict) -> None:
        self.loop.call_soon_threadsafe(self.broadcast, event)

    def broadcast(self, event: dict) -> None:
        msg = json.dumps(event, ensure_ascii=False, default=str)
        for ws in list(self.clients):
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

    def state(self) -> dict:
        return {"type": "state", "running": bool(self.engine and self.engine.running),
                "backend": self.settings.backend, "has_key": get_api_key() is not None,
                "local_available": self.plan != "none" and find_gguf() is not None and find_server() is not None,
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
            await asyncio.to_thread(self.engine_().start)
            return self.state()
        if cmd == "download":
            group = str(msg.get("group", ""))
            if group not in downloads.groups():
                return {"type": "error", "text": f"unknown download {group!r}"}
            if group not in self._downloading:
                self._downloading.add(group)
                asyncio.get_running_loop().run_in_executor(None, self._download, group)
            return self.state()
        if cmd == "stop":
            if self.engine is not None:
                await asyncio.to_thread(self.engine.stop)
            return self.state()
        if cmd == "submit_text":
            text = str(msg.get("text", "")).strip()
            if not text:
                return {"type": "error", "text": "Nothing to explain."}
            self.engine_().submit_text(text, msg.get("speaker", CANDIDATE))
            return None
        if cmd == "reverse_text":
            text = str(msg.get("text", "")).strip()
            backend = self.engine_().explainer.backend
            if not text or backend is None:
                return {"type": "error", "text": "Nothing to translate." if not text else "No model backend yet."}
            out = await asyncio.to_thread(translate, backend, self.kb, text, self.engine_().history())
            return {"type": "reversed", **asdict(out)}
        if cmd == "summary":
            return await asyncio.to_thread(self.engine_().summary)
        if cmd == "list_devices":
            return await asyncio.to_thread(list_devices)
        if cmd == "set_settings":
            changes = {k: v for k, v in msg.items() if k in SETTABLE}
            if changes.get("backend") not in (None, "gemini", "local"):
                return {"type": "error", "text": "backend must be 'gemini' or 'local'"}
            self.settings = self.settings.with_(**changes)
            save_settings(self.settings)
            if self.engine is not None and not self.engine.running:
                self.reset_engine()
            return self.state()
        if cmd == "set_api_key":
            key = str(msg.get("key", "")).strip()
            if len(key) < 20:
                return {"type": "error", "text": "That does not look like an API key."}
            await asyncio.to_thread(set_api_key, key)
            self.reset_engine()
            return self.state()
        if cmd == "clear_api_key":
            await asyncio.to_thread(clear_api_key)
            self.reset_engine()
            return self.state()
        if cmd == "feedback":
            record_feedback(msg)
            return None
        if cmd == "shutdown":
            self.reset_engine()
            asyncio.get_running_loop().call_later(0.1, sys.exit, 0)
            return None
        return {"type": "error", "text": f"unknown command {cmd!r}"}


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
        finally:
            app.clients.discard(ws)

    async with serve(handler, "127.0.0.1", port, max_size=2**20) as server:
        bound = next(iter(server.sockets)).getsockname()[1]
        ready("TECHBRIDGE_READY " + json.dumps({"port": bound, "token": token}))
        await asyncio.Future()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)  # type: ignore[union-attr]
    token = os.environ.get("TECHBRIDGE_TOKEN") or secrets.token_urlsafe(24)
    port = int(os.environ.get("TECHBRIDGE_PORT", "0"))

    async def run() -> None:
        await serve_app(App(asyncio.get_running_loop()), token, port)

    asyncio.run(run())


if __name__ == "__main__":
    main()
