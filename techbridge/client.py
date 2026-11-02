"""Talk to a TechBridge engine from a script: attach to the running app, or start a private one.

The app's engine writes {port, token, pid} to %LOCALAPPDATA%\\TechBridge\\engine.json (engine/server.py).
`connect("auto")` uses that engine when it answers, else starts a private engine for this process only
(no discovery file, closed again by `EngineClient.close`). The CLI (cli.py) is the user of this module.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path

from websockets.exceptions import ConnectionClosed, InvalidStatus, InvalidURI
from websockets.sync.client import ClientConnection
from websockets.sync.client import connect as ws_connect

from .engine.server import discovery_path
from .settings import settings_dir

READY_PREFIX = "TECHBRIDGE_READY "
REPO = Path(__file__).resolve().parents[1]
SPAWN_READY_S = 180.0       # a cold engine imports torch and friends before it listens
CONNECT_S = 3.0


class EngineError(RuntimeError):
    """The engine could not be reached or started. `code` is the CLI exit code."""

    def __init__(self, text: str, code: int = 3):
        super().__init__(text)
        self.code = code


class TimedOut(EngineError):
    def __init__(self, text: str):
        super().__init__(text, code=4)


def read_discovery(path: Path | None = None) -> dict | None:
    """The running app's {port, token, pid}, or None when there is no (readable) file."""
    try:
        info = json.loads((path or discovery_path()).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(info, dict) or not isinstance(info.get("port"), int) or not info.get("token"):
        return None
    return info


def engine_command() -> list[str]:
    """How to start an engine: engine.exe when this is the packaged build, else the repo's module."""
    if getattr(sys, "frozen", False):
        return [sys.executable]
    return [sys.executable, "-m", "techbridge.engine.server"]


class EngineClient:
    """One WebSocket to an engine. Messages are dicts; `request` sends a command and returns its reply."""

    def __init__(self, ws: ClientConnection, source: str, proc: subprocess.Popen | None = None):
        self.ws, self.source, self.proc = ws, source, proc
        self.state: dict | None = None

    # -- opening -----------------------------------------------------------------------

    @classmethod
    def attach(cls, info: dict | None = None) -> EngineClient | None:
        """The running app's engine, or None when there is none (or the file is stale)."""
        info = info or read_discovery()
        if info is None:
            return None
        try:
            ws = ws_connect(f"ws://127.0.0.1:{info['port']}/?token={info['token']}", open_timeout=CONNECT_S,
                            max_size=2**24)
        except (OSError, TimeoutError, InvalidStatus, InvalidURI):
            return None
        client = cls(ws, "app")
        try:
            client.state = client._first_state()
        except (ConnectionClosed, TimeoutError):   # a stale file whose port another program now holds
            ws.close()
            return None
        return client

    @classmethod
    def spawn(cls, backend: str | None = None) -> EngineClient:
        """A private engine for this process. Closed (shut down) by `close`."""
        env = {**os.environ, "TECHBRIDGE_DISCOVERY": "0", "PYTHONIOENCODING": "utf-8"}
        if backend:
            env["TECHBRIDGE_BACKEND"] = backend
        log = settings_dir() / "cli-engine.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        with log.open("w", encoding="utf-8") as err:
            proc = subprocess.Popen(engine_command(), cwd=REPO, env=env, stdout=subprocess.PIPE, stderr=err,
                                    stdin=subprocess.DEVNULL, text=True, encoding="utf-8", creationflags=flags)
        info = _wait_ready(proc, log)
        ws = ws_connect(f"ws://127.0.0.1:{info['port']}/?token={info['token']}", open_timeout=CONNECT_S,
                        max_size=2**24)
        client = cls(ws, "private", proc)
        client.state = client._first_state()
        return client

    def _first_state(self) -> dict:
        msg = self.recv(CONNECT_S)
        if msg.get("type") != "state":
            raise ConnectionClosed(None, None)
        return msg

    # -- talking -----------------------------------------------------------------------

    def send(self, msg: dict) -> None:
        self.ws.send(json.dumps(msg, ensure_ascii=False))

    def recv(self, timeout: float) -> dict:
        """The next message; TimedOut after `timeout` seconds of silence."""
        try:
            raw = self.ws.recv(timeout=timeout)
        except TimeoutError as e:
            raise TimedOut(f"no answer from the engine within {timeout:.0f} s") from e
        except ConnectionClosed as e:
            raise EngineError("the engine closed the connection") from e
        msg = json.loads(raw)
        if msg.get("type") == "state":
            self.state = msg
        return msg

    def events(self, timeout: float) -> Iterator[dict]:
        """Every message until `timeout` seconds have passed in total."""
        end = time.monotonic() + timeout
        while (left := end - time.monotonic()) > 0:
            try:
                yield self.recv(left)
            except TimedOut:
                return

    def request(self, msg: dict, want: set[str], timeout: float) -> dict:
        """Send a command; return the first reply whose type is in `want` (or an error)."""
        self.send(msg)
        end = time.monotonic() + timeout
        while (left := end - time.monotonic()) > 0:
            reply = self.recv(left)
            if reply.get("type") in want or reply.get("type") == "error":
                return reply
        raise TimedOut(f"no {'/'.join(sorted(want))} reply within {timeout:.0f} s")

    def close(self) -> None:
        if self.proc is not None:
            try:
                self.send({"cmd": "shutdown"})
            except (ConnectionClosed, OSError):
                pass
        self.ws.close()
        if self.proc is not None:
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()


def _wait_ready(proc: subprocess.Popen, log: Path) -> dict:
    """Read the engine's stdout until its READY line; keep draining it afterwards."""
    found: list[dict] = []
    done = threading.Event()

    def pump() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            if not found and line.startswith(READY_PREFIX):
                found.append(json.loads(line[len(READY_PREFIX):]))
                done.set()
        done.set()

    threading.Thread(target=pump, daemon=True).start()
    done.wait(SPAWN_READY_S)
    if not found:
        proc.kill()
        raise EngineError(f"the engine did not start (see {log})")
    return found[0]


def connect(mode: str = "auto", backend: str | None = None) -> EngineClient:
    """mode: "app" (the running app only), "private" (always a fresh engine), "auto" (app, else private)."""
    if mode not in ("auto", "app", "private"):
        raise EngineError(f"unknown engine mode {mode!r}", code=2)
    if mode != "private" and backend is None:
        client = EngineClient.attach()
        if client is not None:
            return client
        if mode == "app":
            raise EngineError("TechBridge is not running: open the app first (or use --engine private)")
    return EngineClient.spawn(backend)
