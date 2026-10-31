"""Local LLM: Qwen3-4B-Instruct GGUF on llama-server (OpenAI-compatible).

Neither the weight nor the server binary is a hard-coded path. Resolution order:
  GGUF    1. $TECHBRIDGE_LLM_GGUF   2. a .gguf the user picked in Settings (`use_gguf`)
          3. app store models\\llm\\<GGUF_NAME> (first-run download, group "local")
          4. dev machines: the blob Ollama already holds for the workspace registry key
  server  1. app store models\\llama.cpp\\llama-server.exe (same download group)
          2. dev machines: interpreter.bootstrap.find_llama_server (shared llama.cpp build)

The server is always our own process on a free port only this engine knows, so transcripts never
go to whatever else might answer on a well-known port. On Windows it runs inside a Job Object
with kill-on-close: when the engine is terminated (the app's TerminateProcess skips atexit),
Windows ends the model server too and its VRAM is freed.
"""
from __future__ import annotations

import atexit
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import requests

from .downloads import store_dir

CTX = 8192
GGUF_NAME = "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
DEFAULT_NAME = "Qwen3-4B-Instruct-2507 (Q4_K_M)"
MIN_GGUF_BYTES = 50 * 1024 * 1024        # anything smaller is not a usable chat model
REGISTRY_KEY = "qwen3-4b-instruct"
START_TIMEOUT_S = 120

_server: tuple[subprocess.Popen, int, Path] | None = None   # (process, port, gguf) started by this engine
_custom: Path | None = None                              # a .gguf the user picked instead of the default
_job = None                                              # Windows job handle, kept open for our lifetime


def _ollama_blob(tag: str) -> Path | None:
    try:
        from interpreter.bootstrap import find_ollama  # noqa: PLC0415 - dev-only path
    except ImportError:
        return None
    _exe, models = find_ollama()
    if models is None:
        return None
    name, _, version = tag.partition(":")
    manifest = Path(models) / "manifests" / "registry.ollama.ai" / "library" / name / (version or "latest")
    try:
        layers = json.loads(manifest.read_text(encoding="utf-8"))["layers"]
    except (OSError, ValueError, KeyError):
        return None
    for layer in layers:
        if layer.get("mediaType") == "application/vnd.ollama.image.model":
            blob = Path(models) / "blobs" / layer["digest"].replace(":", "-")
            return blob if blob.exists() else None
    return None


def _registry_ollama_tag() -> str | None:
    try:
        import yaml  # noqa: PLC0415

        from interpreter.bootstrap import MODEL_STORE  # noqa: PLC0415
        reg = yaml.safe_load((Path(MODEL_STORE) / "registry.yaml").read_text(encoding="utf-8"))
        entry = reg["models"][REGISTRY_KEY]
        return entry.get("ref") if entry.get("backend") == "ollama" else None
    except Exception:  # noqa: BLE001 - no workspace store on this machine
        return None


def check_gguf(path: Path) -> str | None:
    """Why `path` cannot be a local model, or None. Only GGUF files (llama.cpp's format) are accepted."""
    if path.suffix.lower() != ".gguf":
        return "Choose a .gguf file (the model format llama.cpp runs)."
    try:
        with path.open("rb") as f:
            magic = f.read(4)
        size = path.stat().st_size
    except OSError:
        return f"{path.name}: cannot read the file."
    if magic != b"GGUF":
        return f"{path.name} is not a GGUF model file."
    if size < MIN_GGUF_BYTES:
        return f"{path.name} is too small to be a chat model."
    return None


def use_gguf(path: str | None) -> str | None:
    """Pick the local model: a .gguf path, or None/"" for the default. Returns an error or None."""
    global _custom
    if not path:
        _custom = None
        return None
    p = Path(path).expanduser()
    err = check_gguf(p)
    if err is None:
        _custom = p
    return err


def find_gguf() -> Path | None:
    env = os.environ.get("TECHBRIDGE_LLM_GGUF")
    if env and Path(env).exists():
        return Path(env)
    if _custom is not None and _custom.exists():
        return _custom
    packaged = store_dir() / "llm" / GGUF_NAME
    if packaged.exists():
        return packaged
    tag = _registry_ollama_tag()
    return _ollama_blob(tag) if tag else None


def model_info() -> dict | None:
    """What the local version would run: {name, file, bytes, custom}, or None when there is no model."""
    gguf = find_gguf()
    if gguf is None:
        return None
    custom = gguf == _custom or str(gguf) == os.environ.get("TECHBRIDGE_LLM_GGUF")
    try:
        size = gguf.stat().st_size
    except OSError:
        return None
    name = gguf.stem if custom else DEFAULT_NAME
    return {"name": name, "file": str(gguf), "bytes": size, "custom": custom}


def find_server() -> Path | None:
    packaged = store_dir() / "llama.cpp" / "llama-server.exe"
    if packaged.exists():
        return packaged
    try:
        from interpreter.bootstrap import find_llama_server  # noqa: PLC0415
    except ImportError:
        return None
    return find_llama_server()


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _kill_with_us(proc: subprocess.Popen) -> None:
    """Windows: tie the child's lifetime to ours (JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE)."""
    global _job
    if sys.platform != "win32":
        return
    import ctypes  # noqa: PLC0415
    from ctypes import wintypes  # noqa: PLC0415

    class IoCounters(ctypes.Structure):
        _fields_ = [(n, ctypes.c_ulonglong) for n in ("r_ops", "w_ops", "o_ops", "r_bytes", "w_bytes", "o_bytes")]

    class BasicLimits(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class ExtendedLimits(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", BasicLimits), ("IoInfo", IoCounters),
                    ("ProcessMemoryLimit", ctypes.c_size_t), ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t), ("PeakJobMemoryUsed", ctypes.c_size_t)]

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateJobObjectW.restype = wintypes.HANDLE
    if _job is None:
        _job = kernel32.CreateJobObjectW(None, None)
        info = ExtendedLimits()
        info.BasicLimitInformation.LimitFlags = 0x2000          # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        kernel32.SetInformationJobObject(_job, 9, ctypes.byref(info), ctypes.sizeof(info))   # extended limits
    kernel32.AssignProcessToJobObject(_job, wintypes.HANDLE(int(proc._handle)))  # type: ignore[attr-defined]


def _alive(session: requests.Session, port: int) -> bool:
    try:
        return session.get(f"http://127.0.0.1:{port}/health", timeout=2).ok
    except requests.RequestException:
        return False


def _vc_runtime_dir() -> Path | None:
    """A folder holding the MSVC runtime (VCRUNTIME140.dll, MSVCP140.dll) that we ship ourselves.

    llama.cpp's release zips do not include it, and a clean Windows may not have the VC++
    redistributable: the packaged engine's own folder (PyInstaller's _internal) has both DLLs."""
    base = Path(getattr(sys, "_MEIPASS", "") or sys.base_prefix)
    return base if (base / "vcruntime140.dll").exists() else None


def _server_env() -> dict[str, str]:
    env = dict(os.environ)
    runtime = _vc_runtime_dir()
    if runtime is not None:                     # searched after llama-server's own folder
        env["PATH"] = f"{runtime}{os.pathsep}{env.get('PATH', '')}"
    return env


def ensure_local_llm() -> tuple[str | None, str | None]:
    """Start (or reuse our own) llama-server. Returns (base_url, None) when ready, else (None, error)."""
    global _server
    session = requests.Session()
    gguf, exe = find_gguf(), find_server()
    if _server is not None:
        proc, port, served = _server
        if served == gguf and proc.poll() is None and _alive(session, port):
            return f"http://127.0.0.1:{port}/v1", None
        proc.terminate()                           # dead, or the user picked another model
        _server = None
    if gguf is None or exe is None:
        return None, "The local model is not installed yet: download it in Settings."
    port = _free_port()
    log = store_dir().parent / "llama-server.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as err:
        proc = subprocess.Popen([str(exe), "-m", str(gguf), "-ngl", "99", "-c", str(CTX), "--port", str(port),
                                 "--host", "127.0.0.1", "-np", "1"], stdout=subprocess.DEVNULL, stderr=err,
                                env=_server_env(), creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    _kill_with_us(proc)
    atexit.register(proc.terminate)
    deadline = time.monotonic() + START_TIMEOUT_S
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return None, f"The local model server stopped while loading (see {log})."
        if _alive(session, port):
            _server = (proc, port, gguf)
            return f"http://127.0.0.1:{port}/v1", None
        time.sleep(0.5)
    proc.terminate()
    return None, "The local model server took too long to start (not enough GPU memory?)."


def local_backend():
    """(ChatBackend for our own local server, None) or (None, error)."""
    from dataclasses import replace  # noqa: PLC0415

    from .backends import LOCAL, ChatBackend  # noqa: PLC0415
    base, err = ensure_local_llm()
    return (ChatBackend(replace(LOCAL, base_url=base)), None) if base else (None, err)
