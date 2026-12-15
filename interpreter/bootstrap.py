"""Make `python gui.py` work with the system Python.

Dependencies live in the project-local .venv. When the entry scripts are run
with a bare system Python (no venv activated), this shim appends the venv's
site-packages to sys.path so imports resolve. Must be imported before any
third-party import.
"""
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Shared installs live in <projects-dir>\shared, reused across sibling projects.
SHARED_DIR = PROJECT_ROOT.parent / "shared"
_OLLAMA_CANDIDATES = [
    SHARED_DIR / "ollama" / "ollama.exe",
    PROJECT_ROOT / "libs" / "ollama" / "ollama.exe",
]
_MODELS_CANDIDATES = [
    PROJECT_ROOT.parent / "models" / "ollama",   # workspace model store
    SHARED_DIR / "ollama-models",                # legacy path (junction)
    PROJECT_ROOT / "models" / "ollama",
]


def find_ollama() -> tuple[Path | None, Path | None]:
    """(ollama.exe, models dir), shared install first. Only techbridge still
    uses it, to find a GGUF in Ollama's store on dev machines."""
    exe = next((p for p in _OLLAMA_CANDIDATES if p.exists()), None)
    models = next((p for p in _MODELS_CANDIDATES if p.exists()), None)
    return exe, models


# ---- llama.cpp (runs the Confucius4-R2T2 ASR and the local LLM) --------------

MODEL_STORE = PROJECT_ROOT.parent / "models"   # machine-wide store, registry.yaml inside


def find_llama_server() -> Path | None:
    """Newest shared llama.cpp build (shared/llama.cpp-b<N>), else project-local."""
    builds = sorted(SHARED_DIR.glob("llama.cpp-b*"), key=lambda p: p.name, reverse=True)
    candidates = [b / "llama-server.exe" for b in builds]
    candidates += [SHARED_DIR / "llama.cpp" / "llama-server.exe",
                   PROJECT_ROOT / "libs" / "llama.cpp" / "llama-server.exe"]
    return next((p for p in candidates if p.exists()), None)


def model_path(key: str) -> Path:
    """Resolve a registry key (work\\models\\registry.yaml) to an absolute path.

    Falls back to <project>/models/<key> (a directory, or a single-file model
    saved as <key>.gguf) so a fresh clone without the machine-wide store, or
    with a store that lacks the key, still works after setup.ps1.
    """
    registry = MODEL_STORE / "model_registry.py"
    reason = f"no registry at {registry}"
    if registry.exists():
        if str(MODEL_STORE) not in sys.path:
            sys.path.insert(0, str(MODEL_STORE))
        from model_registry import path_of  # noqa: PLC0415 - optional dependency

        try:
            return path_of(key)
        except (KeyError, FileNotFoundError, ValueError) as e:
            reason = str(e)
    local = PROJECT_ROOT / "models" / key
    for candidate in (local, local.with_name(f"{key}.gguf")):
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"model {key!r}: {reason}; nothing at {local}[.gguf] either")


def _healthy(port: int) -> bool:
    import requests

    try:
        return requests.get(f"http://127.0.0.1:{port}/health", timeout=2).ok
    except requests.RequestException:
        return False


def _spawn_llama_server(
    model: Path, mmproj: Path | None, port: int, ctx: int, parallel: int,
) -> subprocess.Popen | None:
    """Start llama-server; None when there is no build or the session was
    stopped. It stops with the session (owned_procs.stop_owned) and never
    outlives this process (even on a crash or force-kill)."""
    from .owned_procs import may_start, own

    exe = find_llama_server()
    if exe is None or not may_start():
        return None
    # -cram 0: by default llama-server keeps up to 8 GB of old prompts in RAM;
    # each slot still reuses its own last prompt, which is what helps here.
    # -ngl auto: with too little free VRAM, llama.cpp keeps some layers on the
    # CPU instead of failing. The ASR model (with mmproj) must be all on the GPU.
    cmd = [str(exe), "-m", str(model), "-ngl", "99" if mmproj else "auto", "-c", str(ctx), "-cram", "0",
           "--host", "127.0.0.1", "--port", str(port), "-np", str(parallel)]
    if mmproj is not None:
        cmd += ["--mmproj", str(mmproj)]
    log = Path(os.environ.get("TEMP", ".")) / f"live-interpreter-{model.stem}.log"
    with open(log, "w") as err:
        proc = subprocess.Popen(
            cmd, creationflags=subprocess.CREATE_NO_WINDOW,
            stdout=subprocess.DEVNULL, stderr=err,
        )
    own(proc)
    return proc


LOAD_TIMEOUT_S = 120.0  # a 2 GB GGUF + projector takes ~10-20 s to load


def _wait_healthy(proc: subprocess.Popen, port: int) -> bool:
    from .owned_procs import may_start

    deadline = time.monotonic() + LOAD_TIMEOUT_S
    while time.monotonic() < deadline:
        if _healthy(port):
            return True
        if proc.poll() is not None or not may_start():
            return False
        time.sleep(0.5)
    return False


# ---- our own servers: the ASR model and the local LLM ------------------------

# Two slots, so one speculative request can't hold up a final one. Each gets half
# of LLM_CTX: the longest assistant prompt (6000 Chinese characters of background
# + 12 long segments) is about 4500 tokens, plus up to 600 for the answer.
LLM_CTX = 12288
LLM_SLOTS = 2

_llm_lock = threading.Lock()  # guards the two dicts below, never held while loading
_llm_servers: dict[str, tuple[subprocess.Popen, int]] = {}  # server key -> (server, port)
_load_locks: dict[str, threading.Lock] = {}  # server key -> held while that server loads


def ensure_server(
    key: str, model: Callable[[], Path], mmproj: Path | None = None, *,
    ctx: int, parallel: int, gen: int | None = None,
) -> str | None:
    """Base URL of our own llama-server for `key`, started when needed; None
    when it can't run (no build, failed to load, stopped, or `gen` is from an
    earlier session). The port is picked at random, so audio and conversation
    never go to some other server on a well-known port. Callers asking for the
    same key wait for one load; different keys load side by side."""
    global _llm_servers
    from .owned_procs import may_start

    with _llm_lock:
        load_lock = _load_locks.setdefault(key, threading.Lock())
    with load_lock:
        if not may_start(gen):
            return None
        with _llm_lock:
            proc, port = _llm_servers.get(key, (None, 0))
        if proc is None or proc.poll() is not None:
            port = _free_port()
            proc = _spawn_llama_server(model(), mmproj, port, ctx, parallel)
            if proc is None:
                return None
            with _llm_lock:
                _llm_servers = {**_llm_servers, key: (proc, port)}
        if _wait_healthy(proc, port):
            return f"http://127.0.0.1:{port}"
        # Never reuse a server that didn't come up: the next call starts afresh.
        try:
            proc.terminate()
        except OSError:
            pass
        with _llm_lock:
            _llm_servers = {k: v for k, v in _llm_servers.items() if v[0] is not proc}
        return None


def ensure_llm(key: str) -> str | None:
    """Base URL of the llama-server for registry LLM `key` (see ensure_server)."""
    return ensure_server(key, lambda: model_path(key), ctx=LLM_CTX, parallel=LLM_SLOTS)


def llm_problem(key: str) -> str | None:
    """Why model `key` can't run here (nothing is started), or None."""
    if find_llama_server() is None:
        return "没有找到 llama-server，请先运行 setup.ps1"
    try:
        model_path(key)
    except FileNotFoundError as e:
        return f"没有找到翻译模型: {e}"
    return None


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def ensure_deps() -> None:
    try:
        import sherpa_onnx  # noqa: F401
        import pyaudiowpatch  # noqa: F401
        import numpy  # noqa: F401
        import requests  # noqa: F401
    except ImportError:
        venv_site = PROJECT_ROOT / ".venv" / "Lib" / "site-packages"
        if venv_site.is_dir():
            sys.path.append(str(venv_site))
        else:
            raise SystemExit(
                "依赖缺失且未找到 .venv。请在项目目录执行:\n"
                "  python -m venv .venv && .venv\\Scripts\\pip install -r requirements.txt"
            )
