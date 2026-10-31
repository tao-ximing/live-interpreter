"""Local LLM: Qwen3-4B-Instruct GGUF on llama-server (OpenAI-compatible, port 8092).

Neither the weight nor the server binary is a hard-coded path. Resolution order:
  GGUF    1. $TECHBRIDGE_LLM_GGUF   2. app store models\\llm\\<GGUF_NAME> (first-run download, group
          "local")   3. dev machines: the blob Ollama already holds for the workspace registry key
  server  1. app store models\\llama.cpp\\llama-server.exe (same download group)
          2. dev machines: interpreter.bootstrap.find_llama_server (shared llama.cpp build)
A server started here is terminated when the engine process exits.
"""
from __future__ import annotations

import atexit
import json
import os
import subprocess
import time
from pathlib import Path

import requests

from .downloads import store_dir

PORT = 8092
CTX = 8192
GGUF_NAME = "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
REGISTRY_KEY = "qwen3-4b-instruct"
START_TIMEOUT_S = 120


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


def find_gguf() -> Path | None:
    env = os.environ.get("TECHBRIDGE_LLM_GGUF")
    if env and Path(env).exists():
        return Path(env)
    packaged = store_dir() / "llm" / GGUF_NAME
    if packaged.exists():
        return packaged
    tag = _registry_ollama_tag()
    return _ollama_blob(tag) if tag else None


def find_server() -> Path | None:
    packaged = store_dir() / "llama.cpp" / "llama-server.exe"
    if packaged.exists():
        return packaged
    try:
        from interpreter.bootstrap import find_llama_server  # noqa: PLC0415
    except ImportError:
        return None
    return find_llama_server()


def _alive(session: requests.Session) -> bool:
    try:
        return session.get(f"http://127.0.0.1:{PORT}/health", timeout=2).ok
    except requests.RequestException:
        return False


def ensure_local_llm() -> str | None:
    """Start (or reuse) the local llama-server. Returns an error message, or None when ready."""
    session = requests.Session()
    if _alive(session):
        return None
    gguf, exe = find_gguf(), find_server()
    if gguf is None or exe is None:
        return "The on-this-PC model is not installed yet: download it from Settings."
    log = (store_dir().parent / "llama-server.log")
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open("w", encoding="utf-8") as err:
        proc = subprocess.Popen([str(exe), "-m", str(gguf), "-ngl", "99", "-c", str(CTX), "--port", str(PORT),
                                 "--host", "127.0.0.1", "-np", "1"], stdout=subprocess.DEVNULL, stderr=err,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    atexit.register(proc.terminate)
    deadline = time.monotonic() + START_TIMEOUT_S
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            return f"The local model server stopped while loading (see {log})."
        if _alive(session):
            return None
        time.sleep(0.5)
    proc.terminate()
    return "The local model server took too long to start (not enough GPU memory?)."
