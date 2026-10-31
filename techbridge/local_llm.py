"""Local LLM: Qwen3-4B-Instruct GGUF on llama-server (OpenAI-compatible, port 8092).

The weight is never a hard-coded path. Resolution order:
  1. $TECHBRIDGE_LLM_GGUF (explicit override);
  2. the app's model store, %LOCALAPPDATA%\\TechBridge\\models\\<file> (filled by the first-run
     download in the packaged app, packaging/models.json);
  3. dev machines: the GGUF blob Ollama already holds for the registry key's tag
     (workspace models/registry.yaml -> qwen3-4b-instruct -> ollama ref qwen3:4b-instruct).
The server process is started through interpreter.bootstrap.ensure_llama_server, so it is the
same llama.cpp build the ASR uses and is terminated when the engine exits.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from .settings import settings_dir

PORT = 8092
CTX = 8192
GGUF_NAME = "Qwen3-4B-Instruct-2507-Q4_K_M.gguf"
REGISTRY_KEY = "qwen3-4b-instruct"


def app_model_dir() -> Path:
    return settings_dir() / "models"


def _ollama_blob(tag: str) -> Path | None:
    from interpreter.bootstrap import find_ollama  # noqa: PLC0415 - dev-only path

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
    packaged = app_model_dir() / GGUF_NAME
    if packaged.exists():
        return packaged
    tag = _registry_ollama_tag()
    return _ollama_blob(tag) if tag else None


def ensure_local_llm() -> str | None:
    """Start (or reuse) the local llama-server. Returns an error message, or None when ready."""
    gguf = find_gguf()
    if gguf is None:
        return "The local model is not installed yet (download it from Settings)."
    try:
        from interpreter.bootstrap import ensure_llama_server  # noqa: PLC0415
    except ImportError as e:
        return f"llama-server launcher unavailable: {e}"
    if not ensure_llama_server(gguf, None, PORT, ctx=CTX, parallel=1):
        return "The local model server could not start (no llama.cpp build, or not enough GPU memory)."
    return None
