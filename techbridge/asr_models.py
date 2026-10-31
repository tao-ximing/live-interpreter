"""Speech-recognition engines for TechBridge, built from the outer project's AsrConfig.

The packaged app has no repository `models/` folder and no workspace registry: its ASR
weights are the first-run downloads in the app store (data/downloads.json, group "speech").
In development the outer interpreter.config table is used as is, so Confucius stays
available there. The packaged build always listens with Parakeet on the CPU (PLAN §5.2).
"""
from __future__ import annotations

import dataclasses
import sys

from interpreter.asr import create_asr
from interpreter.config import EN_ASR_MODELS, AsrConfig

from .downloads import installed, store_dir

FINALS_CPU = "parakeet-semi"
PREVIEW = "nemo-80ms"
# outer EN_ASR_MODELS key -> app-store folder (data/downloads.json paths)
_APP_DIRS = {FINALS_CPU: "asr/parakeet-tdt-0.6b-v3-int8", PREVIEW: "asr/fast-conformer-en-80ms"}
_APP_FILES = {FINALS_CPU: ("encoder.int8.onnx", "decoder.int8.onnx", "joiner.int8.onnx"),
              PREVIEW: ("encoder.onnx", "decoder.onnx", "joiner.onnx")}


def frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def app_config(name: str) -> AsrConfig:
    d = store_dir() / _APP_DIRS[name]
    enc, dec, join = (str(d / f) for f in _APP_FILES[name])
    return dataclasses.replace(EN_ASR_MODELS[name], encoder=enc, decoder=dec, joiner=join,
                               tokens=str(d / "tokens.txt"))


def config_for(name: str) -> AsrConfig:
    """App-store weights when they are installed (always in the packaged app), else the outer table."""
    if name in _APP_DIRS and (frozen() or installed("speech")):
        return app_config(name)
    return EN_ASR_MODELS[name]


def make_asr(name: str):
    return create_asr(config_for(name))


def finals_model(local_plan: str) -> str:
    """Confucius on a free GPU in development; Parakeet on the CPU otherwise and when packaged."""
    return "confucius" if local_plan == "gpu" and not frozen() else FINALS_CPU
