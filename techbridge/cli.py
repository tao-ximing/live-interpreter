"""Text mode: explain utterances without audio (prompt work and quick checks).

    .venv/Scripts/python.exe -m techbridge.cli --backend gemini "I made the Kafka consumers idempotent"
    echo "..." | .venv/Scripts/python.exe -m techbridge.cli --backend local
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict

from .backends import BACKENDS, ChatBackend
from .explainer import Explainer
from .kb import ConceptKB
from .local_llm import local_backend
from .settings import get_api_key


def make_backend(name: str) -> ChatBackend:
    if name == "local":                      # our own llama-server on a private port
        backend, err = local_backend()
        if backend is None:
            raise SystemExit(err)
        return backend
    cfg = BACKENDS[name]
    key = get_api_key() if cfg.base_url.startswith("https://") else None
    if cfg.base_url.startswith("https://") and not key:
        raise SystemExit("No Gemini API key: set GEMINI_API_KEY or store one from the app settings.")
    return ChatBackend(cfg, key)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("text", nargs="*", help="utterances, one per argument (default: one per line from stdin)")
    ap.add_argument("--backend", choices=sorted(BACKENDS), default="gemini")
    ap.add_argument("--jd", default="", help="job description text")
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    explainer = Explainer(ConceptKB.load(), make_backend(args.backend), args.jd)
    lines = args.text or [ln for ln in sys.stdin.read().splitlines() if ln.strip()]
    for line in lines:
        print(json.dumps(asdict(explainer.explain(line)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
