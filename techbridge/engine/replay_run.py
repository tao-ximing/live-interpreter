"""Replay a WAV through the real engine (real ASR + model, no sound) and measure resources.

    .venv/Scripts/python.exe -m techbridge.engine.replay_run testclips/podcast.wav --backend gemini-flash
    .venv/Scripts/python.exe -m techbridge.engine.replay_run testclips/podcast.wav --backend local --asr confucius

Prints the events as they happen, then a table: per-second samples of CPU % and RAM of this
process and its children (llama-server for Confucius / the local LLM), and GPU memory per
process from nvidia-smi. Latency: final -> cards, final -> explanation.
Needs the GPU free for --asr confucius / --backend local (PLAN: no GPU tests while gaming).
"""
from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import psutil

from ..backends import BACKENDS, ChatBackend
from ..explainer import Explainer
from ..kb import ConceptKB
from ..local_llm import ensure_local_llm
from ..settings import get_api_key
from .pipeline import Engine, EngineConfig
from .replay import FileCapture


def gpu_mem_by_pid() -> dict[int, int]:
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    result = {}
    for line in out.splitlines():
        pid, _, mem = line.partition(",")
        if pid.strip().isdigit() and mem.strip().isdigit():
            result[int(pid)] = int(mem)
    return result


class Sampler(threading.Thread):
    def __init__(self) -> None:
        super().__init__(daemon=True)
        self.rows: list[dict] = []
        self.stop = threading.Event()

    def run(self) -> None:
        me = psutil.Process()
        procs: dict[int, psutil.Process] = {}
        while not self.stop.wait(1.0):
            for p in [me, *me.children(recursive=True)]:
                if p.pid not in procs:
                    procs[p.pid] = p
                    p.cpu_percent(None)        # prime
            gpu = gpu_mem_by_pid()
            for pid, p in list(procs.items()):
                try:
                    self.rows.append({"name": p.name(), "pid": pid, "cpu": p.cpu_percent(None),
                                      "ram_mb": p.memory_info().rss / 2**20, "vram_mb": gpu.get(pid, 0)})
                except psutil.NoSuchProcess:
                    procs.pop(pid)


def summarise(rows: list[dict]) -> str:
    by_name: dict[str, list[dict]] = {}
    for r in rows:
        by_name.setdefault(r["name"], []).append(r)
    lines = ["| process | CPU % mean / peak | RAM MB peak | VRAM MB peak |", "|---|---|---|---|"]
    for name, rs in sorted(by_name.items()):
        cpu = [r["cpu"] for r in rs]
        lines.append(f"| {name} | {statistics.mean(cpu):.0f} / {max(cpu):.0f} | "
                     f"{max(r['ram_mb'] for r in rs):.0f} | {max(r['vram_mb'] for r in rs)} |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("wav", type=Path)
    ap.add_argument("--backend", choices=sorted(BACKENDS), default="gemini-flash")
    ap.add_argument("--asr", default="confucius", help="interpreter.config.EN_ASR_MODELS key")
    ap.add_argument("--preview", default="nemo-80ms")
    ap.add_argument("--speed", type=float, default=1.0)
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    cfg = BACKENDS[args.backend]
    if args.backend == "local":
        err = ensure_local_llm()
        if err:
            raise SystemExit(err)
    backend = ChatBackend(cfg, get_api_key() if cfg.base_url.startswith("https") else None)
    finals_at: dict[int, float] = {}
    latency: dict[str, list[float]] = {"cards": [], "explained": []}

    def emit(e: dict) -> None:
        now = time.monotonic()
        if e["type"] == "final":
            finals_at[e["id"]] = now
            print(f"[{e['speaker']}] {e['text']}")
        elif e["type"] == "cards" and e["id"] in finals_at:
            latency["cards"].append(now - finals_at[e["id"]])
            if e["cards"]:
                print("   cards:", [c["concept"] for c in e["cards"]])
        elif e["type"] == "explained":
            latency["explained"].append(now - finals_at.get(e["ids"][-1], now))
            print(f"   plain: {e['plain']}\n   signal: {e['signal']} · follow-up: {e['follow_up']}"
                  f"\n   new terms: {[t for t, _ in e['new_terms']]}")
        elif e["type"] in ("status", "error"):
            print(f"-- {e['type']}: {e['text']}")

    capture = FileCapture(args.wav, speed=args.speed)
    engine = Engine(EngineConfig(asr_model=args.asr, preview_model=args.preview or None, enable_mic=False),
                    Explainer(ConceptKB.load(), backend), emit, capture_factory=lambda: capture)
    sampler = Sampler()
    sampler.start()
    engine.start()
    capture.done.wait()
    time.sleep(5.0)                      # let the last explanation land
    engine.close()
    sampler.stop.set()
    print("\n" + summarise(sampler.rows))
    for k, v in latency.items():
        if v:
            print(f"final -> {k}: median {statistics.median(v):.2f} s, max {max(v):.2f} s ({len(v)})")
    print(json.dumps({"samples": len(sampler.rows)}))


if __name__ == "__main__":
    main()
