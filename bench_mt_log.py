"""Translate a real session's finals with several local models, the way the app
does: one DialogueInterpreter per model, both lanes in their original order
(so the 4B keeps its rolling context), glossary on. Dedicated MT models
(Hy-MT) take dialogue._mt_translate's plain prompt; the others the fused
correction+translation JSON prompt.

Output: per-sentence JSONL and a blind side-by-side sheet (model names hidden,
order shuffled per sentence, the key at the bottom) for human judging.

Usage: .venv\\Scripts\\python bench_mt_log.py LOG --until +11:00 --out DIR [model ...]
"""
import argparse
import dataclasses
import json
import random
import re
import sys
import time
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from bench_translate import SENTENCES
from interpreter import owned_procs
from interpreter.config import TranslatorConfig
from interpreter.dialogue import ME, OTHER, DialogueInterpreter

LINE = re.compile(r"^\[[\d:]+ \+(\d+):(\d+)\] (对方|我)\t(.*)$")
DEFAULT_MODELS = ["qwen3-4b-instruct-gguf", "hy-mt2-1.8b-gguf", "hy-mt3-1.8b-gguf"]


def finals(log: Path, until_s: float) -> list[tuple[str, str]]:
    out = []
    for line in log.read_text(encoding="utf-8").splitlines():
        m = LINE.match(line)
        if m and int(m[1]) * 60 + int(m[2]) < until_s and m[4].strip():
            out.append((OTHER if m[3] == "对方" else ME, m[4].strip()))
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("log", type=Path)
    p.add_argument("--until", default="+11:00", help="session offset where the real meeting ends")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("models", nargs="*")
    args = p.parse_args()
    mm, ss = args.until.lstrip("+").split(":")
    items = finals(args.log, int(mm) * 60 + int(ss)) + [(OTHER, s) for s in SENTENCES]
    models = args.models or DEFAULT_MODELS
    print(f"{len(items)} sentences x {len(models)} models")

    results: dict[str, list[dict]] = {}
    for name in models:
        owned_procs.allow_start()
        tr = DialogueInterpreter(dataclasses.replace(TranslatorConfig(), model=name, timeout_s=120))
        t0 = time.monotonic()
        tr.warm_up()
        print(f"{name}: ready in {time.monotonic() - t0:.1f}s")
        rows = []
        for speaker, text in items:
            t0 = time.monotonic()
            try:
                r = tr.interpret(text, speaker)
                rows.append({"src": text, "speaker": speaker, "out": r.translation,
                             "corrected": r.corrected, "s": time.monotonic() - t0})
            except Exception as e:  # noqa: BLE001
                rows.append({"src": text, "speaker": speaker, "out": f"<failed: {e}>", "s": time.monotonic() - t0})
        results[name] = rows
        owned_procs.stop_owned()
        lat = sorted(r["s"] for r in rows)
        print(f"{name}: median {lat[len(lat) // 2]:.2f}s  p90 {lat[int(len(lat) * 0.9)]:.2f}s  max {lat[-1]:.2f}s")

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "mt_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    rng = random.Random(7)
    sheet, key = [], []
    for i, (speaker, text) in enumerate(items):
        order = models[:]
        rng.shuffle(order)
        sheet.append(f"## {i + 1} [{'对方' if speaker == OTHER else '我'}] {text}")
        sheet += [f"- {chr(65 + j)}: {results[m][i]['out']}" for j, m in enumerate(order)]
        key.append(f"{i + 1}: " + " ".join(f"{chr(65 + j)}={m}" for j, m in enumerate(order)))
    (args.out / "mt_blind.md").write_text("\n".join(sheet), encoding="utf-8")
    (args.out / "mt_key.txt").write_text("\n".join(key), encoding="utf-8")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
