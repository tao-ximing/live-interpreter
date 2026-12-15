"""Cohere Transcribe 2 (2B and Nano, transcribe.cpp GGUF) vs the production
recognizer Confucius4-R2T2 Q8_0 (llama-server) on the human-transcribed ESB
sample (testclips/esb, see esb_sample.py), plus a non-speech test.

Every lane gets the same AGC-conditioned audio the live pipeline produces.

  speech     verbatim and fluent WER per subset (scoring from bench_confucius),
             paired cluster-bootstrap 95% CI of each Cohere lane minus confucius
  noise      clips with no speech (silence, low noise after AGC, clicks, hum,
             tones): how many produce any text at all (phantom "the" etc.)
  timing     model load, first decode, compute seconds per audio second

Usage: .venv\\Scripts\\python bench_cohere.py [--limit N] [--skip-confucius]
"""
import argparse
import json
import sys
import time

import numpy as np
import requests
import transcribe_cpp

from bench_confucius import (ESB, agc_condition, bootstrap_diff, confucius_transcribe, corpus_wer,
                             read_wav, score, start_server, wav_bytes)

sys.path.insert(0, r"C:\Users\46025\work\models")
from model_registry import path_of  # noqa: E402

RATE = 16000
COHERE = {"cohere_2b": "cohere-transcribe-2.0-q8_0-gguf", "cohere_nano": "cohere-transcribe-2.0-nano-q8_0-gguf"}
NOISE_S = 5.0


def noise_clips(seed: int = 0) -> dict[str, np.ndarray]:
    """Non-speech audio a meeting loopback really carries, before AGC."""
    rng = np.random.default_rng(seed)
    n = int(NOISE_S * RATE)
    t = np.arange(n) / RATE
    white = rng.standard_normal(n)
    pink = np.cumsum(white)
    pink = (pink - np.convolve(pink, np.ones(400) / 400, mode="same")) / 30
    clicks = np.zeros(n)
    for i in rng.integers(0, n - 200, 40):  # keyboard-like taps
        clicks[i:i + 200] += rng.standard_normal(200) * np.exp(-np.arange(200) / 30)
    hum = sum(np.sin(2 * np.pi * 50 * k * t) / k for k in range(1, 6))
    chime = np.sin(2 * np.pi * 880 * t) * np.exp(-(t % 1.25) * 3)
    db = lambda x, level: x / (np.sqrt(np.mean(x ** 2)) + 1e-12) * 10 ** (level / 20)  # noqa: E731
    return {
        "silence": np.zeros(n),
        "white -60dB": db(white, -60), "white -45dB": db(white, -45),
        "pink -50dB": db(pink, -50), "pink -35dB": db(pink, -35),
        "clicks -40dB": db(clicks, -40), "hum -40dB": db(hum, -40), "chime -30dB": db(chime, -30),
    }


def load_cohere(key: str):
    t0 = time.monotonic()
    model = transcribe_cpp.Model(path_of(COHERE[key]))
    session = model.session()
    load_s = time.monotonic() - t0
    t0 = time.monotonic()
    session.run(np.zeros(RATE, dtype=np.float32), language="en")
    return model, session, load_s, time.monotonic() - t0


def cohere_transcribe(session, x: np.ndarray) -> tuple[str, float, bool]:
    """(text, seconds, truncated): truncated = the decoder looped until the generation cap."""
    t0 = time.monotonic()
    try:
        text, truncated = session.run(x.astype(np.float32), language="en").text.strip(), False
    except transcribe_cpp.errors.OutputTruncated as e:
        partial = getattr(e, "partial_result", None)
        text, truncated = (partial.text.strip() if partial is not None else ""), True
    return text, time.monotonic() - t0, truncated


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=0, help="max utterances per subset (0 = all)")
    p.add_argument("--skip-confucius", action="store_true")
    args = p.parse_args()

    refs = json.loads((ESB / "refs.json").read_text(encoding="utf-8"))
    refs.pop("_meta", None)
    items, per_sub = [], {}
    for k, v in refs.items():
        sub = k.split("/")[0]
        if args.limit and per_sub.get(sub, 0) >= args.limit:
            continue
        per_sub[sub] = per_sub.get(sub, 0) + 1
        items.append((k, str(ESB / k), v["text"], v.get("source", "")))

    lanes = list(COHERE) + ([] if args.skip_confucius else ["confucius"])
    sessions, timing = {}, {}
    for key in COHERE:
        model, sess, load_s, first_s = load_cohere(key)
        sessions[key] = (model, sess)
        timing[key] = {"load_s": load_s, "first_decode_s": first_s}
        print(f"{key}: load {load_s:.1f}s, first decode {first_s:.2f}s")
    proc, http = None, requests.Session()
    if "confucius" in lanes:
        t0 = time.monotonic()
        proc = start_server("Q8_0")
        timing["confucius"] = {"load_s": time.monotonic() - t0}
        print(f"confucius: server up in {timing['confucius']['load_s']:.1f}s")

    rows = []
    out = ESB / "results_cohere.jsonl"
    try:
        with out.open("w", encoding="utf-8") as fh:
            for i, (key, path, ref, source) in enumerate(items, 1):
                x, sr = read_wav(path)
                assert sr == RATE, f"{key}: {sr} Hz"
                xa = agc_condition(x, sr)
                row = {"key": key, "subset": key.split("/")[0], "source": source, "dur": len(x) / sr, "ref": ref}
                for lane in lanes:
                    if lane == "confucius":
                        text, _, dt = confucius_transcribe(http, wav_bytes(xa, sr))
                    else:
                        text, dt, row[f"trunc_{lane}"] = cohere_transcribe(sessions[lane][1], xa)
                    row[lane], row[f"t_{lane}"], row[f"s_{lane}"] = text, dt, score(text, ref)
                rows.append(row)
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
                w = {ln: row[f"s_{ln}"]["edits"] / max(1, row[f"s_{ln}"]["n_ref"]) * 100 for ln in lanes}
                print(f"[{i}/{len(items)}] {key} ({row['dur']:.1f}s) " + " | ".join(f"{ln} {w[ln]:5.1f}" for ln in lanes))

        noise = {}
        for name, raw in noise_clips().items():
            xa = agc_condition(raw.astype(np.float32), RATE)
            noise[name] = {}
            for lane in lanes:
                if lane == "confucius":
                    text = confucius_transcribe(http, wav_bytes(xa, RATE))[0]
                else:
                    text = cohere_transcribe(sessions[lane][1], xa)[0]
                noise[name][lane] = text
    finally:
        if proc is not None:
            proc.terminate()
        for model, sess in sessions.values():
            sess.close()
            model.close()

    report(rows, lanes, noise, timing)
    print(f"\nper-utterance results -> {out}")


def report(rows: list[dict], lanes: list[str], noise: dict, timing: dict) -> None:
    subsets = sorted({r["subset"] for r in rows})
    base = "confucius" if "confucius" in lanes else None
    for fl, title in ((False, "VERBATIM WER %"), (True, "FLUENT WER % (repeats + fillers collapsed)")):
        print("\n" + "=" * 100 + f"\n{title}")
        print(f"{'subset':<18}{'n':>4} | " + " | ".join(f"{ln:>11}" for ln in lanes)
              + ("" if base is None else " | 2B-conf 95% CI      | nano-conf 95% CI"))
        for sub in subsets + ["ALL"]:
            sr = rows if sub == "ALL" else [r for r in rows if r["subset"] == sub]
            line = f"{sub:<18}{len(sr):>4} | " + " | ".join(f"{corpus_wer(sr, ln, fl):11.2f}" for ln in lanes)
            if base is not None:
                for lane in COHERE:
                    lo, hi = bootstrap_diff(sr, lane, base, fl)
                    line += f" | [{lo:+.2f}, {hi:+.2f}]{'*' if lo > 0 or hi < 0 else ' '}"
            print(line)
    audio = sum(r["dur"] for r in rows)
    print("\ncompute seconds per audio second: "
          + " | ".join(f"{ln} {sum(r[f't_{ln}'] for r in rows) / audio:.4f}" for ln in lanes))
    print("slowest single decode: " + " | ".join(f"{ln} {max(r[f't_{ln}'] for r in rows):.2f}s" for ln in lanes))
    print(f"load: {json.dumps(timing)}")
    print("decoder ran into the generation cap (looping): " + " | ".join(
        f"{ln} {sum(1 for r in rows if r.get(f'trunc_{ln}'))}" for ln in COHERE if ln in lanes))
    print("\nNON-SPEECH (text produced on a clip with no speech):")
    for name, out in noise.items():
        print(f"  {name:<14} " + " | ".join(f"{ln}: {out[ln][:40]!r}" for ln in lanes))
    print("  clips with any output: " + " | ".join(
        f"{ln} {sum(1 for o in noise.values() if o[ln])}/{len(noise)}" for ln in lanes))
    print("CI = cluster bootstrap over recordings; * = excludes 0 (negative favours Cohere).")


if __name__ == "__main__":
    main()
