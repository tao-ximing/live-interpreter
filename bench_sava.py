"""SAVA end-of-turn detection vs the production energy endpointer
(asr_semi: a 0.1 s chunk with RMS < 0.004 is silence, 0.9 s of it ends the
sentence) on the ESB clips, fed as live capture feeds them: AGC-conditioned,
0.1 s chunks, over a -60 dBFS noise floor (real loopback silence is not zero).

  A  sentence end   clip + 2 s of floor: how long after the last word each
                    rule closes the sentence; how often it cuts the clip early
  B  thinking pause a 1.2 s pause inserted at a word gap mid-clip: how often
                    each rule wrongly closes the sentence inside the pause
  C  no speech      the noise clips of bench_cohere: how often each rule opens
                    a sentence at all (each opened sentence costs an ASR decode)

SAVA's rule is Inworld's reference policy (transcribe.cpp docs/turn.md): a turn
opens on speech >= 0.5, a silent frame whose paired turn probability is >= 0.9
ends it, 1.6 s of silence ends it anyway, and a turn with < 0.4 s of speech and
< 0.2 s of confident speech is dropped.

Usage: .venv\\Scripts\\python bench_sava.py [--limit N] [--threshold 0.9]
"""
import argparse
import json
import sys
import time

import numpy as np
import transcribe_cpp

from bench_cohere import RATE, noise_clips
from bench_confucius import ESB, agc_condition, read_wav
from interpreter.audio_capture import AutoGain
from interpreter.asr_semi import EnergyGate

sys.path.insert(0, r"C:\Users\46025\work\models")
from model_registry import path_of  # noqa: E402

CHUNK = 1600            # 0.1 s capture chunks
FRAME_S = 0.04          # SAVA frame
LAG = 3                 # speech probability of frame t pairs with turn probability of frame t+3
SILENCE_RMS = 0.004     # asr_semi.SILENCE_RMS
ENERGY_END_S = 0.9      # AsrConfig.rule2_min_trailing_silence
FLOOR_DB = -60.0
LEAD_S, TAIL_S, PAUSE_S = 1.0, 2.0, 1.2


def floor(n: int, rng: np.random.Generator) -> np.ndarray:
    return (rng.standard_normal(n) * 10 ** (FLOOR_DB / 20)).astype(np.float32)


def speech_span(x: np.ndarray) -> tuple[float, float]:
    """(start_s, end_s) of the clip's speech: 20 ms frames above 10% of the loud frames' RMS."""
    n = int(0.02 * RATE)
    rms = np.sqrt(np.mean(x[: len(x) // n * n].reshape(-1, n) ** 2, axis=1))
    on = np.nonzero(rms > 0.1 * np.percentile(rms, 95))[0]
    return on[0] * 0.02, (on[-1] + 1) * 0.02


def word_gap(x: np.ndarray, start_s: float, end_s: float) -> float:
    """The quietest 150 ms point in the middle third of the speech: most likely between words."""
    lo, hi = start_s + (end_s - start_s) * 0.35, start_s + (end_s - start_s) * 0.65
    win, step = int(0.15 * RATE), int(0.01 * RATE)
    best = min(range(int(lo * RATE), int(hi * RATE) - win, step), key=lambda i: float(np.dot(x[i:i + win], x[i:i + win])))
    return (best + win // 2) / RATE


def _rms(x: np.ndarray) -> list[float]:
    return [float(np.sqrt(np.mean(x[i:i + CHUNK] ** 2))) for i in range(0, len(x) - CHUNK + 1, CHUNK)]


def _fixed(rms: float) -> bool:
    """The endpointer before 2026-12-15: a fixed threshold."""
    return rms < SILENCE_RMS


class Session:
    """One AutoGain and one EnergyGate for every clip, as in a live session
    (a fresh AutoGain per clip spends the first 1.4 s ramping up, which no
    live sentence sees)."""

    def __init__(self) -> None:
        self.agc, self.gate = AutoGain(), EnergyGate()

    def condition(self, x: np.ndarray) -> np.ndarray:
        return np.concatenate([self.agc.apply(x[i:i + CHUNK]) for i in range(0, len(x), CHUNK)])


def energy_ends(x: np.ndarray, gate: EnergyGate | None = None) -> list[float]:
    """Times (s) at which the endpointer finalizes a sentence (asr_semi.SemiStreamingAsr.accept).
    gate None: the fixed threshold used before 2026-12-15."""
    is_silence = gate.is_silence if gate else _fixed
    ends, speech, silence = [], False, 0.0
    for n, rms in enumerate(_rms(x)):
        i = n * CHUNK
        if is_silence(rms):
            silence += CHUNK / RATE
        else:
            silence, speech = 0.0, True
        if speech and silence >= ENERGY_END_S:
            ends.append((i + CHUNK) / RATE)
            speech, silence = False, 0.0
    return ends


def energy_opens(x: np.ndarray, adaptive: bool = False, settled: bool = False) -> bool:
    """Does any chunk count as sound? settled: only the last third (x is the clip looped 3x)."""
    is_silence = EnergyGate().is_silence if adaptive else _fixed
    flags = [not is_silence(r) for r in _rms(x)]
    return any(flags[len(flags) * 2 // 3:] if settled else flags)


def sava_probs(turn, x: np.ndarray) -> tuple[np.ndarray, np.ndarray, float]:
    """Feed x in capture-sized chunks; returns (turn probs, speech probs, cpu seconds)."""
    turn.stream_reset()
    tp, sp, t0 = {}, {}, time.perf_counter()
    for i in range(0, len(x), CHUNK):
        r = turn.stream_feed(x[i:i + CHUNK])
        tp.update(zip(range(r.first_frame, r.first_frame + len(r.probs)), r.probs))
        sp.update(zip(range(r.speech_first_frame, r.speech_first_frame + len(r.speech_probs)), r.speech_probs))
    cpu = time.perf_counter() - t0
    n = max(tp) + 1 if tp else 0
    return (np.array([tp.get(i, 0.0) for i in range(n)]), np.array([sp.get(i, 0.0) for i in range(n)]), cpu)


def sava_turns(tp: np.ndarray, sp: np.ndarray, threshold: float) -> list[tuple[float, float]]:
    """Inworld's reference policy -> [(open_s, end_s)], end_s = when the decision is available."""
    turns, open_, speech_f, conf_f, silent_f, start = [], False, 0, 0, 0, 0
    for t in range(len(sp) - LAG):
        s, p = sp[t], tp[t + LAG]
        if not open_:
            if s >= 0.5:
                open_, start, speech_f, conf_f, silent_f = True, t, 0, 0, 0
            else:
                continue
        if s >= 0.5:
            speech_f, silent_f = speech_f + 1, 0
            conf_f += s >= 0.9
            continue
        silent_f += 1
        if p >= threshold or silent_f * FRAME_S >= 1.6:
            if speech_f * FRAME_S >= 0.4 or conf_f * FRAME_S >= 0.2:
                turns.append((start * FRAME_S, (t + LAG + 1) * FRAME_S))
            open_ = False
    return turns


def judge(ends: list[float], speech_end: float, gap: tuple[float, float] | None = None) -> dict:
    """early = closed before the last word (or inside the inserted pause); latency = first close after it."""
    after = [e for e in ends if e >= speech_end]
    row = {"early": sum(1 for e in ends if e < speech_end), "latency": (after[0] - speech_end) if after else None}
    if gap is not None:
        row["in_pause"] = any(gap[0] <= e <= gap[1] + 0.3 for e in ends)
    return row


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--threshold", type=float, default=0.9)
    args = p.parse_args()
    refs = json.loads((ESB / "refs.json").read_text(encoding="utf-8"))
    refs.pop("_meta", None)
    keys, per = [], {}
    for k in refs:
        sub = k.split("/")[0]
        if not args.limit or per.get(sub, 0) < args.limit:
            keys.append(k)
            per[sub] = per.get(sub, 0) + 1

    model = transcribe_cpp.Model(path_of("sava-f16-gguf"), backend="cpu")
    turn = model.turn_session()
    rng = np.random.default_rng(0)
    rows, cpu, audio = [], 0.0, 0.0
    sessions: dict[str, Session] = {}
    for k in keys:
        sess = sessions.setdefault(k.split("/")[0], Session())
        x, sr = read_wav(str(ESB / k))
        s0, s1 = speech_span(x)
        lead, tail = floor(int(LEAD_S * RATE), rng), floor(int(TAIL_S * RATE), rng)
        a = sess.condition(np.concatenate([lead, x + floor(len(x), rng), tail]))
        speech_end = LEAD_S + s1
        tp, sp, c = sava_probs(turn, a)
        cpu, audio = cpu + c, audio + len(a) / RATE
        row = {"key": k, "subset": k.split("/")[0],
               "A": {"energy": judge(energy_ends(a), speech_end),
                     "adaptive": judge(energy_ends(a, sess.gate), speech_end),
                     "sava": judge([e for _, e in sava_turns(tp, sp, args.threshold)], speech_end)}}
        if s1 - s0 >= 3.0:
            g = int(word_gap(x, s0, s1) * RATE)
            xb = np.concatenate([x[:g], np.zeros(int(PAUSE_S * RATE), np.float32), x[g:]])
            b = sess.condition(np.concatenate([lead, xb + floor(len(xb), rng), tail]))
            gap = (LEAD_S + g / RATE, LEAD_S + g / RATE + PAUSE_S)
            tp, sp, _ = sava_probs(turn, b)
            row["B"] = {"energy": judge(energy_ends(b), speech_end + PAUSE_S, gap),
                        "adaptive": judge(energy_ends(b, sess.gate), speech_end + PAUSE_S, gap),
                        "sava": judge([e for _, e in sava_turns(tp, sp, args.threshold)], speech_end + PAUSE_S, gap)}
        rows.append(row)

    noise = {}
    for name, raw in noise_clips().items():
        a = agc_condition(raw.astype(np.float32), RATE)
        tp, sp, _ = sava_probs(turn, a)
        looped = agc_condition(np.tile(raw.astype(np.float32), 3), RATE)
        noise[name] = {"energy": energy_opens(a), "adaptive": energy_opens(a, adaptive=True),
                       "adaptive_settled": energy_opens(looped, adaptive=True, settled=True),
                       "sava": bool(sava_turns(tp, sp, args.threshold)),
                       "sava_max_speech": float(sp.max()) if len(sp) else 0.0}
    turn.close()
    model.close()
    report(rows, noise, cpu / audio, args.threshold)


def report(rows: list[dict], noise: dict, cpu_ratio: float, threshold: float) -> None:
    print(f"SAVA threshold {threshold}; CPU seconds per audio second {cpu_ratio:.4f}")
    for sub in sorted({r["subset"] for r in rows}) + ["ALL"]:
        rs = rows if sub == "ALL" else [r for r in rows if r["subset"] == sub]
        print(f"\n== {sub} ({len(rs)} clips)")
        for rule in ("energy", "adaptive", "sava"):
            lat = [r["A"][rule]["latency"] for r in rs if r["A"][rule]["latency"] is not None]
            early = sum(1 for r in rs if r["A"][rule]["early"])
            bs = [r["B"][rule] for r in rs if "B" in r]
            print(f"  {rule:<7} A: close after last word median {np.median(lat):.2f}s p90 {np.percentile(lat, 90):.2f}s "
                  f"(never closed {len(rs) - len(lat)}), cut early in {early}/{len(rs)} clips"
                  f" | B: closed inside a {PAUSE_S}s pause {sum(b['in_pause'] for b in bs)}/{len(bs)}")
    print("\n== C no speech (opens a sentence?)")
    for name, n in noise.items():
        print(f"  {name:<14} energy {'OPEN' if n['energy'] else '-':<5}"
              f" adaptive {'OPEN' if n['adaptive'] else '-':<5} settled {'OPEN' if n['adaptive_settled'] else '-':<5} sava {'OPEN' if n['sava'] else '-':<5}"
              f" (max speech p {n['sava_max_speech']:.2f})")


if __name__ == "__main__":
    main()
