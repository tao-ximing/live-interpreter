"""Endpointing under AutoGain: a room-noise floor that AutoGain lifts above the
fixed silence threshold must still let a sentence end (it never did: 60 of 320
benchmark clips were only ever cut by the 18 s cap). Digital silence keeps the
old fixed threshold."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from interpreter.asr_semi import SILENCE_RMS, EnergyGate, SemiStreamingAsr  # noqa: E402
from interpreter.audio_capture import AutoGain  # noqa: E402
from interpreter.config import AsrConfig  # noqa: E402

RATE = 16000
CHUNK = RATE // 10


class FakeAsr(SemiStreamingAsr):
    def _load(self) -> None:
        pass

    decodes = 0

    def _decode_samples(self, samples: np.ndarray, rate: int) -> str:
        self.decodes += 1
        return f"words {self.decodes}"  # every decode differs, so every one is an event


def _noise(seconds: float, level: float, rng: np.random.Generator) -> np.ndarray:
    return (rng.standard_normal(int(seconds * RATE)) * level).astype(np.float32)


def _speech(seconds: float, rng: np.random.Generator) -> np.ndarray:
    t = np.arange(int(seconds * RATE)) / RATE
    envelope = 0.5 + 0.5 * np.sin(2 * np.pi * 4 * t)  # syllable-rate loudness
    return (np.sin(2 * np.pi * 220 * t) * envelope * 0.05 + _noise(seconds, 0.001, rng)).astype(np.float32)


def _feed(asr: SemiStreamingAsr, audio: np.ndarray, gain: AutoGain) -> list[tuple[float, bool]]:
    out = []
    for i in range(0, len(audio) - CHUNK + 1, CHUNK):
        for ev in asr.accept(gain.apply(audio[i:i + CHUNK]), RATE):
            out.append(((i + CHUNK) / RATE, ev.is_final))
    return out


def test_sentence_ends_over_an_amplified_noise_floor():
    rng = np.random.default_rng(0)
    floor = 0.001  # -60 dBFS room noise; AutoGain lifts it ~10x, past SILENCE_RMS
    audio = np.concatenate([_noise(3, floor, rng), _speech(3, rng), _noise(4, floor, rng)])
    finals = [t for t, final in _feed(FakeAsr(AsrConfig()), audio, AutoGain()) if final]
    assert finals, "sentence never ended"
    assert 6.0 < finals[0] < 7.6  # within ~1.5 s of the last word, not at the 18 s cap


def test_steady_noise_alone_does_not_open_a_sentence():
    rng = np.random.default_rng(1)
    asr, gain = FakeAsr(AsrConfig()), AutoGain()
    _feed(asr, _noise(8, 0.001, rng), gain)  # gain and floor settle
    assert _feed(asr, _noise(10, 0.001, rng), gain) == []


def test_noise_at_session_start_is_released_within_the_floor_window():
    # While AutoGain ramps up, each noise chunk is louder than the window's
    # oldest one, so a sentence may open; it must end once the floor catches up.
    rng = np.random.default_rng(2)
    events = _feed(FakeAsr(AsrConfig()), _noise(10, 0.001, rng), AutoGain())
    finals = [t for t, final in events if final]
    assert len(finals) <= 1 and all(t < 7.0 for t in finals)


def test_digital_silence_keeps_the_fixed_threshold():
    gate = EnergyGate()
    for _ in range(60):
        assert gate.is_silence(0.0)
    assert gate.is_silence(SILENCE_RMS * 0.9)
    assert not gate.is_silence(SILENCE_RMS * 1.5)


def test_floor_follows_noise_that_starts_after_silence():
    gate = EnergyGate()
    for _ in range(30):
        gate.is_silence(0.0)
    noisy = [gate.is_silence(0.02) for _ in range(80)]
    assert not noisy[0]       # new noise at first looks like sound
    assert all(noisy[-20:])   # within the window it is the floor
