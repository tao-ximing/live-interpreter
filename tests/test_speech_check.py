"""The speech check lets real voices through and stops the noises that made
Confucius invent "The first two were the first two to be released."."""
import wave
from pathlib import Path

import numpy as np
import pytest

from interpreter import asr_semi
from interpreter.config import EN_ASR_MODELS, AsrConfig
from interpreter.speech_check import SpeechCheck, to_vad_rate

pytestmark = pytest.mark.speech_check
RATE = 48000  # what the capture devices deliver
CHUNK = RATE // 10
WAVS = Path(EN_ASR_MODELS["nemo-80ms"].encoder).parent / "test_wavs"


@pytest.fixture(scope="module")
def check_cls():
    check, problem = SpeechCheck.load()
    if check is None:
        pytest.skip(problem)
    return SpeechCheck


def human_speech() -> np.ndarray:
    """A real recorded sentence (LibriSpeech, shipped with the preview model), at 48 kHz."""
    path = WAVS / "0.wav"
    if not path.exists():
        pytest.skip(f"no {path}")
    with wave.open(str(path)) as w:
        x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32) / 32768
        rate = w.getframerate()
    n = int(len(x) * RATE / rate)
    return np.interp(np.linspace(0, len(x), n, endpoint=False), np.arange(len(x)), x).astype(np.float32)


def noises() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(7)
    n = RATE * 3
    white = rng.standard_normal(n).astype(np.float32)
    brown = np.cumsum(white)
    brown = (brown - np.convolve(brown, np.ones(4800) / 4800, mode="same")).astype(np.float32)
    clicks = np.zeros(n, np.float32)
    for start in range(0, n - 400, RATE // 7):  # typing, ~7 keys a second
        clicks[start:start + 400] = rng.standard_normal(400) * np.exp(-np.arange(400) / 60)
    breath = white * np.repeat(np.abs(np.sin(np.linspace(0, 3 * np.pi, n // 480 + 1)))[: n // 480], 480)[:n]
    return {
        "hiss": 0.02 * white,
        "rumble": 0.1 * brown / np.abs(brown).max(),
        "typing": 0.3 * clicks,
        "breathing": 0.05 * breath.astype(np.float32),
    }


def feed(check, audio: np.ndarray) -> bool:
    for i in range(0, len(audio), CHUNK):
        check.accept(audio[i:i + CHUNK], RATE)
    return check.heard


def test_resampling_keeps_the_length():
    assert len(to_vad_rate(np.zeros(4800, np.float32), 48000)) == 1600
    assert len(to_vad_rate(np.zeros(4410, np.float32), 44100)) == 1600


def test_a_real_voice_is_heard(check_cls):
    check, _ = check_cls.load()
    assert feed(check, human_speech())


@pytest.mark.parametrize("name", ["hiss", "rumble", "typing", "breathing"])
def test_noise_is_not_speech(check_cls, name):
    check, _ = check_cls.load()
    assert not feed(check, noises()[name])


class CountingAsr(asr_semi.SemiStreamingAsr):
    def _load(self) -> None:
        self.decodes = 0

    def _decode_samples(self, samples, rate) -> str:
        self.decodes += 1
        return "The first two were the first two to be released."


def run(asr, audio: np.ndarray) -> list:
    events = []
    tail = np.zeros(RATE * 2, np.float32)  # silence that ends the utterance
    signal = np.concatenate([audio, tail])
    for i in range(0, len(signal), CHUNK):
        events += asr.accept(signal[i:i + CHUNK], RATE)
    return events


@pytest.mark.parametrize("name", ["typing", "breathing"])
def test_a_noise_never_reaches_the_engine(check_cls, name):
    asr = CountingAsr(AsrConfig(kind="offline_transducer"))
    assert run(asr, noises()[name]) == []
    assert asr.decodes == 0 and asr.non_speech_dropped >= 1


def test_a_sentence_still_reaches_the_engine(check_cls):
    asr = CountingAsr(AsrConfig(kind="offline_transducer"))
    events = run(asr, human_speech())
    assert [e for e in events if e.is_final] and asr.non_speech_dropped == 0
