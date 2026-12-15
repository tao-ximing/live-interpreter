"""Semi-streaming ASR: an offline model re-decoding a rolling utterance buffer.

Offline models (Parakeet-TDT) are far more accurate than any streaming model,
but only decode complete audio. We fake streaming by re-decoding the growing
utterance every few hundred ms — partials arrive as whole-hypothesis
revisions (the GUI's live line already revises in place), and an energy-based
endpoint triggers the final decode. The re-decode interval self-throttles to
the decode speed, so long utterances can't pile up.
"""
import time
from collections import deque

import numpy as np
import sherpa_onnx

from .asr import AsrEvent
from .config import AsrConfig
from .speech_check import SpeechCheck

SILENCE_RMS = 0.004     # below this a chunk counts as silence (digital silence)
NOISE_MARGIN = 3.0      # ... or below 3x the noise floor (~+10 dB)
FLOOR_WINDOW = 50       # chunks (5 s) over which the quietest chunk is the floor
PRE_ROLL_S = 1.0        # audio kept before detected speech onset
MIN_DECODE_GAP_S = 0.6  # audio-seconds between re-decodes (adaptive floor)
ONSET_PEAK = 0.01       # |sample| above this marks the speech onset for trimming


def _trim_leading_silence(x: np.ndarray, rate: int) -> np.ndarray:
    idx = int(np.argmax(np.abs(x) > ONSET_PEAK))
    return x[max(0, idx - int(0.1 * rate)):]


def _pad(x: np.ndarray, rate: int, front_s: float, back_s: float) -> np.ndarray:
    return np.concatenate([
        np.zeros(int(front_s * rate), dtype=np.float32), x,
        np.zeros(int(back_s * rate), dtype=np.float32),
    ])


class EnergyGate:
    """Decides per chunk whether it is silence.

    AutoGain lifts a room-noise floor (up to 20x) above the fixed SILENCE_RMS,
    and then no chunk ever counts as silence: the sentence ends only at the
    18 s cap (bench 2026-12-15: 60 of 320 clips, 53 of 80 AMI meetings). So the
    threshold also follows the floor, taken as the quietest chunk of the last
    5 s; the gaps between words keep it at the noise even during speech.
    """

    def __init__(self) -> None:
        self._recent: deque[float] = deque(maxlen=FLOOR_WINDOW)

    def is_silence(self, rms: float) -> bool:
        self._recent.append(rms)
        return rms < max(SILENCE_RMS, NOISE_MARGIN * min(self._recent))


# Parakeet-TDT (int8 and fp32 alike) sometimes returns an empty transcript
# for a window that plainly contains speech; which windows fail depends
# chaotically on leading silence, padding and level, and any of these cheap
# perturbations rescues the ones the others miss (bench 2026-09-26: 10/10
# failures recovered by the cascade, 0 by any single variant).
_RESCUE_VARIANTS = (
    _trim_leading_silence,
    lambda x, rate: np.clip(x * 2.0, -1.0, 1.0),
    lambda x, rate: _pad(x, rate, 0.5, 0.5),
    lambda x, rate: _pad(x, rate, 1.0, 2.5),
)


def make_speech_check():
    """(SpeechCheck | None, problem | None); tests replace it."""
    return SpeechCheck.load()


class SemiStreamingAsr:
    """Same accept() interface as StreamingAsr, backed by an offline model."""

    def __init__(self, cfg: AsrConfig):
        self._cfg = cfg
        self._load()
        # Energy finds the utterance; the speech check decides whether it
        # holds a voice at all (speech_check.py). None: energy alone.
        self._check, self.speech_check_problem = make_speech_check()
        self.non_speech_dropped = 0
        self._buf: list[np.ndarray] = []
        self._buf_s = 0.0
        self._rate = 0
        self._speech = False
        self._trailing_silence_s = 0.0
        self._since_decode_s = 0.0
        self._gate = EnergyGate()  # kept across utterances: the floor belongs to the channel
        self._decode_gap_s = MIN_DECODE_GAP_S
        self._last_partial = ""

    def _load(self) -> None:
        self._recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=self._cfg.encoder,
            decoder=self._cfg.decoder,
            joiner=self._cfg.joiner,
            tokens=self._cfg.tokens,
            num_threads=max(self._cfg.num_threads, 8),
            model_type="nemo_transducer",
        )

    def _decode_samples(self, samples: np.ndarray, rate: int) -> str:
        stream = self._recognizer.create_stream()
        stream.accept_waveform(rate, samples)
        self._recognizer.decode_stream(stream)
        return stream.result.text.strip()

    def _decode(self, final: bool = False) -> str:
        audio = np.concatenate(self._buf)
        text = self._decode_samples(audio, self._rate)
        if not text and final:
            text = self._rescue(audio)
        return text

    def _timed_decode(self, final: bool = False) -> str:
        """_decode(), spacing the next re-decode by how long this one took, so
        we never spend more than ~half our time decoding. Here rather than in
        _decode() so that engines overriding _decode() are throttled too."""
        t0 = time.monotonic()
        text = self._decode(final)
        self._decode_gap_s = max(MIN_DECODE_GAP_S, (time.monotonic() - t0) * 1.5)
        return text

    def _rescue(self, audio: np.ndarray) -> str:
        """Final decode came back empty on a window with speech: retry with
        perturbed inputs (see _RESCUE_VARIANTS) and take the first non-empty."""
        rms = float(np.sqrt(np.mean(audio**2))) if audio.size else 0.0
        if rms < SILENCE_RMS:
            return ""
        for variant in _RESCUE_VARIANTS:
            text = self._decode_samples(variant(audio, self._rate), self._rate)
            if text:
                return text
        return ""

    def reset(self) -> None:
        """Discard the utterance in progress (after a gap in the audio)."""
        self._reset()

    def close(self) -> None:
        """Free what the engine holds in this process (the pipeline calls it on stop)."""

    def _heard_speech(self) -> bool:
        return self._check is None or self._check.heard

    def _reset(self) -> None:
        if self._check is not None:
            self._check.new_utterance()
        self._buf = []
        self._buf_s = 0.0
        self._speech = False
        self._trailing_silence_s = 0.0
        self._since_decode_s = 0.0
        self._last_partial = ""

    def accept(self, samples: np.ndarray, sample_rate: int) -> list[AsrEvent]:
        self._rate = sample_rate
        chunk_s = len(samples) / sample_rate
        rms = float(np.sqrt(np.mean(samples**2))) if samples.size else 0.0
        if self._check is not None:
            self._check.accept(samples, sample_rate)

        if self._gate.is_silence(rms):
            self._trailing_silence_s += chunk_s
        else:
            self._trailing_silence_s = 0.0
            self._speech = True

        if not self._speech:
            # Nothing but silence so far: keep only a short pre-roll so the
            # utterance onset isn't clipped, and don't decode anything.
            self._buf.append(samples)
            self._buf_s += chunk_s
            while self._buf and self._buf_s > PRE_ROLL_S:
                self._buf_s -= len(self._buf[0]) / sample_rate
                self._buf.pop(0)
            return []

        self._buf.append(samples)
        self._buf_s += chunk_s
        self._since_decode_s += chunk_s

        # Natural endpoint: enough trailing silence — decode all and reset.
        if self._trailing_silence_s >= self._cfg.rule2_min_trailing_silence:
            if not self._heard_speech():  # a noise, not a sentence: never decode it
                self.non_speech_dropped += 1
                self._reset()
                return []
            text = self._timed_decode(final=True)
            self._reset()
            return [AsrEvent(text=text, is_final=True)] if text else []

        # Hard cap on continuous speech: never cut mid-word — split at the
        # quietest point in the window's tail and carry the remainder over
        # into the next window.
        if self._buf_s >= self._cfg.rule3_min_utterance_length:
            flat = np.concatenate(self._buf)
            tail_n = int(3.0 * sample_rate)
            win_n = max(1, int(0.15 * sample_rate))
            tail = flat[-tail_n:]
            energies = [
                float(np.dot(tail[i:i + win_n], tail[i:i + win_n]))
                for i in range(0, len(tail) - win_n, win_n)
            ]
            split = len(flat) - tail_n + int(np.argmin(energies)) * win_n + win_n // 2
            head, rest = flat[:split], flat[split:]
            self._buf = [head]
            text = self._timed_decode(final=True) if self._heard_speech() else ""
            if not self._heard_speech():
                self.non_speech_dropped += 1
            self._buf = [rest]
            self._buf_s = len(rest) / sample_rate
            self._since_decode_s = 0.0
            self._last_partial = ""
            return [AsrEvent(text=text, is_final=True)] if text else []

        if self._since_decode_s >= self._decode_gap_s and self._heard_speech():
            self._since_decode_s = 0.0
            text = self._timed_decode()
            if text and text != self._last_partial:
                self._last_partial = text
                return [AsrEvent(text=text, is_final=False)]
        return []

