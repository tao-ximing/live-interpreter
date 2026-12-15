"""ASR events, the engine factory, and the sherpa-onnx streaming engine (the preview line)."""
from dataclasses import dataclass

import numpy as np
import sherpa_onnx

from .config import AsrConfig


@dataclass(frozen=True)
class AsrEvent:
    text: str
    is_final: bool


LOOP_MIN_UNITS = 20       # shorter text is never called a loop ("No, no, no.")
LOOP_MAX_DISTINCT = 0.25  # share of distinct words (characters, for Chinese)


def looks_like_loop(text: str) -> bool:
    """A decoder stuck repeating itself: many words, few of them different.
    Seen live: 320 words with only 4 distinct ones. Normal speech, even a
    rambling one, stays far above a quarter of distinct words."""
    words = text.lower().split()
    units = words if len(words) >= 3 else [c for c in text if not c.isspace()]
    return len(units) >= LOOP_MIN_UNITS and len(set(units)) <= len(units) * LOOP_MAX_DISTINCT


def create_asr(cfg: AsrConfig):
    """Factory: one of the engines in config.EN_ASR_MODELS."""
    if cfg.kind == "offline_transducer":
        from .asr_semi import SemiStreamingAsr  # avoid import cycle

        return SemiStreamingAsr(cfg)
    if cfg.kind == "confucius":
        from .asr_confucius import ConfuciusAsr

        return ConfuciusAsr(cfg)
    if cfg.kind == "transcribe_cpp":
        from .asr_transcribe import TranscribeCppAsr

        return TranscribeCppAsr(cfg)
    if cfg.kind == "nemo_transducer":
        return StreamingAsr(cfg)
    raise ValueError(f"unknown ASR engine kind {cfg.kind!r}")


class StreamingAsr:
    """Feed audio chunks in, get partial/final transcript events out."""

    def __init__(self, cfg: AsrConfig):
        self._cfg = cfg
        common = dict(
            tokens=cfg.tokens,
            num_threads=cfg.num_threads,
            sample_rate=cfg.sample_rate,
            feature_dim=80,
            enable_endpoint_detection=True,
            rule1_min_trailing_silence=cfg.rule1_min_trailing_silence,
            rule2_min_trailing_silence=cfg.rule2_min_trailing_silence,
            rule3_min_utterance_length=cfg.rule3_min_utterance_length,
        )
        self._recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
            encoder=cfg.encoder, decoder=cfg.decoder, joiner=cfg.joiner,
            model_type="nemo_transducer", **common,
        )
        self._stream = self._recognizer.create_stream()
        self._last_partial = ""

    def reset(self) -> None:
        """Discard the utterance in progress (after a gap in the audio)."""
        self._stream = self._recognizer.create_stream()
        self._last_partial = ""

    def accept(self, samples: np.ndarray, sample_rate: int) -> list[AsrEvent]:
        """Feed one chunk; returns zero or more transcript events."""
        events: list[AsrEvent] = []
        self._stream.accept_waveform(sample_rate, samples)
        while self._recognizer.is_ready(self._stream):
            self._recognizer.decode_stream(self._stream)

        text = self._recognizer.get_result(self._stream).strip()
        if self._recognizer.is_endpoint(self._stream):
            # Only reset when something was decoded. Resetting an empty stream
            # (rule1 fires every 2.4s during silence) discards buffered but
            # not-yet-decoded leading speech — the first seconds after silence
            # would be lost.
            if text:
                events.append(AsrEvent(text=text, is_final=True))
                self._recognizer.reset(self._stream)
                self._last_partial = ""
        elif text and text != self._last_partial:
            events.append(AsrEvent(text=text, is_final=False))
            self._last_partial = text
        return events
