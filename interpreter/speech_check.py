"""Is there a human voice in this utterance? (Silero VAD, CPU)

The finals engines invent text when they are handed something that is not
speech: Confucius answers breathing, keyboard clicks and headset hiss with
the same sentence, "The first two were the first two to be released." (25
times in the meeting logs since 2026-11-05, both lanes). The energy endpoint
can't tell a voice from a loud noise, so every chunk also goes through Silero,
and an utterance is decoded only once Silero has heard speech in it.

Silero v5, threshold 0.5 (2026-12-15, 320 human-transcribed ESB clips: 314 heard,
the 6 missed are 0.6-1.8 s backchannels; every noise clip rejected, keyboard
clicks included, which v4 let through).

Fails open: without the model file the lane runs on the energy endpoint alone,
and `SpeechCheck.load()` says why.
"""
import numpy as np

VAD_KEY = "silero-vad"
VAD_FILE = "silero_vad_v5.onnx"
VAD_RATE = 16000
THRESHOLD = 0.5            # Silero's speech probability cut
MIN_SPEECH_S = 0.25        # that much voice before it counts as speech
MIN_SILENCE_S = 0.25
BUFFER_S = 30.0


def to_vad_rate(samples: np.ndarray, rate: int) -> np.ndarray:
    if rate == VAD_RATE or samples.size == 0:
        return samples.astype(np.float32, copy=False)
    if rate % VAD_RATE == 0:  # 48 kHz: average each group of three
        k = rate // VAD_RATE
        n = len(samples) - len(samples) % k
        return samples[:n].reshape(-1, k).mean(axis=1).astype(np.float32)
    n = int(len(samples) * VAD_RATE / rate)
    return np.interp(np.linspace(0, len(samples), n, endpoint=False),
                     np.arange(len(samples)), samples).astype(np.float32)


class SpeechCheck:
    """Feed every chunk of a lane; `heard` is True once the current utterance
    contained speech, until `new_utterance()`."""

    def __init__(self, model: str):
        import sherpa_onnx

        cfg = sherpa_onnx.VadModelConfig()
        cfg.silero_vad.model = model
        cfg.silero_vad.threshold = THRESHOLD
        cfg.silero_vad.min_speech_duration = MIN_SPEECH_S
        cfg.silero_vad.min_silence_duration = MIN_SILENCE_S
        cfg.sample_rate = VAD_RATE
        cfg.num_threads = 1
        self._vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=BUFFER_S)
        self.heard = False

    @classmethod
    def load(cls) -> "tuple[SpeechCheck | None, str | None]":
        """(check, None), or (None, why it is unavailable)."""
        from .bootstrap import model_path

        try:
            path = model_path(VAD_KEY)
            if path.is_dir():  # the project-local fallback that setup.ps1 fills
                path = path / VAD_FILE
            if not path.is_file():
                return None, f"没有人声检测模型 {path}"
            return cls(str(path)), None
        except Exception as e:  # noqa: BLE001 - the lane still works without it
            return None, f"人声检测模型加载失败: {e}"

    def accept(self, samples: np.ndarray, rate: int) -> None:
        self._vad.accept_waveform(to_vad_rate(samples, rate))
        if self._vad.is_speech_detected():
            self.heard = True
        while not self._vad.empty():  # finished segments: only the flag matters here
            self.heard = True
            self._vad.pop()

    def new_utterance(self) -> None:
        self.heard = self._vad.is_speech_detected()  # speech running on into the next one
