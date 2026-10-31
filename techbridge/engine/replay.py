"""WAV replay with the LoopbackCapture interface, for tests and demos without speakers.

Nothing is played: the file's samples are fed to the engine in real time (or faster), so an
end-to-end run never makes a sound and never touches the audio devices.
"""
from __future__ import annotations

import threading
import time
import wave
from pathlib import Path

import numpy as np

from interpreter.audio_capture import AudioChunk, ChunkQueue


def read_wav(path: Path) -> tuple[np.ndarray, int]:
    """Mono float32 samples and the sample rate of a PCM WAV."""
    with wave.open(str(path), "rb") as w:
        rate, channels, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        raw = w.readframes(w.getnframes())
    dtype = {1: np.uint8, 2: np.int16, 4: np.int32}[width]
    samples = np.frombuffer(raw, dtype=dtype).astype(np.float32)
    if width == 1:
        samples = (samples - 128.0) / 128.0
    else:
        samples /= float(np.iinfo(dtype).max)
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return samples, rate


class FileCapture:
    """Feeds a WAV as 100 ms chunks. speed=1.0 is real time; speed=0 means as fast as consumed."""

    def __init__(self, path: Path, speed: float = 1.0, chunk_ms: int = 100, tail_silence_s: float = 3.0):
        samples, self.sample_rate = read_wav(path)
        pad = np.zeros(int(self.sample_rate * tail_silence_s), dtype=np.float32)
        self._samples = np.concatenate([samples, pad])
        self._step = int(self.sample_rate * chunk_ms / 1000)
        self._speed = speed
        self._chunks = ChunkQueue(chunk_ms / 1000.0, queue_s=3600.0 if speed == 0 else 3.0)
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.done = threading.Event()
        self.device_name = f"replay:{path.name}"

    @property
    def chunk_s(self) -> float:
        return self._chunks.chunk_s

    def start(self) -> None:
        self._thread = threading.Thread(target=self._feed, daemon=True)
        self._thread.start()

    def _feed(self) -> None:
        t0 = time.monotonic()
        for i, start in enumerate(range(0, len(self._samples), self._step)):
            if self._stop.is_set():
                break
            if self._speed > 0:
                delay = t0 + i * self.chunk_s / self._speed - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
            self._chunks.push(self._samples[start:start + self._step])
        self.done.set()

    def read(self, timeout: float = 0.2) -> AudioChunk | None:
        return self._chunks.pop(timeout)

    def stop(self) -> None:
        self._stop.set()
