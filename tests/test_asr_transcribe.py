"""transcribe.cpp engine in a worker process: both lanes share one worker, the
last close ends it (Stop must give the GPU memory back), a recognizer of a
stopped session decodes nothing and cannot start a worker, a crashed worker is
restarted once, a hung one is ended, a looping truncated output is dropped.
The real worker process and protocol run; only the native library is a fake
(a transcribe_cpp module put first on the worker's PYTHONPATH)."""
import sys
import textwrap
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from interpreter import asr_transcribe as at  # noqa: E402
from interpreter import owned_procs  # noqa: E402
from interpreter.asr import create_asr  # noqa: E402
from interpreter.config import EN_ASR_MODELS  # noqa: E402

FAKE = textwrap.dedent('''
    import os, time, types

    class OutputTruncated(Exception):
        def __init__(self, text):
            super().__init__("truncated")
            self.partial_result = types.SimpleNamespace(text=text)

    errors = types.SimpleNamespace(OutputTruncated=OutputTruncated)

    class Session:
        def run(self, audio, language):
            n = len(audio)
            if n == 1600:
                raise OutputTruncated("the, " * 40)
            if n == 3200:
                raise OutputTruncated("a long but real sentence that ran over")
            if n == 4800:
                os._exit(3)
            if n == 6400:
                time.sleep(5)
            return types.SimpleNamespace(text=f" heard {n} {language} ")

        def close(self):
            pass

    class Model:
        def __init__(self, path):
            if "broken" in path:
                raise RuntimeError("bad file")
            with open(os.environ["FAKE_TC_LOG"], "a") as f:
                f.write(f"load {os.getpid()}\\n")

        def session(self):
            return Session()

        def close(self):
            pass
''')


@pytest.fixture
def fake(tmp_path, monkeypatch):
    (tmp_path / "transcribe_cpp.py").write_text(FAKE, encoding="utf-8")
    log = tmp_path / "loads.txt"
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setenv("FAKE_TC_LOG", str(log))
    monkeypatch.setattr(at, "model_path", lambda key: tmp_path / f"{key}.gguf")
    owned_procs.allow_start()
    yield log
    for path in at.loaded_models():
        at._models.pop(path)[0].close()
    owned_procs.stop_owned()
    owned_procs.allow_start()


def loads(log: Path) -> int:
    return len(log.read_text().splitlines()) if log.exists() else 0


def decode(asr, n: int, rate: int = 16000) -> str:
    return asr._decode_samples(np.zeros(n, np.float32), rate)


def test_lanes_share_one_worker_that_resamples_and_forces_english(fake):
    cfg = EN_ASR_MODELS["cohere-2b"]
    system, mic = create_asr(cfg), create_asr(cfg)
    assert isinstance(system, at.TranscribeCppAsr) and loads(fake) == 1
    assert decode(system, 48000, rate=48000) == "heard 16000 en"
    assert decode(mic, 8000) == "heard 8000 en"
    system.close()
    mic.close()


def test_last_close_ends_the_worker(fake):
    cfg = EN_ASR_MODELS["cohere-2b"]
    system, mic = create_asr(cfg), create_asr(cfg)
    worker = at._worker(system._path)
    system.close()
    assert worker.alive()
    mic.close()
    worker.proc.wait(timeout=5)
    assert at.loaded_models() == []
    mic.close()  # twice is harmless


def test_closed_recognizer_decodes_nothing(fake):
    asr = create_asr(EN_ASR_MODELS["cohere-2b"])
    asr.close()
    assert decode(asr, 16000) == ""


def test_truncated_output_keeps_real_text_and_drops_a_loop(fake):
    asr = create_asr(EN_ASR_MODELS["cohere-2b"])
    assert decode(asr, 3200) == "a long but real sentence that ran over"
    assert decode(asr, 1600) == ""
    asr.close()


def test_crashed_worker_is_restarted_once(fake):
    asr = create_asr(EN_ASR_MODELS["cohere-2b"])
    first = at._worker(asr._path)
    assert decode(asr, 4800) == ""  # crashes, restarts, the retry crashes the new one too
    assert loads(fake) == 2 and not first.alive()
    assert decode(asr, 8000) == "heard 8000 en"  # the next call starts a fresh worker
    asr.close()


def test_hung_worker_is_ended(fake, monkeypatch):
    monkeypatch.setattr(at, "REQUEST_TIMEOUT_S", 1.0)
    asr = create_asr(EN_ASR_MODELS["cohere-2b"])
    first = at._worker(asr._path)
    t0 = time.monotonic()
    assert decode(asr, 6400) == ""
    assert time.monotonic() - t0 < 2.5 and asr.request_errors == 1
    first.proc.wait(timeout=5)  # ended at once, so a late reply can't answer the next request
    assert decode(asr, 8000) == "heard 8000 en"  # not retried; the next call starts a fresh worker
    asr.close()


def test_load_failure_is_reported_and_leaves_nothing(fake, monkeypatch):
    monkeypatch.setattr(at, "model_path", lambda key: Path("C:/store/broken.gguf"))
    with pytest.raises(at.WorkerError, match="bad file"):
        create_asr(EN_ASR_MODELS["cohere-2b"])
    assert at.loaded_models() == []


def test_stopped_session_cannot_start_or_restart_a_worker(fake):
    asr = create_asr(EN_ASR_MODELS["cohere-2b"])
    owned_procs.stop_owned()  # GUI Stop: the worker is ended with the servers
    assert decode(asr, 8000) == ""  # dead worker, restart refused
    with pytest.raises(at.WorkerError):
        create_asr(EN_ASR_MODELS["cohere-2b"])
    asr.close()
