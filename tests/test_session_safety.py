"""Start/stop safety and the diagnostics added on top of the pipeline:
late workers from an earlier session, servers that never come up, a start()
that fails half-way, the stop deadline, ASR retries and loops, the idle stop,
and the interview history. Fakes only: no audio device, no model, no server."""
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from interpreter import asr_confucius as ac  # noqa: E402
from interpreter import bootstrap, llm, owned_procs  # noqa: E402
from interpreter import pipeline as pl  # noqa: E402
from interpreter.asr import AsrEvent, looks_like_loop  # noqa: E402
from interpreter.config import AppConfig, AsrConfig, InterviewConfig, TranslatorConfig  # noqa: E402
from interpreter.interview import InterviewAnswerer  # noqa: E402
from interpreter.meeting_log import fmt_answer  # noqa: E402

CFG = AppConfig(meeting_log_dir="", enable_assistant=False, enable_interview=False,
                enable_tts=False, enable_mic=False)


class Proc:
    def __init__(self):
        self.code = None

    def poll(self):
        return self.code

    def terminate(self):
        self.code = 1


@pytest.fixture
def servers(monkeypatch):
    """Fake llama-server launches; each entry is the started process."""
    started = []

    def popen(cmd, **kw):
        started.append(Proc())
        return started[-1]

    monkeypatch.setattr(bootstrap, "_llm_servers", {})
    monkeypatch.setattr(bootstrap, "find_llama_server", lambda: Path("llama-server.exe"))
    monkeypatch.setattr(bootstrap.subprocess, "Popen", popen)
    monkeypatch.setattr(bootstrap.time, "sleep", lambda s: None)
    monkeypatch.setattr(bootstrap, "_healthy", lambda port: True)
    monkeypatch.setattr(owned_procs, "own", lambda proc: True)
    owned_procs.allow_start()
    yield started
    owned_procs.allow_start()


def _ensure(gen=None):
    return bootstrap.ensure_server("asr:m", lambda: Path("m.gguf"), ctx=4096, parallel=2, gen=gen)


# -- servers -------------------------------------------------------------------

def test_client_from_an_earlier_session_cannot_start_a_server(servers):
    old = owned_procs.generation()
    owned_procs.stop_owned()
    owned_procs.allow_start()  # the next session has started
    assert _ensure(gen=old) is None
    assert servers == []
    assert _ensure(gen=owned_procs.generation())
    assert len(servers) == 1


def test_server_that_never_comes_up_is_killed_and_forgotten(servers, monkeypatch):
    clock = iter(range(0, 10_000, 30))
    monkeypatch.setattr(bootstrap.time, "monotonic", lambda: next(clock))
    monkeypatch.setattr(bootstrap, "_healthy", lambda port: False)
    assert _ensure() is None
    assert servers[0].code == 1          # terminated, not left loading
    assert bootstrap._llm_servers == {}  # the next call starts afresh
    monkeypatch.setattr(bootstrap, "_healthy", lambda port: True)
    assert _ensure()
    assert len(servers) == 2


def test_concurrent_callers_share_one_load(servers, monkeypatch):
    gate = threading.Event()
    monkeypatch.setattr(bootstrap, "_healthy", lambda port: gate.wait(5))
    urls = []
    threads = [threading.Thread(target=lambda: urls.append(_ensure())) for _ in range(2)]
    for t in threads:
        t.start()
    time.sleep(0.1)
    gate.set()
    for t in threads:
        t.join(5)
    assert len(servers) == 1 and len(set(urls)) == 1 and urls[0]


def test_llm_client_from_an_earlier_session_is_refused(monkeypatch):
    calls = []
    monkeypatch.setattr(llm, "ensure_llm", lambda key: calls.append(key) or "http://127.0.0.1:1")
    owned_procs.allow_start()
    old = llm.LocalLlm("m")
    owned_procs.stop_owned()
    owned_procs.allow_start()
    with pytest.raises(llm.LlmError):
        old._connect()
    assert calls == []
    assert llm.LocalLlm("m")._connect() == "http://127.0.0.1:1"


# -- ASR requests ---------------------------------------------------------------

class Reply:
    ok = True

    def raise_for_status(self):
        pass

    def json(self):
        return {"choices": [{"message": {"content": "language English<asr_text> hello"}}]}


@pytest.fixture
def asr(monkeypatch):
    monkeypatch.setattr(ac.ConfuciusAsr, "_load", lambda self: None)
    eng = ac.ConfuciusAsr(AsrConfig(kind="confucius"))
    eng._base, eng.request_errors, eng.posts = "http://127.0.0.1:1", 0, []
    eng.reconnects = []
    monkeypatch.setattr(eng, "_connect", lambda: eng.reconnects.append(1) or True)
    return eng


def _post_with(eng, monkeypatch, *outcomes):
    outcomes = list(outcomes)

    class Session:
        def post(self, url, json, timeout):
            eng.posts.append(timeout)
            out = outcomes.pop(0)
            if isinstance(out, Exception):
                raise out
            return out

    eng._session = Session()


def test_asr_timeout_is_not_retried(asr, monkeypatch):
    _post_with(asr, monkeypatch, requests.Timeout("busy"))
    audio = np.zeros(1600, dtype=np.float32)
    assert asr._request(audio, 16000, "P", 12) == "P"  # nothing new
    assert len(asr.posts) == 1 and asr.reconnects == [] and asr.request_errors == 1
    assert asr.posts[0] == ac.REQUEST_TIMEOUT_S


def test_asr_lost_connection_reconnects_once(asr, monkeypatch):
    _post_with(asr, monkeypatch, requests.ConnectionError("gone"), Reply())
    assert asr._request(np.zeros(1600, dtype=np.float32), 16000, "P", 12).endswith("hello")
    assert asr.reconnects == [1] and asr.request_errors == 0


def test_slow_partial_decodes_space_out_for_every_engine(monkeypatch):
    # ConfuciusAsr overrides _decode(); the throttle must still apply to it.
    monkeypatch.setattr(ac.ConfuciusAsr, "_load", lambda self: None)
    eng = ac.ConfuciusAsr(AsrConfig(kind="confucius"))
    eng._rate = 16000
    clock = iter([0.0, 2.0])
    monkeypatch.setattr(ac.SemiStreamingAsr._timed_decode.__globals__["time"], "monotonic", lambda: next(clock))
    monkeypatch.setattr(eng, "_decode", lambda final=False: "text")
    eng._timed_decode()
    assert eng._decode_gap_s == pytest.approx(3.0)


@pytest.mark.parametrize("text,loop", [
    ("the " * 80 + "uh huh uh huh", True),
    ("我们" * 30, True),
    ("No, no, no.", False),
    ("Can you walk me through how you would handle a production incident where the "
     "database is down and the customer is calling you every five minutes?", False),
    ("好的，那我们先从你最近的一个项目开始聊吧，你主要负责哪一部分？", False),
])
def test_loop_detection(text, loop):
    assert looks_like_loop(text) is loop


# -- pipeline --------------------------------------------------------------------

class FakeCapture:
    sample_rate, chunk_s, device_name = 16000, 0.1, "fake"

    def __init__(self, *a, fail_start=False, **k):
        self.fail_start, self.stopped = fail_start, False
        self.suppress = threading.Event()

    def start(self):
        if self.fail_start:
            raise OSError("device busy")

    def stop(self):
        self.stopped = True

    def read(self, timeout=0.2):
        time.sleep(0.01)
        return None


class FakeInterp:
    out_of_order = 0

    def __init__(self, cfg):
        pass

    def warm_up(self):
        pass


class SilentAsr:
    def accept(self, samples, rate):
        return []

    def reset(self):
        pass


class Fakes:
    def __init__(self):
        self.captures, self.fail_start = [], False

    def capture(self, *a, **k):
        self.captures.append(FakeCapture(fail_start=self.fail_start))
        return self.captures[-1]


@pytest.fixture
def fakes(monkeypatch):
    made = Fakes()
    monkeypatch.setattr(pl, "LoopbackCapture", made.capture)
    monkeypatch.setattr(pl, "KeepAliveOutput", lambda name: FakeCapture())
    monkeypatch.setattr(pl, "DialogueInterpreter", FakeInterp)
    monkeypatch.setattr(pl, "create_asr", lambda cfg: SilentAsr())
    return made


def test_failed_start_undoes_itself(fakes):
    fakes.fail_start = True
    p = pl.InterpreterPipeline(CFG)
    with pytest.raises(OSError):
        p.start()
    assert fakes.captures[0].stopped
    assert not p.running and p._session is None and p._threads == []


def test_console_pipeline_runs_no_speculative_workers(fakes):
    p = pl.InterpreterPipeline(CFG, speculative=False)
    p.start()
    try:
        names = {t._args[1].__name__ for t in p._threads}
        assert "_speculative_worker" not in names and "_asr_loop" in names
    finally:
        p.stop()
    p = pl.InterpreterPipeline(CFG)
    p.start()
    try:
        assert "_speculative_worker" in {t._args[1].__name__ for t in p._threads}
    finally:
        p.stop()


def test_stop_waits_once_for_all_workers(fakes, monkeypatch):
    monkeypatch.setattr(pl, "STOP_JOIN_S", 0.3)
    p = pl.InterpreterPipeline(CFG)
    p.start()
    stuck = [threading.Thread(target=time.sleep, args=(2,), daemon=True) for _ in range(3)]
    for t in stuck:
        t.start()
    p._threads = p._threads + stuck
    t0 = time.monotonic()
    p.stop()
    assert time.monotonic() - t0 < 0.8  # not 3 x 0.3 s


def test_idle_other_side_triggers_one_idle_event(monkeypatch):
    monkeypatch.setattr(pl, "IDLE_CHECK_S", 0.01)
    idle = []
    p = pl.InterpreterPipeline(AppConfig(meeting_log_dir="", idle_stop_min=0.001), on_idle=idle.append)
    sess = pl._Session(1, threading.Event())
    p._session, p._last_other = sess, time.monotonic()
    worker = threading.Thread(target=p._run, args=(sess, p._idle_watchdog))
    worker.start()
    worker.join(2)
    assert len(idle) == 1 and idle[0] >= 0.06


def test_looping_final_is_dropped_and_not_translated():
    finals, status = [], []
    p = pl.InterpreterPipeline(CFG, on_final=lambda *a: finals.append(a), on_status=status.append)
    sess = pl._Session(1, threading.Event())
    p._session = sess

    class LoopAsr(SilentAsr):
        calls = 0

        def accept(self, samples, rate):
            self.calls += 1
            if self.calls > 1:
                sess.stop.set()
                return []
            return [AsrEvent("go " * 60, True), AsrEvent("A real sentence.", True)]

    class Capture(FakeCapture):
        def read(self, timeout=0.2):
            return None

    p._asr, p._fast_asr, p._aec, p._capture = LoopAsr(), None, None, Capture()
    p._segments, p._assist_q, p._interview_q = queue.Queue(), None, None
    p._run(sess, p._asr_loop)
    assert [f[0] for f in finals] == ["A real sentence."]
    assert any("复读" in s for s in status)


# -- interview history -----------------------------------------------------------

class Direct:
    def __init__(self):
        self.histories = []

    def answer(self, question, history, on_text=None):
        from ekb.runtime.direct_common import DirectResult

        self.histories.append([(t.question, t.answer) for t in history])
        return DirectResult(answer=f"suggested for: {question}", notes="", ttft=0.1, seconds=0.2, model="fake")


def test_history_holds_what_i_actually_said():
    a = InterviewAnswerer(InterviewConfig(), TranslatorConfig())
    a._direct = direct = Direct()
    a._ready.set()
    q1 = "What would you do first if you joined the team?"
    q2 = "How would you measure whether that worked out?"
    assert a.handle(q1, already_judged=True) is not None
    a.record_own("I would talk to the people on call first.")
    assert a.handle(q2, already_judged=True) is not None
    assert direct.histories[1] == [(q1, "I would talk to the people on call first.")]
    a.handle("And then what would you change after that first month?", already_judged=True)
    assert direct.histories[2][-1] == (q2, f"suggested for: {q2}")  # mic heard nothing: the suggestion


def test_answer_is_logged():
    class Reply:
        question, answer, notes, model, ttft, seconds = "Q?", "line 1\nline 2", "注意", "m", 0.8, 2.1

    tag, text = fmt_answer(Reply())
    assert tag == "面试" and "问: Q?" in text and "答: line 1\nline 2" in text and "首词 0.8s" in text
