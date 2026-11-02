"""Engine and WebSocket server on fakes: no audio device, no ASR model, no network."""
import asyncio
import json
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import websockets  # noqa: E402

from interpreter.asr import AsrEvent  # noqa: E402
from interpreter.audio_capture import AudioChunk  # noqa: E402
from techbridge.backends import ChatResult  # noqa: E402
from techbridge.engine.pipeline import CANDIDATE, RECRUITER, Engine, EngineConfig  # noqa: E402
from techbridge.engine.server import App, serve_app  # noqa: E402
from techbridge.explainer import Explainer  # noqa: E402
from techbridge.kb import ConceptKB  # noqa: E402


@pytest.fixture
def kb(tmp_path):
    card = {"id": "rag", "concept": "RAG", "kind": "term", "aliases": ["RAG"], "related": [], "weak_aliases": [],
            "context": [], "veto": [], "mishearings": {}, "plain_definition": "looks things up", "analogy": "a"}
    p = tmp_path / "c.jsonl"
    p.write_text(json.dumps(card), encoding="utf-8")
    return ConceptKB.load(p)


class FakeCapture:
    chunk_s, sample_rate, device_name = 0.1, 16000, "fake speakers"

    def __init__(self, seqs):
        self._seqs = list(seqs)

    def start(self):
        pass

    def stop(self):
        pass

    def read(self, timeout=0.2):
        if not self._seqs:
            time.sleep(0.01)
            return None
        return AudioChunk(self._seqs.pop(0), time.monotonic(), np.zeros(1600, dtype=np.float32))


class FakeAsr:
    """Emits the scripted (chunk number -> event) finals; records resets."""

    def __init__(self, script):
        self.script, self.n, self.resets = dict(script), 0, 0

    def accept(self, chunk, rate):
        self.n += 1
        ev = self.script.get(self.n)
        return [ev] if ev else []

    def reset(self):
        self.resets += 1


class SlowBackend:
    def __init__(self, delay=0.0):
        self.delay, self.calls = delay, []

    def complete(self, messages, on_delta=None, json_mode=True, max_tokens=None):
        user = messages[1]["content"]
        utterance = user.split("<<<\n")[-1].split("\n>>>")[0] if "<<<" in user else ""
        self.calls.append(utterance)
        time.sleep(self.delay)
        return ChatResult(text=json.dumps({"corrected": utterance, "plain": "The candidate says something.",
                                           "new_terms": [], "relevant_cards": [], "signal": "vague",
                                           "follow_up": "What did you do?", "summary": "**Experience described**"}),
                          ttft_s=0.01, total_s=self.delay, usage={})


def run_engine(kb, script, seqs, backend, enable_mic=False, wait=1.0):
    events, lock = [], threading.Lock()

    def emit(e):
        with lock:
            events.append(e)

    asr = FakeAsr(script)
    eng = Engine(EngineConfig(preview_model=None, enable_mic=enable_mic), Explainer(kb, backend), emit,
                 capture_factory=lambda: FakeCapture(seqs), mic_factory=lambda: FakeCapture([]),
                 asr_factory=lambda name: asr)
    eng.start()
    time.sleep(wait)
    eng.close()
    return events, asr, eng


def test_final_gives_instant_cards_then_an_explanation(kb):
    events, _, _ = run_engine(kb, {2: AsrEvent("I built a RAG bot for support", True)}, range(5), SlowBackend())
    kinds = [e["type"] for e in events if e["type"] in ("final", "cards", "explained")]
    assert kinds == ["final", "cards", "explained"]
    cards = next(e for e in events if e["type"] == "cards")
    assert [c["id"] for c in cards["cards"]] == ["rag"]
    explained = next(e for e in events if e["type"] == "explained")
    assert explained["ids"] == [cards["id"]] and explained["signal"] == "vague"
    assert explained["session_tokens"] == {"prompt": 0, "output": 0}   # fake backend reports no usage


def test_finals_that_pile_up_are_explained_together(kb):
    script = {1: AsrEvent("first part about the RAG bot", True), 2: AsrEvent("second part about the data", True),
              3: AsrEvent("third part about the pipeline", True)}
    backend = SlowBackend(delay=0.3)
    events, _, _ = run_engine(kb, script, range(6), backend, wait=1.5)
    explained = [e for e in events if e["type"] == "explained"]
    assert sum(len(e["ids"]) for e in explained) == 3 and len(explained) < 3   # coalesced
    assert any("second part" in c and "third part" in c for c in backend.calls)


def test_capture_gap_resets_the_asr(kb):
    _, asr, _ = run_engine(kb, {}, [0, 1, 5, 6], SlowBackend(), wait=0.3)
    assert asr.resets == 1


def test_short_finals_are_not_explained_but_kept_as_context(kb):
    events, _, eng = run_engine(kb, {1: AsrEvent("yeah", True)}, range(3), SlowBackend(), wait=0.4)
    assert not [e for e in events if e["type"] == "explained"]
    assert eng.history() == [(CANDIDATE, "yeah")]


def test_small_talk_is_not_explained_unless_it_names_a_term(kb):
    script = {1: AsrEvent("You too.", True), 2: AsrEvent("Thanks, bye now.", True), 3: AsrEvent("We used RAG.", True)}
    backend = SlowBackend()
    run_engine(kb, script, range(5), backend, wait=0.6)
    assert backend.calls == ["We used RAG."]


def test_a_final_cut_mid_sentence_waits_for_its_ending(kb):
    script = {1: AsrEvent("I led the engineering effort on", True), 4: AsrEvent("retrieval and evaluation.", True)}
    backend = SlowBackend()
    events, _, _ = run_engine(kb, script, range(6), backend, wait=0.9)
    assert backend.calls == ["I led the engineering effort on retrieval and evaluation."]
    assert [e["ids"] for e in events if e["type"] == "explained"] == [[1, 2]]


def test_transcript_records_terms_signal_and_question(kb, tmp_path):
    path = tmp_path / "t.txt"
    eng = Engine(EngineConfig(transcript_path=path), Explainer(kb, SlowBackend()), lambda e: None)
    eng.submit_text("I built a RAG bot for support")
    time.sleep(0.5)
    eng.close()
    text = path.read_text(encoding="utf-8")
    assert "plain: The candidate says something." in text and "terms: RAG = looks things up" in text
    assert "signal: vague" in text and "ask: What did you do?" in text and "None" not in text

    from techbridge.engine.pipeline import transcript_lines
    held = transcript_lines({"plain": None, "faithfulness": {"ok": False}})
    assert held == ["    plain: (held back: the rewrite added something the candidate did not say)"]


def test_typed_input_works_without_audio_and_recruiter_lines_are_context(kb):
    events = []
    eng = Engine(EngineConfig(), Explainer(kb, SlowBackend()), events.append)
    eng.submit_text("Tell me about the bot", speaker=RECRUITER)
    eng.submit_text("I built a RAG bot for support")
    time.sleep(0.5)
    eng.close()
    assert [e["type"] for e in events] == ["final", "final", "cards", "explained"]
    assert eng.history()[0] == (RECRUITER, "Tell me about the bot")
    assert eng.summary()["type"] == "summary"


# -- server -------------------------------------------------------------------------------

def test_server_requires_the_token_and_relays_events(kb, tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    async def scenario():
        loop = asyncio.get_running_loop()
        app = App(loop, kb=kb, engine_factory=lambda: Engine(EngineConfig(), Explainer(kb, SlowBackend()),
                                                             app.emit_threadsafe))
        ready: list[str] = []
        task = asyncio.create_task(serve_app(app, "secret-token", 0, ready=ready.append))
        while not ready:
            await asyncio.sleep(0.01)
        port = json.loads(ready[0].split(" ", 1)[1])["port"]
        with pytest.raises(websockets.ConnectionClosed):
            async with websockets.connect(f"ws://127.0.0.1:{port}/?token=wrong") as ws:
                await ws.recv()
        async with websockets.connect(f"ws://127.0.0.1:{port}/?token=secret-token") as ws:
            assert json.loads(await ws.recv())["type"] == "state"
            await ws.send(json.dumps({"cmd": "submit_text", "text": "I built a RAG bot for support"}))
            seen = []
            while "explained" not in seen:
                seen.append(json.loads(await asyncio.wait_for(ws.recv(), 5))["type"])
            await ws.send(json.dumps({"cmd": "set_settings", "backend": "bogus"}))
            assert json.loads(await ws.recv())["type"] == "error"
            await ws.send(json.dumps({"cmd": "feedback", "target": "card:rag", "vote": 1}))
            await ws.send(json.dumps({"cmd": "get_state"}))
            assert json.loads(await ws.recv())["type"] == "state"
        app.reset_engine()
        task.cancel()
        return seen

    seen = asyncio.run(scenario())
    assert [t for t in seen if t != "submitted"] == ["final", "cards", "explained"]
    assert "submitted" in seen
    assert (tmp_path / "TechBridge" / "feedback.jsonl").exists()


def test_explain_worker_survives_an_unexpected_error(kb):
    class Flaky(Explainer):
        calls = 0

        def explain(self, raw, history=()):
            Flaky.calls += 1
            if Flaky.calls == 1:
                raise RuntimeError("boom")
            return super().explain(raw, history)

    events = []
    eng = Engine(EngineConfig(), Flaky(kb, SlowBackend()), events.append)
    eng.submit_text("first turn about the RAG bot")
    time.sleep(0.4)
    eng.submit_text("second turn about the RAG bot")
    time.sleep(0.4)
    eng.close()
    kinds = [e["type"] for e in events]
    assert "error" in kinds and kinds[-1] == "explained"


def test_settings_are_type_checked_and_bad_files_ignored(tmp_path):
    from techbridge.engine.server import coerce_settings
    from techbridge.settings import Settings, load_settings
    assert coerce_settings({"enable_mic": "false"})[1]
    assert coerce_settings({"loopback_device": "3"})[1]
    assert coerce_settings({"loopback_device": True})[1]
    ok, err = coerce_settings({"loopback_device": 3, "enable_mic": False, "job_description": "x" * 50000, "junk": 1})
    assert err is None and ok["loopback_device"] == 3 and len(ok["job_description"]) == 20000 and "junk" not in ok
    for content in ("[]", '{"enable_mic": "yes", "unknown": 1}', "not json"):
        p = tmp_path / "s.json"
        p.write_text(content, encoding="utf-8")
        assert isinstance(load_settings(p), Settings)


def test_start_is_idempotent_and_key_changes_wait_for_stop(kb, tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    starts = []

    async def scenario():
        loop = asyncio.get_running_loop()

        def factory():
            eng = Engine(EngineConfig(preview_model=None, enable_mic=False), Explainer(kb, SlowBackend()),
                         app.emit_threadsafe, capture_factory=lambda: FakeCapture([]),
                         asr_factory=lambda name: FakeAsr({}))
            original = eng._start
            eng._start = lambda: (starts.append(1), time.sleep(0.2), original())
            return eng

        app = App(loop, kb=kb, engine_factory=factory)
        await asyncio.gather(app.handle({"cmd": "start"}), app.handle({"cmd": "start"}))
        refused = await app.handle({"cmd": "set_api_key", "key": "k" * 30})
        await app.handle({"cmd": "stop"})
        app.reset_engine()
        return refused

    refused = asyncio.run(scenario())
    assert len(starts) == 1
    assert refused["type"] == "error" and "Stop listening" in refused["text"]


def test_state_carries_a_masked_key_never_the_key(kb, tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    from techbridge import settings as st
    secret = "AIzaSyExampleExampleExampleExampl3xQk"
    monkeypatch.setattr(st, "_saved_key", lambda: None)
    monkeypatch.setattr(st, "_registry_env", lambda name: None)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", secret)

    async def scenario():
        app = App(asyncio.get_running_loop(), kb=kb, engine_factory=lambda: None)
        return app.state()

    s = asyncio.run(scenario())
    assert s["has_key"] and s["key_source"] == "GEMINI_API_KEY" and s["key_hint"].endswith("3xQk")
    assert secret not in json.dumps(s)


def test_set_local_model_validates_saves_and_reports_the_model(kb, tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    from techbridge import local_llm
    monkeypatch.setattr(local_llm, "MIN_GGUF_BYTES", 16)
    monkeypatch.setattr(local_llm, "_registry_ollama_tag", lambda: None)
    mine = tmp_path / "Better-9B.gguf"
    mine.write_bytes(b"GGUF" + b"\0" * 60)

    async def scenario():
        app = App(asyncio.get_running_loop(), kb=kb, engine_factory=lambda: None)
        bad = await app.handle({"cmd": "set_local_model", "path": str(tmp_path / "x.zip")})
        ok = await app.handle({"cmd": "set_local_model", "path": f'"{mine}"'})
        reloaded = App(asyncio.get_running_loop(), kb=kb, engine_factory=lambda: None).state()
        back = await app.handle({"cmd": "set_local_model", "path": ""})
        return bad, ok, reloaded, back

    try:
        bad, ok, reloaded, back = asyncio.run(scenario())
    finally:
        local_llm.use_gguf(None)
    assert bad["type"] == "error" and ".gguf" in bad["text"]
    assert ok["local_model"]["name"] == "Better-9B" and ok["local_model"]["custom"]
    assert reloaded["local_model"]["file"] == str(mine)             # remembered across restarts
    assert back["local_model"] is None and back["settings"]["local_gguf"] == ""


def test_import_models_command_reports_and_refreshes_state(kb, tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    from techbridge import downloads
    calls = []

    def fake_import(group, source, root=None):
        calls.append((group, Path(source)))
        return downloads.ImportResult(("asr/a.onnx",), ("asr/b.onnx",), ())

    monkeypatch.setattr(downloads, "import_from", fake_import)

    async def scenario():
        app = App(asyncio.get_running_loop(), kb=kb, engine_factory=lambda: None)
        ok = await app.handle({"cmd": "import_models", "group": "speech", "path": r'"C:\models\asr"'})
        bad = await app.handle({"cmd": "import_models", "group": "nope", "path": "x"})
        empty = await app.handle({"cmd": "import_models", "group": "speech", "path": "  "})
        return ok, bad, empty, app._downloading

    ok, bad, empty, busy = asyncio.run(scenario())
    assert calls == [("speech", Path(r"C:\models\asr"))]          # surrounding quotes from "Copy as path" removed
    assert ok["type"] == "imported" and ok["missing"] == ["asr/b.onnx"] and not busy
    assert bad["type"] == "error" and empty["type"] == "error"
