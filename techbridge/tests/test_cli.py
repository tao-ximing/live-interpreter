"""The CLI against a real engine server on fakes: no audio, no model, no network."""
import asyncio
import json
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from techbridge import cli, client  # noqa: E402
from techbridge.engine.pipeline import Engine, EngineConfig  # noqa: E402
from techbridge.engine.server import App, discovery_path, serve_app  # noqa: E402
from techbridge.explainer import Explainer  # noqa: E402
from techbridge.tests.test_engine import SlowBackend, kb  # noqa: E402, F401 - fixture


@pytest.fixture
def running_app(kb, tmp_path, monkeypatch):  # noqa: F811
    """An engine server in a background loop, discoverable like the app's."""
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    loop = asyncio.new_event_loop()
    ready: list[str] = []
    holder: dict = {}

    def run():
        asyncio.set_event_loop(loop)
        app = App(loop, kb=kb, engine_factory=lambda: Engine(EngineConfig(), Explainer(kb, SlowBackend()),
                                                             app.emit_threadsafe))
        holder["app"] = app
        holder["task"] = loop.create_task(serve_app(app, "tok", 0, ready=ready.append))
        try:
            loop.run_forever()
        finally:
            loop.close()

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    while not ready:
        threading.Event().wait(0.01)
    info = json.loads(ready[0].split(" ", 1)[1])
    discovery_path().parent.mkdir(parents=True, exist_ok=True)
    discovery_path().write_text(json.dumps({**info, "pid": 1}), encoding="utf-8")
    yield holder
    holder["app"].reset_engine()

    async def shut():                    # let the server close before the loop stops
        holder["task"].cancel()
        await asyncio.gather(holder["task"], return_exceptions=True)

    asyncio.run_coroutine_threadsafe(shut(), loop).result(5)
    loop.call_soon_threadsafe(loop.stop)
    thread.join(5)


def run_cli(capsys, *argv) -> tuple[int, list[dict]]:
    code = cli.main(list(argv))
    lines = [json.loads(ln) for ln in capsys.readouterr().out.splitlines() if ln.strip()]
    return code, lines


def test_status_attaches_to_the_running_app(running_app, capsys):
    code, lines = run_cli(capsys, "status")
    assert code == 0
    assert lines[-1]["type"] == "state" and lines[-1]["engine"] == "app"


def test_explain_waits_for_the_explanation_and_can_summarise(running_app, capsys):
    code, lines = run_cli(capsys, "explain", "--summary", "I built a RAG bot for support")
    assert code == 0
    explained, summary = lines
    assert explained["type"] == "explained" and explained["plain"] == "The candidate says something."
    assert [c["concept"] for c in explained["instant_cards"]] == ["RAG"]
    assert summary["type"] == "summary" and "Experience described" in summary["markdown"]


def test_short_and_recruiter_lines_are_reported_as_skipped(running_app, capsys):
    code, lines = run_cli(capsys, "explain", "ok")
    assert code == 0 and lines[0]["type"] == "skipped" and "too short" in lines[0]["reason"]
    code, lines = run_cli(capsys, "explain", "--speaker", "recruiter", "Tell me about the bot")
    assert code == 0 and lines[0]["type"] == "skipped" and "recruiter" in lines[0]["reason"]


def test_engine_errors_and_bad_input_have_their_own_exit_codes(running_app, capsys):
    code, lines = run_cli(capsys, "send", '{"cmd": "nope"}', "--wait", "state")
    assert code == cli.ENGINE_ERROR and "unknown command" in lines[0]["text"]
    code, lines = run_cli(capsys, "set")
    assert code == cli.USAGE
    code, lines = run_cli(capsys, "send", "not json")
    assert code == cli.USAGE


def test_set_saves_the_job_description_and_the_window_follows(running_app, capsys, tmp_path):
    jd = tmp_path / "jd.txt"
    jd.write_text("Senior data engineer, Kafka", encoding="utf-8")
    window = client.EngineClient.attach()          # stands in for the app's window
    try:
        code, lines = run_cli(capsys, "set", "--jd-file", str(jd), "--transcript", "off")
        assert code == 0
        assert lines[0]["settings"]["job_description"] == "Senior data engineer, Kafka"
        pushed = window.recv(5)
        assert pushed["type"] == "state" and pushed["settings"]["save_transcript"] is False
    finally:
        window.close()


def test_app_only_commands_need_the_app(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    code, lines = run_cli(capsys, "--engine", "app", "status")
    assert code == cli.NO_ENGINE and "not running" in lines[0]["text"]
    code, lines = run_cli(capsys, "--engine", "private", "start")
    assert code == cli.USAGE


def test_docs_prints_the_guide_without_an_engine(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))      # no app, and no private engine is started
    assert cli.main(["docs"]) == cli.OK
    assert capsys.readouterr().out.startswith("# TechBridge CLI")


def test_a_stale_discovery_file_is_ignored(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    discovery_path().parent.mkdir(parents=True)
    discovery_path().write_text(json.dumps({"port": 1, "token": "x", "pid": 1}), encoding="utf-8")
    assert client.EngineClient.attach() is None
    discovery_path().write_text("{broken", encoding="utf-8")
    assert client.read_discovery() is None
