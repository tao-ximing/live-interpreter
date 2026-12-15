"""Servers the interpreter starts die with it - also on a force-kill - and
servers that were already running are never touched. Uses tiny Python
processes as stand-ins for llama-server: no GPU, no network."""
import subprocess
import sys
import textwrap
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from interpreter import bootstrap  # noqa: E402

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="job objects are Windows-only")


def _alive(pid: int) -> bool:
    out = subprocess.run(
        ["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True
    ).stdout
    return str(pid) in out


@windows_only
def test_owned_server_dies_when_owner_is_force_killed(tmp_path):
    # The "interpreter": starts a long-running "server", owns it, reports its pid.
    owner_src = textwrap.dedent(f"""
        import subprocess, sys, time
        sys.path.insert(0, {str(ROOT)!r})
        from interpreter.owned_procs import own
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        print(child.pid, own(child), flush=True)
        time.sleep(60)
    """)
    owner = subprocess.Popen([sys.executable, "-c", owner_src], stdout=subprocess.PIPE, text=True)
    pid, guaranteed = owner.stdout.readline().split()
    pid = int(pid)
    try:
        assert guaranteed == "True"
        assert _alive(pid)
        owner.kill()  # TerminateProcess: no atexit, no finally - like Task Manager
        owner.wait(5)
        deadline = time.monotonic() + 5
        while _alive(pid) and time.monotonic() < deadline:
            time.sleep(0.1)
        assert not _alive(pid), "server outlived the force-killed interpreter"
    finally:
        subprocess.run(["taskkill", "/F", "/PID", str(pid)], capture_output=True)
        owner.kill()


class _Resp:
    ok = True


def test_server_already_answering_elsewhere_is_never_used(monkeypatch):
    # Something healthy on the old fixed ASR port (a benchmark, another app)
    # must not get our audio: we always talk to a server we started ourselves.
    import interpreter.owned_procs as owned

    class Proc:
        def poll(self):
            return None

    started = []
    monkeypatch.setattr("requests.get", lambda *a, **k: _Resp())
    monkeypatch.setattr(bootstrap, "_llm_servers", {})
    monkeypatch.setattr(bootstrap, "find_llama_server", lambda: Path("llama-server.exe"))
    monkeypatch.setattr(bootstrap.subprocess, "Popen", lambda cmd, **k: started.append(cmd) or Proc())
    monkeypatch.setattr(owned, "own", lambda proc: True)
    owned.allow_start()
    url = bootstrap.ensure_server("asr:m", lambda: Path("m.gguf"), Path("p.gguf"), ctx=4096, parallel=2)
    assert len(started) == 1 and "--mmproj" in started[0]
    assert url == f"http://127.0.0.1:{started[0][started[0].index('--port') + 1]}"


def test_server_started_here_is_owned(monkeypatch):
    import interpreter.owned_procs as owned

    class Proc:
        def poll(self):
            return None

    fake_proc, owned_procs, health = Proc(), [], iter([False, False, True])
    monkeypatch.setattr(bootstrap, "_llm_servers", {})
    monkeypatch.setattr(bootstrap, "_healthy", lambda port: next(health))
    monkeypatch.setattr(bootstrap, "find_llama_server", lambda: Path("llama-server.exe"))
    monkeypatch.setattr(bootstrap.subprocess, "Popen", lambda *a, **k: fake_proc)
    monkeypatch.setattr(bootstrap.time, "sleep", lambda s: None)
    monkeypatch.setattr(owned, "own", owned_procs.append)
    owned.allow_start()
    assert bootstrap.ensure_server("m", lambda: Path("m.gguf"), ctx=4096, parallel=2)
    assert owned_procs == [fake_proc]


# -- stop button: servers go when the session stops, not only with the process --

SLEEPER = [sys.executable, "-c", "import time; time.sleep(60)"]


@pytest.fixture
def owned():
    """owned_procs with the start gate open again (and nothing left over) afterwards."""
    import interpreter.owned_procs as mod

    mod.allow_start()
    yield mod
    mod.stop_owned()
    mod.allow_start()


def _wait_dead(pid: int, timeout_s: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while _alive(pid) and time.monotonic() < deadline:
        time.sleep(0.1)
    return not _alive(pid)


@windows_only
def test_stop_owned_kills_server_and_its_model_runner(owned):
    # A server may have children of its own; they must go with it.
    server_src = textwrap.dedent("""
        import subprocess, sys, time
        sys.stdin.readline()  # spawn only once this process is in the job
        runner = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        print(runner.pid, flush=True)
        time.sleep(60)
    """)
    server = subprocess.Popen(
        [sys.executable, "-c", server_src],
        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
    )
    assert owned.own(server) is True
    server.stdin.write("go\n")
    server.stdin.flush()
    runner_pid = int(server.stdout.readline())
    try:
        assert _alive(runner_pid)
        assert owned.stop_owned() is True
        assert server.poll() is not None
        assert _wait_dead(runner_pid), "model runner outlived the stop button"
    finally:
        subprocess.run(["taskkill", "/F", "/PID", str(runner_pid)], capture_output=True)
        server.kill()


def test_stop_owned_leaves_other_servers_alone(owned):
    foreign = subprocess.Popen(SLEEPER)
    mine = subprocess.Popen(SLEEPER)
    try:
        owned.own(mine)
        assert owned.stop_owned() is True
        assert mine.poll() is not None
        assert foreign.poll() is None
    finally:
        foreign.kill()
        mine.kill()


def test_servers_can_be_started_and_stopped_again(owned):
    for _ in range(2):
        owned.allow_start()
        proc = subprocess.Popen(SLEEPER)
        try:
            owned.own(proc)
            assert proc.poll() is None
            assert owned.stop_owned() is True
            assert proc.poll() is not None
        finally:
            proc.kill()


def test_late_worker_cannot_restart_a_server_after_stop(owned, monkeypatch):
    # A worker still in an ASR request when the server goes reconnects through
    # ensure_server; that must not bring the model back.
    import requests

    def refused(*a, **k):
        raise requests.ConnectionError("server stopped")

    started = []
    monkeypatch.setattr("requests.get", refused)
    monkeypatch.setattr(bootstrap, "find_llama_server", lambda: Path("llama-server.exe"))
    monkeypatch.setattr(bootstrap, "model_path", lambda key: Path(f"{key}.gguf"))
    monkeypatch.setattr(bootstrap, "_llm_servers", {})
    monkeypatch.setattr(bootstrap.subprocess, "Popen", lambda *a, **k: started.append(a))
    monkeypatch.setattr(bootstrap.time, "sleep", lambda s: None)
    owned.stop_owned()
    assert bootstrap.ensure_server("asr:m", lambda: Path("m.gguf"), ctx=4096, parallel=2) is None
    assert bootstrap.ensure_llm("m") is None
    assert started == []


def test_server_spawned_while_stopping_is_killed(owned):
    # Popen just before stop_owned(), own() just after it.
    proc = subprocess.Popen(SLEEPER)
    try:
        owned.stop_owned()
        assert owned.own(proc) is False
        assert proc.wait(5) is not None
    finally:
        proc.kill()


@pytest.mark.parametrize("pipeline_fails", [False, True])
def test_gui_stop_releases_servers_after_the_pipeline(owned, monkeypatch, tmp_path, pipeline_fails):
    import queue

    import gui

    order = []

    class Pipeline:
        def stop(self):
            order.append("pipeline")
            if pipeline_fails:
                raise RuntimeError("audio device vanished")

    app = gui.InterpreterGui.__new__(gui.InterpreterGui)
    app.pipeline, app.events = Pipeline(), queue.Queue()
    monkeypatch.setattr(gui, "GUI_ERROR_LOG", tmp_path / "gui-errors.log")
    monkeypatch.setattr(owned, "stop_owned", lambda: order.append("servers") or True)
    app._do_stop()
    assert order == ["pipeline", "servers"]
    assert app.events.get_nowait()[0] == "stopped"  # the button must come back
