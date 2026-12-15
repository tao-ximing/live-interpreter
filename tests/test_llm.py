"""Local LLM client and its llama-server: no GPU, no model, no network."""
import sys
from pathlib import Path

import pytest
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from interpreter import bootstrap, llm, owned_procs  # noqa: E402


class Reply:
    def __init__(self, content="hi", finish="stop", status=200):
        self.status_code, self.ok, self.text = status, status == 200, "server says no"
        self._json = {"choices": [{"finish_reason": finish, "message": {"content": content}}]}

    def json(self):
        return self._json


@pytest.fixture
def client(monkeypatch):
    """A LocalLlm whose replies come from `client.replies`; requests land in `client.sent`."""
    connects = []
    monkeypatch.setattr(llm, "ensure_llm", lambda key: connects.append(key) or f"http://127.0.0.1:{len(connects)}")
    c = llm.LocalLlm("some-key")
    c.sent, c.replies, c.connects = [], [], connects

    def post(url, json, timeout):
        c.sent.append((url, json, timeout))
        reply = c.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    monkeypatch.setattr(c._session, "post", post)
    return c


def ask(c, **kw):
    return c.chat([{"role": "user", "content": "x"}], **{"max_tokens": 50, "temperature": 0.2, "timeout_s": 9, **kw})


def test_every_request_is_capped_and_thinking_is_off(client):
    client.replies = [Reply("<think>hmm</think> 你好 ")]
    assert ask(client, json_mode=True) == "你好"
    url, body, timeout = client.sent[0]
    assert url == "http://127.0.0.1:1/v1/chat/completions" and timeout == 9
    assert body["max_tokens"] == 50 and body["response_format"] == {"type": "json_object"}
    assert body["chat_template_kwargs"] == {"enable_thinking": False}


def test_cut_off_answer_is_an_error_unless_allowed(client):
    client.replies = [Reply("on and on", "length"), Reply("YES", "length")]
    with pytest.raises(llm.LlmError, match="50 tokens"):
        ask(client)
    assert ask(client, allow_cut=True) == "YES"


def test_http_error_reports_the_reason(client):
    client.replies = [Reply(status=400)]
    with pytest.raises(llm.LlmError, match="HTTP 400: server says no"):
        ask(client)


def test_dead_server_is_restarted_once(client):
    client.replies = [Reply("one"), requests.ConnectionError("gone"), Reply("two")]
    assert ask(client) == "one"
    assert ask(client) == "two"
    assert client.connects == ["some-key"] * 2
    assert client.sent[-1][0].startswith("http://127.0.0.1:2/")  # its new port


def test_timeout_is_not_retried(client):
    client.replies = [requests.ReadTimeout("slow")]
    with pytest.raises(requests.ReadTimeout):
        ask(client)
    assert len(client.sent) == 1


def test_unavailable_server_raises_but_not_during_warm_up(monkeypatch):
    monkeypatch.setattr(llm, "ensure_llm", lambda key: None)
    c = llm.LocalLlm("some-key")
    c.warm_up()
    with pytest.raises(llm.LlmError, match="some-key"):
        ask(c)


# -- ensure_llm: one private server per model ---------------------------------


class FakeProc:
    def __init__(self):
        self.code = None

    def poll(self):
        return self.code

    def wait(self, timeout=None):
        return self.code or 0

    def terminate(self):
        self.code = 1


@pytest.fixture
def servers(monkeypatch):
    """Fake llama-server launches; each entry is (command, process)."""
    started = []

    def popen(cmd, **kw):
        started.append((cmd, FakeProc()))
        return started[-1][1]

    monkeypatch.setattr(bootstrap, "_llm_servers", {})
    monkeypatch.setattr(bootstrap, "model_path", lambda key: Path(f"{key}.gguf"))
    monkeypatch.setattr(bootstrap, "find_llama_server", lambda: Path("llama-server.exe"))
    monkeypatch.setattr(bootstrap.subprocess, "Popen", popen)
    monkeypatch.setattr(bootstrap.time, "sleep", lambda s: None)
    monkeypatch.setattr(bootstrap, "_healthy", lambda port: True)
    monkeypatch.setattr(owned_procs, "own", lambda proc: True)
    owned_procs.allow_start()
    yield started
    owned_procs.allow_start()


def test_one_server_per_model_on_its_own_port(servers):
    a, b = bootstrap.ensure_llm("a"), bootstrap.ensure_llm("b")
    assert bootstrap.ensure_llm("a") == a != b
    assert [cmd[cmd.index("-m") + 1] for cmd, _ in servers] == ["a.gguf", "b.gguf"]
    assert all(cmd[cmd.index("--host") + 1] == "127.0.0.1" for cmd, _ in servers)


def test_exited_server_is_replaced_but_not_after_stop(servers):
    assert bootstrap.ensure_llm("a")
    servers[0][1].code = 1
    assert bootstrap.ensure_llm("a")
    assert len(servers) == 2
    servers[1][1].code = 1
    owned_procs.stop_owned()
    assert bootstrap.ensure_llm("a") is None
    assert len(servers) == 2


def test_server_that_dies_while_loading_fails_at_once(servers, monkeypatch):
    sleeps = []
    monkeypatch.setattr(bootstrap, "_healthy", lambda port: False)
    monkeypatch.setattr(bootstrap.time, "sleep", lambda s: (sleeps.append(s), setattr(servers[0][1], "code", 1)))
    assert bootstrap.ensure_llm("a") is None
    assert len(sleeps) == 1


def test_llm_problem_names_what_is_missing(monkeypatch):
    monkeypatch.setattr(bootstrap, "find_llama_server", lambda: None)
    assert "llama-server" in bootstrap.llm_problem("a")
    monkeypatch.setattr(bootstrap, "find_llama_server", lambda: Path("x"))

    def missing(key):
        raise FileNotFoundError(f"no {key}")

    monkeypatch.setattr(bootstrap, "model_path", missing)
    assert "no a" in bootstrap.llm_problem("a")
    monkeypatch.setattr(bootstrap, "model_path", lambda key: Path("a.gguf"))
    assert bootstrap.llm_problem("a") is None
