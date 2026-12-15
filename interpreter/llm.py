"""Chat client for the local LLM: OpenAI-compatible calls to our own llama-server.

Translation, the meeting assistant and the interview judge share it, so they
share one server per model. Every call must say how many tokens it may
produce: without a cap, one request that never stops holds up the others.
"""
from __future__ import annotations

import logging
import re

import requests

from . import owned_procs
from .bootstrap import ensure_llm

log = logging.getLogger(__name__)

# Qwen3's recommended sampling (the values Ollama applied); the temperature
# stays per call. llama-server's own defaults are different.
SAMPLING = {"top_k": 20, "top_p": 0.8, "min_p": 0.0}

WARM_UP_TIMEOUT_S = 60.0  # the very first request has taken over 10 s

_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)


class LlmError(RuntimeError):
    """The server could not be used, or the answer is unusable."""


def strip_think(content: str) -> str:
    """Remove thinking artifacts some models emit although thinking is off."""
    content = _THINK_RE.sub("", content)
    return content.replace("/no_think", "").replace("/think", "").strip()


class LocalLlm:
    """One model, by registry key. Safe to call from several threads."""

    def __init__(self, model: str):
        self.model = model
        self._gen = owned_procs.generation()  # the session this client belongs to
        self._base: str | None = None
        self._session = requests.Session()

    def warm_up(self) -> None:
        """Load the model and run it once, so the first segment isn't slow."""
        try:
            self.chat([{"role": "user", "content": "Hi"}], max_tokens=1, temperature=0.0,
                      timeout_s=WARM_UP_TIMEOUT_S, allow_cut=True)
        except (LlmError, OSError) as e:  # requests' errors are OSErrors
            log.warning("LLM warm-up failed: %s", e)  # the first call reports it

    def chat(self, messages: list[dict], *, max_tokens: int, temperature: float,
             timeout_s: float, json_mode: bool = False, allow_cut: bool = False) -> str:
        """The answer text. Raises LlmError when it hit `max_tokens`, unless
        `allow_cut`: a cut-off translation is wrong, often a repetition loop."""
        body = {
            "messages": messages, "max_tokens": max_tokens, "temperature": temperature,
            "chat_template_kwargs": {"enable_thinking": False}, **SAMPLING,
        }
        if json_mode:  # decoder-level constraint, not a polite request
            body["response_format"] = {"type": "json_object"}
        r = self._post(body, timeout_s)
        if not r.ok:
            raise LlmError(f"{self.model}: HTTP {r.status_code}: {r.text[:200]}")
        choice = r.json()["choices"][0]
        if choice.get("finish_reason") == "length" and not allow_cut:
            raise LlmError(f"{self.model}: output did not stop within {max_tokens} tokens")
        return strip_think(choice["message"].get("content") or "")

    def _post(self, body: dict, timeout_s: float) -> requests.Response:
        url = f"{self._base or self._connect()}/v1/chat/completions"
        try:
            return self._session.post(url, json=body, timeout=timeout_s)
        except requests.ConnectionError:
            # The server died (or closed an idle connection): bring it back
            # once. After a stop, ensure_llm refuses and this raises instead.
            url = f"{self._connect()}/v1/chat/completions"
            return self._session.post(url, json=body, timeout=timeout_s)

    def _connect(self) -> str:
        # A client from an earlier session (a worker that was stuck in a request
        # when Stop was pressed) must not start or use the new session's server.
        base = ensure_llm(self.model) if owned_procs.may_start(self._gen) else None
        if base is None:
            raise LlmError(f"本地模型 {self.model} 未能启动（显存不足，或会话已停止）")
        self._base = base
        return base
