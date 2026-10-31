"""One chat client for both backends: the local llama-server and Gemini speak the same
OpenAI-compatible /chat/completions protocol, so switching is base_url + model + key.

Latency lessons from interpreter/ and ekb/ apply here: one keep-alive Session per backend
(a new TLS / TCP connection costs ~1 s; on Windows "localhost" costs another ~2 s, so the
local URL is 127.0.0.1), thinking off where the model has it, streaming so the first words
can be shown early.
"""
from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import requests

GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta/openai"
LOCAL_BASE = "http://127.0.0.1:8092/v1"


@dataclass(frozen=True)
class BackendConfig:
    name: str                      # "gemini" | "local"
    base_url: str
    model: str
    extra: dict = field(default_factory=dict)   # merged into every request body
    timeout_s: float = 30.0
    temperature: float = 0.2
    max_tokens: int = 500


GEMINI = BackendConfig(
    name="gemini", base_url=GEMINI_BASE, model="gemini-3.5-flash-lite",
    # flash-lite has no thinking and rejects reasoning_effort; flash needs it set to "none".
)
GEMINI_FLASH = BackendConfig(
    name="gemini-flash", base_url=GEMINI_BASE, model="gemini-3.5-flash",
    extra={"reasoning_effort": "none"},
)
LOCAL = BackendConfig(
    name="local", base_url=LOCAL_BASE, model="qwen3-4b-instruct",
    extra={"chat_template_kwargs": {"enable_thinking": False}},
)
BACKENDS = {b.name: b for b in (GEMINI, GEMINI_FLASH, LOCAL)}
# API default (eval 2026-10-31, 185 rows): flash explains 88% of out-of-KB terms vs 62% for
# flash-lite, judge 95% vs 93%, at 1.30 s vs 0.95 s median first token.
DEFAULT_API = GEMINI_FLASH.name


@dataclass(frozen=True)
class ChatResult:
    text: str
    ttft_s: float                  # request start -> first content token
    total_s: float
    usage: dict                    # provider token counts, when reported


class BackendError(RuntimeError):
    """A request failed in a way the caller should show (HTTP error, timeout, empty answer)."""


class ChatBackend:
    def __init__(self, cfg: BackendConfig, api_key: str | None = None):
        self.cfg = cfg
        self._session = requests.Session()
        if api_key:
            self._session.headers["Authorization"] = f"Bearer {api_key}"

    def complete(self, messages: list[dict], on_delta: Callable[[str], None] | None = None,
                 json_mode: bool = True, max_tokens: int | None = None) -> ChatResult:
        body = {"model": self.cfg.model, "messages": messages, "stream": True,
                "temperature": self.cfg.temperature, "max_tokens": max_tokens or self.cfg.max_tokens,
                "stream_options": {"include_usage": True}, **self.cfg.extra}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        t0 = time.perf_counter()
        ttft = 0.0
        parts: list[str] = []
        usage: dict = {}
        try:
            with self._session.post(f"{self.cfg.base_url}/chat/completions", json=body, stream=True,
                                    timeout=self.cfg.timeout_s) as r:
                if r.status_code != 200:
                    raise BackendError(f"{self.cfg.name} HTTP {r.status_code}: {r.text[:300]}")
                for line in r.iter_lines():
                    if not line.startswith(b"data: ") or line == b"data: [DONE]":
                        continue
                    data = json.loads(line[6:])
                    usage = data.get("usage") or usage
                    for choice in data.get("choices", []):
                        delta = (choice.get("delta") or {}).get("content") or ""
                        if delta:
                            if not parts:
                                ttft = time.perf_counter() - t0
                            parts.append(delta)
                            if on_delta:
                                on_delta(delta)
        except requests.RequestException as e:
            raise BackendError(f"{self.cfg.name} unreachable: {e}") from e
        text = "".join(parts)
        if not text.strip():
            raise BackendError(f"{self.cfg.name} returned an empty answer")
        return ChatResult(text=text, ttft_s=ttft, total_s=time.perf_counter() - t0, usage=usage)

    def ping(self) -> bool:
        try:
            r = self._session.get(f"{self.cfg.base_url}/models", timeout=5)
            return r.status_code == 200
        except requests.RequestException:
            return False

    def close(self) -> None:
        self._session.close()
