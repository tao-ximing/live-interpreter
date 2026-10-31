"""Choosing the local LLM: only real GGUF files are accepted; Settings shows what is in use."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from techbridge import local_llm  # noqa: E402


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path / "appdata"))
    monkeypatch.delenv("TECHBRIDGE_LLM_GGUF", raising=False)
    monkeypatch.setattr(local_llm, "_registry_ollama_tag", lambda: None)    # no dev Ollama fallback
    monkeypatch.setattr(local_llm, "MIN_GGUF_BYTES", 16)
    local_llm.use_gguf(None)
    yield
    local_llm.use_gguf(None)


def gguf(path: Path, body: bytes = b"GGUF" + b"\0" * 60) -> Path:
    path.write_bytes(body)
    return path


def test_only_gguf_files_are_accepted(tmp_path):
    assert ".gguf" in local_llm.check_gguf(gguf(tmp_path / "m.bin"))          # wrong extension
    assert "not a GGUF" in local_llm.check_gguf(gguf(tmp_path / "fake.gguf", b"PK\3\4" + b"\0" * 60))
    assert "too small" in local_llm.check_gguf(gguf(tmp_path / "tiny.gguf", b"GGUF"))
    assert "cannot read" in local_llm.check_gguf(tmp_path / "missing.gguf")
    assert local_llm.check_gguf(gguf(tmp_path / "ok.GGUF")) is None


def test_a_picked_model_wins_over_the_default_and_can_be_undone(tmp_path):
    default = local_llm.store_dir() / "llm" / local_llm.GGUF_NAME
    default.parent.mkdir(parents=True)
    gguf(default)
    info = local_llm.model_info()
    assert info["name"] == local_llm.DEFAULT_NAME and not info["custom"]

    mine = gguf(tmp_path / "Qwen3.9-8B-Q4_K_M.gguf")
    assert local_llm.use_gguf(str(mine)) is None
    assert local_llm.find_gguf() == mine
    info = local_llm.model_info()
    assert info == {"name": "Qwen3.9-8B-Q4_K_M", "file": str(mine), "bytes": 64, "custom": True}

    assert local_llm.use_gguf("") is None
    assert local_llm.find_gguf() == default


def test_a_rejected_file_leaves_the_current_model(tmp_path):
    mine = gguf(tmp_path / "a.gguf")
    local_llm.use_gguf(str(mine))
    assert local_llm.use_gguf(str(tmp_path / "notes.txt")) is not None
    assert local_llm.find_gguf() == mine


def test_no_model_means_no_info():
    assert local_llm.model_info() is None
