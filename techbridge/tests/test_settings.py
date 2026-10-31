"""API key lookup: saved key wins, then the environment; the UI only ever sees a masked hint."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from techbridge import settings  # noqa: E402

KEY = "AIzaSyExampleExampleExampleExampl3xQk"


@pytest.fixture
def clean(monkeypatch):
    for name in settings.KEY_ENVS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(settings, "_saved_key", lambda: None)
    monkeypatch.setattr(settings, "_registry_env", lambda name: None)
    return monkeypatch


def test_no_key_anywhere(clean):
    assert settings.key_source() is None and settings.get_api_key() is None


@pytest.mark.parametrize("name", ["GEMINI_API_KEY", "GOOGLE_API_KEY"])
def test_key_found_in_the_process_environment(clean, name):
    clean.setenv(name, f"  {KEY}  ")
    assert settings.key_source() == (name, KEY)


def test_gemini_variable_wins_over_google(clean):
    clean.setenv("GOOGLE_API_KEY", "google-key-google-key-1")
    clean.setenv("GEMINI_API_KEY", KEY)
    assert settings.key_source() == ("GEMINI_API_KEY", KEY)


def test_key_set_in_windows_after_launch_is_found(clean):
    clean.setattr(settings, "_registry_env", lambda name: KEY if name == "GEMINI_API_KEY" else None)
    assert settings.key_source() == ("GEMINI_API_KEY", KEY)


def test_a_key_saved_in_the_app_overrides_the_environment(clean):
    clean.setenv("GEMINI_API_KEY", "env-key-env-key-env-key")
    clean.setattr(settings, "_saved_key", lambda: KEY)
    assert settings.key_source() == ("saved", KEY)


def test_hint_shows_dots_and_last_four_only():
    hint = settings.key_hint(KEY)
    assert hint == "•" * 8 + "3xQk" and KEY[:-4] not in hint
    assert settings.key_hint("short") == "•" * 8 and settings.key_hint(None) == ""
