"""Shared test setup."""
import pytest


@pytest.fixture(autouse=True)
def _no_speech_check(request, monkeypatch):
    """Recognizer tests feed tones and envelopes, which Silero rightly calls
    non-speech; they test the energy endpoint, so they run without the check.
    Tests of the check itself mark themselves `speech_check`."""
    if request.node.get_closest_marker("speech_check"):
        return
    from interpreter import asr_semi

    monkeypatch.setattr(asr_semi, "make_speech_check", lambda: (None, None))


def pytest_configure(config):
    config.addinivalue_line("markers", "speech_check: runs the real Silero speech check")
