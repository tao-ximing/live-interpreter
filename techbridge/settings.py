"""User settings and secrets.

The Gemini key comes from the Windows Credential Manager (via `keyring`) when the app has
stored one, else from GEMINI_API_KEY in the process or Windows user environment (the same
lookup ekb uses). It is never written to a settings file.
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass, replace
from pathlib import Path

KEYRING_SERVICE = "TechBridge"
KEYRING_USER = "gemini-api-key"
KEY_ENV = "GEMINI_API_KEY"


def settings_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / ".local" / "share")
    return Path(base) / "TechBridge"


@dataclass(frozen=True)
class Settings:
    backend: str = "gemini"            # "gemini" | "local"
    loopback_device: int | None = None  # None = default speakers
    mic_device: int | None = None       # None = default microphone; mic is context only
    enable_mic: bool = True
    save_transcript: bool = False       # off by default (PLAN §9)
    job_description: str = ""

    def with_(self, **changes) -> "Settings":
        return replace(self, **changes)


def load_settings(path: Path | None = None) -> Settings:
    path = path or settings_dir() / "settings.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return Settings()
    if not isinstance(raw, dict):            # hand-edited or corrupted file: start from defaults
        return Settings()
    known = {k: v for k, v in raw.items() if k in Settings.__dataclass_fields__}
    try:
        return Settings(**known)
    except TypeError:
        return Settings()


def save_settings(s: Settings, path: Path | None = None) -> None:
    path = path or settings_dir() / "settings.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(s), indent=2), encoding="utf-8")


def get_api_key() -> str | None:
    try:
        import keyring
        key = keyring.get_password(KEYRING_SERVICE, KEYRING_USER)
        if key:
            return key
    except Exception:  # noqa: BLE001 - no keyring backend: fall back to the environment
        pass
    key = os.environ.get(KEY_ENV)
    if key:
        return key
    if sys.platform == "win32":
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, "Environment") as k:
                return winreg.QueryValueEx(k, KEY_ENV)[0]
        except OSError:
            return None
    return None


def set_api_key(key: str) -> None:
    """Store the key in the Windows Credential Manager. Raises if keyring is unavailable."""
    import keyring
    keyring.set_password(KEYRING_SERVICE, KEYRING_USER, key.strip())


def clear_api_key() -> None:
    try:
        import keyring
        keyring.delete_password(KEYRING_SERVICE, KEYRING_USER)
    except Exception:  # noqa: BLE001 - nothing stored
        pass
