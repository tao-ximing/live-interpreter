"""User settings and secrets.

Gemini key lookup: a key the user saved in the app (Windows Credential Manager, via `keyring`)
wins, because saving one is a deliberate override; otherwise GEMINI_API_KEY or GOOGLE_API_KEY
from the process environment, the Windows user environment or the system environment. The app
asks for a key only when none of these has one. The key is never written to a settings file and
never sent to the UI; the UI gets `key_hint()`, dots plus the last four characters.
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
KEY_ENVS = (KEY_ENV, "GOOGLE_API_KEY")   # both are read by Google's own SDKs
_SYSTEM_ENV = r"SYSTEM\CurrentControlSet\Control\Session Manager\Environment"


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
    local_gguf: str = ""                # a .gguf the user picked for the local version; "" = the default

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


def _saved_key() -> str | None:
    try:
        import keyring
        return keyring.get_password(KEYRING_SERVICE, KEYRING_USER) or None
    except Exception:  # noqa: BLE001 - no keyring backend: fall back to the environment
        return None


def _registry_env(name: str) -> str | None:
    """A variable set in Windows after this process started (user first, then system)."""
    if sys.platform != "win32":
        return None
    import winreg
    for hive, sub in ((winreg.HKEY_CURRENT_USER, "Environment"), (winreg.HKEY_LOCAL_MACHINE, _SYSTEM_ENV)):
        try:
            with winreg.OpenKey(hive, sub) as k:
                value = str(winreg.QueryValueEx(k, name)[0]).strip()
        except OSError:
            continue
        if value:
            return value
    return None


def env_api_key() -> tuple[str, str] | None:
    """(variable name, key) from the environment, or None."""
    for name in KEY_ENVS:
        value = (os.environ.get(name) or "").strip() or _registry_env(name)
        if value:
            return name, value
    return None


def key_source() -> tuple[str, str] | None:
    """("saved", key) | (env variable name, key) | None."""
    saved = _saved_key()
    if saved:
        return "saved", saved
    return env_api_key()


def get_api_key() -> str | None:
    found = key_source()
    return found[1] if found else None


def key_hint(key: str | None) -> str:
    """What the UI may show of a key: dots and the last four characters."""
    if not key:
        return ""
    return "•" * 8 + (key[-4:] if len(key) >= 12 else "")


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
