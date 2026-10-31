"""First-run model downloads (data/downloads.json) into the app's model store.

Every file is fetched to `<name>.part` (resumed with an HTTP Range request after an
interruption; a complete .part left by a crash is verified without a request), checked against
its SHA-256 (or its exact size when the source publishes no hash), then renamed. Zips with
"extract" are unpacked next to it; a `<zip>.extracted` marker, written only after a full
extraction, is what makes the group count as installed.
Weights live in %LOCALAPPDATA%\\TechBridge\\models, never in the app folder.
"""
from __future__ import annotations

import hashlib
import json
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import requests

from .settings import settings_dir

MANIFEST = Path(__file__).resolve().parent / "data" / "downloads.json"
CHUNK = 1 << 20

Progress = Callable[[int, int, str], None]     # (bytes done, bytes total, file name)


@dataclass(frozen=True)
class FileSpec:
    url: str
    path: str
    size: int
    sha256: str | None = None
    extract: str | None = None


def store_dir() -> Path:
    return settings_dir() / "models"


def groups() -> dict[str, dict]:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))["groups"]


def files(group: str) -> list[FileSpec]:
    return [FileSpec(**f) for f in groups()[group]["files"]]


def _done_marker(dest: Path) -> Path:
    """Written after a zip is fully extracted; an interrupted extraction leaves none."""
    return dest.with_name(dest.name + ".extracted")


def _complete(root: Path, spec: FileSpec) -> bool:
    dest = root / spec.path
    return dest.exists() and (spec.extract is None or _done_marker(dest).exists())


def installed(group: str, root: Path | None = None) -> bool:
    root = root or store_dir()
    return all(_complete(root, f) for f in files(group))


def group_size(group: str) -> int:
    return sum(f.size for f in files(group))


def status(root: Path | None = None) -> dict[str, dict]:
    return {g: {"label": spec["label"], "installed": installed(g, root), "bytes": group_size(g)}
            for g, spec in groups().items()}


def _verify(path: Path, spec: FileSpec) -> bool:
    if path.stat().st_size != spec.size:
        return False
    if spec.sha256 is None:
        return True
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(CHUNK), b""):
            h.update(block)
    return h.hexdigest() == spec.sha256


def _fetch(session: requests.Session, spec: FileSpec, dest: Path, on_bytes: Callable[[int], None]) -> None:
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    if have > spec.size or (have == spec.size and not _verify(part, spec)):
        part.unlink()                              # oversized, or complete but corrupt: refetch
        have = 0
    if have < spec.size:                           # a complete .part (killed before rename) needs no request
        headers = {"Range": f"bytes={have}-"} if have else {}
        with session.get(spec.url, headers=headers, stream=True, timeout=60, allow_redirects=True) as r:
            if r.status_code == 416:               # the server does not accept our offset: start over
                part.unlink(missing_ok=True)
                raise RuntimeError(f"{dest.name}: the download had to restart, please retry")
            if r.status_code == 200 and have:      # server ignored the range: start over
                have = 0
            elif r.status_code not in (200, 206):
                raise RuntimeError(f"{dest.name}: HTTP {r.status_code}")
            on_bytes(have)
            with part.open("ab" if have else "wb") as f:
                for block in r.iter_content(CHUNK):
                    f.write(block)
                    on_bytes(len(block))
    else:
        on_bytes(have)
    if not _verify(part, spec):
        part.unlink()
        raise RuntimeError(f"{dest.name}: download corrupted (size or checksum mismatch), please retry")
    part.replace(dest)


def download(group: str, progress: Progress, root: Path | None = None,
             session: requests.Session | None = None) -> None:
    """Fetch every missing file of `group`. Raises RuntimeError with a user-readable message."""
    root = root or store_dir()
    session = session or requests.Session()
    specs = files(group)
    total = sum(f.size for f in specs)
    done = sum(f.size for f in specs if (root / f.path).exists())
    for spec in specs:
        dest = root / spec.path
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            before = done

            def on_bytes(n: int, _name: str = dest.name) -> None:
                nonlocal done
                done += n
                progress(done, total, _name)

            try:
                _fetch(session, spec, dest, on_bytes)
            except requests.RequestException as e:
                raise RuntimeError(f"{dest.name}: network error ({e}); the download resumes when you retry") from e
            done = before + spec.size
        if spec.extract and not _done_marker(dest).exists():   # also redoes an interrupted extraction
            try:
                with zipfile.ZipFile(dest) as z:
                    z.extractall(root / spec.extract)
            except (zipfile.BadZipFile, OSError) as e:
                raise RuntimeError(f"{dest.name}: could not unpack ({e}); free some disk space and retry") from e
            _done_marker(dest).write_text("ok", encoding="utf-8")
        progress(done, total, dest.name)
