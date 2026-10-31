"""First-run model downloads (data/downloads.json) into the app's model store.

Every file is fetched to `<name>.part` (resumed with an HTTP Range request after an
interruption; a complete .part left by a crash is verified without a request), checked against
its SHA-256 (or its exact size when the source publishes no hash), then renamed. Zips with
"extract" are unpacked next to it; a `<zip>.extracted` marker, written only after a full
extraction, is what makes the group count as installed.
Weights live in %LOCALAPPDATA%\\TechBridge\\models, never in the app folder.

Instead of downloading, a user can import files they already have (`import_from`: a folder, a
zip, or one file). A file is taken when its name and size match the manifest and its SHA-256
checks out; it is hard-linked into the store when on the same drive (no extra disk), else copied.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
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
    return {g: {"label": spec["label"], "model": spec.get("model", ""), "installed": installed(g, root),
                "bytes": group_size(g)}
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
        _unpack(root, spec)
        progress(done, total, dest.name)


def _unpack(root: Path, spec: FileSpec) -> None:
    """Extract a zip spec once it is in place; also redoes an interrupted extraction."""
    dest = root / spec.path
    if not spec.extract or not dest.exists() or _done_marker(dest).exists():
        return
    try:
        with zipfile.ZipFile(dest) as z:
            z.extractall(root / spec.extract)
    except (zipfile.BadZipFile, OSError) as e:
        raise RuntimeError(f"{dest.name}: could not unpack ({e}); free some disk space and retry") from e
    _done_marker(dest).write_text("ok", encoding="utf-8")


# ---------------------------------------------------------------------------- import

MAX_SCAN_FILES = 20000          # a mistaken pick of a whole drive must not walk all of it
MAX_SCAN_DEPTH = 6


@dataclass(frozen=True)
class ImportResult:
    imported: tuple[str, ...]    # store paths filled by this import
    missing: tuple[str, ...]     # store paths still absent afterwards
    rejected: tuple[str, ...]    # files with the right name and size but a wrong checksum


def _candidates(source: Path) -> list[Path]:
    if source.is_file():
        return [source]
    found: list[Path] = []
    base = len(source.parts)
    for dirpath, dirnames, filenames in os.walk(source):
        if len(Path(dirpath).parts) - base >= MAX_SCAN_DEPTH:
            dirnames.clear()
        for name in filenames:
            found.append(Path(dirpath) / name)
            if len(found) >= MAX_SCAN_FILES:
                return found
    return found


def _place(src: Path, dest: Path) -> None:
    """Hard link (same drive, zero extra bytes) or copy, via .part so a crash leaves no half file."""
    part = dest.with_name(dest.name + ".part")
    part.unlink(missing_ok=True)
    try:
        os.link(src, part)
    except OSError:
        shutil.copyfile(src, part)
    part.replace(dest)


Wanted = dict[tuple[str, int], list[FileSpec]]   # (lower-case file name, size) -> specs still missing


def _take(path: Path, wanted: Wanted, root: Path, imported: list[str], rejected: list[str]) -> None:
    try:
        size = path.stat().st_size
    except OSError:
        return
    specs = wanted.get((path.name.lower(), size))
    if not specs:
        return
    for spec in list(specs):
        if _verify(path, spec):
            dest = root / spec.path
            dest.parent.mkdir(parents=True, exist_ok=True)
            _place(path, dest)
            imported.append(spec.path)
            specs.remove(spec)
            return
    rejected.append(str(path))


def _take_from_zip(zpath: Path, wanted: Wanted, root: Path, imported: list[str], rejected: list[str]) -> None:
    """Pull matching members out of a zip the user picked (e.g. a downloaded model archive)."""
    try:
        with zipfile.ZipFile(zpath) as z:
            for info in z.infolist():
                specs = wanted.get((Path(info.filename).name.lower(), info.file_size))
                if not specs:
                    continue
                spec = specs[0]
                dest = root / spec.path
                dest.parent.mkdir(parents=True, exist_ok=True)
                part = dest.with_name(dest.name + ".part")
                with z.open(info) as src, part.open("wb") as out:
                    shutil.copyfileobj(src, out, CHUNK)
                if _verify(part, spec):
                    part.replace(dest)
                    imported.append(spec.path)
                    specs.remove(spec)
                else:
                    part.unlink()
                    rejected.append(f"{zpath.name}/{info.filename}")
    except (zipfile.BadZipFile, OSError) as e:
        raise RuntimeError(f"{zpath.name}: could not read the zip ({e})") from e


def import_from(group: str, source: Path, root: Path | None = None) -> ImportResult:
    """Fill the missing files of `group` from files the user already has (a folder, a zip or one
    file). Raises RuntimeError with a user-readable message when the source cannot be read."""
    root = root or store_dir()
    source = Path(source).expanduser()
    if not source.exists():
        raise RuntimeError(f"{source}: no such file or folder")
    specs = files(group)
    wanted: Wanted = {}
    for spec in specs:
        if not (root / spec.path).exists():
            wanted.setdefault((Path(spec.path).name.lower(), spec.size), []).append(spec)
    manifest_zips = {Path(s.path).name.lower() for s in specs if s.extract}
    imported: list[str] = []
    rejected: list[str] = []
    for path in _candidates(source):
        if not any(wanted.values()):
            break
        _take(path, wanted, root, imported, rejected)
        if path.suffix.lower() == ".zip" and path.name.lower() not in manifest_zips and path.exists():
            _take_from_zip(path, wanted, root, imported, rejected)
    for spec in specs:
        _unpack(root, spec)
    missing = tuple(s.path for s in specs if not _complete(root, s))
    # Look-alikes (another variant with the same name and size) only matter if the file is still missing.
    still = {Path(m).name.lower() for m in missing}
    rejected = [r for r in rejected if Path(r.replace("/", os.sep)).name.lower() in still]
    return ImportResult(tuple(imported), missing, tuple(rejected))
