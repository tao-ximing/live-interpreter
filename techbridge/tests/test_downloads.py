"""Downloader: resume, checksum, corruption and zip extraction, on a fake HTTP session."""
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from techbridge import downloads  # noqa: E402


class FakeResponse:
    def __init__(self, body: bytes, status: int):
        self.body, self.status_code = body, status

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def iter_content(self, n):
        for i in range(0, len(self.body), 7):
            yield self.body[i:i + 7]


class FakeSession:
    def __init__(self, blobs: dict[str, bytes], honour_range=True):
        self.blobs, self.honour_range, self.ranges = blobs, honour_range, []

    def get(self, url, headers=None, **kw):
        body = self.blobs[url]
        rng = (headers or {}).get("Range")
        self.ranges.append(rng)
        if rng and self.honour_range:
            start = int(rng.split("=")[1].rstrip("-"))
            return FakeResponse(body[start:], 206)
        return FakeResponse(body, 200)


@pytest.fixture
def manifest(tmp_path, monkeypatch):
    payload = b"model weights " * 50
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w") as z:
        z.writestr("llama-server.exe", b"exe")
    zbytes = zbuf.getvalue()
    spec = {"groups": {"g": {"label": "test", "files": [
        {"url": "u1", "path": "m/model.bin", "size": len(payload), "sha256": hashlib.sha256(payload).hexdigest()},
        {"url": "u2", "path": "m/tokens.txt", "size": 5},
        {"url": "u3", "path": "rt/rt.zip", "size": len(zbytes), "sha256": hashlib.sha256(zbytes).hexdigest(),
         "extract": "rt"}]}}}
    path = tmp_path / "downloads.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    monkeypatch.setattr(downloads, "MANIFEST", path)
    return {"u1": payload, "u2": b"hello", "u3": zbytes}


def test_downloads_verify_extract_and_report_progress(tmp_path, manifest):
    root = tmp_path / "store"
    seen = []
    downloads.download("g", lambda d, t, n: seen.append((d, t)), root=root, session=FakeSession(manifest))
    assert (root / "m/model.bin").read_bytes() == manifest["u1"]
    assert (root / "rt/llama-server.exe").read_bytes() == b"exe"
    assert downloads.installed("g", root)
    assert seen[-1][0] == seen[-1][1] == downloads.group_size("g")


def test_interrupted_download_resumes_with_a_range_request(tmp_path, manifest):
    root = tmp_path / "store"
    part = root / "m" / "model.bin.part"
    part.parent.mkdir(parents=True)
    part.write_bytes(manifest["u1"][:100])
    session = FakeSession(manifest)
    downloads.download("g", lambda *a: None, root=root, session=session)
    assert session.ranges[0] == "bytes=100-"
    assert (root / "m/model.bin").read_bytes() == manifest["u1"]


def test_server_ignoring_range_restarts_cleanly(tmp_path, manifest):
    root = tmp_path / "store"
    part = root / "m" / "model.bin.part"
    part.parent.mkdir(parents=True)
    part.write_bytes(b"x" * 100)
    downloads.download("g", lambda *a: None, root=root, session=FakeSession(manifest, honour_range=False))
    assert (root / "m/model.bin").read_bytes() == manifest["u1"]


def test_corrupted_file_is_rejected_and_not_installed(tmp_path, manifest):
    root = tmp_path / "store"
    bad = dict(manifest, u1=b"y" * len(manifest["u1"]))
    with pytest.raises(RuntimeError, match="corrupted"):
        downloads.download("g", lambda *a: None, root=root, session=FakeSession(bad))
    assert not (root / "m/model.bin").exists() and not (root / "m/model.bin.part").exists()
    assert not downloads.installed("g", root)


def test_shipped_manifest_is_well_formed():
    for group, spec in json.loads(downloads.MANIFEST.read_text(encoding="utf-8"))["groups"].items():
        for f in spec["files"]:
            assert f["url"].startswith("https://") and f["size"] > 0, (group, f)
            assert f.get("sha256") or f["size"] < 1_000_000, (group, f["path"])   # big files are hashed


def test_complete_part_from_a_crash_is_verified_without_a_request(tmp_path, manifest):
    root = tmp_path / "store"
    part = root / "m" / "model.bin.part"
    part.parent.mkdir(parents=True)
    part.write_bytes(manifest["u1"])
    session = FakeSession(manifest)
    downloads.download("g", lambda *a: None, root=root, session=session)
    assert (root / "m/model.bin").read_bytes() == manifest["u1"]
    assert "u1" not in [r for r in session.ranges if r]             # no Range request for the full file
    assert session.ranges.count(None) == 2                          # only u2 and u3 were fetched


def test_http_416_resets_the_partial_file(tmp_path, manifest):
    class Refuses(FakeSession):
        def get(self, url, headers=None, **kw):
            if headers and headers.get("Range"):
                return FakeResponse(b"", 416)
            return super().get(url, headers, **kw)

    root = tmp_path / "store"
    part = root / "m" / "model.bin.part"
    part.parent.mkdir(parents=True)
    part.write_bytes(manifest["u1"][:10])
    with pytest.raises(RuntimeError, match="restart"):
        downloads.download("g", lambda *a: None, root=root, session=Refuses(manifest))
    assert not part.exists()
    downloads.download("g", lambda *a: None, root=root, session=Refuses(manifest))   # the retry works
    assert downloads.installed("g", root)


def test_interrupted_extraction_is_redone_and_not_counted_as_installed(tmp_path, manifest):
    root = tmp_path / "store"
    downloads.download("g", lambda *a: None, root=root, session=FakeSession(manifest))
    (root / "rt" / "rt.zip.extracted").unlink()                       # as if killed mid-extraction
    (root / "rt" / "llama-server.exe").unlink()
    assert not downloads.installed("g", root)
    session = FakeSession(manifest)
    downloads.download("g", lambda *a: None, root=root, session=session)
    assert (root / "rt" / "llama-server.exe").exists() and downloads.installed("g", root)
    assert session.ranges == []                                       # nothing re-downloaded


# ---------------------------------------------------------------------------- import

def _write(folder: Path, name: str, data: bytes) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_bytes(data)
    return folder / name


def test_import_from_a_folder_links_matching_files_and_unpacks_zips(tmp_path, manifest):
    src = tmp_path / "my models" / "nested"
    _write(src, "model.bin", manifest["u1"])
    _write(src, "tokens.txt", manifest["u2"])
    _write(src, "rt.zip", manifest["u3"])
    _write(src, "unrelated.txt", b"ignore me")
    store = tmp_path / "store"
    r = downloads.import_from("g", tmp_path / "my models", root=store)
    assert sorted(r.imported) == ["m/model.bin", "m/tokens.txt", "rt/rt.zip"]
    assert r.missing == () and r.rejected == ()
    assert downloads.installed("g", store) and (store / "rt" / "llama-server.exe").read_bytes() == b"exe"
    assert (src / "model.bin").exists()                  # the user's own copy is left alone
    assert not list(store.rglob("*.part"))


def test_import_rejects_a_wrong_checksum_and_reports_what_is_missing(tmp_path, manifest):
    src = tmp_path / "src"
    bad = bytearray(manifest["u1"])
    bad[0] ^= 1                                          # same name and size, different content
    _write(src, "model.bin", bytes(bad))
    _write(src, "tokens.txt", manifest["u2"])
    store = tmp_path / "store"
    r = downloads.import_from("g", src, root=store)
    assert r.imported == ("m/tokens.txt",)
    assert set(r.missing) == {"m/model.bin", "rt/rt.zip"}
    assert len(r.rejected) == 1 and r.rejected[0].endswith("model.bin")
    assert not downloads.installed("g", store)


def test_import_from_a_model_archive_zip(tmp_path, manifest):
    archive = tmp_path / "sherpa-model.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("sherpa-model/model.bin", manifest["u1"])
        z.writestr("sherpa-model/tokens.txt", manifest["u2"])
    store = tmp_path / "store"
    r = downloads.import_from("g", archive, root=store)
    assert sorted(r.imported) == ["m/model.bin", "m/tokens.txt"] and r.missing == ("rt/rt.zip",)
    assert (store / "m" / "model.bin").read_bytes() == manifest["u1"]


def test_import_then_download_fetches_only_the_rest(tmp_path, manifest):
    src = tmp_path / "src"
    _write(src, "model.bin", manifest["u1"])
    store = tmp_path / "store"
    downloads.import_from("g", src, root=store)
    session = FakeSession(manifest)
    downloads.download("g", lambda *a: None, root=store, session=session)
    assert len(session.ranges) == 2 and downloads.installed("g", store)


def test_import_from_a_missing_path_is_a_readable_error(tmp_path, manifest):
    with pytest.raises(RuntimeError, match="no such file or folder"):
        downloads.import_from("g", tmp_path / "nope", root=tmp_path / "store")
