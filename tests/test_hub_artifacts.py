"""Unit tests for the Hub artifact utility, using synthetic bundles and mocked Hub operations."""

import hashlib
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip("huggingface_hub")

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("hub_artifacts", ROOT / "scripts/maintenance/hub_artifacts.py")
ha = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ha)

REV = "a" * 40
OTHER_REV = "b" * 40


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _bundle(tmp_path: Path) -> Path:
    root = tmp_path / "bundle"
    (root / "raw").mkdir(parents=True)
    (root / "figure.pdf").write_bytes(b"%PDF synthetic")
    (root / "raw" / "notes.txt").write_text("provenance\n")
    ha.write_manifest(root, "synthetic")
    return root


def _pointer(tmp_path: Path, data: bytes, **top) -> Path:
    doc = {
        "schema": ha.POINTER_SCHEMA,
        "schema_version": 1,
        "repository": "owner/repo",
        **top,
        "files": [{"path": "f.bin", "hub_path": "x/f.bin", "revision": REV, "sha256": _digest(data), "size_bytes": len(data)}],
    }
    path = tmp_path / "artifacts.json"
    path.write_text(json.dumps(doc))
    return path


class FakeHub:
    """Serves bytes keyed by (repo_type, path, revision) and records download arguments."""

    def __init__(self, store, tmp_path):
        self.store, self.tmp, self.calls = store, tmp_path / "cache", []

    def __call__(self, repo_id, filename, repo_type=None, revision=None, cache_dir=None):
        self.calls.append({"repo_type": repo_type, "revision": revision, "cache_dir": cache_dir, "filename": filename})
        key = (repo_type, filename, revision)
        if key not in self.store:
            raise RuntimeError("not found")
        out = self.tmp / filename
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(self.store[key])
        return str(out)


@pytest.fixture
def fake_hub(monkeypatch, tmp_path):
    import huggingface_hub

    def install(store):
        hub = FakeHub(store, tmp_path)
        monkeypatch.setattr(huggingface_hub, "hf_hub_download", hub)
        return hub

    return install


def test_manifest_records_sizes_and_checksums_and_verifies(tmp_path):
    root = _bundle(tmp_path)
    doc = json.loads((root / ha.MANIFEST).read_text())
    assert doc["files"]["figure.pdf"] == {"sha256": _digest(b"%PDF synthetic"), "size_bytes": 14}
    assert ha.verify_manifest(root) == 2


@pytest.mark.parametrize("mutation", ["modify", "delete", "extra"])
def test_verify_rejects_changed_missing_or_extra_files(tmp_path, mutation):
    root = _bundle(tmp_path)
    if mutation == "modify":
        (root / "figure.pdf").write_bytes(b"%PDF syntheticX")
    elif mutation == "delete":
        (root / "figure.pdf").unlink()
    else:
        (root / "stray.png").write_bytes(b"x")
    with pytest.raises(ha.ArtifactError):
        ha.verify_manifest(root)


def test_verify_rejects_unsafe_manifest_paths(tmp_path):
    root = _bundle(tmp_path)
    doc = json.loads((root / ha.MANIFEST).read_text())
    doc["files"]["../escape"] = {"sha256": "0" * 64, "size_bytes": 1}
    (root / ha.MANIFEST).write_text(json.dumps(doc))
    with pytest.raises(ha.ArtifactError, match="unsafe"):
        ha.verify_manifest(root)


@pytest.mark.parametrize("bad", ["/abs", "a/../b", "a\\b", "", "a//b", "dir/"])
def test_unsafe_relative_paths(bad):
    with pytest.raises(ha.ArtifactError):
        ha.validate_relative_posix_path(bad)


def test_pointer_legacy_defaults_to_model_and_explicit_types_validate(tmp_path):
    legacy = json.loads(_pointer(tmp_path, b"x").read_text())
    assert ha.pointer_repo_type(legacy) == "model"
    for repo_type in ("model", "dataset"):
        ha.validate_pointer_doc({**legacy, "repo_type": repo_type, "source_repository": "owner/gh", "provenance": "README.md"})
    with pytest.raises(ha.ArtifactError, match="repo_type"):
        ha.validate_pointer_doc({**legacy, "repo_type": "space"})


@pytest.mark.parametrize(
    ("field", "value"),
    [("revision", "main"), ("revision", "A" * 40), ("sha256", "0" * 63), ("size_bytes", -1), ("size_bytes", True), ("path", "../x")],
)
def test_pointer_rejects_invalid_entries(tmp_path, field, value):
    doc = json.loads(_pointer(tmp_path, b"x").read_text())
    doc["files"][0][field] = value
    with pytest.raises(ha.ArtifactError):
        ha.validate_pointer_doc(doc)


def test_pointer_rejects_duplicate_paths(tmp_path):
    doc = json.loads(_pointer(tmp_path, b"x").read_text())
    doc["files"].append(dict(doc["files"][0]))
    with pytest.raises(ha.ArtifactError, match="duplicate"):
        ha.validate_pointer_doc(doc)


def test_fetch_passes_repo_type_and_fresh_cache(tmp_path, fake_hub):
    data = b"dataset bytes"
    hub = fake_hub({("dataset", "x/f.bin", REV): data})
    pointer = _pointer(tmp_path, data, repo_type="dataset")
    cache = tmp_path / "fresh-cache"
    assert ha.fetch(pointer, tmp_path / "out", cache_dir=cache) == 1
    assert (tmp_path / "out" / "f.bin").read_bytes() == data
    assert hub.calls == [{"repo_type": "dataset", "revision": REV, "cache_dir": cache, "filename": "x/f.bin"}]


def test_fetch_legacy_pointer_uses_model(tmp_path, fake_hub):
    hub = fake_hub({("model", "x/f.bin", REV): b"m"})
    ha.fetch(_pointer(tmp_path, b"m"), tmp_path / "out")
    assert hub.calls[0]["repo_type"] == "model"


def test_fetch_refuses_conflicting_local_file_and_reuses_identical(tmp_path, fake_hub):
    data = b"good"
    hub = fake_hub({("model", "x/f.bin", REV): data})
    out = tmp_path / "out"
    out.mkdir()
    (out / "f.bin").write_bytes(b"other")
    with pytest.raises(ha.ArtifactError, match="Refusing to overwrite"):
        ha.fetch(_pointer(tmp_path, data, repo_type="model"), out)
    assert (out / "f.bin").read_bytes() == b"other"
    (out / "f.bin").write_bytes(data)
    ha.fetch(_pointer(tmp_path, data, repo_type="model"), out)
    assert hub.calls == []


def test_fetch_checksum_failure_places_nothing(tmp_path, fake_hub):
    fake_hub({("model", "x/f.bin", REV): b"tampered"})
    with pytest.raises(ha.ArtifactError, match="mismatch"):
        ha.fetch(_pointer(tmp_path, b"expected", repo_type="model"), tmp_path / "out")
    assert not (tmp_path / "out" / "f.bin").exists()


def test_fetch_file_selector_rejects_unknown_path(tmp_path, fake_hub):
    fake_hub({})
    with pytest.raises(ha.ArtifactError, match="--file"):
        ha.fetch(_pointer(tmp_path, b"x", repo_type="model"), tmp_path / "out", files=["missing.bin"])


def test_fetch_refuses_tracked_default_destination(tmp_path, fake_hub):
    if shutil.which("git") is None:
        pytest.skip("git unavailable")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    fake_hub({("model", "x/f.bin", REV): b"x"})
    with pytest.raises(ha.ArtifactError, match="not Git-ignored"):
        ha.fetch(_pointer(tmp_path, b"x", repo_type="model"), None)


def test_hub_errors_are_sanitised(tmp_path, monkeypatch):
    import huggingface_hub

    def boom(*args, **kwargs):
        raise RuntimeError("Authorization: Bearer hf_secret")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", boom)
    with pytest.raises(ha.ArtifactError) as info:
        ha.fetch(_pointer(tmp_path, b"x", repo_type="model"), tmp_path / "out")
    assert "hf_secret" not in str(info.value)
    assert "RuntimeError" in str(info.value)


class FakeApi:
    def __init__(self, *, private=True, sha=REV, files=(), fail_commit=None):
        self.info = SimpleNamespace(private=private, sha=sha)
        self.files, self.fail_commit, self.commits = list(files), fail_commit, []

    def repo_info(self, repo_id, repo_type):
        if repo_type != "model":
            raise RuntimeError("repository not found")
        return self.info

    def list_repo_files(self, repo_id, repo_type, revision):
        return self.files

    def create_commit(self, repo_id, operations, commit_message, repo_type, parent_commit):
        if self.fail_commit:
            raise self.fail_commit
        self.commits.append({"paths": sorted(op.path_in_repo for op in operations), "parent": parent_commit})
        return SimpleNamespace(oid=OTHER_REV)


def _publish(root, api, **overrides):
    kwargs = {"repo_id": "owner/repo", "repo_type": "model", "path_in_repo": "experimental/evidence/b_v1", "parent_commit": REV, "confirm": True, "api": api}
    kwargs.update(overrides)
    return ha.publish(root, **kwargs)


def test_publish_uploads_bundle_with_parent_guard(tmp_path):
    api = FakeApi(files=[".gitattributes"])
    assert _publish(_bundle(tmp_path), api) == OTHER_REV
    assert api.commits == [
        {
            "paths": ["experimental/evidence/b_v1/bundle-manifest.json", "experimental/evidence/b_v1/figure.pdf", "experimental/evidence/b_v1/raw/notes.txt"],
            "parent": REV,
        }
    ]


@pytest.mark.parametrize(
    ("api", "overrides", "message"),
    [
        (FakeApi(private=False), {}, "not private"),
        (FakeApi(sha=OTHER_REV), {}, "Remote head"),
        (FakeApi(files=["experimental/evidence/b_v1/old.pdf"]), {}, "existing Hub path"),
        (FakeApi(), {"confirm": False}, "--confirm"),
        (FakeApi(), {"repo_type": "dataset"}, "lookup"),
        (FakeApi(), {"repo_type": "space"}, "repo_type"),
        (FakeApi(), {"parent_commit": "main"}, "40-hex"),
        (FakeApi(fail_commit=RuntimeError("412 parent mismatch token=hf_secret")), {}, "commit"),
    ],
)
def test_publish_refusals(tmp_path, api, overrides, message):
    with pytest.raises(ha.ArtifactError, match=message) as info:
        _publish(_bundle(tmp_path), api, **overrides)
    assert "hf_secret" not in str(info.value)
    assert api.commits == []


def test_publish_refuses_unverified_bundle(tmp_path):
    root = _bundle(tmp_path)
    (root / "figure.pdf").write_bytes(b"changed")
    with pytest.raises(ha.ArtifactError):
        _publish(root, FakeApi())


def _remote_store(root: Path, prefix: str) -> dict:
    return {("model", f"{prefix}/{p.relative_to(root).as_posix()}", OTHER_REV): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def test_restore_verify_full_and_single_file_with_pointer(tmp_path, fake_hub):
    root = _bundle(tmp_path)
    hub = fake_hub(_remote_store(root, "e/b_v1"))
    cache = tmp_path / "fresh"
    items = ha.restore_verify(repo_id="owner/repo", repo_type="model", revision=OTHER_REV, path_in_repo="e/b_v1", into=tmp_path / "r1", cache_dir=cache)
    assert {i["path"] for i in items} == {"figure.pdf", "raw/notes.txt", ha.MANIFEST}
    assert all(call["cache_dir"] == cache for call in hub.calls)
    doc = ha.pointer_doc("owner/repo", "model", items, {"source_repository": "owner/gh"})
    assert ha.validate_pointer_doc(doc)[0]["revision"] == OTHER_REV

    single = ha.restore_verify(repo_id="owner/repo", repo_type="model", revision=OTHER_REV, path_in_repo="e/b_v1", into=tmp_path / "r2", files=["figure.pdf"])
    assert [i["path"] for i in single] == ["figure.pdf"]
    assert sorted(p.name for p in (tmp_path / "r2").iterdir()) == ["figure.pdf"]


def test_restore_verify_rejects_nonempty_destination_and_bad_bytes(tmp_path, fake_hub):
    root = _bundle(tmp_path)
    store = _remote_store(root, "e/b_v1")
    store[("model", "e/b_v1/figure.pdf", OTHER_REV)] = b"corrupt"
    fake_hub(store)
    busy = tmp_path / "busy"
    busy.mkdir()
    (busy / "keep.txt").write_text("unrelated")
    with pytest.raises(ha.ArtifactError, match="empty"):
        ha.restore_verify(repo_id="owner/repo", repo_type="model", revision=OTHER_REV, path_in_repo="e/b_v1", into=busy)
    assert (busy / "keep.txt").read_text() == "unrelated"
    with pytest.raises(ha.ArtifactError, match="mismatch"):
        ha.restore_verify(repo_id="owner/repo", repo_type="model", revision=OTHER_REV, path_in_repo="e/b_v1", into=tmp_path / "r")


def test_restore_verify_requires_immutable_revision(tmp_path):
    with pytest.raises(ha.ArtifactError, match="40-hex"):
        ha.restore_verify(repo_id="owner/repo", repo_type="model", revision="main", path_in_repo="e/b", into=tmp_path / "r")
