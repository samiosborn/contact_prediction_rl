"""Checksummed research-artifact bundles on the Hub, and Git pointers that restore them.

Adapted from ``samiosborn/tactile-adaptation-rl`` ``scripts/maintenance/hub_artifacts.py`` (revision
``49bc0f3e049a7849b53c4ae5d6bf1d8defab3d19``). Generated research artifacts live in this repository's
private Hugging Face archive; Git keeps documentation and ``artifacts.json`` pointers. See
``docs/artifacts.md``. Subcommands:

``manifest DIR --description TEXT``
    Write ``DIR/bundle-manifest.json`` listing the SHA-256 and size of every other file.
``verify DIR``
    Check every file of ``DIR`` against its ``bundle-manifest.json`` (size, SHA-256, safe relative
    paths, and that none is missing or extra).
``publish DIR --repo-id ID --repo-type TYPE --path-in-repo PATH --parent-commit SHA --confirm``
    Verify ``DIR``, check that the repository is private, that its head is still ``SHA`` and that
    ``PATH`` is unused, then upload the bundle in one commit guarded by ``SHA``. Prints the commit.
``restore-verify --repo-id ID --repo-type TYPE --revision SHA --path-in-repo PATH --into DIR``
    Download the bundle manifest and files from the pinned commit into an empty ignored ``DIR``
    (optionally with a fresh ``--cache-dir`` and only selected ``--file`` entries), verify every
    size and SHA-256, and optionally write an ``artifacts.json`` pointer for the verified files.
``fetch POINTER [--into DIR] [--file PATH] [--cache-dir DIR]``
    Download the files listed in an ``artifacts.json`` pointer from their pinned 40-hex Hub
    commits, verify each SHA-256 and size, and place them next to the pointer (or under ``--into``)
    using atomic no-clobber placement. Identical existing files are reused; conflicting existing
    files fail clearly and are never overwritten. Without ``--into``, destinations must be ignored
    by Git.

Pointer format (``artifacts.json``), as JSON:

    {"schema": "tactile-hub-artifact-pointer", "schema_version": 1,
     "repository": "<Hub repo id>", "repo_type": "model" | "dataset",
     "files": [{"path": "<relative restore path>", "hub_path": "<path in the Hub repository>",
                "revision": "<40-hex commit>", "sha256": "<64-hex digest>", "size_bytes": n,
                "description": "<optional>"}, ...]}

``repo_type`` is optional for legacy pointers and then means ``model``. Further top-level fields
(``source_repository``, ``provenance``, ``generator_revision``, ``regeneration_command``) are
informational and ignored by the validator.
"""

from __future__ import annotations

import argparse
import errno
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path, PurePosixPath
from typing import Any

MANIFEST = "bundle-manifest.json"
POINTER_SCHEMA = "tactile-hub-artifact-pointer"
POINTER_SCHEMA_VERSION = 1
REPO_TYPES = ("model", "dataset")
LEGACY_REPO_TYPE = "model"
_HEX40 = re.compile(r"^[0-9a-f]{40}$")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")


class ArtifactError(RuntimeError):
    """Raised when a pointer, manifest, destination path, Hub state or downloaded artifact is invalid."""


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def validate_relative_posix_path(raw: Any, *, field: str = "path") -> PurePosixPath:
    """Validate a clean relative POSIX path with no traversal, drive, or empty segments."""
    if not isinstance(raw, str) or not raw:
        raise ArtifactError(f"Invalid {field}: expected non-empty string, got {raw!r}")
    if "\\" in raw or "\x00" in raw or "//" in raw:
        raise ArtifactError(f"Invalid {field}: disallowed separator or NUL in {raw!r}")
    posix = PurePosixPath(raw)
    if posix.is_absolute() or raw.startswith("/"):
        raise ArtifactError(f"Invalid {field}: absolute path not allowed: {raw!r}")
    if not posix.parts or any(part in ("", ".", "..") for part in posix.parts) or raw.endswith("/"):
        raise ArtifactError(f"Invalid {field}: unsafe path component in {raw!r}")
    return posix


def validate_revision(raw: Any, *, field: str = "revision") -> str:
    if not isinstance(raw, str) or not _HEX40.fullmatch(raw):
        raise ArtifactError(f"Invalid {field}: expected a full 40-hex commit, got {raw!r}")
    return raw


def validate_repo_type(raw: Any) -> str:
    if raw not in REPO_TYPES:
        raise ArtifactError(f"Invalid repo_type {raw!r}: expected one of {REPO_TYPES}")
    return raw


def pointer_repo_type(doc: Mapping[str, Any]) -> str:
    """Return the pointer's repository type; legacy pointers without one refer to model repos."""
    return validate_repo_type(doc.get("repo_type", LEGACY_REPO_TYPE))


def validate_pointer_doc(doc: Any, *, source: str = "artifacts.json") -> list[dict[str, Any]]:
    """Validate an ``artifacts.json`` document and return its normalised file entries."""
    if not isinstance(doc, Mapping):
        raise ArtifactError(f"{source}: pointer root must be a JSON object")
    if doc.get("schema") != POINTER_SCHEMA:
        raise ArtifactError(f"{source}: expected schema {POINTER_SCHEMA!r}, got {doc.get('schema')!r}")
    if doc.get("schema_version") != POINTER_SCHEMA_VERSION:
        raise ArtifactError(f"{source}: expected schema_version {POINTER_SCHEMA_VERSION}, got {doc.get('schema_version')!r}")
    repo = doc.get("repository")
    if not isinstance(repo, str) or not repo.strip() or "/" not in repo:
        raise ArtifactError(f"{source}: invalid repository {repo!r}")
    try:
        pointer_repo_type(doc)
    except ArtifactError as exc:
        raise ArtifactError(f"{source}: {exc}") from exc
    files = doc.get("files")
    if not isinstance(files, list) or not files:
        raise ArtifactError(f"{source}: 'files' must be a non-empty list")

    seen_paths: set[str] = set()
    validated: list[dict[str, Any]] = []
    for idx, item in enumerate(files):
        if not isinstance(item, Mapping):
            raise ArtifactError(f"{source}: files[{idx}] must be an object")
        rel_str = validate_relative_posix_path(item.get("path"), field=f"{source}:files[{idx}].path").as_posix()
        if rel_str in seen_paths:
            raise ArtifactError(f"{source}: duplicate destination path {rel_str!r}")
        seen_paths.add(rel_str)
        hub_rel = validate_relative_posix_path(item.get("hub_path"), field=f"{source}:files[{idx}].hub_path")
        rev = validate_revision(item.get("revision"), field=f"{source}:files[{idx}].revision")
        digest = item.get("sha256")
        if not isinstance(digest, str) or not _HEX64.fullmatch(digest):
            raise ArtifactError(f"{source}: files[{idx}] sha256 must be 64 lowercase hex chars, got {digest!r}")
        size = item.get("size_bytes")
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ArtifactError(f"{source}: files[{idx}] size_bytes must be a non-negative int, got {size!r}")
        validated.append({"path": rel_str, "hub_path": hub_rel.as_posix(), "revision": rev, "sha256": digest, "size_bytes": size})
    return validated


def _safe_target(base: Path, rel_posix: str) -> Path:
    """Resolve ``base / rel_posix`` while rejecting symlinks and any escape outside ``base``."""
    posix = validate_relative_posix_path(rel_posix)
    if base.is_symlink():
        raise ArtifactError(f"Destination base directory cannot be a symlink: {base}")
    base_resolved = base.resolve()
    current = base
    for part in posix.parts:
        current = current / part
        if current.is_symlink():
            raise ArtifactError(f"Refusing symlink in destination path: {current}")
    resolved = current.resolve()
    if not resolved.is_relative_to(base_resolved) or resolved == base_resolved:
        raise ArtifactError(f"Destination path escapes base directory: {rel_posix!r}")
    return current


def _publish_no_clobber(src_verified: Path, target: Path) -> None:
    """Atomically place ``src_verified`` at ``target`` without overwriting an existing file."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=".hub-artifact-", suffix=".tmp", dir=target.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as dst, src_verified.open("rb") as src:
            shutil.copyfileobj(src, dst, length=1 << 20)
            dst.flush()
            os.fsync(dst.fileno())
        try:
            os.link(tmp_path, target)
        except FileExistsError as exc:
            raise ArtifactError(f"Refusing to overwrite destination created concurrently: {target}") from exc
        except OSError as exc:
            if exc.errno not in (errno.EPERM, errno.EOPNOTSUPP, errno.EXDEV, errno.EMLINK):
                raise
            out_fd = os.open(target, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            try:
                with os.fdopen(out_fd, "wb") as dst, tmp_path.open("rb") as src:
                    shutil.copyfileobj(src, dst, length=1 << 20)
                    dst.flush()
                    os.fsync(dst.fileno())
            except BaseException:
                target.unlink(missing_ok=True)
                raise
    finally:
        tmp_path.unlink(missing_ok=True)


def _files(root: Path) -> list[Path]:
    out: list[Path] = []
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ArtifactError(f"Bundle directory contains a symlink: {path}")
        if path.is_file() and path.name != MANIFEST:
            out.append(path)
    return out


def write_manifest(root: Path, description: str) -> dict[str, Any]:
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    doc = {
        "bundle": root.name,
        "description": description,
        "source_revision": revision,
        "files": {p.relative_to(root).as_posix(): {"sha256": sha256(p), "size_bytes": p.stat().st_size} for p in _files(root)},
    }
    (root / MANIFEST).write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return doc


def _manifest_entries(doc: Any, *, source: str) -> dict[str, Mapping[str, Any]]:
    files_meta = doc.get("files") if isinstance(doc, Mapping) else None
    if not isinstance(files_meta, Mapping) or not files_meta:
        raise ArtifactError(f"{source}: 'files' must be a non-empty object")
    expected: dict[str, Mapping[str, Any]] = {}
    for rel, meta in files_meta.items():
        clean = validate_relative_posix_path(rel, field="bundle-manifest.files").as_posix()
        if clean == MANIFEST:
            raise ArtifactError(f"{source}: the manifest cannot list itself")
        if not isinstance(meta, Mapping):
            raise ArtifactError(f"{source}: metadata for {clean!r} must be an object")
        digest = meta.get("sha256")
        size = meta.get("size_bytes")
        if not isinstance(digest, str) or not _HEX64.fullmatch(digest):
            raise ArtifactError(f"{source}: invalid sha256 for {clean!r}")
        if isinstance(size, bool) or not isinstance(size, int) or size < 0:
            raise ArtifactError(f"{source}: invalid size_bytes for {clean!r}")
        expected[clean] = meta
    return expected


def _check_file(path: Path, *, sha: str, size: int, label: str) -> None:
    actual_size = path.stat().st_size
    if actual_size != size:
        raise ArtifactError(f"size mismatch for {label}: expected {size}, got {actual_size}")
    actual_sha = sha256(path)
    if actual_sha != sha:
        raise ArtifactError(f"checksum mismatch for {label}: expected {sha}, got {actual_sha}")


def verify_manifest(root: Path) -> int:
    manifest = root / MANIFEST
    if not manifest.is_file():
        raise ArtifactError(f"missing {manifest}")
    expected = _manifest_entries(json.loads(manifest.read_text(encoding="utf-8")), source=str(manifest))
    present = {p.relative_to(root).as_posix() for p in _files(root)}
    if present != set(expected):
        raise ArtifactError(f"file set differs: extra {sorted(present - set(expected))}, missing {sorted(set(expected) - present)}")
    for rel, meta in expected.items():
        _check_file(_safe_target(root, rel), sha=meta["sha256"], size=meta["size_bytes"], label=rel)
    return len(expected)


def _hub_error(exc: Exception, action: str) -> ArtifactError:
    """Summarise a Hub failure without echoing request headers or credentials."""
    status = getattr(getattr(exc, "response", None), "status_code", None)
    detail = f", HTTP {status}" if status is not None else ""
    return ArtifactError(f"Hub {action} failed ({type(exc).__name__}{detail})")


def _download(repo_id: str, repo_type: str, hub_path: str, revision: str, cache_dir: Path | None) -> Path:
    from huggingface_hub import hf_hub_download

    try:
        return Path(hf_hub_download(repo_id, hub_path, repo_type=repo_type, revision=revision, cache_dir=cache_dir))
    except Exception as exc:
        raise _hub_error(exc, f"download of {hub_path}@{revision}") from exc


def _git_ignored(path: Path) -> bool:
    """Return whether Git ignores ``path``; paths outside any work tree count as ignored."""
    anchor = path.resolve().parent
    while not anchor.exists():
        anchor = anchor.parent
    probe = subprocess.run(["git", "-C", str(anchor), "rev-parse", "--show-toplevel"], capture_output=True, text=True)
    if probe.returncode != 0:
        return True
    result = subprocess.run(["git", "-C", probe.stdout.strip(), "check-ignore", "-q", "--no-index", str(path.resolve())], capture_output=True)
    return result.returncode == 0


def _select(items: list[dict[str, Any]], files: Sequence[str] | None) -> list[dict[str, Any]]:
    if not files:
        return items
    by_path = {item["path"]: item for item in items}
    missing = sorted(set(files) - set(by_path))
    if missing:
        raise ArtifactError(f"--file not listed: {missing}")
    return [by_path[f] for f in dict.fromkeys(files)]


def _place_verified(items: list[dict[str, Any]], base: Path, download) -> None:
    """Preflight every destination, then download, verify and place each file without clobbering."""
    pending: list[tuple[dict[str, Any], Path]] = []
    for item in items:
        target = _safe_target(base, item["path"])
        if target.exists():
            if not target.is_file():
                raise ArtifactError(f"Destination exists and is not a regular file: {target}")
            actual_size, actual_sha = target.stat().st_size, sha256(target)
            if actual_size == item["size_bytes"] and actual_sha == item["sha256"]:
                continue
            raise ArtifactError(f"Refusing to overwrite conflicting local file {target}: expected sha256={item['sha256']} ({item['size_bytes']} B), found sha256={actual_sha} ({actual_size} B)")
        pending.append((item, target))
    for item, target in pending:
        cached = download(item)
        _check_file(cached, sha=item["sha256"], size=item["size_bytes"], label=f"{item['hub_path']}@{item['revision']} from Hub")
        _publish_no_clobber(cached, target)


def fetch(pointer: Path, into: Path | None, *, files: Sequence[str] | None = None, cache_dir: Path | None = None) -> int:
    doc = json.loads(pointer.read_text(encoding="utf-8"))
    items = _select(validate_pointer_doc(doc, source=str(pointer)), files)
    repository, repo_type = str(doc["repository"]), pointer_repo_type(doc)
    base = into if into is not None else pointer.parent
    if into is None:
        tracked_risk = [item["path"] for item in items if not _git_ignored(_safe_target(base, item["path"]))]
        if tracked_risk:
            raise ArtifactError(f"Destinations next to {pointer} are not Git-ignored ({tracked_risk[:3]}...); pass --into an ignored directory such as outputs/hub-restore/")
    _place_verified(items, base, lambda item: _download(repository, repo_type, item["hub_path"], item["revision"], cache_dir))
    return len(items)


def _bundle_prefix(path_in_repo: str) -> str:
    return validate_relative_posix_path(path_in_repo, field="--path-in-repo").as_posix()


def publish(root: Path, *, repo_id: str, repo_type: str, path_in_repo: str, parent_commit: str, confirm: bool, api: Any = None) -> str:
    """Upload a verified bundle to an unused path of a private repository, guarded by its head."""
    validate_repo_type(repo_type)
    validate_revision(parent_commit, field="--parent-commit")
    prefix = _bundle_prefix(path_in_repo)
    count = verify_manifest(root)
    if not confirm:
        raise ArtifactError("Refusing to publish without --confirm")
    if api is None:
        from huggingface_hub import HfApi

        api = HfApi()
    try:
        info = api.repo_info(repo_id, repo_type=repo_type)
    except Exception as exc:
        raise _hub_error(exc, f"lookup of {repo_type} repository {repo_id}") from exc
    if info.private is not True:
        raise ArtifactError(f"Refusing to publish: {repo_type} repository {repo_id} is not private")
    if info.sha != parent_commit:
        raise ArtifactError(f"Remote head of {repo_id} is {info.sha}, not --parent-commit {parent_commit}; inspect the change before retrying")
    try:
        existing = api.list_repo_files(repo_id, repo_type=repo_type, revision=parent_commit)
    except Exception as exc:
        raise _hub_error(exc, f"listing of {repo_id}") from exc
    clash = [f for f in existing if f == prefix or f.startswith(prefix + "/")]
    if clash:
        raise ArtifactError(f"Refusing to overwrite existing Hub path {prefix!r} ({len(clash)} files present)")

    from huggingface_hub import CommitOperationAdd

    paths = [*_files(root), root / MANIFEST]
    operations = [CommitOperationAdd(path_in_repo=f"{prefix}/{p.relative_to(root).as_posix()}", path_or_fileobj=str(p)) for p in paths]
    try:
        commit = api.create_commit(
            repo_id,
            operations=operations,
            commit_message=f"Archive {prefix} ({count} files and manifest)",
            repo_type=repo_type,
            parent_commit=parent_commit,
        )
    except Exception as exc:
        raise _hub_error(exc, f"commit to {repo_id}") from exc
    return validate_revision(commit.oid, field="returned commit")


def restore_verify(
    *,
    repo_id: str,
    repo_type: str,
    revision: str,
    path_in_repo: str,
    into: Path,
    cache_dir: Path | None = None,
    files: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Restore a published bundle from its pinned commit into an empty directory and verify it."""
    validate_repo_type(repo_type)
    validate_revision(revision)
    prefix = _bundle_prefix(path_in_repo)
    if into.exists() and any(into.iterdir()):
        raise ArtifactError(f"Restore directory must be empty: {into}")
    if not _git_ignored(into / MANIFEST):
        raise ArtifactError(f"Restore directory is not Git-ignored: {into}")
    manifest_path = _download(repo_id, repo_type, f"{prefix}/{MANIFEST}", revision, cache_dir)
    manifest_doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = _manifest_entries(manifest_doc, source=f"{prefix}/{MANIFEST}@{revision}")
    items = [{"path": rel, "hub_path": f"{prefix}/{rel}", "revision": revision, "sha256": meta["sha256"], "size_bytes": meta["size_bytes"]} for rel, meta in sorted(expected.items())]
    manifest_item = {"path": MANIFEST, "hub_path": f"{prefix}/{MANIFEST}", "revision": revision, "sha256": sha256(manifest_path), "size_bytes": manifest_path.stat().st_size}
    items = _select([*items, manifest_item], files)
    into.mkdir(parents=True, exist_ok=True)
    _place_verified(items, into, lambda item: _download(repo_id, repo_type, item["hub_path"], revision, cache_dir))
    if not files:
        restored = {p.relative_to(into).as_posix() for p in _files(into)}
        if restored != set(expected):
            raise ArtifactError(f"restored file set differs from manifest: {sorted(restored ^ set(expected))}")
        verify_manifest(into)
    return items


def pointer_doc(repo_id: str, repo_type: str, items: list[dict[str, Any]], extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    doc: dict[str, Any] = {"schema": POINTER_SCHEMA, "schema_version": POINTER_SCHEMA_VERSION, "repository": repo_id, "repo_type": validate_repo_type(repo_type)}
    doc.update(extra or {})
    doc["files"] = items
    validate_pointer_doc(doc, source="generated pointer")
    return doc


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    m = sub.add_parser("manifest")
    m.add_argument("directory", type=Path)
    m.add_argument("--description", required=True)
    v = sub.add_parser("verify")
    v.add_argument("directory", type=Path)
    f = sub.add_parser("fetch")
    f.add_argument("pointer", type=Path, nargs="+")
    f.add_argument("--into", type=Path)
    f.add_argument("--file", action="append", help="restore only this pointer path (repeatable)")
    f.add_argument("--cache-dir", type=Path)
    for name in ("publish", "restore-verify"):
        p = sub.add_parser(name)
        p.add_argument("--repo-id", required=True)
        p.add_argument("--repo-type", required=True, choices=REPO_TYPES)
        p.add_argument("--path-in-repo", required=True, help="remote bundle directory")
    pub = sub.choices["publish"]
    pub.add_argument("directory", type=Path)
    pub.add_argument("--parent-commit", required=True, help="expected current 40-hex head of the Hub repository")
    pub.add_argument("--confirm", action="store_true", help="explicitly authorise the upload")
    rv = sub.choices["restore-verify"]
    rv.add_argument("--revision", required=True)
    rv.add_argument("--into", type=Path, required=True)
    rv.add_argument("--cache-dir", type=Path)
    rv.add_argument("--file", action="append", help="restore only this bundle path (repeatable)")
    rv.add_argument("--write-pointer", type=Path, help="write an artifacts.json pointer for the verified files")
    rv.add_argument("--pointer-metadata", type=Path, help="JSON object of extra top-level pointer fields")
    args = parser.parse_args(argv)
    try:
        if args.command == "manifest":
            print(len(write_manifest(args.directory, args.description)["files"]), "files listed")
        elif args.command == "verify":
            print(verify_manifest(args.directory), "files verified")
        elif args.command == "fetch":
            for pointer in args.pointer:
                print(pointer, fetch(pointer, args.into, files=args.file, cache_dir=args.cache_dir), "files restored and verified")
        elif args.command == "publish":
            print(publish(args.directory, repo_id=args.repo_id, repo_type=args.repo_type, path_in_repo=args.path_in_repo, parent_commit=args.parent_commit, confirm=args.confirm))
        else:
            items = restore_verify(repo_id=args.repo_id, repo_type=args.repo_type, revision=args.revision, path_in_repo=args.path_in_repo, into=args.into, cache_dir=args.cache_dir, files=args.file)
            print(len(items), "files restored and verified")
            if args.write_pointer:
                extra = json.loads(args.pointer_metadata.read_text(encoding="utf-8")) if args.pointer_metadata else None
                doc = pointer_doc(args.repo_id, args.repo_type, items, extra)
                args.write_pointer.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
                print("pointer written to", args.write_pointer)
    except ArtifactError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
