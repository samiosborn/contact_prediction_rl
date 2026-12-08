"""Provenance shared by the benchmark capture and plotting commands."""

import hashlib
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def capture_provenance(script: Path, packages: tuple[str, ...]) -> dict:
    """Record the checked-out revision and worktree status at invocation."""
    return {
        "source_revision": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "git_status_porcelain": subprocess.check_output(["git", "status", "--porcelain=v1", "--untracked-files=all"], text=True).splitlines(),
        "script_sha256": sha256(script),
        "provenance_script_sha256": sha256(Path(__file__)),
        "uv_lock_sha256": sha256(Path("uv.lock")),
        "python": sys.version,
        "packages": {name: version(name) for name in packages},
        "command": [sys.executable, *sys.argv],
    }
