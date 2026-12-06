"""Provenance of the code that produced a run."""
from __future__ import annotations

import subprocess
from functools import lru_cache
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=5,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


@lru_cache(maxsize=1)
def git_sha() -> str | None:
    """Current commit, suffixed `-dirty` when a tracked file has uncommitted changes."""
    sha = _git("rev-parse", "HEAD")
    if sha is None:
        return None
    changed = _git("status", "--porcelain", "--untracked-files=no")
    return f"{sha[:12]}-dirty" if changed else sha[:12]


@lru_cache(maxsize=1)
def is_repo() -> bool:
    return _git("rev-parse", "--git-dir") is not None
