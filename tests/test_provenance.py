"""The commit an answer records says whether the code that collected it had changed."""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

from cbaf import provenance

pytestmark = pytest.mark.skipif(shutil.which("git") is None, reason="needs git")


def git(repo: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    git(tmp_path, "init", "-q")
    git(tmp_path, "config", "user.email", "test@example.com")
    git(tmp_path, "config", "user.name", "Test")
    (tmp_path / "code.py").write_text("x = 1\n", encoding="utf-8")
    git(tmp_path, "add", "code.py")
    git(tmp_path, "commit", "-q", "-m", "Add code")
    monkeypatch.setattr(provenance, "REPO_ROOT", tmp_path)
    provenance.git_sha.cache_clear()
    yield tmp_path
    provenance.git_sha.cache_clear()


def test_answers_written_into_the_repository_leave_the_commit_clean(repo):
    (repo / "runs").mkdir()
    (repo / "runs" / "responses.jsonl").write_text("{}\n", encoding="utf-8")
    sha = provenance.git_sha()
    assert sha is not None and not sha.endswith("-dirty")


def test_a_changed_tracked_file_marks_the_commit_dirty(repo):
    (repo / "code.py").write_text("x = 2\n", encoding="utf-8")
    assert provenance.git_sha().endswith("-dirty")
