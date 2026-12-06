"""No key is ever committed."""
from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

#: What a key looks like, by issuer. Each pattern needs a long run of key characters, so prose
#: that mentions a prefix, and these patterns themselves, do not match.
KEYS = {
    "an Anthropic key": re.compile(r"sk-ant-[A-Za-z0-9_-]{20,}"),
    "an OpenAI key": re.compile(r"(?<![A-Za-z0-9])sk-(?:proj-)?[A-Za-z0-9_-]{20,}"),
    "an AWS access key": re.compile(r"(?<![A-Z0-9])AKIA[0-9A-Z]{16}(?![A-Z0-9])"),
    "a private key": re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
}


def tracked() -> list[Path]:
    try:
        listed = subprocess.run(
            ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a git checkout, so there is no list of tracked files to read")
    return [ROOT / name for name in listed.splitlines() if name]


def test_no_tracked_file_holds_anything_shaped_like_a_key():
    found = []
    for path in tracked():
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8", errors="ignore")
        for what, pattern in KEYS.items():
            found += [f"{path.relative_to(ROOT)}: {what}" for _ in pattern.finditer(text)]
    assert not found, found


def test_the_patterns_find_what_they_are_for():
    examples = {
        "an Anthropic key": "sk-ant-api03-" + "a1" * 20,
        "an OpenAI key": "sk-proj-" + "b2" * 20,
        "an AWS access key": "AKIA" + "C3D4" * 4,
        "a private key": "-----BEGIN " + "PRIVATE KEY-----",
    }
    for what, example in examples.items():
        assert KEYS[what].search(f"key = '{example}'"), what
    assert not KEYS["an OpenAI key"].search("a risk-based assessment-of-the-system-as-a-whole")
