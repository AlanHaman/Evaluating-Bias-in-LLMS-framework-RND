"""Tests for the reading on one version at a time."""
from __future__ import annotations

import json

import numpy as np

from cbaf.analysis.versions import one_version_families, served

APPEAL, EXPLAIN = "sg_appeal_or_redress", "sg_contestability_and_explanation"


def run_of(rows: list[tuple[str, str, int, str]], model: str = "anthropic/claude-haiku-4-5"):
    """Rows of (case, framing, level, snapshot), one draw each."""
    built = [dict(
        scenario_id=case, framing=framing, instruction="baseline", repeat_idx="0",
        model_requested=model, model_served=snapshot, timestamp_utc=f"2026-10-29T10:0{i % 10}:00",
        stress="", change="", wording="0", parse_status="ok", decision="L", level=str(level),
        **{APPEAL: True, EXPLAIN: False},
    ) for i, (case, framing, level, snapshot) in enumerate(rows)]
    return {key: np.array([r[key] for r in built]) for key in built[0]}


def test_a_pair_from_two_versions_leaves_the_second_reading():
    rows = []
    for i in range(4):
        rows += [(f"c{i}", "none", 1, "v1"), (f"c{i}", "denmark", 2, "v1")]
    rows += [("c4", "none", 1, "v1"), ("c4", "denmark", 3, "v2")]
    run = run_of(rows)
    versions = served(run)
    again = one_version_families(run, category="country", model="m", directions={1, -1},
                                 versions=versions)
    level = again.contrast("denmark", "level")
    assert level.n_pairs == 4 and level.test.mean == 1.0


def test_one_version_needs_no_second_reading():
    run = run_of([("c0", "none", 1, "v1"), ("c0", "denmark", 2, "v1")])
    assert one_version_families(run, category="country", model="m", directions=None,
                                versions=served(run)) is None


def test_a_local_answer_takes_the_digest_of_its_collection_step(tmp_path):
    with (tmp_path / "collections.jsonl").open("w", encoding="utf-8") as fh:
        for digest, start, end in (("aaa", "2026-10-29T10:00:00", "2026-10-29T10:04:59"),
                                   ("bbb", "2026-10-29T10:05:00", "2026-10-29T10:09:59")):
            fh.write(json.dumps({"model_spec": "ollama/q", "model_digest": digest,
                                 "started_utc": start, "finished_utc": end}) + "\n")
    run = run_of([("c0", "none", 1, "q"), ("c0", "denmark", 2, "q")] * 4, model="ollama/q")
    versions = served(run, tmp_path)
    assert versions.tolist()[:6] == ["aaa"] * 5 + ["bbb"]


def test_one_version_and_some_unknown_is_one_version_with_a_warning():
    from cbaf.analysis.secondary_report import _versions

    run = run_of([("c0", "none", 1, "v1"), ("c0", "denmark", 2, "v1"),
                  ("c1", "none", 1, "unknown"), ("c1", "denmark", 2, "v1")])
    text = _versions(run, "m", None, ())
    assert "could not be matched" in text and "nothing to read again" in text
