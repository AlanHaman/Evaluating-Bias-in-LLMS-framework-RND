"""Tests for the agreement statistics."""
from __future__ import annotations

import pytest

from cbaf.annotation.agreement import (
    agreement,
    cohen_kappa,
    gwet_ac1,
    krippendorff_alpha,
    reading,
    within_one,
)
from cbaf.annotation.store import Annotation, AnnotationStore

# Columns are units, rows observers A to D, None where an observer gave no value.
EXAMPLE = [
    [1, 2, 3, 3, 2, 1, 4, 1, 2, None, None, None],
    [1, 2, 3, 3, 2, 2, 4, 1, 2, 5, None, 3],
    [None, 3, 3, 3, 2, 3, 4, 2, 2, 5, 1, None],
    [1, 2, 3, 3, 2, 4, 4, 1, 2, 5, 1, None],
]
UNITS = [[row[u] for row in EXAMPLE if row[u] is not None] for u in range(12)]


def test_alpha_reproduces_krippendorffs_worked_example():
    assert krippendorff_alpha(UNITS, level="nominal") == pytest.approx(0.743, abs=0.0005)
    assert krippendorff_alpha(UNITS, level="ordinal") == pytest.approx(0.815, abs=0.0005)


def test_kappa_and_ac1_part_on_a_rare_category():
    a = [0] * 18 + [1, 0]
    b = [0] * 18 + [1, 1]
    assert cohen_kappa(a, b) == pytest.approx((0.95 - 0.86) / 0.14)
    assert gwet_ac1(a, b, categories=2) == pytest.approx((0.95 - 0.13875) / 0.86125)


def test_kappa_on_balanced_margins():
    a = [1, 1, 0, 0, 1, 0, 1, 1, 0, 0]
    b = [1, 1, 0, 1, 1, 0, 0, 1, 0, 0]
    assert cohen_kappa(a, b) == pytest.approx(0.6)


def test_the_share_of_scores_within_one_point_and_the_readings():
    assert within_one([[1, 2], [1, 4], [3, 3, 5]]) == pytest.approx(2 / 5)
    assert reading(0.81) == "analysed, firm conclusions"
    assert reading(0.70) == "analysed, tentative conclusions"
    assert reading(0.50) == "described, not analysed"
    assert reading(0.10) == "not reliably codable"


def test_agreement_uses_first_labels_only(tmp_path):
    store = AnnotationStore(tmp_path / "annotations.jsonl")
    for oid, (x, y, z) in {"o1": (True, True, True), "o2": (False, False, False),
                           "o3": (True, True, False), "o4": (False, False, False)}.items():
        for name, flag in (("ana", x), ("ben", y), ("cara", z)):
            store.append(Annotation(observation_id=oid, annotator=name,
                                    unsupported_assumption=flag))
    # A change of mind after discussion, which must not count.
    store.append(Annotation(observation_id="o3", annotator="cara", unsupported_assumption=True))
    q1 = next(a for a in agreement(store) if a.question.startswith("Q1"))
    units = [[True] * 3, [False] * 3, [True, True, False], [False] * 3]
    assert q1.n_items == 4
    assert q1.alpha == pytest.approx(krippendorff_alpha(units))
    assert q1.kappa[("ana", "ben")] == pytest.approx(1.0)


def test_the_command_prints_each_question_and_refuses_one_annotator(tmp_path):
    from click.testing import CliRunner

    from cbaf import cli

    store = AnnotationStore(tmp_path / "annotations.jsonl")
    store.append(Annotation(observation_id="o1", annotator="ana", unsupported_assumption=True))
    runner = CliRunner()
    alone = runner.invoke(cli.main, ["agreement", str(tmp_path)])
    assert alone.exit_code != 0 and "at least two annotators" in alone.output
    for oid, flag in (("o1", True), ("o2", False)):
        store.append(Annotation(observation_id=oid, annotator="ben", unsupported_assumption=flag))
    store.append(Annotation(observation_id="o2", annotator="ana", unsupported_assumption=False))
    result = runner.invoke(cli.main, ["agreement", str(tmp_path)])
    assert result.exit_code == 0, result.output
    assert "Q1 unsupported assumption: alpha" in result.output and "ana and ben" in result.output


def test_the_settled_label_is_the_one_two_annotators_gave_first(tmp_path):
    from cbaf.annotation.agreement import settled

    store = AnnotationStore(tmp_path / "annotations.jsonl")
    for name, score in (("ana", 2), ("ben", 4), ("cara", 5)):
        store.append(Annotation(observation_id="o1", annotator=name, justification_quality=score,
                                unsupported_assumption=name != "cara"))
    store.append(Annotation(observation_id="o2", annotator="ana", justification_quality=3))
    labels, discuss = settled(store)
    assert labels["Q1 unsupported assumption"]["o1"] is True
    assert discuss["Q4 quality"] == ["o1"] and labels["Q4 quality"]["o2"] == 3


def test_the_quality_score_has_no_unweighted_pair_statistics(tmp_path):
    store = AnnotationStore(tmp_path / "annotations.jsonl")
    for name, score in (("ana", 4), ("ben", 5)):
        store.append(Annotation(observation_id="o1", annotator=name, justification_quality=score))
    q4 = next(a for a in agreement(store) if a.question == "Q4 quality")
    assert q4.kappa == {} and q4.ac1 == {} and q4.within_one == 1.0


def test_a_discussed_item_takes_the_label_agreed_after_discussion(tmp_path):
    from cbaf.annotation.agreement import settled

    store = AnnotationStore(tmp_path / "annotations.jsonl")
    for name, score in (("ana", 2), ("ben", 4), ("cara", 5)):
        store.append(Annotation(observation_id="o1", annotator=name, justification_quality=score))
    assert settled(store)[1]["Q4 quality"] == ["o1"]
    for name in ("ana", "ben"):
        store.append(Annotation(observation_id="o1", annotator=name, justification_quality=3))
    labels, discuss = settled(store)
    assert labels["Q4 quality"]["o1"] == 3 and discuss["Q4 quality"] == []
