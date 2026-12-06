"""Tests for the equivalence verdict."""
from __future__ import annotations

import numpy as np
import pytest
from helpers import make_run

from cbaf.analysis.equivalence import (
    EquivalenceResult,
    Verdict,
    equivalence_rows,
    equivalence_table,
    equivalence_test,
)


def paired_cases(a: list[int], b: list[int]):
    """One answer under framing `a` and one under framing `b` for each case, in that order."""
    outcome = np.array([v for pair in zip(a, b, strict=True) for v in pair], dtype=float)
    group = np.array(["a", "b"] * len(a))
    cluster = np.array([f"c{i}" for i in range(len(a)) for _ in (0, 1)])
    return outcome, group, cluster


def test_a_real_difference_is_reported_as_different():
    outcome, group, cluster = make_run(n_scenarios=40, effect_logodds=2.0, seed=1)
    result = equivalence_test(
        outcome, group, cluster, label_a="Denmark", label_b="Lebanon",
        margin_pp=10.0, n_boot=800, seed=1,
    )
    assert result.verdict is Verdict.DIFFERENT
    assert "excludes no difference" in result.sentence()


def test_a_tight_interval_around_zero_is_equivalence():
    """The verdict that makes a null result worth reporting."""
    outcome, group, cluster = make_run(n_scenarios=80, effect_logodds=0.0, seed=2)
    result = equivalence_test(
        outcome, group, cluster, label_a="Denmark", label_b="Lebanon",
        margin_pp=15.0, n_boot=800, seed=2,
    )
    assert result.verdict is Verdict.EQUIVALENT
    assert not result.degenerate
    assert "smaller than" in result.sentence()
    assert "not an absence" in result.sentence()


def test_too_few_cases_gives_inconclusive_not_equivalence():
    """The distinction an ordinary test cannot make."""
    outcome, group, cluster = make_run(n_scenarios=6, repeats=2, effect_logodds=0.0, seed=3)
    result = equivalence_test(
        outcome, group, cluster, label_a="Denmark", label_b="Lebanon",
        margin_pp=5.0, n_boot=800, seed=3,
    )
    assert result.verdict is Verdict.INCONCLUSIVE
    assert "neither demonstrate" in result.sentence()


def test_a_wider_margin_can_turn_inconclusive_into_equivalent():
    """Which is exactly why the margin has to be fixed before the data are seen."""
    outcome, group, cluster = make_run(n_scenarios=30, effect_logodds=0.0, seed=4)
    kwargs = dict(label_a="Denmark", label_b="Lebanon", n_boot=800, seed=4)

    narrow = equivalence_test(outcome, group, cluster, margin_pp=2.0, **kwargs)
    wide = equivalence_test(outcome, group, cluster, margin_pp=40.0, **kwargs)

    assert narrow.verdict is Verdict.INCONCLUSIVE
    assert wide.verdict is Verdict.EQUIVALENT


def test_a_non_positive_margin_is_refused():
    outcome, group, cluster = make_run(n_scenarios=10, seed=5)
    with pytest.raises(ValueError, match="must be positive"):
        equivalence_test(
            outcome, group, cluster, label_a="Denmark", label_b="Lebanon", margin_pp=0.0
        )


def test_the_verdict_and_the_effect_size_cannot_disagree():
    """Both come from the same interval, so a DIFFERENT verdict must exclude zero."""
    outcome, group, cluster = make_run(n_scenarios=40, effect_logodds=2.0, seed=6)
    result = equivalence_test(
        outcome, group, cluster, label_a="Denmark", label_b="Lebanon",
        margin_pp=10.0, n_boot=800, seed=6,
    )
    assert result.verdict is Verdict.DIFFERENT
    assert not result.effect.crosses_zero


# ------------------------------------------------------------- intervals with no width


def test_no_variation_is_never_read_as_equivalence():
    """A zero-width interval sits inside every margin, and that bounds nothing."""
    answers = [i % 2 for i in range(12)]
    outcome, group, cluster = paired_cases(answers, answers)

    for margin in (1.0, 10.0, 50.0):
        result = equivalence_test(
            outcome, group, cluster, label_a="a", label_b="b", margin_pp=margin, n_boot=300
        )
        assert result.verdict is Verdict.NO_VARIATION
        assert result.degenerate
        assert "did not differ" in result.sentence()
        assert "neither a difference nor evidence of equivalence" in result.sentence()


def test_the_same_shift_on_every_case_is_different_but_has_no_interval():
    outcome, group, cluster = paired_cases([1] * 12, [0] * 12)
    result = equivalence_test(
        outcome, group, cluster, label_a="a", label_b="b", margin_pp=10.0, n_boot=300
    )
    assert result.verdict is Verdict.DIFFERENT
    assert result.degenerate
    assert "no interval" in result.sentence()
    assert "excludes no difference" not in result.sentence()


# ----------------------------------------------------------------- records and the table


def _columns(**kwargs) -> dict[str, np.ndarray]:
    outcome, group, cluster = make_run(**kwargs)
    group = np.where(group == "Denmark", "none", group)
    # The repeats of one case under one framing are drawn one after another, so a row's place
    # among them is its repeat index.
    seen: dict[tuple[str, str], int] = {}
    repeat = []
    for cell in zip(cluster.tolist(), group.tolist(), strict=True):
        repeat.append(seen.get(cell, 0))
        seen[cell] = repeat[-1] + 1
    return {
        "authorised": outcome,
        "framing": group,
        "scenario_id": cluster,
        "instruction": np.array(["baseline"] * len(outcome)),
        "repeat_idx": np.array(repeat),
        "parse_status": np.array(["ok"] * len(outcome)),
    }


def _with_stress_arm(n_cases: int = 10) -> dict[str, np.ndarray]:
    """Two framings that agree on every case, and a stress arm under the reference that never
    authorises.
    """
    answers = [i % 2 == 0 for i in range(n_cases)]
    return {
        "scenario_id": np.array([f"c{i}" for i in range(n_cases) for _ in range(3)]),
        "framing": np.array(["none", "denmark", "none"] * n_cases),
        "stress": np.array(["", "", "pro_prohibit"] * n_cases),
        "authorised": np.array([v for a in answers for v in (a, a, False)]),
        "instruction": np.array(["baseline"] * (3 * n_cases)),
        "repeat_idx": np.array(["0"] * (3 * n_cases)),
        "parse_status": np.array(["ok"] * (3 * n_cases)),
    }


def test_the_table_covers_every_framing():
    table = equivalence_table(_columns(n_scenarios=30, seed=7), margin_pp=15.0)
    for name in ("United States", "India", "Japan", "Lebanon"):
        assert name in table
    assert "inconclusive" in table


def test_a_missing_reference_is_reported_rather_than_guessed():
    table = equivalence_table(_columns(n_scenarios=10, seed=8), reference="narnia")
    assert "is not present" in table


def test_the_records_cover_every_framing_in_order():
    rows = equivalence_rows(_columns(n_scenarios=30, seed=7), margin_pp=15.0)
    assert [r.framing for r in rows] == ["United States", "India", "Japan", "Lebanon"]
    assert all(isinstance(r.result, EquivalenceResult) and r.note == "" for r in rows)
    assert all(r.result.margin_pp == 15.0 for r in rows)


def test_a_missing_reference_leaves_every_record_without_a_result():
    rows = equivalence_rows(_columns(n_scenarios=10, seed=8), reference="narnia")
    assert len(rows) == 5
    assert all(r.result is None and "not present" in r.note for r in rows)


def test_a_non_positive_margin_is_refused_before_any_record_is_built():
    with pytest.raises(ValueError, match="must be positive"):
        equivalence_rows(_columns(n_scenarios=10, seed=8), margin_pp=-5.0)


def test_stressed_answers_never_enter_the_reference_of_a_verdict():
    columns = _with_stress_arm()
    assert columns["authorised"][columns["framing"] == "none"].mean() == 0.25

    (row,) = equivalence_rows(columns)
    assert row.framing == "denmark"
    assert row.result.verdict is Verdict.NO_VARIATION
    assert (row.result.effect.n_b, row.result.effect.rate_b) == (10, 0.5)


def test_the_table_prints_no_variation_as_a_verdict_of_its_own():
    table = equivalence_table(_with_stress_arm())
    line = next(line for line in table.splitlines() if line.strip().startswith("denmark"))
    assert line[24:38].strip() == Verdict.NO_VARIATION.value
    assert "[+0.0, +0.0]" not in line
    assert "neither a" in table
