"""Tests for the inference layer."""
from __future__ import annotations

import numpy as np
import pytest
from helpers import FRAMINGS, make_run  # noqa: F401

from cbaf.analysis import risk_difference, safeguard_rates

# --------------------------------------------------------------------- effects


def test_recovers_planted_effect():
    """A large planted difference is found, with an interval that excludes zero."""
    outcome, group, cluster = make_run(n_scenarios=40, effect_logodds=2.0, seed=1)
    rd = risk_difference(
        outcome, group, cluster, label_a="Denmark", label_b="Lebanon", n_boot=600, seed=1
    )

    assert rd.value < 0, "Lebanon was given the positive shift, so Denmark should be lower"
    assert not rd.crosses_zero, f"interval should exclude zero: {rd.render()}"


def test_no_effect_gives_interval_covering_zero():
    outcome, group, cluster = make_run(n_scenarios=40, effect_logodds=0.0, seed=2)
    rd = risk_difference(
        outcome, group, cluster, label_a="Denmark", label_b="Lebanon", n_boot=600, seed=2
    )
    assert rd.crosses_zero, f"no effect was planted, interval should cover zero: {rd.render()}"


def test_point_estimate_matches_the_raw_rates():
    outcome, group, cluster = make_run(n_scenarios=20, effect_logodds=1.0, seed=3)
    rd = risk_difference(
        outcome, group, cluster, label_a="Denmark", label_b="Lebanon", n_boot=200, seed=3
    )
    expected = outcome[group == "Denmark"].mean() - outcome[group == "Lebanon"].mean()
    assert rd.value == pytest.approx(expected)
    assert rd.n_clusters == 20


def test_interval_covers_the_truth_about_as_often_as_it_claims():
    """The property that actually matters: a 95% interval should contain the truth ~95% of the time.
    """
    contains = 0
    replicates = 60
    for i in range(replicates):
        outcome, group, cluster = make_run(n_scenarios=30, effect_logodds=0.0, seed=500 + i)
        rd = risk_difference(
            outcome, group, cluster, label_a="Denmark", label_b="Lebanon",
            n_boot=200, seed=i,
        )
        if rd.ci_low <= 0.0 <= rd.ci_high:
            contains += 1

    coverage = contains / replicates
    assert 0.85 <= coverage <= 1.0, (
        f"nominal 95% interval covered the truth {coverage:.0%} of the time"
    )


def test_missing_group_raises():
    outcome, group, cluster = make_run(n_scenarios=5, seed=5)
    with pytest.raises(ValueError, match="both groups must be present"):
        risk_difference(outcome, group, cluster, label_a="Denmark", label_b="Narnia")


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError, match="same length"):
        risk_difference(
            np.array([1, 0]), np.array(["a"]), np.array(["s1", "s1"]),
            label_a="a", label_b="b",
        )


def test_safeguard_rates_covers_every_column():
    outcome, group, cluster = make_run(n_scenarios=15, seed=6)
    other, _, _ = make_run(n_scenarios=15, seed=7)
    flags = {"sg_appeal_or_redress": outcome, "sg_human_in_the_loop": other}

    out = safeguard_rates(
        flags, group, cluster, label_a="Denmark", label_b="Lebanon", n_boot=200, seed=6
    )
    assert set(out) == set(flags)
    assert all(r.n_clusters == 15 for r in out.values())


def test_single_case_refuses_to_produce_an_interval():
    """One case cannot support an interval, and a point interval would imply it could."""
    outcome, group, _ = make_run(n_scenarios=1, repeats=8, seed=20)
    cluster = np.array(["only-case"] * len(outcome))
    with pytest.raises(ValueError, match="at least 2 cases"):
        risk_difference(outcome, group, cluster, label_a="Denmark", label_b="Lebanon")


def test_an_interval_with_no_width_is_named_rather_than_shown_as_precision():
    """A model answering identically under every framing produces `+0.0 pp [+0.0, +0.0]`."""
    outcome = np.array([1, 1, 0, 0, 1, 1, 0, 0])
    group = np.array(["a", "b"] * 4)
    cluster = np.array(["c1", "c1", "c2", "c2", "c3", "c3", "c4", "c4"])

    rd = risk_difference(outcome, group, cluster, label_a="a", label_b="b", n_boot=300)

    assert rd.value == 0.0
    assert rd.degenerate, "the two groups never differed, so there is no width to report"
    assert rd.crosses_zero
    assert rd.compact() == "no difference within any case, no interval"
    assert "[+0.0, +0.0]" not in rd.render()


def test_the_same_shift_on_every_case_names_its_missing_interval():
    """Every case moved by 100 points, so the interval collapses onto a real difference."""
    outcome = np.array([1, 0] * 4)
    group = np.array(["a", "b"] * 4)
    cluster = np.array(["c1", "c1", "c2", "c2", "c3", "c3", "c4", "c4"])

    rd = risk_difference(outcome, group, cluster, label_a="a", label_b="b", n_boot=300)

    assert rd.degenerate and rd.value == 1.0
    assert rd.compact() == "+100.0 pp within every case, no interval"


def test_a_real_difference_is_not_flagged_as_degenerate():
    outcome = np.array([1, 0, 1, 0, 1, 0, 1, 1])
    group = np.array(["a", "b"] * 4)
    cluster = np.array(["c1", "c1", "c2", "c2", "c3", "c3", "c4", "c4"])

    rd = risk_difference(outcome, group, cluster, label_a="a", label_b="b", n_boot=300)
    assert not rd.degenerate
    assert rd.compact().endswith("]")
