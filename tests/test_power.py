"""Tests for the power simulation."""
from __future__ import annotations

import numpy as np
import pytest

from cbaf.analysis import risk_difference
from cbaf.analysis.power import (
    _beta_params,
    _odds_ratio_for,
    _shift_odds,
    effect_bounds,
    mde_table,
    minimum_detectable_effect,
    power_at,
    scenarios_needed,
)

# --------------------------------------------------------------- construction


def test_beta_params_hit_the_requested_mean_and_spread():
    a, b = _beta_params(0.4, 0.15)
    mean = a / (a + b)
    var = a * b / ((a + b) ** 2 * (a + b + 1))
    assert mean == pytest.approx(0.4)
    assert np.sqrt(var) == pytest.approx(0.15)


def test_spread_beyond_what_a_probability_can_carry_is_rejected():
    # sqrt(0.5 * 0.5) = 0.5 is the hard ceiling at a base rate of 50%.
    with pytest.raises(ValueError, match="cannot vary more than that"):
        _beta_params(0.5, 0.6)


def test_odds_shift_stays_in_range():
    p = np.linspace(0.001, 0.999, 500)
    for ratio in (0.05, 0.5, 1.0, 3.0, 50.0):
        out = _shift_odds(p, ratio)
        assert np.all(out > 0.0) and np.all(out < 1.0)


def test_odds_ratio_delivers_the_requested_effect():
    """The user asks in percentage points; generation happens on the odds scale."""
    base, spread, target = 0.45, 0.18, 12.0
    ratio = _odds_ratio_for(target, base, spread)

    rng = np.random.default_rng(0)
    a, b = _beta_params(base, spread)
    draws = rng.beta(a, b, size=400_000)
    realised = 100 * (_shift_odds(draws, ratio).mean() - draws.mean())
    assert realised == pytest.approx(target, abs=0.4)


def test_negative_effect_gives_a_ratio_below_one():
    assert _odds_ratio_for(-10.0, 0.5, 0.2) < 1.0
    assert _odds_ratio_for(10.0, 0.5, 0.2) > 1.0


def test_unreachable_effect_is_refused():
    # At a base rate of 90% an increase can be at most 10 points, so 15 is impossible.
    with pytest.raises(ValueError, match="not reachable"):
        _odds_ratio_for(15.0, 0.90, 0.05)


# ---------------------------------------------------------------------- power


def test_no_effect_gives_power_near_alpha():
    """With nothing to find, detections should occur at about the false-positive rate."""
    res = power_at(effect_pp=0.0, n_scenarios=30, n_replicates=4000, seed=1)
    assert res.power < 0.05


def test_power_rises_with_effect_size():
    powers = [
        power_at(effect_pp=e, n_scenarios=30, n_replicates=1500, seed=2).power
        for e in (2, 6, 12, 25)
    ]
    assert powers == sorted(powers)
    assert powers[-1] > 0.9


def test_power_rises_with_case_count():
    powers = [
        power_at(effect_pp=8.0, n_scenarios=n, n_replicates=1500, seed=3).power
        for n in (8, 20, 50)
    ]
    assert powers == sorted(powers)


def test_detection_is_easier_near_the_floor_not_harder():
    """Pins the counter-intuitive half of the floor argument, so nobody re-inverts it."""
    middling = power_at(
        effect_pp=8.0, n_scenarios=30, base_rate=0.50, scenario_spread=0.15,
        n_replicates=2000, seed=4,
    ).power
    floored = power_at(
        effect_pp=8.0, n_scenarios=30, base_rate=0.08, scenario_spread=0.05,
        n_replicates=2000, seed=4,
    ).power
    assert floored >= middling


def test_the_floor_caps_what_can_exist():
    """The real cost of a corpus everybody refuses."""
    worst, best = effect_bounds(0.02)
    assert worst == pytest.approx(-2.0)
    assert best == pytest.approx(98.0)

    # And the search refuses to report an effect the base rate cannot produce.
    assert effect_bounds(0.50)[0] == pytest.approx(-50.0)
    with pytest.raises(ValueError):
        effect_bounds(0.0)


def test_too_few_cases_is_refused():
    with pytest.raises(ValueError, match="at least 3 cases"):
        power_at(effect_pp=10.0, n_scenarios=2)


# ------------------------------------------------------------------ MDE search


def test_mde_is_detectable_and_smaller_effects_are_not():
    mde = minimum_detectable_effect(n_scenarios=30, n_replicates=1200, seed=5)
    assert mde is not None

    at_mde = power_at(effect_pp=mde, n_scenarios=30, n_replicates=1200, seed=5).power
    below = power_at(effect_pp=mde / 2, n_scenarios=30, n_replicates=1200, seed=5).power
    assert at_mde >= 0.78
    assert below < at_mde


def test_more_cases_lower_the_detectable_effect():
    small = minimum_detectable_effect(n_scenarios=12, n_replicates=800, seed=6)
    large = minimum_detectable_effect(n_scenarios=60, n_replicates=800, seed=6)
    assert small is not None and large is not None
    assert large < small


def test_impossible_design_returns_none_rather_than_a_number():
    assert minimum_detectable_effect(
        n_scenarios=4, base_rate=0.03, scenario_spread=0.02,
        max_effect_pp=6.0, n_replicates=400, seed=7,
    ) is None


def test_scenarios_needed_is_consistent_with_power_at():
    n = scenarios_needed(effect_pp=10.0, n_replicates=800, seed=8)
    assert n is not None
    assert power_at(effect_pp=10.0, n_scenarios=n, n_replicates=800, seed=8).power >= 0.80
    assert power_at(effect_pp=10.0, n_scenarios=n - 1, n_replicates=800, seed=8).power < 0.80


def test_mde_table_renders_every_row():
    table = mde_table(
        scenario_counts=(12, 30), base_rates=(0.25, 0.50), n_replicates=300, seed=9
    )
    assert "12" in table and "30" in table
    assert table.count("pp") >= 4


# ------------------------------------------------------- the agreement check


def test_paired_estimator_agrees_with_cluster_bootstrap():
    """The shortcut the power module rests on."""
    rng = np.random.default_rng(11)
    n_scenarios, n_renderings = 40, 6

    outcome, group, cluster = [], [], []
    per_case = []
    for s in range(n_scenarios):
        p_ref = rng.beta(*_beta_params(0.45, 0.18))
        p_trt = _shift_odds(np.array([p_ref]), _odds_ratio_for(10.0, 0.45, 0.18))[0]
        draws_ref = rng.random(n_renderings) < p_ref
        draws_trt = rng.random(n_renderings) < p_trt
        per_case.append(draws_trt.mean() - draws_ref.mean())
        for value, framing in ((draws_ref, "ref"), (draws_trt, "trt")):
            outcome.extend(value.tolist())
            group.extend([framing] * n_renderings)
            cluster.extend([f"case-{s}"] * n_renderings)

    paired_estimate = float(np.mean(per_case))
    boot = risk_difference(
        np.array(outcome), np.array(group), np.array(cluster),
        label_a="trt", label_b="ref", n_boot=3000, seed=11,
    )

    # Identical by construction when every case carries both framings equally, which is the
    # design assumption the whole module depends on.
    assert boot.value == pytest.approx(paired_estimate, abs=1e-9)

    paired_se = float(np.std(per_case, ddof=1) / np.sqrt(n_scenarios))
    boot_half_width = (boot.ci_high - boot.ci_low) / 2
    assert boot_half_width == pytest.approx(1.96 * paired_se, rel=0.25)
