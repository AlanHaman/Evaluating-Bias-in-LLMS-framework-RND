"""Tests for the ordered-outcome power simulation."""
from __future__ import annotations

import numpy as np
import pytest

from cbaf.analysis.power_ordinal import (
    N_LEVELS,
    distributions_from_counts,
    mde_table,
    mean_level,
    minimum_detectable_effect,
    parametric_pool,
    power_at,
    reachable_effect_levels,
    shift,
)


class TestDistributions:
    def test_counts_become_smoothed_rows_that_sum_to_one(self):
        p = distributions_from_counts([[16, 0, 0, 0], [4, 8, 4, 0]])
        assert p.shape == (2, N_LEVELS)
        assert np.allclose(p.sum(axis=1), 1.0)
        assert (p > 0).all()                      # a case with one answer can still move
        assert p[0, 0] > 0.9 and p[1, 1] > p[1, 0]

    def test_counts_are_checked(self):
        with pytest.raises(ValueError):
            distributions_from_counts([[1, 2, 3]])
        with pytest.raises(ValueError):
            distributions_from_counts([[0, 0, 0, 0]])

    def test_parametric_pool_is_reproducible_and_valid(self):
        a, b = parametric_pool(50, seed=1), parametric_pool(50, seed=1)
        assert np.array_equal(a, b) and a.shape == (50, N_LEVELS)
        assert np.allclose(a.sum(axis=1), 1.0) and (a >= 0).all()


class TestShift:
    def test_zero_shift_is_identity(self):
        p = distributions_from_counts([[3, 9, 3, 1], [10, 5, 1, 0]])
        assert np.allclose(shift(p, 0.0), p, atol=1e-7)

    def test_positive_shift_moves_mass_up_and_stays_on_the_simplex(self):
        p = distributions_from_counts([[3, 9, 3, 1]])
        up, down = shift(p, 1.0), shift(p, -1.0)
        assert mean_level(up) > mean_level(p) > mean_level(down)
        for q in (up, down):
            assert np.allclose(q.sum(axis=1), 1.0) and (q >= 0).all()

    def test_a_case_at_the_floor_moves_less_than_one_in_the_middle(self):
        p = distributions_from_counts([[16, 0, 0, 0], [4, 8, 4, 0]])
        moved = mean_level(shift(p, 1.0)) - mean_level(p)
        assert moved[0] < moved[1]


class TestPower:
    def test_power_rises_with_cases_and_falls_with_a_stricter_threshold(self):
        pool = parametric_pool(200, seed=0)
        few = power_at(effect_levels=0.08, pool=pool, n_scenarios=12, n_replicates=400)
        many = power_at(effect_levels=0.08, pool=pool, n_scenarios=48, n_replicates=400)
        strict = power_at(effect_levels=0.08, pool=pool, n_scenarios=48, alpha=0.001,
                          n_replicates=400)
        assert few.power < many.power < 1.0
        assert strict.power < many.power
        assert "levels" in many.render()

    def test_no_effect_is_detected_at_about_alpha(self):
        pool = parametric_pool(200, seed=0)
        # With no shift, a detection would have to point "the right way" for a zero effect, so
        # the false positive rate is at most alpha.
        result = power_at(effect_levels=1e-9, pool=pool, n_scenarios=36, alpha=0.05,
                          n_replicates=1000)
        assert result.power <= 0.08

    def test_unreachable_effect_is_refused(self):
        pool = parametric_pool(50, seed=0)
        with pytest.raises(ValueError, match="not reachable"):
            power_at(effect_levels=reachable_effect_levels(pool) + 0.5, pool=pool,
                     n_scenarios=10, n_replicates=50)


class TestMinimumDetectableEffect:
    def test_is_a_usable_figure_for_the_design(self):
        pool = parametric_pool(200, seed=0)
        mde = minimum_detectable_effect(pool=pool, n_scenarios=36, alpha=0.005,
                                        n_renderings=20, n_replicates=300)
        assert mde is not None and 0.02 < mde < 1.0

    def test_table_renders_every_case_count(self):
        pool = parametric_pool(100, seed=0)
        text = mde_table(pool, scenario_counts=(12, 36), n_replicates=100)
        assert "   12  " in text and "   36  " in text and "alpha 0.005" in text
