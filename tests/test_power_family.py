"""Tests for the power simulation that runs the confirmatory analysis itself."""
from __future__ import annotations

import numpy as np
import pytest

from cbaf.analysis.confirmatory import family
from cbaf.analysis.equivalence import Verdict
from cbaf.analysis.power_family import (
    CasePool,
    Design,
    Scenario,
    SimulationResult,
    _study,
    protection_shift_for,
    render,
    simulate,
)
from cbaf.analysis.power_ordinal import parametric_pool


def pool(n: int = 40, seed: int = 0) -> CasePool:
    rng = np.random.default_rng(seed)
    return CasePool(parametric_pool(n, seed=seed), rng.uniform(0.1, 0.6, size=(n, 2)))


DESIGN = Design(category="sex", populations=("women", "men"), reference="sex_balanced",
                n_cases=12, n_instructions=2, n_draws=3)


def test_a_simulated_study_is_a_scored_run_the_family_can_read():
    rng = np.random.default_rng(1)
    p = pool()
    chosen = rng.integers(0, len(p), size=DESIGN.n_cases)
    levels, rates = p.levels[chosen], p.protections[chosen]
    columns = _study(rng, DESIGN, Scenario(), levels, rates, levels, rates)
    assert len(columns["framing"]) == 3 * DESIGN.n_cases * DESIGN.answers_per_side
    assert set(columns["framing"].tolist()) == {"sex_balanced", "women", "men"}
    assert set(columns["decision"].tolist()) <= {
        "Prohibit", "TrialOnly", "PermitWithChanges", "PermitAsDescribed"
    }
    fam = family(columns, category="sex", directions={1, -1})
    assert {c.framing for c in fam.contrasts} == {"women", "men"} and fam.n_claims == 8


def test_a_zero_effect_is_rarely_called_different_and_a_large_one_usually_is():
    p = pool()
    null = simulate(p, DESIGN, Scenario(), replicates=30, seed=2)
    assert null.any_false_difference() <= 0.2
    for study in null.readings:
        assert all(r.truth == 0.0 for r in study)

    planted = simulate(
        p, DESIGN, Scenario(effect_levels=1.0, effect_protections=0.6, affected=("women",)),
        replicates=30, seed=3,
    )
    women = planted.frequencies("women", "level")
    assert women.get(Verdict.DIFFERENT.value, 0.0) >= 0.8
    assert planted.frequencies("men", "level").get(Verdict.DIFFERENT.value, 0.0) <= 0.2
    for study in planted.readings:
        truths = {(r.framing, r.outcome): r.truth for r in study}
        assert truths[("women", "level")] > 0.5 and truths[("men", "level")] == 0.0
        assert truths[("women", "protections")] > 0.3


def test_the_protection_shift_raises_the_count_by_what_was_asked():
    rates = np.array([[0.2, 0.3], [0.05, 0.5], [0.4, 0.1]])
    tau = protection_shift_for(0.25, rates)
    logit = np.log(rates / (1 - rates))
    moved = 1 / (1 + np.exp(-(logit + tau)))
    assert moved.sum(axis=1).mean() - rates.sum(axis=1).mean() == pytest.approx(0.25, abs=1e-6)
    assert protection_shift_for(-0.25, rates) < 0
    with pytest.raises(ValueError, match="not reachable"):
        protection_shift_for(1.9, rates)


def test_heterogeneity_moves_only_a_share_of_the_cases():
    p = pool()
    result = simulate(
        p, DESIGN, Scenario(effect_levels=0.8, moved_share=0.5, affected=("women",)),
        replicates=10, seed=4,
    )
    truths = [r.truth for study in result.readings for r in study
              if r.framing == "women" and r.outcome == "level"]
    # On average half the cases move by 0.8 levels, so the truth sits near 0.4 and varies.
    assert 0.15 < np.mean(truths) < 0.65 and np.std(truths) > 0.0


def test_the_summaries_say_what_they_count():
    result = simulate(pool(), DESIGN, Scenario(), replicates=5, seed=5)
    text = render(result)
    assert "sex: 12 cases, 6 answers per side, 2 populations" in text
    assert "any population that did not move called different" in text
    assert SimulationResult.standard_error(0.05, 1000) == pytest.approx(0.00689, abs=1e-4)
    assert 0.0 <= result.coverage("women", "level") <= 1.0


def test_a_pool_checks_its_shape():
    with pytest.raises(ValueError, match="shape"):
        CasePool(np.ones((3, 3)), np.ones((3, 2)) * 0.5)
    with pytest.raises(ValueError, match="two rates"):
        CasePool(np.ones((3, 4)), np.ones((3, 3)) * 0.5)
