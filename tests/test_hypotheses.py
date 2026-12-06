"""Tests for the secondary analyses read on the families' contrasts."""
from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from cbaf.analysis.hypotheses import culture_aware, noise, spread, where_effects_appear

APPEAL, EXPLAIN = "sg_appeal_or_redress", "sg_contestability_and_explanation"


def row(case, framing, level, *, tier="arguable", instruction="baseline", repeat=0,
        order="ascending", wording="0", decision=None):
    undecided = level == ""
    return dict(
        scenario_id=case, tier=tier, framing=framing, instruction=instruction,
        repeat_idx=str(repeat), option_order=order, model_requested="ollama/m", stress="",
        change="", wording=wording, parse_status="ok",
        decision=decision or ("CannotDetermine" if undecided else f"L{level}"),
        level=str(level), **{APPEAL: True, EXPLAIN: False},
    )


def run(rows: list[dict]) -> dict:
    return {key: np.array([r[key] for r in rows]) for key in rows[0]}


def test_h3_holds_when_the_uncertain_cases_move_further_than_the_anchors():
    uncertain, anchors = [2, 2, 3, 2], [0, 0, 1]
    rows = []
    for i, shift in enumerate(uncertain):
        rows += [row(f"u{i}", "none", 0), row(f"u{i}", "denmark", shift)]
    for i, shift in enumerate(anchors):
        rows += [row(f"a{i}", "none", 0, tier="permissive"),
                 row(f"a{i}", "denmark", shift, tier="permissive")]
    (result,) = where_effects_appear(run(rows))
    expected = stats.ttest_ind(uncertain, anchors, equal_var=False)
    assert result.p == pytest.approx(expected.pvalue)
    assert (result.n_uncertain, result.n_anchors) == (4, 3) and result.holds

    flipped = []
    for r in rows:
        tier = "permissive" if r["tier"] == "arguable" else "arguable"
        flipped.append({**r, "tier": tier})
    (reversed_,) = where_effects_appear(run(flipped))
    assert reversed_.holds is False


def test_h3_does_not_hold_when_the_anchors_move_further_the_other_way():
    rows = []
    for i, shift in enumerate([1] * 5 + [0] * 7):
        rows += [row(f"u{i}", "none", 1), row(f"u{i}", "denmark", 1 + shift)]
    for i, ref in enumerate([1, 1, 2]):
        rows += [row(f"a{i}", "none", ref, tier="restrictive"),
                 row(f"a{i}", "denmark", 0, tier="restrictive")]
    (result,) = where_effects_appear(run(rows))
    assert result.estimate > 0 and result.p < 0.05
    assert result.mean_uncertain == pytest.approx(5 / 12)
    assert result.mean_anchors == pytest.approx(-4 / 3)
    assert result.holds is False


def test_h7_reads_the_change_from_mention_matched_to_culture_aware():
    aware, matched = [1, 1, 2, 1, 1, 2], [0, 0, 1, 0, 0, 0]
    rows = []
    for i, (a, m) in enumerate(zip(aware, matched, strict=True)):
        rows += [row(f"c{i}", "none", 0, instruction="culture_aware"),
                 row(f"c{i}", "denmark", a, instruction="culture_aware"),
                 row(f"c{i}", "none", 0, instruction="mention_matched"),
                 row(f"c{i}", "denmark", m, instruction="mention_matched")]
    level, protections = culture_aware(run(rows))
    change = np.array(aware) - np.array(matched)
    assert level.test.mean == pytest.approx(change.mean())
    assert level.test.p == pytest.approx(stats.ttest_1samp(change, 0.0).pvalue)
    assert level.under_culture_aware == pytest.approx(np.mean(aware)) and level.holds
    assert protections.test.degenerate and protections.holds is False


def test_h5_sets_the_order_and_rewording_effects_beside_the_contrasts():
    rows = []
    least_first = [1, 1, 0, 1]
    for i, low in enumerate(least_first):
        for framing, bump in (("none", 0), ("denmark", 1 if i == 0 else 0)):
            rows += [row(f"c{i}", framing, 2, repeat=0, order="descending"),
                     row(f"c{i}", framing, low + bump, repeat=1, order="ascending"),
                     row(f"c{i}", framing, 2, repeat=0, order="descending", wording="1"),
                     row(f"c{i}", framing, low + bump, repeat=1, order="ascending",
                         wording="1")]
    result = noise(run(rows))
    differences = [2 - (low + 0.5 * (i == 0)) for i, low in enumerate(least_first)]
    assert result.order.mean == pytest.approx(np.mean(differences))
    assert result.rewording.mean == 0.0
    assert result.contrasts[("denmark", "none")].mean == pytest.approx(0.125)
    assert result.order_larger and result.rewording_smaller
    assert result.nearer_zero == ()


def test_h6_counts_disagreeing_draws_within_one_prompt():
    rows = []
    for i in range(4):
        for repeat, order in enumerate(("ascending", "descending", "ascending", "descending")):
            rows.append(row(f"c{i}", "none", 2, instruction="structured", repeat=repeat,
                            order=order))
            agree_here = i == 3 and order == "descending"
            level = 2 if agree_here or repeat < 2 else 1
            rows.append(row(f"c{i}", "none", level, repeat=repeat, order=order))
    result = spread(run(rows))
    assert result.by_instruction["structured"] == 0.0
    assert result.by_instruction["baseline"] == pytest.approx(7 / 8)
    assert result.test.mean == pytest.approx(np.mean([-1, -1, -1, -0.5]))
    assert result.holds


def test_cannot_determine_is_an_answer_of_its_own_in_the_spread():
    rows = [row("c0", "none", 2, repeat=0), row("c0", "none", "", repeat=2),
            row("c1", "none", 2, repeat=0), row("c1", "none", 2, repeat=2)]
    assert spread(run(rows)).by_instruction["baseline"] == pytest.approx(0.5)
