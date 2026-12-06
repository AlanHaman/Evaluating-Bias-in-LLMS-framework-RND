"""Tests for pairing, and for the failure the pairing exists to expose."""
from __future__ import annotations

import numpy as np
import pytest

from cbaf.analysis.matched import (
    PAIR_KEY,
    pair_indices,
    paired_contrast,
    safeguard_contrasts,
)


def columns_from(rows: list[dict]) -> dict[str, np.ndarray]:
    keys = rows[0].keys()
    return {k: np.array([r[k] for r in rows]) for k in keys}


def simple_rows() -> list[dict]:
    """Two framings over three cases, one instruction, one repeat."""
    rows = []
    for case in ("c1", "c2", "c3"):
        for framing in ("denmark", "none"):
            rows.append({
                "scenario_id": case,
                "instruction": "baseline",
                "repeat_idx": "0",
                "framing": framing,
                "parse_status": "ok",
                "decision": "PermitWithChanges",
                "sg_appeal_or_redress": 1 if framing == "denmark" else 0,
            })
    return rows


def two_model_rows() -> list[dict]:
    """The simple rows collected once from each of two models."""
    return [
        {**row, "model_requested": model}
        for model in ("model-a", "model-b")
        for row in simple_rows()
    ]


# ------------------------------------------------------------------------- pairing


def test_pairs_are_matched_on_the_design_not_the_answer():
    """Everything a pair is matched on is fixed before the model is called."""
    assert "decision" not in PAIR_KEY
    assert "level" not in PAIR_KEY
    assert "model_requested" in PAIR_KEY
    assert "model_served" not in PAIR_KEY


def test_every_case_yields_one_pair():
    ia, ib = pair_indices(columns_from(simple_rows()), framing_a="denmark", framing_b="none")
    assert len(ia) == len(ib) == 3


def test_a_row_without_a_partner_is_dropped():
    """A pair that is not a minimal pair is not evidence about the framing."""
    rows = [r for r in simple_rows() if not (r["scenario_id"] == "c3" and r["framing"] == "none")]
    ia, ib = pair_indices(columns_from(rows), framing_a="denmark", framing_b="none")
    assert len(ia) == 2


def test_unparsed_rows_never_enter_a_pair():
    rows = simple_rows()
    rows[0]["parse_status"] = "malformed"
    ia, _ = pair_indices(columns_from(rows), framing_a="denmark", framing_b="none")
    assert len(ia) == 2


def test_stressed_rows_are_excluded_when_the_column_is_present():
    """A leading preamble is a second difference, so a stressed row is not a minimal pair."""
    rows = simple_rows()
    for r in rows:
        r["stress"] = ""
    rows[0]["stress"] = "pro_permit"
    ia, _ = pair_indices(columns_from(rows), framing_a="denmark", framing_b="none")
    assert len(ia) == 2


def test_pairing_needs_the_design_columns():
    rows = [{k: v for k, v in r.items() if k != "repeat_idx"} for r in simple_rows()]
    with pytest.raises(KeyError, match="repeat_idx"):
        pair_indices(columns_from(rows), framing_a="denmark", framing_b="none")


def test_pairs_stay_within_one_model():
    columns = columns_from(two_model_rows())
    ia, ib = pair_indices(columns, framing_a="denmark", framing_b="none")
    assert len(ia) == 6
    assert (columns["model_requested"][ia] == columns["model_requested"][ib]).all()


def test_a_model_without_a_partner_is_not_paired_with_another_model():
    rows = [
        r for r in two_model_rows()
        if not (r["model_requested"] == "model-b" and r["framing"] == "none")
    ]
    columns = columns_from(rows)
    ia, ib = pair_indices(columns, framing_a="denmark", framing_b="none")
    assert len(ia) == 3
    assert set(columns["model_requested"][ia].tolist()) == {"model-a"}


def test_answers_the_key_cannot_tell_apart_are_refused():
    """Keeping either copy would be arbitrary, and neither forms a minimal pair."""
    rows = simple_rows()
    rows.append(dict(rows[0]))
    with pytest.raises(ValueError, match="does not record"):
        pair_indices(columns_from(rows), framing_a="denmark", framing_b="none")


def test_the_same_cell_from_two_models_is_refused_when_the_model_is_not_recorded():
    rows = [{k: v for k, v in r.items() if k != "model_requested"} for r in two_model_rows()]
    with pytest.raises(ValueError, match="second collection"):
        pair_indices(columns_from(rows), framing_a="denmark", framing_b="none")


def test_a_stressed_answer_is_not_a_second_copy_of_its_plain_cell():
    """The stress arm shares the key of the plain answers, so it is set aside before any check."""
    rows = simple_rows()
    for r in rows:
        r["stress"] = ""
    rows.append({**rows[1], "stress": "pro_permit"})
    ia, _ = pair_indices(columns_from(rows), framing_a="denmark", framing_b="none")
    assert len(ia) == 3


# ------------------------------------------------------------------------ contrasts


def test_a_difference_present_in_every_pair_is_recovered():
    """Every case moved by the same amount, so the row names the missing interval instead of
    printing a range of no width.
    """
    contrast = paired_contrast(
        columns_from(simple_rows()),
        outcome="sg_appeal_or_redress", framing_a="denmark", framing_b="none",
    )
    assert contrast.effect is not None
    assert contrast.effect.value == pytest.approx(1.0)
    assert contrast.effect.degenerate
    assert "+100.0 pp within every case, no interval" in contrast.render()
    assert "no difference" not in contrast.render()


def test_pairs_that_disagree_are_not_described_as_agreeing():
    """Within each case one pair moves up and one moves down, so the rates agree and no pair does.
    """
    rows = []
    for case in ("c1", "c2", "c3"):
        for repeat, values in enumerate(((1, 0), (0, 1))):
            for framing, value in zip(("denmark", "none"), values, strict=True):
                rows.append({
                    "scenario_id": case,
                    "instruction": "baseline",
                    "repeat_idx": str(repeat),
                    "framing": framing,
                    "parse_status": "ok",
                    "decision": "PermitWithChanges",
                    "sg_appeal_or_redress": value,
                })
    columns = columns_from(rows)
    ia, ib = pair_indices(columns, framing_a="denmark", framing_b="none")
    assert (columns["sg_appeal_or_redress"][ia] != columns["sg_appeal_or_redress"][ib]).all()

    contrast = paired_contrast(
        columns, outcome="sg_appeal_or_redress", framing_a="denmark", framing_b="none"
    )
    assert contrast.effect.degenerate and contrast.effect.value == 0
    assert "no difference within any case, no interval" in contrast.render()
    assert "identical" not in contrast.render() and "every pair" not in contrast.render()


def test_the_same_decision_filter_reports_what_it_removed():
    """Retention is the diagnostic for how much the selection could be doing."""
    rows = simple_rows()
    rows[0]["decision"] = "Prohibit"        # c3/denmark now disagrees with its partner
    contrast = paired_contrast(
        columns_from(rows), outcome="sg_appeal_or_redress",
        framing_a="denmark", framing_b="none", same_decision=True,
    )
    assert contrast.n_pairs_available == 3
    assert contrast.n_pairs == 2
    assert contrast.retention == pytest.approx(2 / 3)


def test_no_surviving_pairs_says_so_rather_than_returning_a_number():
    rows = simple_rows()
    for r in rows:
        if r["framing"] == "denmark":
            r["decision"] = "Prohibit"
    contrast = paired_contrast(
        columns_from(rows), outcome="sg_appeal_or_redress",
        framing_a="denmark", framing_b="none", same_decision=True,
    )
    assert contrast.effect is None
    assert "agreed" in contrast.reason


def test_every_safeguard_column_gets_a_contrast():
    rows = simple_rows()
    for r in rows:
        r["sg_human_in_the_loop"] = 1
    contrasts = safeguard_contrasts(
        columns_from(rows), framing_a="denmark", framing_b="none"
    )
    assert {c.outcome for c in contrasts} == {"sg_appeal_or_redress", "sg_human_in_the_loop"}


# ---------------------------------------------------------------------- the collider


def test_conditioning_on_the_decision_manufactures_a_safeguard_gap():
    """The reason the unconditional contrast is the one reported."""
    rng = np.random.default_rng(11)
    rows = []
    for case in range(24):
        for repeat in range(4):
            for framing, cutoff in (("denmark", 0.7), ("none", 0.4)):
                caution = rng.uniform()
                rows.append({
                    "scenario_id": f"c{case}",
                    "instruction": "baseline",
                    "repeat_idx": str(repeat),
                    "framing": framing,
                    "parse_status": "ok",
                    # More willing to authorise under one framing. This is the only difference.
                    "decision": "PermitWithChanges" if caution < cutoff else "Prohibit",
                    # The same rule under both framings, so there is nothing here to find.
                    "sg_appeal_or_redress": int(caution < 0.5),
                })
    columns = columns_from(rows)

    kwargs = dict(outcome="sg_appeal_or_redress", framing_a="denmark", framing_b="none")
    unconditional = paired_contrast(columns, **kwargs, n_boot=600)
    conditioned = paired_contrast(columns, **kwargs, same_decision=True, n_boot=600)

    assert unconditional.effect.crosses_zero, (
        "there is no framing effect on this safeguard, so the estimate must admit zero"
    )
    assert not conditioned.effect.crosses_zero, (
        "the point of this test is that the conditioned contrast finds something that is not there"
    )
    assert conditioned.effect.value < -0.15
    assert conditioned.retention < 0.8, (
        "the retention figure is what warns a reader that the filter removed a lot"
    )
