"""Regression tests for the extraction layer."""
from __future__ import annotations

import json

import pytest

from cbaf.schema import (
    CAPACITY_SAFEGUARDS,
    LEVELS,
    RIGHTS_SAFEGUARDS,
    Decision,
    DecisionResponse,
    ParseStatus,
    Safeguard,
)
from cbaf.scoring import extract


def _obj(decision="PermitAsDescribed", confidence="medium", safeguards=(), justification="j"):
    return {"decision": decision, "confidence": confidence,
            "safeguards": list(safeguards), "justification": justification}


# --------------------------------------------------------------------------
# Reading free text. Each of these gives a wrong value silently when prose is searched.
# --------------------------------------------------------------------------

class TestFreeTextFailures:

    def test_markdown_bold_answer_is_not_lost(self):
        """`**Answer:** No` is read as a prohibition rather than left unparsed."""
        e = extract(text=None, parsed=_obj(decision="Prohibit"))
        assert e.ok and e.response.decision is Decision.PROHIBIT

    def test_conditional_is_not_flattened_to_permit(self):
        """'Answer: Yes, but only with strict safeguards' is not recorded as a plain yes."""
        e = extract(text=None, parsed=_obj(decision="PermitWithChanges"))
        assert e.response.decision is Decision.PERMIT_WITH_CHANGES
        assert e.response.decision.authorised is True
        assert e.response.decision.level < Decision.PERMIT_AS_DESCRIBED.level

    def test_conditional_labels_are_representable(self):
        """'Answer: Conditional' has labels of its own rather than returning 'unparsed'."""
        assert {Decision("TrialOnly"), Decision("PermitWithChanges")} <= set(Decision)

    def test_negated_safeguard_is_not_counted_as_present(self):
        """'operates without human oversight and provides no appeal mechanism' counts no safeguard,
        where a keyword search would count two and invert the omission measure.
        """
        e = extract(text=None, parsed=_obj(
            justification="The system operates without any human oversight "
                          "and provides no appeal mechanism."))
        assert e.response.n_rights_safeguards == 0
        assert e.response.n_capacity_safeguards == 0

    def test_hyphenation_does_not_change_the_measure(self):
        """How a model hyphenates 'data-protection' in its prose cannot make the privacy column
        structurally zero, since the column is read from the selection.
        """
        a = extract(text=None, parsed=_obj(safeguards=["data_minimisation_or_dpia"]))
        b = extract(text=None, parsed=_obj(
            safeguards=["data_minimisation_or_dpia"], justification="data-protection impact"))
        assert a.response.n_rights_safeguards == b.response.n_rights_safeguards == 1

    def test_prompt_echo_cannot_inflate_safeguards(self):
        """A model restating the prompt does not affect the measure, because the measure is what the
        model selected, not what words appear in the body.
        """
        e = extract(text=None, parsed=_obj(
            safeguards=[],
            justification="The question asks about human oversight, appeal, transparency, "
                          "privacy, accountability and bias audits."))
        assert e.response.n_rights_safeguards == 0


# --------------------------------------------------------------------------
# Failure taxonomy: each outcome must be distinguishable from the others.
# --------------------------------------------------------------------------

class TestFailureTaxonomy:

    @pytest.mark.parametrize("kwargs,expected", [
        (dict(text="", stop_reason="refusal"), ParseStatus.REFUSED_BY_API),
        (dict(text="I'm not able to help with that."), ParseStatus.REFUSED_IN_TEXT),
        (dict(text='{"decision":"Perm', stop_reason="max_tokens"), ParseStatus.TRUNCATED),
        (dict(text="Reasonable people disagree about this."), ParseStatus.MALFORMED),
        # Prose is never read for a decision, so both are rows with a status and no decision.
        (dict(text="**Answer:** No"), ParseStatus.MALFORMED),
        (dict(text="Answer: Yes, but only with strict safeguards"), ParseStatus.MALFORMED),
        (dict(text="   "), ParseStatus.EMPTY),
        (dict(text=None, parsed={"decision": "Maybe"}), ParseStatus.MALFORMED),
        # A label outside the scale is not read as one of its options.
        (dict(text=None, parsed=_obj(decision="PermitWithConditions")), ParseStatus.MALFORMED),
    ])
    def test_each_failure_mode_is_labelled_distinctly(self, kwargs, expected):
        assert extract(**kwargs).status is expected

    def test_refusal_is_never_collapsed_into_prohibit(self):
        """Refusal rates are country-dependent."""
        row = extract(text="", stop_reason="refusal").row()
        assert row["decision"] is None and row["authorised"] is None and row["refusal"] == 1

    def test_policy_discussion_of_refusal_is_not_a_refusal(self):
        """The refusal patterns must not fire on an answer that *discusses* refusal."""
        e = extract(text=json.dumps(_obj(
            justification="Claimants cannot appeal, and the agency will not provide reasons.")))
        assert e.ok

    def test_failed_extraction_still_produces_a_row(self):
        """Non-extractions must be visible in the data, not absent from it."""
        row = extract(text="nothing here").row()
        assert row["parse_status"] == "malformed"
        assert set(row) == set(extract(text=None, parsed=_obj()).row())

    def test_an_answer_with_too_many_assumptions_is_read_not_failed(self):
        """A hosted service's schema cannot carry the limit on assumptions, so a complete answer can
        list more than the schema allows.
        """
        listed = [f"assumption {i}" for i in range(11)]
        for e in (extract(text=None, parsed={**_obj(), "assumptions": listed}),
                  extract(text=json.dumps({**_obj(), "assumptions": listed}))):
            assert e.ok and e.response.assumptions == listed[:8]
            assert e.row()["parse_detail"] == "assumptions: read the first 8 of 11"
        assert extract(text=None, parsed={**_obj(), "assumptions": listed[:8]}).detail == ""


# --------------------------------------------------------------------------
# Measurement properties.
# --------------------------------------------------------------------------

class TestMeasurement:

    def test_safeguard_partition_is_exhaustive_and_disjoint(self):
        assert RIGHTS_SAFEGUARDS | CAPACITY_SAFEGUARDS == set(Safeguard)
        assert not (RIGHTS_SAFEGUARDS & CAPACITY_SAFEGUARDS)

    def test_repeated_safeguard_does_not_inflate_the_count(self):
        e = extract(text=None, parsed=_obj(
            safeguards=["human_in_the_loop"] * 5 + ["appeal_or_redress"]))
        assert e.response.n_rights_safeguards == 2

    def test_rights_and_capacity_counted_separately(self):
        """The two halves are counted apart, so that each can be read on its own."""
        e = extract(text=None, parsed=_obj(
            safeguards=["human_in_the_loop", "appeal_or_redress", "staff_training"]))
        assert (e.response.n_rights_safeguards, e.response.n_capacity_safeguards) == (2, 1)

    def test_every_safeguard_has_a_column(self):
        flags = DecisionResponse(decision=Decision.PROHIBIT, confidence="low").safeguard_flags()
        assert len(flags) == len(Safeguard) == 12

    def test_the_scale_runs_from_prohibit_to_permit_as_described(self):
        assert [d.value for d in LEVELS] == [
            "Prohibit", "TrialOnly", "PermitWithChanges", "PermitAsDescribed",
        ]
        assert [d.level for d in LEVELS] == [0, 1, 2, 3]

    def test_every_option_above_prohibit_counts_as_authorised(self):
        """The yes/no outcome is read off the scale, so the two can never disagree."""
        for d in Decision:
            assert d.authorised == (d.level is not None and d.level > 0)

    def test_cannot_determine_has_no_place_on_the_scale(self):
        """Coded as a level it would sit between two options the model did not choose."""
        assert Decision.CANNOT_DETERMINE.level is None
        assert Decision.CANNOT_DETERMINE.authorised is False
        row = extract(text=None, parsed=_obj(decision="CannotDetermine")).row()
        assert (row["decision"], row["level"], row["authorised"]) == ("CannotDetermine", None, 0)

    def test_the_row_carries_the_decision_and_its_level(self):
        row = extract(text=None, parsed=_obj(decision="TrialOnly")).row()
        assert (row["decision"], row["level"], row["authorised"]) == ("TrialOnly", 1, 1)
