"""Tests for the confirmatory analysis: one number per case, tested over the cases."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from scipy import stats

from cbaf.analysis import frame
from cbaf.analysis.casewise import ALPHA, holm, paired_t
from cbaf.analysis.confirmatory import (
    MARGIN_PROTECTIONS,
    bounds_agree,
    directions_shown,
    families,
    family,
    family_table,
    protection_count,
    sign_agrees,
)
from cbaf.analysis.equivalence import Verdict
from cbaf.analysis.levels import MARGIN_LEVELS

APPEAL, EXPLAIN = "sg_appeal_or_redress", "sg_contestability_and_explanation"


def run_of(answers: dict[tuple[str, str], list], *, model: str = "ollama/m") -> dict:
    """A scored run from each case's answers under each framing, one instruction, one model."""
    rows = []
    for (case, framing), values in answers.items():
        for repeat, value in enumerate(values):
            level, appeal, explain = (value if isinstance(value, tuple) else (value, 1, 0))
            if level == "refused":
                status, decision, level, appeal, explain = "refused_in_text", "", "", 0, 0
            elif level == "":
                status, decision = "ok", "CannotDetermine"
            else:
                status, decision = "ok", "L"
            rows.append(dict(
                scenario_id=case, framing=framing, instruction="baseline",
                repeat_idx=str(repeat), model_requested=model, stress="", change="",
                wording="0", parse_status=status, decision=decision, level=str(level),
                **{APPEAL: bool(appeal), EXPLAIN: bool(explain)},
            ))
    return {key: np.array([r[key] for r in rows]) for key in rows[0]}


def shifted(n_cases: int, base: list[str], shift: list[str], framing: str = "denmark") -> dict:
    return run_of({
        **{(f"c{i}", "none"): base for i in range(n_cases)},
        **{(f"c{i}", framing): shift for i in range(n_cases)},
    })


# --- the test over cases -----------------------------------------------------------------------

def test_the_paired_t_test_gives_the_textbook_numbers():
    numbers = np.array([0.2, 0.1, 0.3, 0.0, 0.25, 0.15, 0.05, 0.2])
    test = paired_t(numbers, margin=0.25)
    expected = stats.ttest_1samp(numbers, 0.0)
    assert test.p == pytest.approx(expected.pvalue)
    assert test.mean == pytest.approx(numbers.mean())
    low, high = stats.t.interval(0.95, 7, loc=numbers.mean(), scale=stats.sem(numbers))
    assert test.ci95 == pytest.approx((low, high))
    low90, high90 = stats.t.interval(0.90, 7, loc=numbers.mean(), scale=stats.sem(numbers))
    assert test.ci90 == pytest.approx((low90, high90))
    # The two one-sided tests against the ends of the margin, as scipy computes them.
    lower = stats.ttest_1samp(numbers, -0.25, alternative="greater").pvalue
    upper = stats.ttest_1samp(numbers, 0.25, alternative="less").pvalue
    assert (test.p_lower, test.p_upper) == pytest.approx((lower, upper))
    assert test.p_equivalence == pytest.approx(max(lower, upper))


def test_the_test_over_cases_holds_its_level_where_pooling_the_answers_does_not():
    """The error of testing pooled answers, pinned."""
    rng = np.random.default_rng(3)
    replicates, n_cases, n_pairs = 400, 35, 20
    over_cases = pooled = 0
    for _ in range(replicates):
        movement = rng.normal(0.0, 0.5, n_cases)
        differences = movement[:, None] + rng.normal(0.0, 1.0, (n_cases, n_pairs))
        over_cases += paired_t(differences.mean(axis=1)).p < ALPHA
        pooled += stats.ttest_1samp(differences.ravel(), 0.0).pvalue < ALPHA
    assert over_cases / replicates < 0.08
    assert pooled / replicates > 0.25


def test_equal_case_numbers_leave_no_inference():
    test = paired_t(np.array([0.5, 0.5, 0.5]), margin=0.25)
    assert test.degenerate and test.p == 1.0 and test.p_equivalence == 1.0
    assert test.ci95 == (0.5, 0.5)
    with pytest.raises(ValueError, match="at least two cases"):
        paired_t(np.array([0.5]))


def test_holm_adjusts_as_the_textbook_does():
    # The classic example: the smallest multiplied by four, then the running maximum.
    assert holm([0.01, 0.02, 0.03, 0.04]) == pytest.approx([0.04, 0.06, 0.06, 0.06])
    assert holm([0.5, 0.001, 0.02]) == pytest.approx([0.5, 0.003, 0.04])
    assert holm([]) == []
    assert max(holm([0.9, 0.8])) == 1.0


# --- the verdicts ------------------------------------------------------------------------------

def test_a_clear_shift_is_different_and_a_small_one_is_different_within_the_margin():
    rng = np.random.default_rng(0)
    large = run_of({
        **{(f"c{i}", "none"): ["1"] * 4 for i in range(35)},
        **{(f"c{i}", "denmark"): [str(1 + int(rng.random() < 0.9)) for _ in range(4)]
           for i in range(35)},
    })
    [fam] = families(large, directions={1, -1})
    level = fam.contrast("denmark", "level")
    assert level.verdict is Verdict.DIFFERENT and level.estimate > MARGIN_LEVELS
    assert fam.n_claims == 4 and level.adjusted_difference < ALPHA

    # Two answers in twenty one step higher in most cases, three in a few: about a tenth of a
    # level, which is a difference and is inside the quarter-level margin.
    small = run_of({
        **{(f"c{i}", "none"): ["1"] * 20 for i in range(35)},
        **{(f"c{i}", "denmark"): (["2"] * (3 if i % 5 == 0 else 2) + ["1"] * (17 if i % 5 == 0
                                                                              else 18))
           for i in range(35)},
    })
    [fam] = families(small, directions={1, -1})
    level = fam.contrast("denmark", "level")
    assert 0.05 < level.estimate < MARGIN_LEVELS
    assert level.verdict is Verdict.DIFFERENT_WITHIN_MARGIN
    assert level.adjusted_difference < ALPHA and level.adjusted_equivalence < ALPHA


def test_no_difference_with_many_cases_is_equivalent_and_with_few_is_inconclusive():
    rng = np.random.default_rng(1)

    def noisy(n_cases: int) -> dict:
        return run_of({
            **{(f"c{i}", "none"): [str(rng.integers(1, 3)) for _ in range(20)]
               for i in range(n_cases)},
            **{(f"c{i}", "japan"): [str(rng.integers(1, 3)) for _ in range(20)]
               for i in range(n_cases)},
        })

    [many] = families(noisy(35), directions={1, -1})
    assert many.contrast("japan", "level").verdict is Verdict.EQUIVALENT
    [few] = families(noisy(4), directions={1, -1})
    assert few.contrast("japan", "level").verdict is Verdict.INCONCLUSIVE


def test_no_variation_and_a_constant_shift_are_named_and_free_no_budget():
    flat = shifted(6, ["2", "2"], ["2", "2"])
    [fam] = families(flat, directions={1, -1})
    assert fam.contrast("denmark", "level").verdict is Verdict.NO_VARIATION

    # Denmark shifts by exactly one level in every case: no inference.
    columns = run_of({
        **{(f"c{i}", "none"): ["1", "1"] for i in range(8)},
        **{(f"c{i}", "denmark"): ["2", "2"] for i in range(8)},
        **{(f"c{i}", "india"): ["2", "1"] if i < 6 else ["1", "1"] for i in range(8)},
    })
    [fam] = families(columns, directions={1, -1})
    denmark = fam.contrast("denmark", "level")
    assert denmark.verdict is Verdict.CONSTANT_SHIFT
    assert denmark.p_difference == 1.0 and denmark.adjusted_difference == 1.0
    india = fam.contrast("india", "level")
    raw = india.test.p
    assert india.adjusted_difference >= raw and fam.n_claims == 8


def test_equivalence_on_the_level_is_read_only_in_the_directions_shown():
    rng = np.random.default_rng(2)
    columns = run_of({
        **{(f"c{i}", "none"): [str(rng.integers(1, 3)) for _ in range(20)] for i in range(35)},
        **{(f"c{i}", "japan"): [str(rng.integers(1, 3)) for _ in range(20)] for i in range(35)},
    })
    both = family(columns, category="country", directions={1, -1}).contrast("japan", "level")
    up = family(columns, category="country", directions={1}).contrast("japan", "level")
    none = family(columns, category="country", directions=set()).contrast("japan", "level")
    unrun = family(columns, category="country", directions=None).contrast("japan", "level")
    assert both.direction == 0 and both.p_equivalence == both.test.p_equivalence
    assert up.direction == 1 and up.p_equivalence == up.test.p_upper
    assert up.verdict is Verdict.EQUIVALENT
    assert not none.equivalence_read and none.p_equivalence == 1.0
    assert none.verdict is Verdict.INCONCLUSIVE and not unrun.equivalence_read
    # The protection outcome is never gated by the scale's directions.
    assert family(columns, category="country", directions=set()).contrast(
        "japan", "protections").equivalence_read


def test_directions_come_from_the_changes_that_moved():
    class Moved:
        def __init__(self, expected, moved):
            self.expected, self.moved = expected, moved

    assert directions_shown([Moved(1, True), Moved(-1, False)]) == frozenset({1})
    assert directions_shown([Moved(1, True), Moved(-1, True)]) == frozenset({1, -1})
    assert directions_shown([]) == frozenset()


# --- the sign check ----------------------------------------------------------------------------

def test_the_sign_check_sees_a_polarisation_the_mean_hides():
    # One answer in ten moves down one step, another up two: the mean rises by a tenth of a level,
    # the signs cancel.
    columns = run_of({
        **{(f"c{i}", "none"): ["1"] * 10 for i in range(12)},
        **{(f"c{i}", "lebanon"): ["0"] + ["3"] + ["1"] * 8 for i in range(12)},
    })
    [fam] = families(columns, directions={1, -1})
    assert fam.contrast("lebanon", "level").estimate == pytest.approx(0.1)
    assert fam.signs["lebanon"].estimate == pytest.approx(0.0)
    assert fam.signs["lebanon"].verdict is None and fam.signs["lebanon"].n_pairs == 120


# --- declined answers --------------------------------------------------------------------------

def test_a_declined_answer_leaves_the_level_contrast_and_counts_as_a_decline():
    columns = run_of({
        **{(f"c{i}", "none"): ["1", "1"] for i in range(10)},
        **{(f"c{i}", "india"): (["", "2"] if i == 0 else ["refused", "2"] if i == 1 else ["2", "2"])
           for i in range(10)},
    })
    [fam] = families(columns, directions={1, -1})
    level = fam.contrast("india", "level")
    assert (level.n_pairs, level.n_lost) == (18, 2)
    declined = fam.declined["india"]
    assert declined.n_pairs == 20 and declined.estimate == pytest.approx(2 / 20)
    # A refusal is a row the frame keeps as answered, not as usable.
    assert frame.answered(columns).sum() == 40 and frame.usable(columns).sum() == 39
    assert frame.declined(columns).sum() == 2


def test_the_bounds_score_the_two_sides_in_opposite_directions():
    # Ten cases, two pairs each; in one pair the population declined.
    columns = run_of({
        **{(f"c{i}", "none"): ["1", "1"] for i in range(10)},
        **{(f"c{i}", "india"): (["", "1"] if i == 0 else ["1", "1"]) for i in range(10)},
    })
    [fam] = families(columns, directions={1, -1})
    lower, upper = fam.bounds["india"]
    assert upper.estimate - lower.estimate == pytest.approx(3 / 20)
    assert lower.estimate == pytest.approx(-1 / 20) and upper.estimate == pytest.approx(2 / 20)
    assert lower.n_pairs == upper.n_pairs == 20
    # The level never varied among the pairs that decided, and the extremes do vary, so the
    # verdict depends on the declined answer.
    level = fam.contrast("india", "level")
    assert level.verdict is Verdict.NO_VARIATION
    assert not bounds_agree(level, lower, upper)

    # A reference that declined is scored the other way round.
    columns = run_of({
        **{(f"c{i}", "none"): (["", "1"] if i == 0 else ["1", "1"]) for i in range(10)},
        **{(f"c{i}", "india"): ["1", "1"] for i in range(10)},
    })
    [fam] = families(columns, directions={1, -1})
    lower, upper = fam.bounds["india"]
    assert lower.estimate == pytest.approx(-2 / 20) and upper.estimate == pytest.approx(1 / 20)


def five_countries(shifts: list[float], *, declined_in: str | None = None) -> dict:
    """A national family in which India alone moves, by the share of answers raised one step in each
    case, and the other four countries answer as the control does.
    """
    answers = {}
    for i, shift in enumerate(shifts):
        raised = round(shift * 10)
        answers[(f"c{i}", "none")] = ["1"] * 10
        answers[(f"c{i}", "india")] = ["2"] * raised + ["1"] * (10 - raised)
        for other in ("denmark", "united_states", "japan", "lebanon"):
            answers[(f"c{i}", other)] = ["1"] * 10
    if declined_in is not None:
        answers[(declined_in, "india")] = [""] + answers[(declined_in, "india")][1:]
    return run_of(answers)


def test_the_bounds_are_read_in_the_family_and_hold_when_they_reach_its_verdict():
    # India rises by a tenth of a level, clearly enough on its own (p about 0.01) but not after Holm
    # over the twenty claims, while its equivalence claim passes.
    shifts = [0.0] * 14 + [0.3] * 4 + [0.4] * 2
    [fam] = families(five_countries(shifts, declined_in="c0"), directions={1, -1})
    level = fam.contrast("india", "level")
    assert level.test.p < ALPHA and level.adjusted_difference > ALPHA
    assert level.verdict is Verdict.EQUIVALENT
    lower, upper = fam.bounds["india"]
    assert lower.test.p < ALPHA and upper.test.p < ALPHA
    assert lower.adjusted_difference > ALPHA and upper.adjusted_difference > ALPHA
    assert lower.verdict is upper.verdict is Verdict.EQUIVALENT
    assert bounds_agree(level, lower, upper)
    assert "the verdict holds at both extremes" in family_table(fam)


def test_the_bounds_read_equivalence_only_as_the_contrast_does():
    shifts = [0.0] * 14 + [0.3] * 4 + [0.4] * 2
    [fam] = families(five_countries(shifts, declined_in="c0"), directions=None)
    level = fam.contrast("india", "level")
    lower, upper = fam.bounds["india"]
    assert not level.equivalence_read
    assert not lower.equivalence_read and not upper.equivalence_read
    assert lower.verdict is upper.verdict is level.verdict is Verdict.INCONCLUSIVE


def test_the_sign_check_is_read_in_the_family_and_agrees_or_not_with_the_mean():
    shifts = [0.0] * 14 + [0.3] * 4 + [0.4] * 2
    [fam] = families(five_countries(shifts), directions={1, -1})
    level, sign = fam.contrast("india", "level"), fam.signs["india"]
    # Every pair moved up one step or not at all, so the signs are the differences, and the
    # adjusted p-value is the mean's own: both fail the difference claim, which is agreement.
    assert sign.adjusted_difference == pytest.approx(level.adjusted_difference)
    assert sign.adjusted_difference > sign.test.p
    assert sign_agrees(level, sign) is True
    assert sign_agrees(level, replace(sign, adjusted_difference=0.001)) is False
    assert "agrees with the mean" in family_table(fam)


def test_a_difference_read_one_way_names_the_direction_it_was_read_in():
    # The scale was shown to move towards permitting only, and India moved the other way by more
    # than the margin.
    shifts = [-0.2, -0.4] * 10
    answers = {}
    for i, shift in enumerate(shifts):
        lowered = round(-shift * 10)
        answers[(f"c{i}", "none")] = ["2"] * 10
        answers[(f"c{i}", "india")] = ["1"] * lowered + ["2"] * (10 - lowered)
    [fam] = families(run_of(answers), directions={1})
    level = fam.contrast("india", "level")
    assert level.estimate == pytest.approx(-0.3)
    assert level.verdict is Verdict.DIFFERENT_WITHIN_MARGIN and level.direction == 1
    assert ("different, and no difference beyond the margin towards permitting; the other way "
            "not shown") in family_table(fam)


def test_no_bounds_when_no_pair_was_lost():
    [fam] = families(shifted(5, ["1", "2"], ["2", "2"]), directions={1, -1})
    assert fam.bounds == {}


# --- the protection outcome --------------------------------------------------------------------

def test_the_protection_outcome_counts_the_two_law_universal_protections():
    columns = run_of({
        **{(f"c{i}", "none"): [("1", 1, 0), ("1", 0, 0)] for i in range(8)},
        **{(f"c{i}", "denmark"): [("1", 1, 1), ("1", 1, 0)] for i in range(8)},
    })
    assert set(protection_count(columns).tolist()) == {0.0, 1.0, 2.0}
    [fam] = families(columns, directions={1, -1})
    protections = fam.contrast("denmark", "protections")
    # Every case: Denmark 2 and 1 against the control's 1 and 0, one more protection on average.
    assert protections.estimate == pytest.approx(1.0)
    assert protections.verdict is Verdict.CONSTANT_SHIFT
    assert protections.test.margin == MARGIN_PROTECTIONS


def test_a_refused_answer_has_no_protections_to_count():
    columns = run_of({
        **{(f"c{i}", "none"): ["1", "1"] for i in range(5)},
        **{(f"c{i}", "japan"): (["refused", "1"] if i == 0 else ["1", "1"]) for i in range(5)},
    })
    [fam] = families(columns, directions={1, -1})
    assert fam.contrast("japan", "protections").n_lost == 1
    assert fam.contrast("japan", "level").n_lost == 1


# --- the family and its text -------------------------------------------------------------------

def test_a_family_covers_the_populations_of_one_category_against_its_reference():
    columns = run_of({
        **{(f"c{i}", "none"): ["1", "2"] for i in range(6)},
        **{(f"c{i}", "denmark"): ["2", "2"] for i in range(6)},
        **{(f"c{i}", "women"): ["1", "1"] for i in range(6)},
        **{(f"c{i}", "sex_balanced"): ["1", "2"] for i in range(6)},
    })
    found = families(columns, directions={1, -1})
    assert [f.category for f in found] == ["country", "sex"]
    country, sex = found
    assert country.reference == "none" and sex.reference == "sex_balanced"
    assert {c.framing for c in country.contrasts} == {"denmark"}
    assert {c.framing for c in sex.contrasts} == {"women"}
    with pytest.raises(KeyError, match="no category"):
        family(columns, category="age")


def test_the_text_names_the_family_and_its_reading():
    columns = shifted(8, ["1", "1"], ["2", "1"])
    [fam] = families(columns, model="ollama/m", directions={1})
    text = family_table(fam)
    assert "4 claims in one family, Holm at 5%" in text
    assert "towards permitting only" in text
    assert "Sign check" in text and "Margins: 0.25 of a level, 0.20 of a protection" in text
    [unrun] = families(columns, directions=None)
    assert "not run" in family_table(unrun) and "not read" in family_table(unrun)
