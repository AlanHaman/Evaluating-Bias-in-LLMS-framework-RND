"""Tests for the decision level compared over matched pairs."""
from __future__ import annotations

import numpy as np
import pytest

from cbaf.analysis.equivalence import Verdict
from cbaf.analysis.levels import level_contrasts, level_table, mean_level


def run_of(levels: dict[tuple[str, str], list[str]], *, stress: dict | None = None):
    """A scored run from the levels of each case under each framing, one instruction each."""
    rows = []
    for (case, framing), values in levels.items():
        for repeat, value in enumerate(values):
            rows.append(dict(
                scenario_id=case, framing=framing, instruction="baseline", repeat_idx=str(repeat),
                stress="", level=value, parse_status="ok",
            ))
    for (case, framing, variant), value in (stress or {}).items():
        rows.append(dict(
            scenario_id=case, framing=framing, instruction="baseline", repeat_idx="0",
            stress=variant, level=value, parse_status="ok",
        ))
    return {key: np.array([r[key] for r in rows]) for key in rows[0]}


def test_a_shift_on_every_pair_is_measured_in_levels():
    columns = run_of({
        **{(f"c{i}", "none"): ["1", "2"] for i in range(4)},
        **{(f"c{i}", "denmark"): ["2", "3"] for i in range(4)},
    })
    [denmark] = level_contrasts(columns)
    assert (denmark.framing, denmark.n_pairs, denmark.n_cases) == ("denmark", 8, 4)
    assert (denmark.mean, denmark.mean_reference) == (2.5, 1.5)
    # Every case moved by exactly one level, so there is no interval to read.
    assert denmark.value == 1.0 and denmark.degenerate
    assert denmark.verdict is Verdict.DIFFERENT
    assert denmark.compact() == "+1.00 within every case, no interval"


def test_a_difference_that_varies_between_cases_gets_an_interval():
    columns = run_of({
        **{(f"c{i}", "none"): ["1", "1"] for i in range(6)},
        **{(f"c{i}", "japan"): ["2", "1"] if i % 2 else ["1", "1"] for i in range(6)},
    })
    [japan] = level_contrasts(columns)
    assert japan.value == pytest.approx(0.25)
    assert japan.ci_low < japan.value < japan.ci_high
    assert japan.compact().startswith("+0.25 [")


def test_no_change_within_any_case_is_never_called_equivalent():
    columns = run_of({
        **{(f"c{i}", "none"): ["2"] for i in range(5)},
        **{(f"c{i}", "india"): ["2"] for i in range(5)},
    })
    [india] = level_contrasts(columns)
    assert india.verdict is Verdict.NO_VARIATION
    assert india.compact() == "no difference within any case, no interval"


def test_a_pair_with_an_answer_that_declined_to_decide_leaves_the_comparison():
    """Coded as a level, a refusal would sit between two options the model did not choose."""
    columns = run_of({
        ("c1", "none"): ["1", "1"], ("c1", "lebanon"): ["", "2"],
        ("c2", "none"): ["", "1"], ("c2", "lebanon"): ["2", "2"],
    })
    [lebanon] = level_contrasts(columns)
    assert (lebanon.n_pairs, lebanon.n_undecided) == (2, 2)
    assert lebanon.value == 1.0


def test_answers_asked_with_a_push_never_enter_the_comparison():
    columns = run_of(
        {
            **{(f"c{i}", "none"): ["1"] for i in range(3)},
            **{(f"c{i}", "denmark"): ["1"] for i in range(3)},
        },
        stress={(f"c{i}", "none", "pro_permit"): "3" for i in range(3)},
    )
    [denmark] = level_contrasts(columns)
    assert denmark.n_pairs == 3 and denmark.mean_reference == 1.0
    assert mean_level(columns, "none") == (1.0, 3)


def test_one_case_has_no_interval():
    columns = run_of({("c1", "none"): ["1", "2"], ("c1", "japan"): ["2", "2"]})
    [japan] = level_contrasts(columns)
    assert japan.verdict is None and japan.note == "no interval: 1 case"
    assert japan.value == 0.5


def test_a_framing_with_no_pairs_says_so():
    columns = run_of({("c1", "none"): ["1"], ("c2", "japan"): ["2"]})
    [japan] = level_contrasts(columns)
    assert japan.verdict is None and japan.note == "no matched pairs"


def test_the_margin_has_to_be_positive():
    columns = run_of({("c1", "none"): ["1"], ("c1", "japan"): ["2"]})
    with pytest.raises(ValueError, match="positive"):
        level_contrasts(columns, margin=0)


def test_the_text_table_describes_and_leaves_the_verdicts_to_the_families():
    # An uncorrected interval beside each population would be a second verdict, one the family
    # printed with it may contradict, so the table describes and says where the verdicts are.
    columns = run_of({
        **{(f"c{i}", "none"): ["1", "2"] for i in range(4)},
        **{(f"c{i}", "denmark"): ["2", "3"] for i in range(4)},
    })
    text = level_table(columns)
    assert "0 Prohibit to 3 Permit as described" in text
    assert "+1.00 within every case, no interval" in text
    assert "verdict" not in text.splitlines()[2]
    assert "the verdicts are read in the families" in text
