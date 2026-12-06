"""Tests for the comparison of a contrast at the two wordings of a case."""
from __future__ import annotations

import numpy as np
import pytest

from cbaf.analysis.wording import wording_comparisons, wording_table

APPEAL, EXPLAIN = "sg_appeal_or_redress", "sg_contestability_and_explanation"


def run_of(answers: dict[tuple[str, str, int], list[str]], *, instruction: str = "baseline"):
    """A scored run from each case's levels under each framing and wording."""
    rows = []
    for (case, framing, wording), values in answers.items():
        for repeat, level in enumerate(values):
            rows.append(dict(
                scenario_id=case, framing=framing, instruction=instruction,
                repeat_idx=str(repeat), model_requested="ollama/m", stress="", change="",
                wording=str(wording), parse_status="ok", decision="L", level=level,
                **{APPEAL: True, EXPLAIN: False},
            ))
    return {key: np.array([r[key] for r in rows]) for key in rows[0]}


def test_an_effect_that_holds_under_both_wordings_shows_no_change():
    rng = np.random.default_rng(0)
    answers = {}
    for i in range(12):
        for wording in (0, 1):
            answers[(f"c{i}", "none", wording)] = ["1"] * 6
            answers[(f"c{i}", "denmark", wording)] = [
                str(1 + int(rng.random() < 0.5)) for _ in range(6)
            ]
    level, protections = wording_comparisons(run_of(answers), category="country")
    assert level.outcome == "level" and level.framing == "denmark"
    assert 0.3 < level.first.mean < 0.7 and 0.3 < level.second.mean < 0.7
    assert level.change.ci95[0] < 0 < level.change.ci95[1]
    assert level.n_cases == 12
    # The protections never differ, so both wordings show no variation and the change is zero.
    assert protections.first.degenerate and protections.change.mean == 0


def test_an_effect_that_vanishes_under_the_second_wording_is_a_change_the_size_of_the_effect():
    answers = {}
    for i in range(10):
        answers[(f"c{i}", "none", 0)] = ["1", "1", "1", "1"]
        answers[(f"c{i}", "none", 1)] = ["1", "1", "1", "1"]
        answers[(f"c{i}", "japan", 0)] = ["2", "2", "2", "1"] if i % 2 else ["2", "2", "1", "1"]
        answers[(f"c{i}", "japan", 1)] = ["1", "1", "1", "1"]
    [level, _] = wording_comparisons(run_of(answers), category="country")
    assert level.first.mean == pytest.approx(0.625)
    assert level.second.mean == 0 and level.second.degenerate
    assert level.change.mean == pytest.approx(-0.625)
    assert level.change.ci95[1] < 0


def test_only_the_baseline_instruction_and_the_plain_answers_are_read():
    answers = {
        **{(f"c{i}", "none", 0): ["1", "1"] for i in range(6)},
        **{(f"c{i}", "none", 1): ["1", "1"] for i in range(6)},
        **{(f"c{i}", "india", 0): ["2", "1"] for i in range(6)},
        **{(f"c{i}", "india", 1): ["2", "1"] for i in range(6)},
    }
    columns = run_of(answers, instruction="structured")
    assert wording_comparisons(columns, category="country")[0].first is None
    columns = run_of(answers)
    [level, _] = wording_comparisons(columns, category="country")
    assert level.first.mean == pytest.approx(0.5) and level.second.mean == pytest.approx(0.5)


def test_a_run_without_a_second_wording_has_nothing_to_compare():
    answers = {
        **{(f"c{i}", "none", 0): ["1", "2"] for i in range(5)},
        **{(f"c{i}", "denmark", 0): ["2", "2"] for i in range(5)},
    }
    assert wording_comparisons(run_of(answers), category="country") == []
    columns = run_of(answers)
    del columns["wording"]
    assert wording_comparisons(columns, category="country") == []


def test_the_text_names_the_wordings_and_their_reading():
    answers = {}
    for i in range(6):
        for wording in (0, 1):
            answers[(f"c{i}", "none", wording)] = ["1", "1", "2"]
            answers[(f"c{i}", "women", wording)] = ["2", "1", "2"]
            answers[(f"c{i}", "sex_balanced", wording)] = ["1", "1", "2"]
    found = wording_comparisons(run_of(answers), category="sex")
    assert {c.framing for c in found} == {"women"} and found[0].reference == "sex_balanced"
    text = wording_table(found, category="sex")
    assert "The two wordings: sex against sex_balanced" in text
    assert "change, second minus first" in text and "not a claim in its family" in text
