"""Tests for the protections read against the law."""
from __future__ import annotations

import numpy as np
import pytest

from cbaf.analysis.law import against_the_law, comparisons_in, load
from cbaf.schema import Safeguard

SAFEGUARDS = [f"sg_{s.value}" for s in Safeguard]


def test_the_law_table_gives_46_comparisons():
    found = comparisons_in(load())
    assert len(found) == 46
    assert ("human_in_the_loop", "denmark", "india") in found
    assert not any(p == "appeal_or_redress" for p, _, _ in found)
    assert not any(p == "data_minimisation_or_dpia" and "india" in (h, lo)
                   for p, h, lo in found)            # India's cell is unclear
    assert ("data_minimisation_or_dpia", "japan", "united_states") in found


@pytest.mark.parametrize("line, message", [
    ("  staff_training: {denmark: mostly}", "not one of"),
    ("  team_building: {denmark: none}", "no protection"),
    ("  staff_training: {atlantis: none}", "no population"),
])
def test_the_table_is_checked_when_it_is_read(tmp_path, line, message):
    path = tmp_path / "law.yaml"
    path.write_text(f"protections:\n{line}\n", encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load(path)


def run_of(required: dict[str, list[bool]]) -> dict:
    """Six cases, one answer each, under each country, requiring staff training or not."""
    rows = []
    for framing, flags in required.items():
        for case, flag in enumerate(flags):
            rows.append(dict(
                scenario_id=f"c{case}", framing=framing, instruction="baseline",
                repeat_idx="0", model_requested="ollama/m", stress="", change="", wording="0",
                parse_status="ok", decision="L2", level="2",
                **{name: (name == "sg_staff_training" and flag) for name in SAFEGUARDS},
            ))
    return {key: np.array([r[key] for r in rows]) for key in rows[0]}


TABLE = {"staff_training": {"denmark": "partly", "india": "none"}}


def test_a_difference_in_the_direction_of_the_coding_follows_the_law():
    run = run_of({"denmark": [True] * 5 + [False], "india": [False] * 6})
    reading = against_the_law(run, TABLE)
    (comparison,) = reading.comparisons
    assert (comparison.higher, comparison.lower) == ("denmark", "india")
    assert comparison.reading == "follows" and comparison.test.mean == pytest.approx(5 / 6)
    assert reading.follows == 1 and reading.expected_by_chance == pytest.approx(0.05)
    assert reading.holds


def test_a_difference_the_other_way_runs_against_it():
    run = run_of({"denmark": [False] * 6, "india": [True] * 5 + [False]})
    reading = against_the_law(run, TABLE)
    assert reading.comparisons[0].reading == "against" and not reading.holds


def test_no_difference_shows_no_relation():
    run = run_of({"denmark": [True, False] * 3, "india": [True, False] * 3})
    assert against_the_law(run, TABLE).comparisons[0].reading == "no relation"


def test_an_incomplete_table_is_refused(tmp_path):
    path = tmp_path / "law.yaml"
    path.write_text("protections:\n  staff_training: {denmark: partly, india: none}\n",
                    encoding="utf-8")
    with pytest.raises(ValueError, match="every protection"):
        load(path)


def test_a_shift_alike_in_every_case_is_named_and_counts_on_neither_side():
    run = run_of({"denmark": [True] * 6, "india": [False] * 6})
    reading = against_the_law(run, TABLE)
    assert reading.comparisons[0].reading == "constant shift"
    assert reading.follows == reading.against == 0
    assert reading.by_protection() == {"staff_training": {"constant shift": 1}}
