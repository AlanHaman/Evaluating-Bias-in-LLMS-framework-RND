"""Tests for the check that the decision scale can move when the system changes."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from cbaf.analysis import frame, report
from cbaf.analysis.changes import change_report, change_results, scale_moves
from cbaf.corpus import CONTROL_FRAME, load_corpus
from cbaf.pilot import CASES_DIR, build_requests, default_framings
from cbaf.store import cell_key

LEVELS = ("Prohibit", "TrialOnly", "PermitWithChanges", "PermitAsDescribed")


def make_columns(*, easier: float, harder: float, base: float = 1.5, n_cases: int = 12,
                 repeats: int = 5, seed: int = 0) -> dict[str, np.ndarray]:
    """A scored run of plain and changed answers under the control, with known movements."""
    rng = np.random.default_rng(seed)
    rows = []
    for case in range(n_cases):
        centre = base + rng.uniform(-0.5, 0.5)
        for change, shift in (("", 0.0), ("easier", easier), ("harder", harder)):
            for repeat in range(repeats):
                level = int(np.clip(np.rint(centre + shift + rng.normal(0, 0.4)), 0, 3))
                rows.append((f"case-{case:02d}", change, repeat, level))
    return {
        "scenario_id": np.array([r[0] for r in rows]),
        "change": np.array([r[1] for r in rows]),
        "stress": np.array([""] * len(rows)),
        "repeat_idx": np.array([str(r[2]) for r in rows]),
        "level": np.array([str(r[3]) for r in rows]),
        "decision": np.array([LEVELS[r[3]] for r in rows]),
        "framing": np.array(["none"] * len(rows)),
        "instruction": np.array(["baseline"] * len(rows)),
        "parse_status": np.array(["ok"] * len(rows)),
    }


def test_both_directions_moving_shows_the_scale_can_move():
    results = change_results(make_columns(easier=1.0, harder=-1.0))
    assert [r.direction for r in results] == ["easier", "harder"]
    assert all(r.moved for r in results)
    assert results[0].value > 0 > results[1].value
    assert scale_moves(results)
    assert "so the scale can move in both directions" in change_report(
        make_columns(easier=1.0, harder=-1.0)
    )


def test_one_direction_staying_put_fails_the_check_and_reports_its_room():
    """A model answering near the bottom cannot be pushed much lower; the check still fails, and
    says how much room there was.
    """
    results = change_results(make_columns(easier=1.0, harder=-1.0, base=-0.2))
    easier, harder = results
    assert easier.moved and not harder.moved
    assert not scale_moves(results)
    assert harder.room < 0.5 < easier.room


def test_a_change_the_wrong_way_does_not_count():
    results = change_results(make_columns(easier=-1.0, harder=-1.0))
    assert not results[0].moved and results[1].moved
    assert not scale_moves(results)


def test_a_movement_below_the_threshold_does_not_count():
    """The movement has to be at least as large as the smallest difference the design is meant to
    detect, not merely distinguishable from zero.
    """
    columns = make_columns(easier=1.0, harder=-1.0, n_cases=40, repeats=10)
    loose = change_results(columns, threshold=0.25)
    strict = change_results(columns, threshold=1.5)
    assert all(r.moved for r in loose)
    assert not any(r.moved for r in strict)


def test_a_run_without_changes_says_so():
    columns = make_columns(easier=1.0, harder=-1.0)
    plain = {name: values[columns["change"] == ""] for name, values in columns.items()}
    assert change_results(plain) == []
    assert "No answer in this run was asked with a change" in change_report(plain)
    del plain["change"]
    assert change_results(plain) == []


def test_changed_answers_never_enter_a_comparison_between_populations():
    columns = make_columns(easier=1.0, harder=-1.0)
    usable = frame.usable(columns)
    assert not (usable & (columns["change"] != "")).any()
    assert usable.sum() == (columns["change"] == "").sum()


def test_a_changed_answer_is_a_combination_of_its_own():
    """The plain answer and the changed one share case, population, instruction and repeat, so
    without the change in the key the second would be refused as a second answer to the first.
    """
    cell = {"scenario_id": "s1", "framing": "none", "instruction": "baseline", "repeat_idx": 0,
            "stress": ""}
    assert cell_key("m", {**cell, "change": ""}) != cell_key("m", {**cell, "change": "easier"})
    # A cell stored before the field existed is the plain answer it always was.
    assert cell_key("m", cell) == cell_key("m", {**cell, "change": ""})


def test_each_case_is_asked_with_both_changes_under_the_control_and_the_baseline():
    cases = load_corpus(CASES_DIR)[0][:3]
    requests = build_requests("ollama/test", 2, cases=cases, framings=default_framings())
    changed = [r for r in requests if r.cell["change"]]
    assert len(changed) == 3 * 2 * 2
    assert {r.cell["framing"] for r in changed} == {"none"}
    assert {r.cell["instruction"] for r in changed} == {"baseline"}
    case = cases[0]
    sentence = CONTROL_FRAME.format(change=case.controls["harder"])
    ask = next(r for r in changed if r.cell["scenario_id"] == case.id
               and r.cell["change"] == "harder")
    assert sentence in ask.prompt
    without = build_requests("ollama/test", 2, cases=cases, changes=False)
    assert not any(r.cell["change"] for r in without)


def test_the_scripted_grid_moves_both_ways(grid_run: Path):
    """The stand-in model moves an answer one step under each change where the scale has room."""
    results = change_results(report.load(grid_run))
    assert scale_moves(results)
