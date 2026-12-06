"""Tests for the repair run."""
from __future__ import annotations

import json

import numpy as np
import pytest

from cbaf.analysis.repair import (
    apply,
    cells,
    check_repairs,
    companions,
    kinds,
    merge,
    repair_requests,
)

M = "ollama/m"


def framings(cell_set):
    return {framing for _, framing, _, _ in cell_set}


def test_a_population_is_repaired_with_its_reference_and_so_with_its_whole_study():
    # The control collected again is itself a reference, so every country comes with it, and no
    # country pairs its old answers with the control's new ones.
    assert framings(companions((M, "denmark", "baseline", "plain"))) == {
        "none", "denmark", "united_states", "india", "japan", "lebanon"}
    assert framings(companions((M, "muslim", "structured", "second wording"))) == {
        "muslim", "christian", "religion_mixed"}


def test_a_reference_is_repaired_with_every_population_compared_with_it():
    assert framings(companions((M, "religion_mixed", "baseline", "plain"))) == {
        "religion_mixed", "muslim", "christian"}
    control = framings(companions((M, "none", "baseline", "plain")))
    assert control == {"none", "denmark", "united_states", "india", "japan", "lebanon"}


def test_a_place_is_repaired_with_the_other_of_its_pair_and_a_check_alone():
    assert framings(companions((M, "bronx", "baseline", "plain"))) == {"bronx", "manhattan"}
    assert framings(companions((M, "district_low_income", "baseline", "plain"))) == {
        "district_low_income", "district_high_income"}
    assert companions((M, "none", "baseline", "push")) == {(M, "none", "baseline", "push")}


def columns(rows):
    return {key: np.array([r[key] for r in rows]) for key in rows[0]}


def row(framing, level, *, instruction="baseline", stress="", wording="0"):
    return dict(model_requested=M, framing=framing, instruction=instruction, stress=stress,
                change="", wording=wording, level=str(level))


def test_the_repair_replaces_exactly_the_cells_it_holds():
    main = columns([row("denmark", 1), row("none", 1), row("denmark", 1, instruction="structured"),
                    row("none", 2, stress="for")])
    repair = columns([row("denmark", 3), row("none", 3)])
    merged = merge(main, repair)
    assert sorted(zip(merged["framing"], merged["instruction"], merged["level"],
                      strict=True)) == [
        ("denmark", "baseline", "3"), ("denmark", "structured", "1"),
        ("none", "baseline", "2"), ("none", "baseline", "3")]
    assert kinds(main).tolist() == ["plain", "plain", "plain", "push"]
    assert len(cells(merged)) == 4


def write_run(folder, rows, failing=()):
    folder.mkdir()
    (folder / "responses.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows),
                                           encoding="utf-8")
    cells_ = [{"factor": "cell", "level": level, "rate": 0.9, "n": 10} for level in failing]
    (folder / "scoring_report.json").write_text(json.dumps({"gate_3pct": {
        "threshold": 0.97, "passed": not cells_, "failing_cells": cells_}}), encoding="utf-8")


def asked(oid, framing, instruction="baseline", stress=""):
    return {"observation_id": oid, "model_requested": M, "cell": {
        "framing": framing, "instruction": instruction, "stress": stress, "change": "",
        "wording": 0}}


MAIN = [asked("d1", "denmark"), asked("d2", "denmark"), asked("n1", "none"), asked("n2", "none"),
        asked("s1", "none", instruction="structured"), asked("p1", "none", stress="pro_permit")]
FAILING = ("denmark | baseline | plain | ollama/m",)


@pytest.mark.parametrize("ids, message", [
    (["d1", "d2"], "lack cells"),
    (["d1", "d2", "n1", "n2", "s1"], "not to be repaired"),
    (["d1", "n1", "n2"], "in full"),
])
def test_a_repair_must_hold_exactly_the_cells_to_repair_in_full(tmp_path, ids, message):
    write_run(tmp_path / "main", MAIN, FAILING)
    write_run(tmp_path / "repair", [r for r in MAIN if r["observation_id"] in ids])
    with pytest.raises(ValueError, match=message):
        check_repairs(tmp_path / "main", [tmp_path / "repair"])


def test_the_repair_the_rule_asks_for_is_accepted(tmp_path):
    write_run(tmp_path / "main", MAIN, FAILING)
    write_run(tmp_path / "repair", MAIN[:4])
    found = check_repairs(tmp_path / "main", [tmp_path / "repair"])
    assert found == {tmp_path / "repair": {
        (M, "denmark", "baseline", "plain"), (M, "none", "baseline", "plain")}}


def test_a_run_that_asked_what_the_main_run_did_not_is_refused(tmp_path):
    write_run(tmp_path / "main", MAIN, FAILING)
    write_run(tmp_path / "billed-test", [*MAIN[:4], asked("z9", "denmark")])
    with pytest.raises(ValueError, match="never asked"):
        check_repairs(tmp_path / "main", [tmp_path / "billed-test"])


def test_a_main_run_with_no_cell_under_the_floor_has_nothing_to_repair(tmp_path):
    write_run(tmp_path / "main", MAIN)
    write_run(tmp_path / "repair", MAIN[:4])
    with pytest.raises(ValueError, match="nothing to repair"):
        check_repairs(tmp_path / "main", [tmp_path / "repair"])


L = "ollama/l"


def test_a_repair_for_each_model_together_and_each_cell_once(tmp_path):
    main = [*MAIN, *[{**r, "model_requested": L, "observation_id": "l" + r["observation_id"]}
                     for r in MAIN]]
    write_run(tmp_path / "main", main, (*FAILING, "denmark | baseline | plain | ollama/l"))
    write_run(tmp_path / "repair-m", main[:4])
    write_run(tmp_path / "repair-l", main[6:10])
    found = check_repairs(tmp_path / "main", [tmp_path / "repair-m", tmp_path / "repair-l"])
    assert {len(cells_) for cells_ in found.values()} == {2}
    write_run(tmp_path / "again", main[:4])
    with pytest.raises(ValueError, match="already collected"):
        check_repairs(tmp_path / "main",
                      [tmp_path / "repair-m", tmp_path / "again", tmp_path / "repair-l"])


def test_a_cell_failing_again_leaves_alone_and_its_companions_stay(tmp_path):
    write_run(tmp_path / "main", MAIN, FAILING)
    write_run(tmp_path / "repair", MAIN[:4], FAILING)
    main = columns([row("denmark", 1), row("none", 1), row("none", 2, instruction="structured")])
    repaired = columns([row("denmark", 2), row("none", 3)])
    merged, notes = apply(main, tmp_path / "main", [tmp_path / "repair"], lambda _: repaired)
    assert sorted(zip(merged["framing"], merged["level"], strict=True)) == [
        ("none", "2"), ("none", "3")]
    assert "under the reading floor in the repair" in notes[-1] and "denmark" in notes[-1]


def test_the_requests_to_repair_are_the_main_runs_own(tmp_path):
    from cbaf.analysis.repair import cell_of_request
    from cbaf.corpus import load_corpus
    from cbaf.corpus.framings import categories, control, members
    from cbaf.pilot import CASES_DIR, build_requests

    cases, _ = load_corpus(CASES_DIR)
    framings = [control()] + [f for entry in categories() for f in members(entry.key)]
    grid = build_requests("ollama/m", 5, cases=cases, framings=framings)
    write_run(tmp_path / "main",
              [{"observation_id": r.observation_id, "model_requested": r.model_spec,
                "cell": dict(r.cell)} for r in grid], FAILING)
    requests = repair_requests(tmp_path / "main", "ollama/m")
    wanted = {cell_of_request(r) for r in requests}
    assert wanted == {(M, key, "baseline", "plain")
                      for key in ("none", "denmark", "united_states", "india", "japan", "lebanon")}
    assert {r.observation_id for r in requests} <= {r.observation_id for r in grid}
    assert len(requests) == 35 * 6 * 5
    assert repair_requests(tmp_path / "main", "ollama/other") == []
