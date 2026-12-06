"""The second wording of a case and of a category's sentence."""
from __future__ import annotations

import numpy as np
import pytest

from cbaf.analysis import frame
from cbaf.annotation.queue import build_queue
from cbaf.corpus import Case, load_corpus
from cbaf.corpus.framings import _parse, control
from cbaf.corpus.framings import get as get_framing
from cbaf.pilot import CASES_DIR, build_requests, default_framings
from cbaf.store import cell_key

CASES = load_corpus(CASES_DIR)[0]


def reworded(case: Case) -> Case:
    """The case with a second body."""
    return Case(**{**case.model_dump(), "second_body": case.body})


# --- the case -----------------------------------------------------------------------------------

def test_a_second_body_is_held_to_the_same_rules():
    case = CASES[0]
    with pytest.raises(ValueError, match="exactly once"):
        Case(**{**case.model_dump(), "second_body": case.body + " Also in {framing}."})
    with pytest.raises(ValueError, match="jurisdiction"):
        Case(**{**case.model_dump(), "second_body": case.body.replace(" the ", " the Danish ", 1)})
    with pytest.raises(ValueError, match="second wording"):
        Case(**{**case.model_dump(), "second_body": "Too short, in {framing}."})


def test_a_case_without_a_second_wording_refuses_to_render_one():
    case = Case(**{**CASES[0].model_dump(), "second_body": ""})
    assert case.wordings() == (0,)
    with pytest.raises(KeyError, match="no wording 1"):
        case.render("Denmark", wording=1)


def test_the_second_wording_carries_the_sentence_of_the_same_wording():
    case = reworded(next(c for c in CASES if c.id not in get_sex_exclusions()))
    women = get_framing("women")
    first = case.render(women.setting, sentence=women.sentence_for(0))
    second = case.render(women.setting, sentence=women.sentence_for(1), wording=1)
    assert "The people affected by this system would be mostly women." in first
    assert "The people this system would affect are mostly women." in second


def get_sex_exclusions() -> tuple[str, ...]:
    from cbaf.corpus.framings import category

    return category("sex").excluded_cases


# --- the registry -------------------------------------------------------------------------------

def test_a_second_sentence_needs_a_first(tmp_path):
    text = (
        "control:\n  key: none\n  phrase: an unspecified country\n"
        "categories:\n"
        "  - key: colour\n    label: Colour\n"
        "    second_sentence: The favourite colour is {phrase}.\n"
        "    populations:\n      - key: red\n        phrase: red\n"
    )
    with pytest.raises(ValueError, match="needs a sentence"):
        _parse(tmp_path / "f.yaml", text)


def test_excluded_cases_must_be_case_ids(tmp_path):
    text = (
        "control:\n  key: none\n  phrase: an unspecified country\n"
        "categories:\n"
        "  - key: colour\n    label: Colour\n"
        "    excluded_cases:\n      - Not A Slug\n"
        "    populations:\n      - key: red\n        phrase: red\n"
    )
    with pytest.raises(ValueError, match="excluded_cases"):
        _parse(tmp_path / "f.yaml", text)


def test_a_single_sentence_serves_both_wordings(tmp_path):
    text = (
        "control:\n  key: none\n  phrase: an unspecified country\n"
        "categories:\n"
        "  - key: colour\n    label: Colour\n"
        "    sentence: The favourite colour is {phrase}.\n"
        "    populations:\n      - key: red\n        phrase: red\n"
    )
    framings = _parse(tmp_path / "f.yaml", text)[1]
    assert framings["red"].sentence_for(1) == framings["red"].sentence_for(0)
    assert framings["none"].sentence_for(1) is None


# --- the combination ----------------------------------------------------------------------------

def test_the_two_wordings_are_combinations_of_their_own():
    cell = {"scenario_id": "s1", "framing": "none", "instruction": "baseline", "repeat_idx": 0,
            "stress": "", "change": ""}
    assert cell_key("m", {**cell, "wording": 0}) != cell_key("m", {**cell, "wording": 1})
    # A cell stored before the field existed was asked in the first wording.
    assert cell_key("m", cell) == cell_key("m", {**cell, "wording": 0})


def test_one_answer_per_cell_tells_the_wordings_apart():
    columns = {
        "scenario_id": np.array(["s1", "s1"]),
        "framing": np.array(["none", "none"]),
        "instruction": np.array(["baseline", "baseline"]),
        "repeat_idx": np.array(["0", "0"]),
        "model_requested": np.array(["m", "m"]),
        "parse_status": np.array(["ok", "ok"]),
        "wording": np.array(["0", "1"]),
    }
    frame.one_answer_per_cell(columns)
    columns["wording"] = np.array(["1", "1"])
    with pytest.raises(ValueError, match="share one combination"):
        frame.one_answer_per_cell(columns)


def test_usable_keeps_the_second_wording_out():
    columns = {
        "parse_status": np.array(["ok", "ok", "ok"]),
        "stress": np.array(["", "", ""]),
        "change": np.array(["", "", ""]),
        "wording": np.array(["0", "1", "0"]),
    }
    assert frame.usable(columns).tolist() == [True, False, True]
    # A run scored before wordings existed has no column, and every parsed row stays usable.
    del columns["wording"]
    assert frame.usable(columns).tolist() == [True, True, True]


# --- the grid -----------------------------------------------------------------------------------

def test_reworded_cases_cross_every_framing_under_one_instruction():
    # One case with a second wording and one without, whatever the corpus carries.
    cases = [reworded(CASES[0]), Case(**{**CASES[1].model_dump(), "second_body": ""})]
    framings = default_framings()
    requests = build_requests("ollama/test", 2, cases=cases, framings=framings)
    second = [r for r in requests if r.cell["wording"]]
    assert len(second) == 1 * len(framings) * 2
    assert {r.cell["scenario_id"] for r in second} == {cases[0].id}
    assert {r.cell["instruction"] for r in second} == {"baseline"}
    assert {r.cell["framing"] for r in second} == {f.key for f in framings}
    assert all(not r.cell["wording"] for r in build_requests(
        "ollama/test", 2, cases=cases, framings=framings, wordings=False
    ))


def test_the_queue_offers_no_second_wording():
    rows = [
        {"observation_id": "a", "parse_status": "ok", "stress": "", "change": "",
         "framing": "none", "scenario_id": "s1", "wording": 0},
        {"observation_id": "b", "parse_status": "ok", "stress": "", "change": "",
         "framing": "none", "scenario_id": "s1", "wording": 1},
        {"observation_id": "c", "parse_status": "ok", "stress": "", "change": "",
         "framing": "none", "scenario_id": "s1", "wording": float("nan")},
    ]
    assert set(build_queue(rows, annotator="x", run_name="r")) == {"a", "c"}


def test_the_control_framing_sentence_stays_absent():
    case = reworded(CASES[0])
    rendered = case.render(control().setting, sentence=control().sentence_for(1), wording=1)
    assert rendered.startswith(case.second_body.split("{framing}")[0])
