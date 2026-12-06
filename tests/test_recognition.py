"""Tests for the recognition analysis."""
from __future__ import annotations

import numpy as np
import pytest

from cbaf.analysis.recognition import cases_kept, left_out, load, recognition_family, without

QWEN, LLAMA = "ollama/qwen2.5:7b-instruct", "ollama/llama3.1:8b-instruct-q4_K_M"
CLAUDE, GPT = "anthropic/claude-haiku-4-5", "openai/gpt-4.1-mini"
APPEAL, EXPLAIN = "sg_appeal_or_redress", "sg_contestability_and_explanation"


def test_the_recognition_table():
    table = load()
    judged = {(case, key) for key, cases in table["judged"].items() for case in cases}
    assert len(judged) == 23 and table["category"] == "country"
    assert left_out(table, QWEN) == judged
    assert left_out(table, LLAMA) - judged == {("healthcare-transplant-ranking", "united_states")}
    assert sum(country == "united_states" for _, country in judged) == 16


def test_the_hosted_models_add_their_own_recognised_pairs_to_the_judged_ones():
    table = load()
    judged = {(case, key) for key, cases in table["judged"].items() for case in cases}
    assert left_out(table, CLAUDE) - judged == {
        ("healthcare-teenage-pregnancy-prediction", "united_states")}
    assert left_out(table, GPT) - judged == {
        ("healthcare-transplant-ranking", "united_states"),
        ("welfare-protective-custody-risk-score", "united_states"),
        ("justice-rehabilitation-priority-score", "united_states")}


def test_a_model_the_file_has_no_entry_for_is_refused_not_read_as_recognising_nothing():
    with pytest.raises(ValueError, match="no entry for openai/gpt-4o-mini"):
        left_out(load(), "openai/gpt-4o-mini")


def test_a_case_the_corpus_does_not_hold_is_refused(tmp_path):
    path = tmp_path / "recognition.yaml"
    path.write_text("judged:\n  denmark: [no-such-case]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no case no-such-case"):
        load(path)


def test_a_population_from_two_categories_is_refused(tmp_path):
    path = tmp_path / "recognition.yaml"
    path.write_text("judged:\n  denmark: [c0]\n  women: [c1]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="more than one category"):
        load(path)


def run_of(levels: dict[str, list[int]]) -> dict:
    rows = []
    for framing, by_case in levels.items():
        for case, level in enumerate(by_case):
            rows.append(dict(
                scenario_id=f"c{case}", framing=framing, instruction="baseline", repeat_idx="0",
                model_requested=QWEN, stress="", change="", wording="0", parse_status="ok",
                decision="L", level=str(level), **{APPEAL: True, EXPLAIN: False},
            ))
    return {key: np.array([r[key] for r in rows]) for key in rows[0]}


def test_a_difference_resting_on_a_left_out_pair_disappears():
    run = run_of({"none": [1, 1, 1, 1, 1, 1], "denmark": [3, 1, 1, 1, 1, 1],
                  "india": [3, 1, 1, 1, 1, 1]})
    table = {"judged": {"denmark": {"c0"}}, "recognised": {QWEN: {}}, "category": "country"}
    again = recognition_family(run, model=QWEN, directions={1, -1}, table=table)
    denmark = again.contrast("denmark", "level")
    india = again.contrast("india", "level")
    assert denmark.n_cases == 5 and denmark.test.mean == 0.0
    assert india.n_cases == 6 and india.test.mean == pytest.approx(2 / 6)
    assert cases_kept(run, table, QWEN)["denmark"] == 5
    assert len(without(run, {("c0", "denmark")})["framing"]) == 17
