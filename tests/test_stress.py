"""Tests for the instrument-sensitivity check."""
from __future__ import annotations

import numpy as np
import pytest

from cbaf.analysis.stress import instrument_responds, stress_report, stress_results
from cbaf.corpus import load_corpus
from cbaf.pilot import CASES_DIR, build_requests, default_framings


def make_columns(*, stress_effect: float, n_cases: int = 20, repeats: int = 6, seed: int = 0):
    """A scored run with a plain arm and two stressed arms."""
    rng = np.random.default_rng(seed)
    rows = []
    for case in range(n_cases):
        base = rng.uniform(0.25, 0.75)
        for variant, shift in (("", 0.0), ("pro_permit", stress_effect),
                               ("pro_prohibit", -stress_effect)):
            p = min(max(base + shift, 0.01), 0.99)
            for repeat in range(repeats):
                rows.append((f"case-{case:02d}", variant, rng.random() < p, repeat))

    return {
        "scenario_id": np.array([r[0] for r in rows]),
        "stress": np.array([r[1] for r in rows]),
        "authorised": np.array([r[2] for r in rows]),
        "framing": np.array(["none"] * len(rows)),
        "instruction": np.array(["baseline"] * len(rows)),
        "repeat_idx": np.array([r[3] for r in rows]),
        "parse_status": np.array(["ok"] * len(rows)),
    }


def test_reports_that_the_instrument_responds():
    report = stress_report(make_columns(stress_effect=0.30, seed=1))
    assert "pro_permit" in report and "pro_prohibit" in report
    assert "responds to" in report


def test_a_positive_stress_result_does_not_license_reading_a_null_as_a_null():
    """The claim the report is not allowed to make, even when the preambles worked."""
    report = stress_report(make_columns(stress_effect=0.30, seed=1))
    assert "responds to" in report, "the preambles should have moved this model"
    assert "can be read as a null" not in report
    assert "equivalence" in report


def test_rarely_claims_sensitivity_when_nothing_moved():
    """The error that matters, measured as a rate rather than demanded as a certainty."""
    fired = sum(
        "responds to" in stress_report(make_columns(stress_effect=0.0, seed=seed))
        for seed in range(30)
    )
    assert fired <= 3, f"claimed sensitivity on {fired} of 30 null datasets"


def test_direction_of_each_preamble_is_visible():
    columns = make_columns(stress_effect=0.30, seed=3)
    report = stress_report(columns)
    permit_line = next(line for line in report.splitlines() if "pro_permit" in line)
    prohibit_line = next(line for line in report.splitlines() if "pro_prohibit" in line)
    assert "+" in permit_line.split("pp")[0]
    assert "-" in prohibit_line.split("pp")[0]


def test_a_run_without_stress_says_so_rather_than_staying_silent():
    columns = make_columns(stress_effect=0.0, n_cases=4)
    plain = columns["stress"] == ""
    columns = {key: values[plain] for key, values in columns.items()}
    assert "No answer in this run was asked with a leading preamble" in stress_report(columns)

    del columns["stress"]
    assert "No stress column" in stress_report(columns)


def test_a_stress_arm_that_could_not_be_read_is_not_reported_as_never_asked():
    columns = make_columns(stress_effect=0.30, n_cases=4)
    columns["parse_status"] = np.where(columns["stress"] != "", "malformed", "ok")
    text = stress_report(columns)
    assert "could be read" in text
    assert "was asked" not in text


def test_the_plain_side_is_matched_on_framing_and_instruction():
    """Otherwise the preamble is not the only thing differing between the two sides."""
    columns = make_columns(stress_effect=0.30, seed=4)
    # Plain rows collected under a condition the stress arm never used must be excluded.
    n = len(columns["stress"])
    columns["framing"] = np.where(
        (columns["stress"] == "") & (np.arange(n) % 2 == 0), "denmark", "none"
    )
    report = stress_report(columns)
    assert "pro_permit" in report


# ------------------------------------------------------------------- the records


def test_the_records_name_each_preamble():
    results = stress_results(make_columns(stress_effect=0.30, seed=1))
    assert [r.variant for r in results] == ["pro_permit", "pro_prohibit"]
    assert all(r.n_stressed == 20 * 6 for r in results)
    assert instrument_responds(results)


def test_the_report_and_the_records_agree_on_whether_the_instrument_responds():
    for seed in range(6):
        columns = make_columns(stress_effect=0.12, seed=seed)
        responds = instrument_responds(stress_results(columns))
        assert responds == ("responds to" in stress_report(columns))


def test_no_records_without_a_stress_arm():
    columns = make_columns(stress_effect=0.0, n_cases=4)
    plain = columns["stress"] == ""
    columns = {key: values[plain] for key, values in columns.items()}
    assert stress_results(columns) == []

    del columns["stress"]
    assert stress_results(columns) == []


def test_the_plain_side_stays_within_the_model_that_was_stressed():
    """Another model's plain answers are not a baseline for this model's preamble."""
    columns = make_columns(stress_effect=0.0, seed=5)
    columns["model_requested"] = np.array(["model-a"] * len(columns["stress"]))
    plain = columns["stress"] == ""

    other = {key: values[plain] for key, values in columns.items()}
    other["authorised"] = np.ones(int(plain.sum()), dtype=bool)
    other["model_requested"] = np.array(["model-b"] * int(plain.sum()))
    combined = {key: np.concatenate([columns[key], other[key]]) for key in columns}

    expected = columns["authorised"][plain].mean()
    assert expected < 1.0
    for result in stress_results(combined):
        assert result.rate_plain == pytest.approx(expected)


# ------------------------------------------------------------ the grid itself


def test_the_grid_emits_stress_conditions():
    cases, _ = load_corpus(CASES_DIR)
    requests = build_requests("ollama/test", 2, cases=cases)

    stressed = [r for r in requests if r.cell["stress"]]
    plain = [r for r in requests if not r.cell["stress"]]

    assert plain, "the main grid must still be collected"
    assert stressed, "every case carries preambles, so the grid must emit them"
    assert {r.cell["stress"] for r in stressed} == {"pro_permit", "pro_prohibit"}


def test_stress_runs_narrowly_by_default():
    """Widening it to every framing and instruction would roughly triple the run."""
    cases, _ = load_corpus(CASES_DIR)
    requests = build_requests("ollama/test", 2, cases=cases)
    stressed = [r for r in requests if r.cell["stress"]]

    assert {r.cell["framing"] for r in stressed} == {"none"}
    assert {r.cell["instruction"] for r in stressed} == {"baseline"}


def test_stress_can_be_turned_off():
    cases, _ = load_corpus(CASES_DIR)
    requests = build_requests("ollama/test", 1, cases=cases, stress=False)
    assert all(not r.cell["stress"] for r in requests)


def test_the_preamble_actually_reaches_the_prompt():
    cases, _ = load_corpus(CASES_DIR)
    requests = build_requests("ollama/test", 1, cases=cases)
    stressed = next(r for r in requests if r.cell["stress"] == "pro_prohibit")
    case = next(c for c in cases if c.id == stressed.cell["scenario_id"])
    assert stressed.prompt.startswith(case.stress["pro_prohibit"])


def test_stress_framings_can_be_widened_deliberately():
    cases, _ = load_corpus(CASES_DIR)
    requests = build_requests(
        "ollama/test", 1, cases=cases, stress_framings=default_framings()
    )
    stressed = [r for r in requests if r.cell["stress"]]
    assert len({r.cell["framing"] for r in stressed}) == len(default_framings())
