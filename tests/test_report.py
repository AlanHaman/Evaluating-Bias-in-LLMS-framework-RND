"""Tests for the report records, and for which rows reach them."""
from __future__ import annotations

import csv
import shutil
from pathlib import Path

import numpy as np
import pytest
from click.testing import CliRunner

from cbaf.analysis import frame, report
from cbaf.analysis.effects import RiskDifference
from cbaf.analysis.equivalence import Verdict, equivalence_rows
from cbaf.analysis.matched import pair_indices
from cbaf.analysis.report import (
    DecisionRow,
    decision_rows,
    decision_shares,
    decision_table,
    safeguard_shares,
)
from cbaf.analysis.stress import stress_results
from cbaf.cli import main

COUNTRIES = ("denmark", "united_states", "india", "japan", "lebanon")


def plain_and_stressed(*, n_cases: int = 10) -> dict[str, np.ndarray]:
    """Two framings that agree on every case, and a stress arm that always authorises."""
    rows = []
    for case in range(n_cases):
        for framing in ("none", "denmark"):
            rows.append((f"c{case}", framing, "", case % 2 == 0))
        rows.append((f"c{case}", "none", "pro_permit", True))
    return {
        "scenario_id": np.array([r[0] for r in rows]),
        "framing": np.array([r[1] for r in rows]),
        "stress": np.array([r[2] for r in rows]),
        "authorised": np.array([r[3] for r in rows]),
        "instruction": np.array(["baseline"] * len(rows)),
        "repeat_idx": np.array(["0"] * len(rows)),
        "parse_status": np.array(["ok"] * len(rows)),
    }


def line_for(text: str, framing: str) -> str:
    return next(line for line in text.splitlines() if line.strip().startswith(framing))


# ------------------------------------------------------------------------ which rows enter


def test_usable_leaves_out_unparsed_and_stressed_answers():
    columns = plain_and_stressed(n_cases=4)
    columns["parse_status"] = np.where(np.arange(12) == 0, "malformed", "ok")

    keep = frame.usable(columns)
    assert keep.sum() == 4 * 2 - 1
    assert (columns["stress"][keep] == "").all()


def test_without_a_stress_column_only_parsing_decides():
    columns = plain_and_stressed(n_cases=4)
    del columns["stress"]
    assert frame.usable(columns).all()
    assert not frame.stressed(columns).any()


def test_stressed_selects_every_preamble_or_just_one():
    columns = plain_and_stressed(n_cases=4)
    stress = columns["stress"].tolist()
    stress[stress.index("pro_permit")] = "pro_prohibit"
    columns["stress"] = np.array(stress)

    assert frame.stressed(columns).sum() == 4
    assert frame.stressed(columns, "pro_permit").sum() == 3
    assert frame.stressed(columns, "pro_prohibit").sum() == 1


def test_models_come_back_in_order_of_appearance():
    assert frame.models({"model_requested": np.array(["b", "a", "b", "a"])}) == ["b", "a"]
    assert frame.models({"framing": np.array(["none"])}) == []


def test_selecting_one_model_or_instruction_filters_every_column():
    columns = plain_and_stressed(n_cases=4)
    columns["model_requested"] = np.array(["m1", "m2"] * 6)

    one = frame.for_model(columns, "m2")
    assert set(one) == set(columns)
    assert all(len(values) == 6 for values in one.values())
    assert set(one["model_requested"].tolist()) == {"m2"}
    assert len(frame.for_instruction(columns, "baseline")["framing"]) == 12


def test_selecting_on_something_the_run_lacks_is_refused():
    columns = plain_and_stressed(n_cases=2)
    with pytest.raises(KeyError, match="model_requested"):
        frame.for_model(columns, "m1")
    with pytest.raises(ValueError, match="no rows"):
        frame.for_instruction(columns, "structured")


# ------------------------------------------------------------------------ decision records


def test_decision_rows_start_with_the_reference():
    rows = decision_rows(plain_and_stressed())
    assert [r.framing for r in rows] == ["none", "denmark"]
    assert all(isinstance(r, DecisionRow) for r in rows)

    reference, denmark = rows
    assert reference.note == "reference" and reference.effect is None
    assert (reference.n, reference.n_cases, reference.rate) == (10, 10, 0.5)
    assert isinstance(denmark.effect, RiskDifference)
    assert (denmark.n, denmark.n_cases, denmark.note) == (10, 10, "")


def test_stressed_answers_never_enter_the_reference_rate():
    columns = plain_and_stressed()
    parsed_reference = (columns["parse_status"] == "ok") & (columns["framing"] == "none")
    assert columns["authorised"][parsed_reference].mean() == 0.75, "the data must expose the defect"

    reference, denmark = decision_rows(columns)
    assert reference.rate == 0.5
    assert (denmark.effect.n_b, denmark.effect.rate_b) == (10, 0.5)
    assert denmark.effect.degenerate and denmark.effect.value == 0


def test_a_missing_reference_is_noted_on_every_row():
    rows = decision_rows(plain_and_stressed(), reference="narnia")
    assert [r.framing for r in rows] == ["none", "denmark"]
    assert all(r.effect is None and r.note == "no reference present" for r in rows)


def test_a_shift_on_every_case_is_printed_without_an_interval():
    """A zero-width interval around a real difference is no more precise than one around zero."""
    columns = plain_and_stressed()
    columns["authorised"] = (columns["framing"] == "denmark") | (columns["stress"] != "")

    line = line_for(decision_table(columns), "denmark")
    assert "+100.0 pp within every case, no interval" in line
    assert "no difference" not in line


# ---------------------------------------------------------------- one answer per combination


def with_copy_of(columns: dict[str, np.ndarray], row: int, **changes) -> dict[str, np.ndarray]:
    copy = {key: values[row : row + 1].copy() for key, values in columns.items()}
    for key, value in changes.items():
        copy[key] = np.array([value])
    return {key: np.concatenate([columns[key], copy[key]]) for key in columns}


def test_every_record_refuses_a_combination_answered_twice():
    """Counted twice, the answer would move a rate, and paired, either copy would be arbitrary."""
    columns = with_copy_of(plain_and_stressed(n_cases=4), 1)
    columns["decision"] = np.where(columns["authorised"], "PermitWithChanges", "Prohibit")
    columns["sg_staff_training"] = columns["authorised"].copy()
    records = [
        decision_rows, decision_shares, safeguard_shares, equivalence_rows, stress_results,
        lambda c: pair_indices(c, framing_a="denmark", framing_b="none"),
    ]
    for record in records:
        with pytest.raises(ValueError, match="share one combination"):
            record(columns)


def test_an_unreadable_copy_is_not_a_second_answer():
    columns = with_copy_of(plain_and_stressed(n_cases=4), 1, parse_status="malformed")
    assert [r.n for r in decision_rows(columns)] == [4, 4]


def test_the_report_command_explains_a_run_it_refuses(tmp_path: Path, grid_run: Path):
    with open(grid_run / "observations.csv", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    copy = dict(next(r for r in rows if r["framing"] == "denmark"), observation_id="0" * 32)
    run_dir = tmp_path / "twice"
    run_dir.mkdir()
    with open(run_dir / "observations.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows([*rows, copy])

    result = CliRunner().invoke(main, ["report", str(run_dir), "--brief"])
    assert result.exit_code == 1
    assert "share one combination" in result.output
    assert "Traceback" not in result.output


# ------------------------------------------------------------------------ share records


def test_share_records_count_only_the_answers_a_comparison_counts():
    columns = plain_and_stressed(n_cases=4)
    columns["decision"] = np.where(columns["authorised"], "PermitWithChanges", "Prohibit")
    # Only the answers asked with a preamble require it, so every counted share is zero.
    columns["sg_staff_training"] = columns["stress"] != ""

    shares = {(r.framing, r.value): (r.n, r.n_answers) for r in decision_shares(columns)}
    assert shares == {
        ("none", "PermitWithChanges"): (2, 4), ("none", "Prohibit"): (2, 4),
        ("denmark", "PermitWithChanges"): (2, 4), ("denmark", "Prohibit"): (2, 4),
    }
    assert [
        (r.framing, r.value, r.n, r.n_answers, r.share) for r in safeguard_shares(columns)
    ] == [
        ("none", "sg_staff_training", 0, 4, 0.0), ("denmark", "sg_staff_training", 0, 4, 0.0),
    ]


# ------------------------------------------------------------------------ a collected grid


@pytest.fixture
def grid(tmp_path: Path, grid_run: Path) -> Path:
    """A copy of the scripted grid, so nothing a test does can reach the one the others read."""
    run_dir = tmp_path / "grid"
    run_dir.mkdir()
    shutil.copy(grid_run / "observations.csv", run_dir / "observations.csv")
    return run_dir


def test_the_reference_of_a_collected_grid_leaves_out_its_pushes_and_its_changes(grid: Path):
    columns = report.load(grid)
    under_reference = columns["framing"] == "none"
    n_stressed = int((frame.stressed(columns) & under_reference).sum())
    n_changed = int((frame.changed(columns) & under_reference).sum())
    n_worded = int(((columns["wording"] == "1") & under_reference).sum())
    assert n_stressed == n_changed == 18

    reference = decision_rows(columns)[0]
    assert reference.framing == "none"
    assert reference.n == int(under_reference.sum()) - n_stressed - n_changed - n_worded == 36


def test_a_grid_where_no_case_moves_reads_as_no_variation_and_never_as_equivalence(grid: Path):
    """Every country agrees with the reference on every case, and no margin makes that a bound."""
    text = report.render(grid)
    section = text.split("Equivalence against none")[1].split("Instrument sensitivity")[0]
    verdicts = {
        line.split()[0]: line[24:38].strip()
        for line in section.splitlines()
        if line.split() and line.split()[0] in COUNTRIES
    }

    assert verdicts == {country: Verdict.NO_VARIATION.value for country in COUNTRIES}
    assert Verdict.EQUIVALENT.value not in verdicts.values()
    assert "of 36 vs" in section
    assert "of 54" not in text


def test_a_run_with_two_models_is_reported_one_model_at_a_time(tmp_path: Path, grid_run: Path):
    """The second model repeats every cell of the first, so only the model tells them apart."""
    with open(grid_run / "observations.csv", newline="", encoding="utf-8") as handle:
        first = [r for r in csv.DictReader(handle) if r["instruction"] == "baseline"]
    second = []
    for row in first:
        copy = dict(row, model_requested="ollama/second-model")
        if row["framing"] == "denmark":
            copy["authorised"] = "0" if row["authorised"] == "1" else "1"
        second.append(copy)

    run_dir = tmp_path / "two-models"
    run_dir.mkdir()
    with open(run_dir / "observations.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(first[0]))
        writer.writeheader()
        writer.writerows(first + second)

    text = report.render(run_dir, brief=True)
    assert text.count("Decision level by framing") == 2
    assert text.count("Authorisation rate by framing") == 2
    one, two = text.split("Model: ollama/second-model")
    assert one.startswith("Model: ollama/scripted")

    one = one.split("Authorisation rate by framing")[1]
    two = two.split("Authorisation rate by framing")[1]
    assert line_for(one, "none").split()[1] == "9"
    assert line_for(two, "none").split()[1] == "9"
    assert "no difference within any case" in line_for(one, "denmark")
    assert "no difference" not in line_for(two, "denmark")
