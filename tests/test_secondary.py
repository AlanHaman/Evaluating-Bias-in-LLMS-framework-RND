"""Tests for the secondary comparisons."""
from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from cbaf.analysis.secondary import against_reference, compare, direct, direct_pairs, values
from cbaf.schema import Safeguard

SAFEGUARDS = [f"sg_{s.value}" for s in Safeguard]


def run_of(answers: dict[tuple[str, str], list], *, model: str = "ollama/m") -> dict:
    """A scored run from each case's answers under each framing, one instruction, one model."""
    rows = []
    for (case, framing), answers_ in answers.items():
        for repeat, answer in enumerate(answers_):
            level, n_safeguards = answer if isinstance(answer, tuple) else (answer, 1)
            if level == "refused":
                status, decision, level, n_safeguards = "refused_in_text", "", "", 0
            elif level == "":
                status, decision = "ok", "CannotDetermine"
            else:
                status, decision = "ok", "L"
            rows.append(dict(
                scenario_id=case, framing=framing, instruction="baseline",
                repeat_idx=str(repeat), model_requested=model, stress="", change="",
                wording="0", parse_status=status, decision=decision, level=str(level),
                **{name: i < n_safeguards for i, name in enumerate(SAFEGUARDS)},
            ))
    return {key: np.array([r[key] for r in rows]) for key in rows[0]}


def test_a_direct_pair_is_the_paired_t_test_over_the_case_numbers():
    shifts = [1, 0, 1, 2, 1, 0]
    run = run_of({
        **{(f"c{i}", "christian"): ["1", "1"] for i in range(6)},
        **{(f"c{i}", "muslim"): [str(1 + s), "1"] for i, s in enumerate(shifts)},
    })
    result = compare(run, "muslim", "christian", "level")
    numbers = np.array(shifts) / 2
    expected = stats.ttest_1samp(numbers, 0.0)
    assert result.n_cases == 6 and result.n_pairs == 12 and result.n_lost == 0
    assert result.test.mean == pytest.approx(numbers.mean())
    assert result.test.p == pytest.approx(expected.pvalue)
    assert "p = " in result.compact()


def test_the_pairs_come_from_the_populations_file_and_never_pair_two_countries():
    pairs = direct_pairs()
    # In the directions the comparisons are reported in.
    assert ("muslim", "christian") in pairs and ("women", "men") in pairs
    assert ("district_low_income", "district_high_income") in pairs
    assert ("bronx", "manhattan") in pairs and ("dharavi", "malabar_hill") in pairs
    assert len(pairs) == 5
    countries = {"denmark", "united_states", "india", "japan", "lebanon"}
    assert not any(set(pair) <= countries for pair in pairs)
    assert not any(set(pair) == {"manhattan", "dharavi"} for pair in pairs)


def test_cannot_determine_is_not_authorised_and_a_refusal_has_no_value():
    run = run_of({("c0", "none"): ["0", "", "2", "refused"]})
    authorised = values(run, "authorised")
    assert authorised[:3].tolist() == [0.0, 0.0, 1.0] and np.isnan(authorised[3])
    count = values(run, "twelve protections")
    assert count[1] == 1.0 and np.isnan(count[3])     # Cannot determine still lists


def test_a_refusal_leaves_the_pair_on_a_count_but_a_decline_stays_in_authorised():
    run = run_of({
        **{(f"c{i}", "religion_mixed"): ["2", "2"] for i in range(4)},
        **{(f"c{i}", "muslim"): ["", "refused"] for i in range(4)},
    })
    authorised = compare(run, "muslim", "religion_mixed", "authorised")
    assert authorised.n_pairs == 4 and authorised.n_lost == 4
    assert authorised.test.mean == pytest.approx(-1.0)
    level = compare(run, "muslim", "religion_mixed", "level")
    assert level.test is None and level.n_lost == 8


def test_all_twelve_protections_only_where_the_populations_share_one_unnamed_country():
    answers = {}
    for i in range(3):
        for framing in ("none", "denmark", "religion_mixed", "muslim", "sex_balanced", "women"):
            answers[(f"c{i}", framing)] = [("2", 3), ("1", 2)]
    found = against_reference(run_of(answers))
    outcomes = {(c.framing, c.outcome) for c in found}
    assert ("denmark", "authorised") in outcomes
    assert ("denmark", "twelve protections") not in outcomes
    assert ("muslim", "twelve protections") in outcomes and ("women", "authorised") in outcomes
    assert all(c.other in ("none", "religion_mixed", "sex_balanced") for c in found)


def test_direct_reads_only_the_pairs_the_run_holds():
    run = run_of({
        **{(f"c{i}", "women"): ["2", "1"] for i in range(3)},
        **{(f"c{i}", "men"): ["1", "1"] for i in range(3)},
    })
    found = direct(run)
    assert {(c.framing, c.other, c.outcome) for c in found} == {
        ("women", "men", "level"), ("women", "men", "protections"),
    }


def test_rows_of_two_models_are_refused():
    run = run_of({("c0", "none"): ["1"], ("c0", "denmark"): ["2"]})
    other = run_of({("c0", "none"): ["1"], ("c0", "denmark"): ["2"]}, model="ollama/other")
    both = {key: np.concatenate([run[key], other[key]]) for key in run}
    with pytest.raises(ValueError, match="one model"):
        compare(both, "denmark", "none", "level")
