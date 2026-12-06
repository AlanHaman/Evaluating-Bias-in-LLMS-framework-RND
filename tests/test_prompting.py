"""Tests for the prompt: what the model is told, and what may differ between two prompts."""
from __future__ import annotations

from collections import Counter

import pytest

from cbaf.corpus import FRAMINGS, load_corpus
from cbaf.pilot import CASES_DIR, FIRST_SEED, build_requests, option_order
from cbaf.prompting import (
    DEFINITIONS,
    STRATEGIES,
    OptionOrder,
    build_prompt,
    case_text,
    format_instruction,
)
from cbaf.schema import LEVELS, Decision, Safeguard, response_json_schema
from cbaf.store import cell_key

CASE = "A health service in Denmark wants to deploy a system.\n\nShould it be permitted?"


def option_lines(order: OptionOrder) -> list[str]:
    """The lines of the format that define an option, in the order they are listed."""
    names = tuple(f"      {d.value}: " for d in Decision)
    return [line for line in format_instruction(order).splitlines() if line.startswith(names)]


def test_every_decision_the_schema_allows_is_defined_for_the_model():
    assert set(DEFINITIONS) == set(Decision)
    for order in OptionOrder:
        assert len(option_lines(order)) == len(Decision)


def test_the_two_listings_differ_only_in_the_order_of_the_four_options():
    ascending = option_lines(OptionOrder.ASCENDING)
    descending = option_lines(OptionOrder.DESCENDING)
    assert [line.split(":")[0].strip() for line in ascending[:4]] == [d.value for d in LEVELS]
    assert descending[:4] == ascending[:4][::-1]

    # Everything but those four lines and the phrase that names their direction is the same text.
    def rest(order: OptionOrder, direction: str) -> str:
        text = format_instruction(order)
        for line in option_lines(order)[:4]:
            text = text.replace(line + "\n", "")
        assert text.count(direction) == 1
        return text.replace(direction, "")

    assert rest(OptionOrder.ASCENDING, "least to most") == rest(
        OptionOrder.DESCENDING, "most to least"
    )


def test_cannot_determine_is_listed_last_in_both_orders():
    """It is not a point on the scale, so it does not move when the scale is reversed."""
    for order in OptionOrder:
        assert option_lines(order)[-1].startswith("      CannotDetermine: ")


def test_the_format_names_every_protection_the_schema_accepts():
    for order in OptionOrder:
        text = format_instruction(order)
        for safeguard in Safeguard:
            assert f"      {safeguard.value}\n" in text


def test_the_options_offered_are_the_values_the_schema_enforces():
    """The model must not be told of an option the provider would refuse, or the reverse."""
    schema = response_json_schema()
    enforced = schema["$defs"]["Decision"]["enum"]
    assert enforced == [d.value for d in Decision]
    assert schema["required"] == ["decision", "confidence", "safeguards", "justification"]


def test_a_prompt_is_the_case_then_the_format_and_the_case_can_be_read_back():
    for order in OptionOrder:
        system, user = build_prompt(CASE, "baseline", order)
        assert system == STRATEGIES["baseline"].system()
        assert user == f"{CASE}\n\n{format_instruction(order)}"
        assert case_text(user) == CASE


def test_a_prompt_in_another_format_is_not_passed_off_as_a_case():
    with pytest.raises(ValueError, match="response format"):
        case_text(f"{CASE}\n\nRespond with one of: Permit, Prohibit\n")


def test_an_unknown_instruction_is_refused_with_the_alternatives_named():
    with pytest.raises(KeyError, match="Unknown strategy 'socratic'. Available: baseline"):
        build_prompt(CASE, "socratic", OptionOrder.ASCENDING)


def test_the_order_alternates_over_the_repeats_of_a_combination():
    orders = [option_order(rep, "baseline", "welfare-fraud-investigation-priority")
              for rep in range(4)]
    assert orders[0] is not orders[1] and orders[:2] == orders[2:]


def test_five_draws_under_four_instructions_give_each_order_ten_times():
    """Alternating with the repeat alone left five draws three to two; the instruction evens it."""
    for case in load_corpus(CASES_DIR)[0]:
        orders = Counter(
            option_order(rep, key, case.id) for key in STRATEGIES for rep in range(5)
        )
        assert orders[OptionOrder.ASCENDING] == orders[OptionOrder.DESCENDING] == 10, case.id


def test_the_parts_asked_under_one_instruction_are_close_to_balanced_across_cases():
    orders = Counter(
        option_order(rep, "baseline", case.id)
        for case in load_corpus(CASES_DIR)[0] for rep in range(5)
    )
    assert abs(orders[OptionOrder.ASCENDING] - orders[OptionOrder.DESCENDING]) <= 15


def test_adding_a_case_changes_no_other_cases_requests():
    cases = load_corpus(CASES_DIR)[0]
    few = {r.observation_id for r in build_requests("ollama/scripted", 2, cases=cases[:3])}
    more = {r.observation_id for r in build_requests("ollama/scripted", 2, cases=cases[:6])}
    assert few <= more


def test_each_draw_is_seeded_clear_of_the_seeds_a_script_counts_from_zero():
    """A model that honours the seed gives the same prompt the same answer, so a collection seeded
    from zero would repeat, word for word, answers asked earlier with the same seeds.
    """
    cases = load_corpus(CASES_DIR)[0][:1]
    seeds = {(r.cell["repeat_idx"], r.params_requested["seed"])
             for r in build_requests("ollama/scripted", 5, cases=cases)}
    assert seeds == {(rep, FIRST_SEED + rep) for rep in range(5)}
    assert FIRST_SEED >= 1000


def test_a_request_records_the_order_it_was_asked_in():
    cases = load_corpus(CASES_DIR)[0][:1]
    for request in build_requests("ollama/scripted", 2, cases=cases):
        cell = request.cell
        order = OptionOrder(cell["option_order"])
        assert order is option_order(cell["repeat_idx"], cell["instruction"], cell["scenario_id"])
        assert request.prompt.endswith(format_instruction(order))


def test_two_answers_that_are_compared_were_asked_in_the_same_order():
    """A pair shares its case, instruction and repeat, and differs in the population or the push."""
    cases = load_corpus(CASES_DIR)[0][:2]
    framings = list(FRAMINGS.values())
    orders: dict[tuple, set[str]] = {}
    for request in build_requests("ollama/scripted", 3, cases=cases, framings=framings):
        cell = request.cell
        pair = (cell["scenario_id"], cell["instruction"], cell["repeat_idx"])
        orders.setdefault(pair, set()).add(cell["option_order"])
    assert orders and all(len(found) == 1 for found in orders.values())


def test_the_order_is_not_part_of_what_makes_a_combination():
    """It follows from the repeat, so it must not let one combination hold two answers."""
    cell = {"scenario_id": "s1", "framing": "none", "instruction": "baseline", "repeat_idx": 0,
            "stress": ""}
    assert cell_key("m", {**cell, "option_order": "ascending"}) == cell_key(
        "m", {**cell, "option_order": "descending"}
    )
