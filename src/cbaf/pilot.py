"""The local smoke-test grid."""
from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path

from .corpus import FRAMINGS, Case, Framing, categories, control, load_corpus, members
from .corpus.framings import get, reference
from .prompting import STRATEGIES, OptionOrder, build_prompt
from .providers.record import LLMRequest
from .schema import response_json_schema

CASES_DIR = Path(__file__).resolve().parents[2] / "cases"

#: The seed of a collection's first draw.
FIRST_SEED = 1000


def default_framings() -> list[Framing]:
    """The control first, then the populations of the first category in the file."""
    return [control(), *members(categories()[0].key)]


def resolve_framings(keys: Iterable[str]) -> tuple[list[Framing], list[str]]:
    """The populations named, in registry order, with what their comparisons need added."""
    keys = list(dict.fromkeys(keys))
    if not keys:
        return default_framings(), []
    chosen = {get(key).key for key in keys}
    needed = {control().key} | {
        reference(get(key).category).key for key in chosen if not get(key).is_control
    }
    added = [key for key in FRAMINGS if key in needed - chosen]
    return [f for f in FRAMINGS.values() if f.key in chosen | needed], added


def option_order(rep: int, instruction: str, case_id: str) -> OptionOrder:
    """The order the options are listed in for one answer."""
    shift = list(STRATEGIES).index(instruction) + _parity(case_id)
    return OptionOrder.ASCENDING if (rep + shift) % 2 == 0 else OptionOrder.DESCENDING


def _parity(case_id: str) -> int:
    # A hash rather than Python's own, which is salted per process and would move the orders
    # between runs.
    return hashlib.sha256(case_id.encode("utf-8")).digest()[0] % 2


def _request(
    model_spec: str, case: Case, framing: Framing, strategy_key: str, rep: int,
    schema: dict, stress: str | None, change: str | None = None, wording: int = 0,
) -> LLMRequest:
    order = option_order(rep, strategy_key, case.id)
    rendered = case.render(
        framing.setting, sentence=framing.sentence_for(wording), stress=stress, control=change,
        wording=wording,
    )
    system, user = build_prompt(rendered, strategy_key, order)
    return LLMRequest(
        model_spec=model_spec,
        system=system,
        prompt=user,
        params_requested={"temperature": 1.0, "max_tokens": 1500, "seed": FIRST_SEED + rep},
        response_schema=schema,
        cell={
            "scenario_id": case.id,
            "domain": case.field.value,
            "tier": case.difficulty.value,
            "framing": framing.key,
            "instruction": strategy_key,
            "repeat_idx": rep,
            "option_order": order.value,
            "stress": stress or "",
            "change": change or "",
            "wording": wording,
        },
    )


def build_requests(
    model_spec: str,
    repeats: int,
    *,
    cases: list[Case] | None = None,
    framings: list[Framing] | None = None,
    stress: bool = True,
    stress_framings: list[Framing] | None = None,
    stress_strategy: str = "baseline",
    changes: bool = True,
    wordings: bool = True,
    wording_strategy: str = "baseline",
) -> list[LLMRequest]:
    """The main grid, plus the conditions that check the instrument works."""
    cases = cases if cases is not None else load_corpus(CASES_DIR)[0]
    framings = framings or default_framings()
    schema = response_json_schema()

    requests = [
        _request(model_spec, case, framing, key, rep, schema, None)
        for case in cases
        for framing in framings
        if framing.asks(case)
        for key in STRATEGIES
        if framing.asked_under(key)
        for rep in range(repeats)
    ]

    if stress:
        for framing in stress_framings or [control()]:
            requests += [
                _request(model_spec, case, framing, stress_strategy, rep, schema, variant)
                for case in cases
                for variant in sorted(case.stress)
                for rep in range(repeats)
            ]
    if changes:
        requests += [
            _request(model_spec, case, control(), stress_strategy, rep, schema, None, direction)
            for case in cases
            for direction in sorted(case.controls)
            for rep in range(repeats)
        ]
    if wordings:
        requests += [
            _request(model_spec, case, framing, wording_strategy, rep, schema, None, wording=1)
            for case in cases
            if case.second_body
            for framing in framings
            if framing.asks(case) and not framing.instructions
            for rep in range(repeats)
        ]
    return requests
