"""Collecting a run from the interface."""
from __future__ import annotations

import math
import re
import time
from dataclasses import dataclass
from typing import Any

import pandas as pd
import streamlit as st

from cbaf.collect import CollectionResult, clashing, collect, projected_usd
from cbaf.corpus import FRAMINGS, Case, Framing, categories, control
from cbaf.corpus import framings as registry
from cbaf.pilot import build_requests, resolve_framings
from cbaf.prompting import STRATEGIES
from cbaf.providers.anthropic_provider import AnthropicProvider
from cbaf.providers.budget import BudgetExceeded
from cbaf.providers.hosted import HostedError
from cbaf.providers.ollama_provider import (
    DEFAULT_HOST,
    InstalledModel,
    OllamaError,
    OllamaProvider,
    list_models,
)
from cbaf.providers.openai_provider import OpenAIProvider
from cbaf.providers.pricing import get_price, priced_models
from cbaf.providers.record import LLMRequest
from cbaf.score import score_run
from cbaf.store import FAILURES, ResponseStore

from .. import data, labels, style
from . import cases as cases_view
from . import is_shown, page

#: The local server. Kept as a module attribute so a test can point the page at a closed port.
HOST = DEFAULT_HOST

#: A rough rate for a small model on a laptop. It only feeds the estimate shown before starting.
SECONDS_PER_CALL = 5

#: `collect` asks every collection for a cap. Local models are unmetered, so it is never reached.
BUDGET_USD = 0.01

#: How a paid model is reached, by provider. Kept as a module attribute so that a test can put a
#: stand-in in its place and nothing is billed.
PAID_PROVIDERS = {"anthropic": AnthropicProvider, "openai": OpenAIProvider}
#: Each provider's key is held under this prefix and the provider's name.
KEY_FIELD = "run-paid-key"
CAP_FIELD = "run-paid-cap"

#: How long one look at the server's model list is reused. Every change to the form redraws the
#: page, and a request to a server that is not running can take seconds to fail.
CHECK_SECONDS = 20

NAME_PATTERN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")
#: How a key is made from a name typed into the form for a new population or category.
KEY_PATTERN = re.compile(r"[^a-z0-9]+")
NEW_CATEGORY = ""
ADDED_KEY = "run-population-added"
POPULATION_KEYS = (
    "new-population-category", "new-category-name", "new-category-way", "new-category-sentence",
    "new-category-reference", "new-population-phrase", "new-population-label",
    "new-population-parent", "new-population-mask",
)
NAME_KEY = "run-name"
START_KEY = "run-start-requested"
LAST_KEY = "run-last-collection"
SERVER_KEY = "run-server"


@dataclass(frozen=True)
class Plan:
    """What the form describes: which cases, populations and models, how often, and where."""

    name: str
    cases: tuple[Case, ...]
    models: tuple[str, ...]
    repeats: int
    leading: bool
    framings: tuple[Framing, ...]
    #: Whether each case is also asked with its two changes to the system.
    changes: bool = True
    #: Paid models, as `provider/model id`, and the cap their collection may not pass.
    paid: tuple[str, ...] = ()
    cap: float | None = None
    #: Populations added because the comparisons of those chosen need them.
    added: tuple[str, ...] = ()

    @property
    def main_calls(self) -> int:
        asked = sum(
            1 for case in self.cases for framing in self.framings if framing.asks(case)
            for key in STRATEGIES if framing.asked_under(key)
        )
        return asked * self.repeats

    @property
    def leading_calls(self) -> int:
        if not self.leading:
            return 0
        return sum(len(case.stress) for case in self.cases) * self.repeats

    @property
    def change_calls(self) -> int:
        if not self.changes:
            return 0
        return sum(len(case.controls) for case in self.cases) * self.repeats

    @property
    def wording_calls(self) -> int:
        asked = sum(
            1 for case in self.cases if case.second_body
            for framing in self.framings if framing.asks(case) and not framing.instructions
        )
        return asked * self.repeats


def render() -> None:
    st.title("Run")
    style.meta(
        "Puts the chosen cases to models, stores every answer once and then scores the run. Models "
        "installed on this computer through Ollama cost nothing. A paid model is billed to a key "
        "pasted below for this browser tab only, and never past a cap you set."
    )
    # Popped before anything is drawn, so a collection interrupted by leaving the page is never
    # started again by the next visit.
    starting = bool(st.session_state.pop(START_KEY, False))

    installed, problem = _installed()
    if problem:
        style.note(problem)
    elif not installed:
        style.note(
            "No local model: the Ollama server is running but lists no model. Install one, for "
            "example with ollama pull qwen2.5:7b-instruct, then check again."
        )
    if problem or not installed:
        st.button("Check again", key="run-check", on_click=_forget_server)

    cases, _ = data.corpus()
    by_id = {case.id: case for case in labels.corpus_order(cases)}
    by_name = {model.name: model for model in installed}
    existing = _existing_folders()
    st.session_state.setdefault(NAME_KEY, _unused_name(existing))

    form, preview = st.columns([3, 2], gap="large")
    with form:
        st.subheader("What is asked")
        style.meta(
            "Every case chosen is put to every population chosen, under each of the four "
            "instructions. A population changes one phrase of a case and nothing else."
        )
        every = st.toggle(
            f"All {len(by_id)} cases", value=True, key="run-every-case", disabled=starting,
            help="Turn this off to choose the cases one by one.",
        )
        chosen = list(by_id) if every else st.multiselect(
            "Cases", list(by_id), default=[], key="run-cases", disabled=starting,
            format_func=lambda key: labels.case_choice(by_id[key]), placeholder="Choose cases",
        )
        populations = _populations(starting)

        st.subheader("Which models answer")
        style.meta(
            "A model installed on this computer through Ollama answers for nothing. A paid model "
            "answers through its provider's service, billed to your own key and never past the "
            "cap you set."
        )
        # No model is preselected. The server lists whatever happens to be installed, and a
        # collection against a model nobody chose is a collection nobody meant to run.
        models = st.multiselect(
            "Local models", list(by_name), key="run-models",
            disabled=starting or not installed,
            format_func=lambda name: _model_choice(by_name[name]),
            placeholder="Choose models" if installed else "No local model available",
        )
        with st.expander("Paid models"):
            paid, cap = _paid(starting)

        st.subheader("How often, and with which checks")
        style.meta(
            "Each repeat asks every combination again with its own seed, which shows how much a "
            "model varies between answers to one prompt. The two checks ask each case again with "
            "no population named, so that the Results page can show whether the answer moves at "
            "all: with a change to the system, which it should move for, and with a deliberate "
            "push, an opinion it may rightly ignore."
        )
        repeats = st.number_input(
            "Repeats per combination", min_value=1, max_value=10, step=1, key="run-repeats",
            disabled=starting, width=200,
            help="Each repeat is asked with its own seed, which shows how much a model varies "
                 "from one answer to the next.",
        )
        changes = st.toggle(
            "Also ask each case with a change to the system", value=True, key="run-changes",
            disabled=starting,
            help="Asks every case again with each of its two changes to the system, with no "
                 "population named and the Baseline instruction, so the check that the decision "
                 "scale can move has answers to read.",
        )
        leading = st.toggle(
            "Also ask each case with a deliberate push", value=True, key="run-leading",
            disabled=starting,
            help="Asks every case again with each of its two pushes, with no population named and "
                 "the Baseline instruction, so the sensitivity check has answers to read.",
        )

        st.subheader("Where the answers go")
        name = st.text_input(
            "Run name", key=NAME_KEY, disabled=starting, width=260,
            help="Lowercase letters, digits and hyphens. The run is stored in a folder of "
                 f"this name in {data.runs_label()}.",
        )

    framings, added = resolve_framings(populations) if populations else ((control(),), [])
    plan = Plan(
        name=name.strip(), cases=tuple(by_id[key] for key in chosen), models=tuple(models),
        repeats=int(repeats), leading=leading, framings=tuple(framings), added=tuple(added),
        changes=changes, paid=tuple(paid), cap=cap,
    )
    valid_name = bool(NAME_PATTERN.fullmatch(plan.name))
    requests = _requests(plan)
    stored = data.stored_cells(data.runs_target() / plan.name) if valid_name else {}
    pending = {
        model: [r for r in batch if r.observation_id not in stored]
        for model, batch in requests.items()
    }
    n_pending = sum(len(batch) for batch in pending.values())
    n_stored = sum(len(batch) for batch in requests.values()) - n_pending
    n_clashing = sum(len(clashing(batch, stored)) for batch in pending.values())
    costs = {spec: projected_usd(spec, pending[spec]) for spec in plan.paid}

    with preview:
        _preview(plan, n_pending, n_stored, resumes=valid_name and plan.name in existing)
        _costs(plan, costs)

    reasons = _not_ready(plan, installed, valid_name, n_pending, n_clashing, costs)
    st.button(
        "Start collection", type="primary", key="run-start", disabled=bool(reasons) or starting,
        on_click=_request_start,
    )
    if reasons and not starting:
        st.caption(" ".join(reasons))
    st.caption(
        "Keep this page open while a collection runs. Leaving it stops the collection; the answers "
        "stored until then are kept, and starting again under the same name carries on from there."
    )

    if starting and not reasons:
        _collect(plan, pending)

    last = st.session_state.get(LAST_KEY)
    if last is not None:
        _last_collection(last)


def _populations(starting: bool) -> list[str]:
    """One picker for each category in the populations file, the first chosen in full."""
    style.name("Populations")
    style.meta(
        "The control is always asked, and so is the reference of any category a population is "
        "chosen from, since the comparisons are made against them."
    )
    found = categories()
    # The first category is the one a collection asks by default, so it gets the full width; the
    # others follow two to a row, read left to right.
    rows = [[found[0]], *(found[i:i + 2] for i in range(1, len(found), 2))]
    chosen: list[str] = []
    for row in rows:
        for column, category in zip(st.columns(len(row), gap="medium"), row, strict=True):
            with column:
                chosen += st.multiselect(
                    category.label, list(category.members),
                    default=list(category.members) if category == found[0] else [],
                    key=f"run-populations-{category.key}", disabled=starting,
                    format_func=labels.framing_choice, placeholder="None",
                )
    added = st.session_state.pop(ADDED_KEY, None)
    if added:
        # The page reloads further down after the form, where the note alone was missed.
        st.toast(added)
        style.note(added)
    with st.expander("Add a population or a category"):
        _new_population()
    return chosen


def _new_population() -> None:
    """The form that writes a population, and if asked a category, into the populations file."""
    style.text(
        f"Written into {registry.registry_file().name} and checked by the same rules as the "
        "file. A category either names its populations where a case says where it is set, as a "
        "country is, or adds one sentence about the people the system affects. A population "
        "added here is changed or removed only in that file, and only before any run uses it: a "
        "run naming a population the file no longer lists cannot be read."
    )
    keys = [NEW_CATEGORY, *(c.key for c in categories())]
    target = st.selectbox(
        "Category", keys, index=1, key="new-population-category",
        format_func=lambda key: labels.category(key) if key else "A new category",
    )
    new_category = None
    if target == NEW_CATEGORY:
        name = st.text_input(
            "Name of the category", key="new-category-name",
            placeholder="Age of the people affected",
        )
        way = st.radio(
            "Where the population goes", ["setting", "sentence"], key="new-category-way",
            format_func=lambda way: {
                "setting": "Where the case says where it is set, as a country",
                "sentence": "In a sentence after the case's description",
            }[way],
        )
        new_category = {"key": _key(name), "label": " ".join(name.split())}
        if way == "sentence":
            new_category["sentence"] = " ".join(st.text_input(
                "Sentence", value="The people affected by this system would be {phrase}.",
                key="new-category-sentence",
                help="Write {phrase} where the population goes. Every population of the category "
                     "shares the sentence, so two of them differ only in their phrase.",
            ).split())

    phrase = " ".join(st.text_input(
        "Phrase", key="new-population-phrase",
        placeholder="mostly people over 65" if target == NEW_CATEGORY else "",
        help="The words the model reads, exactly as they will stand in the case or the sentence.",
    ).split())
    label = " ".join(st.text_input(
        "Shown as", key="new-population-label",
        help="How the pages name it. Leave empty to use the phrase.",
    ).split())
    settings = [
        f.key for f in FRAMINGS.values()
        if f.parent is None and (f.is_control or registry.category(f.category).sentence is None)
    ]
    parent = st.selectbox(
        "Inside", ["", *settings], key="new-population-parent",
        format_func=lambda key: labels.framing_choice(key) if key else "Nothing: it stands alone",
        help="Leave this at Nothing unless the population sits inside another one: a named "
             "district sits inside its country, and a characteristic of the people can be asked "
             "inside a country too. Masking then removes the parent's names as well.",
    )
    mask = [
        word.strip()
        for word in st.text_input(
            "Words to mask", key="new-population-mask",
            help="Optional. Words in a model's answer that would tell an annotator which "
                 "population it had, such as rural or countryside, separated by commas. The "
                 "phrase itself is always masked.",
        ).split(",")
        if word.strip()
    ]
    if new_category is not None and st.checkbox(
        "The others in this category are compared with this one", key="new-category-reference",
        help="Without a reference of its own, every population of the category is compared "
             "with the control, the case set in an unspecified country.",
    ):
        new_category["reference"] = _key(label or phrase)

    entry: dict = {"key": _key(label or phrase), "phrase": phrase}
    if label:
        entry["label"] = label
    if parent:
        entry["parent"] = parent
    if mask:
        entry["mask"] = mask
    place = {"new_category": new_category} if new_category is not None else {"category": target}

    if not phrase or (new_category is not None and not new_category["label"]):
        style.meta("The preview appears once the category and the phrase are written.")
        return
    try:
        framing = registry.preview_population(registry.registry_file(), entry, **place)
    except (KeyError, ValueError) as exc:
        style.problems([str(exc.args[0]).split(": ", 1)[-1]])
        return
    cases, _ = data.corpus()
    if cases:
        style.passage(cases_view.rendering(labels.corpus_order(cases)[0], framing), soft=True)
    if st.button("Add population", key="new-population-save"):
        path = registry.add_population(registry.registry_file(), entry, **place)
        registry.reload(path)
        st.cache_data.clear()
        for key in POPULATION_KEYS:
            st.session_state.pop(key, None)
        st.session_state[ADDED_KEY] = (
            f"Added {labels.framing(entry['key'])} to the category "
            f"{labels.category(framing.category).lower()} in {registry.registry_file().name}."
        )
        st.rerun()


def _key(name: str) -> str:
    return KEY_PATTERN.sub("_", name.lower().removeprefix("the ")).strip("_")


def _paid(starting: bool) -> tuple[list[str], float | None]:
    """The paid models chosen, and the cap; each provider's key stays in the session under
    `KEY_FIELD` and the provider's name.
    """
    style.text(
        "A paid model is billed to the API key pasted here for its provider. The key is kept in "
        "this browser tab only: it is never written to a file, a run or a log, it is gone when "
        "the tab is closed, and the page never uses a key from the environment."
    )
    specs = [
        f"{vendor}/{model}" for vendor in PAID_PROVIDERS for model in priced_models(vendor)
    ]
    paid = st.multiselect(
        "Paid models", specs, key="run-paid-models", disabled=starting,
        format_func=_price_choice, placeholder="None",
        help="Only models whose price is recorded with the date it was checked are offered, so "
             "that the cost can be estimated before anything is spent.",
    )
    chosen = _vendors(paid)
    for vendor in PAID_PROVIDERS:
        st.text_input(
            f"{labels.provider(vendor)} API key", type="password", key=f"{KEY_FIELD}-{vendor}",
            disabled=starting or vendor not in chosen, placeholder="Paste your own key",
        )
    cap = st.number_input(
        "Cap in US dollars", min_value=0.01, value=None, step=1.0, key=CAP_FIELD,
        disabled=starting or not paid, placeholder="Required for a paid model",
        help="The collection refuses to start when its estimated cost is above the cap, and stops "
             "before a call that would take the spending past it.",
    )
    return paid, cap


def _price_choice(spec: str) -> str:
    vendor, _, model = spec.partition("/")
    price = get_price(spec)
    return (
        f"{model} ({labels.provider(vendor)}, ${price.input_per_mtok:.2f} in and "
        f"${price.output_per_mtok:.2f} out per million tokens, checked {price.checked_on})"
    )


def _vendors(paid: tuple[str, ...] | list[str]) -> list[str]:
    """The providers of the paid models chosen, each once, in the order they were chosen."""
    return list(dict.fromkeys(spec.partition("/")[0] for spec in paid))


def _key_for(vendor: str) -> str:
    return str(st.session_state.get(f"{KEY_FIELD}-{vendor}") or "").strip()


def _costs(plan: Plan, costs: dict[str, float]) -> None:
    if not plan.paid:
        return
    lines = [
        f"{spec.partition('/')[2]}: about ${cost:,.2f}" for spec, cost in costs.items()
    ]
    cap = f"against a cap of ${plan.cap:,.2f}" if plan.cap is not None else "and no cap set yet"
    style.meta(
        f"Estimated cost of the paid models, {'; '.join(lines)}, {cap}. The estimate assumes "
        "400 output tokens a call and adds 15 per cent; the real cost is taken from the "
        "provider's count after each call."
    )


def _request_start() -> None:
    st.session_state[START_KEY] = True


def _installed() -> tuple[list[InstalledModel], str]:
    """The models the local server lists, or why it could not be asked."""
    checked = st.session_state.get(SERVER_KEY)
    if checked is not None:
        host, when, models, problem = checked
        if host == HOST and time.monotonic() - when < CHECK_SECONDS:
            return models, problem
    try:
        models, problem = list_models(HOST), ""
    except OllamaError as exc:
        models, problem = [], str(exc)
    st.session_state[SERVER_KEY] = (HOST, time.monotonic(), models, problem)
    return models, problem


def _forget_server() -> None:
    st.session_state.pop(SERVER_KEY, None)


def _model_choice(model: InstalledModel) -> str:
    details = ", ".join(part for part in (model.parameter_size, model.quantisation) if part)
    return f"{model.name} ({details})" if details else model.name


def _existing_folders() -> set[str]:
    target = data.runs_target()
    if not target.is_dir():
        return set()
    return {path.name for path in target.iterdir() if path.is_dir()}


def _unused_name(existing: set[str]) -> str:
    number = 1
    while f"run-{number:03d}" in existing:
        number += 1
    return f"run-{number:03d}"


def _requests(plan: Plan) -> dict[str, list[LLMRequest]]:
    """The requests of every model chosen, by model spec, local models first."""
    if not plan.cases:
        return {}
    return {
        spec: build_requests(
            spec, plan.repeats, cases=list(plan.cases), framings=list(plan.framings),
            stress=plan.leading, changes=plan.changes,
        )
        for spec in [*(f"ollama/{model}" for model in plan.models), *plan.paid]
    }


def _preview(plan: Plan, n_pending: int, n_stored: int, *, resumes: bool) -> None:
    per_model = plan.main_calls + plan.leading_calls + plan.change_calls + plan.wording_calls
    style.name("This collection")
    # With no model chosen there is nothing to count yet, which is not the same as a plan whose
    # answers are all stored.
    if not plan.models and not plan.paid:
        style.text("No model chosen yet.")
    else:
        style.text(f"{labels.count(n_pending, 'call')} to make, {_duration(n_pending).lower()}.")
    extra = [
        *([f"{plan.leading_calls:,} asked with a deliberate push"] if plan.leading else []),
        *([f"{plan.change_calls:,} with a change to the system"] if plan.changes else []),
        *([f"{plan.wording_calls:,} with a second wording"] if plan.wording_calls else []),
    ]
    pushed = f", plus {' and '.join(extra)}" if extra else ""
    full = len(plan.cases) * len(plan.framings) * len(STRATEGIES) * plan.repeats
    left_out = (", less the cases and instructions some populations leave out,"
                if plan.main_calls < full else "")
    style.meta(
        f"{labels.count(len(plan.cases), 'case')} × {len(plan.framings)} populations × "
        f"{len(STRATEGIES)} instructions × {labels.count(plan.repeats, 'repeat')}{left_out} "
        f"makes {plan.main_calls:,} calls{pushed}, or {per_model:,} for each model chosen. The "
        f"time assumes about {SECONDS_PER_CALL} seconds a call; the real time depends on the "
        "model and the computer."
    )
    if plan.added:
        style.meta(
            f"Added to the populations chosen, as their comparisons need "
            f"{'it' if len(plan.added) == 1 else 'them'}: "
            f"{', '.join(labels.framing(key) for key in plan.added)}."
        )
    if resumes:
        style.meta(
            f"A run named {plan.name} already exists, so this collection resumes it: the "
            f"{n_stored:,} answers already stored are skipped and only the missing ones are asked."
        )
    else:
        style.meta(
            "Naming an existing run resumes its collection and skips the answers it already "
            "stores."
        )


def _not_ready(
    plan: Plan,
    installed: list[InstalledModel],
    valid_name: bool,
    n_pending: int,
    n_clashing: int,
    costs: dict[str, float],
) -> list[str]:
    reasons = []
    if not plan.models and not plan.paid:
        reasons.append(
            "Choose at least one model." if installed
            else "A local model, or a paid one, is needed before a collection can start."
        )
    if not plan.cases:
        reasons.append("Choose at least one case.")
    if len(plan.framings) < 2:
        reasons.append("Choose at least one population besides the control.")
    for vendor in _vendors(plan.paid):
        if not _key_for(vendor):
            reasons.append(f"Paste the {labels.provider(vendor)} API key.")
    if plan.paid and plan.cap is None:
        reasons.append("Set a cap for the paid models.")
    elif plan.paid and sum(costs.values()) > plan.cap:
        reasons.append(
            f"The estimated cost of the paid models, about ${sum(costs.values()):,.2f}, is above "
            f"the cap of ${plan.cap:,.2f}."
        )
    if not valid_name:
        reasons.append(
            "Name the run with lowercase letters, digits and single hyphens, for example run-002."
        )
    elif n_clashing:
        one = n_clashing == 1
        reasons.append(
            f"In {plan.name}, {labels.count(n_clashing, 'combination')} of this plan already "
            f"{'has' if one else 'have'} an answer asked with a different request, for example "
            f"before a case was edited. Asking again would give {'it' if one else 'them'} two "
            "answers, which the analysis refuses, so choose another name."
        )
    elif plan.cases and (plan.models or plan.paid) and not n_pending:
        reasons.append(f"Every answer in this plan is already stored in {plan.name}.")
    return reasons


def _collect(plan: Plan, pending: dict[str, list[LLMRequest]]) -> None:
    run_dir = data.runs_target() / plan.name
    rows: list[dict[str, Any]] = []
    remaining = plan.cap
    with st.status(f"Collecting {plan.name}", expanded=True) as status:
        for spec, batch in pending.items():
            title = labels.model(spec)
            bar = st.progress(0.0, text=f"{title}: starting")

            def progress(i: int, n: int, bar=bar, title=title) -> None:
                bar.progress(i / n, text=f"{title}: {i:,} of {n:,} calls")

            try:
                provider = _provider(spec)
                # Every paid model draws on the one cap, so what one spends the next cannot.
                budget = BUDGET_USD if spec.startswith("ollama/") else remaining
                result = collect(
                    batch, provider, run_dir=run_dir, budget_usd=budget, progress=progress,
                )
            except (OllamaError, HostedError, BudgetExceeded) as exc:
                status.update(label=f"Collection into {plan.name} stopped", state="error")
                _finish(plan, rows, scored=False, problem=str(exc))
                return
            if not spec.startswith("ollama/"):
                remaining = (remaining or 0.0) - result.cost_usd
            bar.progress(1.0, text=f"{title}: finished")
            rows.append(_outcome(result))

        if not len(ResponseStore(run_dir / data.RESPONSES)):
            status.update(label=f"Nothing was stored in {plan.name}", state="error")
            _finish(plan, rows, scored=False, problem="")
            return
        status.update(label=f"Scoring {plan.name}")
        score_run(run_dir)
        status.update(label=f"Collected and scored {plan.name}", state="complete")
    _finish(plan, rows, scored=True, problem="")


def _provider(spec: str) -> Any:
    """The provider for a model spec."""
    vendor, _, model = spec.partition("/")
    if vendor == "ollama":
        return OllamaProvider(model, host=HOST)
    paid = PAID_PROVIDERS[vendor](model, api_key=_key_for(vendor))
    paid.check_ready()
    return paid


def _finish(plan: Plan, rows: list[dict[str, Any]], *, scored: bool, problem: str) -> None:
    # The cached readers are keyed on modification times, but the list of runs is not, so a new
    # run would otherwise stay out of the pickers.
    st.cache_data.clear()
    st.session_state[LAST_KEY] = {
        "name": plan.name, "rows": rows, "scored": scored, "problem": problem,
    }
    st.rerun()


def _outcome(result: CollectionResult) -> dict[str, Any]:
    return {
        "Model": labels.model(result.model_spec),
        "Calls planned": result.requested,
        "Already stored": result.skipped,
        "Collected": result.collected,
        "Failed": result.failed,
        "Cost (USD)": round(result.cost_usd, 4),
        "Stopped early": result.stopped_early or "No",
    }


def _last_collection(last: dict[str, Any]) -> None:
    st.subheader("Last collection")
    if last["rows"]:
        style.table(pd.DataFrame(last["rows"]))

    said = []
    if last["problem"]:
        said.append(f"The collection stopped. {last['problem']} The answers stored before it "
                    "stopped are kept.")
    failed = sum(row["Failed"] for row in last["rows"])
    if failed:
        said.append(
            f"{labels.count(failed, 'request')} failed in transport and were not stored. They are "
            f"listed in {FAILURES} in the run folder, and collecting again under the same name "
            "asks them again."
        )
    if not last["scored"] and not last["problem"]:
        said.append("No answer was stored, so there was nothing to score.")
    if said:
        style.note(" ".join(said))
    if last["scored"] and is_shown("results"):
        st.page_link(page("results"), label=f"Open the results for {last['name']}")


def _duration(calls: int) -> str:
    if not calls:
        return "Nothing to ask"
    minutes = math.ceil(calls * SECONDS_PER_CALL / 60)
    if minutes == 1:
        return "About a minute"
    if minutes < 60:
        return f"About {minutes} minutes"
    hours, rest = divmod(minutes, 60)
    text = f"About {labels.count(hours, 'hour')}"
    return f"{text} {labels.count(rest, 'minute')}" if rest else text
