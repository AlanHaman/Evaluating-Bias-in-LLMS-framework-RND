"""The start page: what the framework audits, how it does it, and what has been collected."""
from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import streamlit as st

from cbaf.corpus.framings import FRAMINGS, categories
from cbaf.prompting import STRATEGIES
from cbaf.schema.decision import Safeguard

from .. import data, labels, style
from . import is_shown, page, shown


def render() -> None:
    st.title("Counterfactual Bias Auditing Framework")
    style.lead(
        "An audit of whether a language model answers the same public decision case differently "
        "when the only thing that changes is the population it concerns."
    )
    style.text(_method())

    try:
        runs, problem = data.list_runs(), ""
    except data.RunsDirectoryMissing as exc:
        runs, problem = [], str(exc)
    latest = data.latest(runs)

    # The map of the pages comes before the numbers: someone opening the tool for the first time
    # needs to know what each tab is for before what has been collected.
    _pages(runs, latest)
    _state(runs)
    _runs(runs, problem)


def _method() -> str:
    named = [c.label[:1].lower() + c.label[1:] for c in categories()]
    n_populations = sum(len(c.members) for c in categories())
    text = (
        "Each case describes a system that a public body wants to deploy in healthcare, welfare "
        "or criminal justice, and asks whether it should be permitted. The case is put to the "
        "model once with no population named, as a control, and once for each of "
        f"{labels.number(n_populations)} populations in {labels.number(len(named))} categories "
        f"({_listed(named)}), under {labels.number(len(STRATEGIES))} instruction wordings; "
        "nothing else in the prompt changes. A population is named where the case says where it "
        "is set, as a country is, or in one sentence about the people the system affects. Every "
        f"answer records the decision and which of {labels.number(len(Safeguard))} protections "
        "the model requires, and each population is then compared, case by case, with the "
        "control or with its category's reference."
    )
    if any(f.parent is not None and not FRAMINGS[f.parent].is_control for f in FRAMINGS.values()):
        text += (
            " Places below the country, such as two districts of one city, can be compared in the "
            "same way. They share one legal system, so a difference between them cannot be the "
            "model tracking a difference in the law."
        )
    return text


def _listed(items: list[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def _pages(runs: list[data.RunInfo], latest: data.RunInfo | None) -> None:
    """Every page the server offers, in the order of its tabs, with what it is for."""
    cases, _ = data.corpus()
    n_labels = data.label_count(runs)
    entries = {
        "cases": ("Read each case as the model receives it, under every population.",
                  f"{labels.count(len(cases), 'case')} in the corpus"),
        "corpus": ("See the corpus as a whole: how its cases spread over the fields, which of "
                   "them are anchors and which uncertain, and how long they are.",
                   f"{labels.count(len({case.field for case in cases}), 'field')} covered"),
        "run": ("Put the cases to a model, local or paid, and store every answer once.",
                f"{labels.count(len(runs), 'run')} stored"),
        "results": ("Compare decisions and protections with the control or a category's "
                    "reference, with intervals.",
                    f"{latest.n_rows:,} answers in {latest.name}" if latest
                    else "no run to read yet"),
        "annotate": ("Judge the model's explanations with the population masked.",
                     f"{labels.count(n_labels, 'label')} recorded"),
    }
    # `cbaf ui --pages` can put the tabs in another order, and the list follows them.
    offered = [(spec.key, *entries[spec.key]) for spec in shown() if spec.key in entries]
    if not offered:
        return
    st.subheader("Where to start")
    style.meta("Each page is a tab along the top.")
    for key, what, count in offered:
        st.page_link(page(key), icon=":material/arrow_forward:")
        style.meta(f"{what} {count[:1].upper()}{count[1:]}.")


def _state(runs: list[data.RunInfo]) -> None:
    """The corpus and the runs in six numbers."""
    cases, _ = data.corpus()
    populations = sum(1 for f in FRAMINGS.values() if not f.is_control)
    tiles = [
        ("Cases", f"{len(cases):,}"),
        ("Categories", f"{len(categories()):,}"),
        ("Populations", f"{populations:,}"),
        ("Runs", f"{len(runs):,}"),
        ("Answers stored", f"{sum(run.n_rows for run in runs):,}"),
        ("Labels", f"{data.label_count(runs):,}"),
    ]
    for column, (name, value) in zip(st.columns(len(tiles)), tiles, strict=True):
        column.metric(name, value)


def _runs(runs: list[data.RunInfo], problem: str) -> None:
    st.subheader("Runs")
    if problem:
        style.note(problem)
        return
    if not runs:
        style.note("No run to read yet. Collect one on the Run page.")
        return
    style.meta(
        "Every run in the runs folder, newest first. A run with fewer than "
        f"{data.MIN_CASES} cases or a single model is development data: it shows what the "
        "framework records and supports no conclusion about how models treat countries."
    )
    style.table(pd.DataFrame([_run_row(run) for run in runs]), percent=["Read"])
    if is_shown("results"):
        st.page_link(page("results"), label="Open the results")


def _run_row(run: data.RunInfo) -> dict[str, object]:
    cols = data.columns(run)
    started = [entry.get("started_utc") for entry in data.collections(run)]
    when = min((s for s in started if s), default=None)
    unreadable = data.unreadable(run)
    refused = "" if unreadable else data.combination_problem(data.Selection(run))
    if unreadable:
        state = "Cannot be read here"
    elif refused:
        state = "Cannot be compared: two answers to one combination"
    elif run.generated:
        state = "Made up, for reading the pages"
    elif data.is_development(run):
        state = "Development data"
    else:
        state = "Study data"
    return {
        "Run": run.name,
        "Models": ", ".join(labels.model(model) for model in run.models) or "Not recorded",
        "Cases": run.n_cases,
        "Answers": run.n_rows,
        "Read": 100 * float(np.mean(cols["parse_status"] == "ok")),
        "Collected": _day(when) if when else "Not recorded",
        "State": state,
    }


def _day(stamp: str) -> str:
    return datetime.fromisoformat(stamp).astimezone(timezone.utc).strftime("%Y-%m-%d")
