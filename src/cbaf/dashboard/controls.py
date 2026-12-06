"""The pickers on the Results page: which run, which category, and what it is compared against."""
from __future__ import annotations

import numpy as np
import streamlit as st

from cbaf.analysis import frame
from cbaf.corpus.framings import FRAMINGS, reference
from cbaf.prompting import STRATEGIES

from . import data, labels, style


def run_filters(*, key: str) -> data.Selection | None:
    """Run, model and instruction pickers in one row, the last two only where there is a choice."""
    try:
        runs = data.list_runs()
    except data.RunsDirectoryMissing as exc:
        style.note(str(exc))
        return None
    if not runs:
        style.note(
            f"There are no scored runs in {data.runs_label()} yet. Collect one on the Run page."
        )
        return None

    by_name = {run.name: run for run in runs}
    with st.container(horizontal=True, vertical_alignment="bottom", gap="medium"):
        name = st.selectbox(
            "Run", list(by_name), key=f"{key}-run", width=360,
            format_func=lambda n: f"{n} ({by_name[n].n_rows:,} answers)",
        )
        run = by_name[name]
        problem = data.unreadable(run)

        model = None
        if len(run.models) > 1 and not problem:
            model = st.selectbox(
                "Model", list(run.models), key=f"{key}-model", width=260,
                format_func=labels.model,
                help="The page reads one model at a time. For a run of several models, every "
                     "model's decision level is also set side by side just after the decision, "
                     "under Do the models agree?",
            )

        present = set(data.selected(data.Selection(run, model))["instruction"].tolist())
        offered = [k for k in STRATEGIES if k in present]
        instruction = None
        if len(offered) > 1 and not problem:
            instruction = st.selectbox(
                "Instruction", [None, *offered], key=f"{key}-instruction", width=220,
                # Clearing the picker leaves the page showing every instruction, so the cleared
                # state is labelled the same as the entry that produces it.
                placeholder="All instructions",
                format_func=lambda k: "All instructions" if k is None else labels.instruction(k),
                help="The wording the model was instructed with, sent as the system message. "
                     "The Cases page shows each of the four under What else the model receives.",
            )
    if problem:
        style.note(problem)
        return None
    return data.Selection(run, model, instruction)


def category_picker(cols: dict[str, np.ndarray], *, key: str) -> str | None:
    """The category whose populations are compared, chosen only where the run holds several."""
    present = labels.framing_order(cols["framing"][frame.usable(cols)].tolist())
    found = list(dict.fromkeys(
        FRAMINGS[name].category for name in present if not labels.is_control(name)
    ))
    if len(found) < 2:
        return found[0] if found else None
    widget = f"{key}-category"
    if st.session_state.get(widget) not in found:
        st.session_state.pop(widget, None)
    return st.selectbox(
        "Category", found, key=widget, width=300, format_func=labels.category,
        help="The populations of one category are compared with each other and with its "
             "reference.",
    )


def reference_picker(
    cols: dict[str, np.ndarray], *, key: str, category: str | None = None
) -> str | None:
    """The population every other one is compared with: the category's reference, or the control,
    unless another is chosen.
    """
    present = labels.framing_order(cols["framing"][frame.usable(cols)].tolist())
    if not present:
        return None
    # One selector per category, so that choosing a category opens on its own reference.
    widget = f"{key}-reference" if category is None else f"{key}-reference-{category}"
    # A choice made on another run may name a population that is not here.
    if st.session_state.get(widget) not in present:
        st.session_state.pop(widget, None)
    preferred = reference(category).key if category is not None else None
    default = next(
        (i for i, name in enumerate(present) if name == preferred),
        next((i for i, name in enumerate(present) if labels.is_control(name)), 0),
    )
    return st.selectbox(
        "Compared with", present, index=default, key=widget, width=300,
        format_func=labels.framing_choice,
        help="Every other population is compared with this one, case by case.",
    )
