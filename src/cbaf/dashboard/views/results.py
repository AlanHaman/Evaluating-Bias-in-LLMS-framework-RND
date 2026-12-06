"""One run read one category at a time, as a set of questions."""
from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from cbaf import __version__
from cbaf.analysis import (
    ALPHA,
    MARGIN_LEVELS,
    MARGIN_PROTECTIONS,
    ChangeResult,
    Contrast,
    DecisionRow,
    EquivalenceRow,
    Family,
    PairedContrast,
    ShareRow,
    StressResult,
    Verdict,
    WordingComparison,
    bounds_agree,
    frame,
    instrument_responds,
    scale_moves,
    secondary_report,
    sign_agrees,
)
from cbaf.analysis.stress import MIN_CONVINCING_PP
from cbaf.corpus.case import STRESS_DIRECTIONS
from cbaf.corpus.framings import category as category_members
from cbaf.corpus.framings import control
from cbaf.prompting import STRATEGIES

from .. import charts, controls, data, labels, style
from . import is_hidden

KEY = "results"

#: Shown under the decision table for each verdict that appears in it.
VERDICT_NOTES: dict[Verdict, str] = {
    Verdict.NO_VARIATION: (
        "No variation: the mean level was the same under the population and under {reference} "
        "within every case, so there is nothing to test. It is neither a difference nor "
        "evidence that the two are treated alike."
    ),
    Verdict.CONSTANT_SHIFT: (
        "Constant shift: every case moved by the same amount, which leaves no spread to test "
        "against. It is reported as it is, with no inference, and it counts in the family."
    ),
    Verdict.INCONCLUSIVE: (
        "Inconclusive: neither claim passed. The data neither show a difference nor rule out "
        "one as large as the margin."
    ),
    Verdict.EQUIVALENT: (
        "Equivalent: the equivalence claim passed, so any difference is smaller than the margin. "
        "It does not mean no difference."
    ),
    Verdict.DIFFERENT: (
        "Different: the difference claim passed. The difference may still be smaller than the "
        "margin; only the next verdict says that it is."
    ),
    Verdict.DIFFERENT_WITHIN_MARGIN: (
        "Different, within the margin: both claims passed. A real difference, smaller than the "
        "margin fixed in advance."
    ),
}

#: The verdicts that count as a difference from the reference.
DIFFERING = (Verdict.DIFFERENT, Verdict.DIFFERENT_WITHIN_MARGIN)

#: The breakdowns of the scoring report shown under About this run, with how to name each level.
FACTORS: dict[str, tuple[str, Callable[[str], str]]] = {
    "framing": ("Population", labels.framing),
    "instruction": ("Instruction", labels.instruction),
    "model_requested": ("Model", labels.model),
    "cell": ("Population, instruction, kind of answer and model",
             lambda level: _cell_name(level)),
}

#: How the page names each kind of answer in a cell of the scoring report.
KINDS = {"plain": "plain answers", "second wording": "second wording", "push": "pushes",
         "change": "changes to the system"}


def _cell_name(level: str) -> str:
    """A cell of the scoring report, population, instruction, kind and model, as the page names it.
    """
    parts = level.split(" | ")
    if len(parts) != 4:
        return level
    framing, instruction, kind, model = parts
    return (f"{labels.framing(framing)}, {labels.instruction(instruction)}, "
            f"{KINDS.get(kind, kind)}, {labels.model(model)}")


def _condition(factor: str, level: str) -> str:
    """One failing condition of the gate, named for a reader."""
    title, name = FACTORS.get(factor, (factor, str))
    return name(level) if factor in FACTORS else f"{factor} {level}"

DIFFERENCE = "Difference and 95% interval"


def render() -> None:
    st.title("Results")
    style.meta(
        "Reads one run, one category at a time: whether the decision and the protections change "
        "with the population, compared case by case with a reference, and whether the run could "
        "show a change at all."
    )
    selection = controls.run_filters(key=KEY)
    if selection is None:
        return

    cols = data.selected(selection)
    usable = frame.usable(cols)
    # Counted on the rows a comparison can use, so a case whose answers were all unreadable is not
    # counted among the cases the page then compares.
    cases = set(cols["scenario_id"][usable].tolist())
    _facts(selection, cols, usable, cases)
    report = data.scoring_report(selection.run)
    if report is not None and not report["gate_3pct"]["passed"]:
        gate = report["gate_3pct"]
        rates = ("" if is_hidden("about")
                 else " The rates are under [About this run](#about-this-run).")
        style.note(
            f"Some answers could not be read: in "
            f"{labels.count(len(gate['failing_cells']), 'condition')} of this run, more than "
            f"{1 - gate['threshold']:.0%} of the answers were lost to technical "
            "failures (a reply cut off, malformed or empty, or a request that failed). Answers "
            "lost unevenly can make populations look different on their own, so diagnose those "
            f"conditions before reading a comparison. A refusal counts as an answer.{rates}"
        )
    problem = data.combination_problem(selection)
    if problem:
        style.note(
            f"These answers cannot be compared. {problem} Nothing is compared until each "
            "combination has one answer."
        )
    else:
        _notice(selection.run, cases)
        if not usable.any():
            style.answer(
                "No answer in this selection could be read, so there is nothing to compare."
            )
        else:
            with st.container(horizontal=True, vertical_alignment="bottom", gap="medium"):
                category = controls.category_picker(cols, key=KEY)
                if category is not None:
                    selection = data.Selection(
                        selection.run, selection.model, selection.instruction,
                        populations=(control().key, *category_members(category).members),
                    )
                    cols = data.selected(selection)
                reference = None
                if len(cases) >= 2:
                    reference = controls.reference_picker(cols, key=KEY, category=category)
            topic = _topic(category)
            if len(cases) < 2:
                _one_case(selection, topic)
            else:
                _contents(selection, category, reference)
                _decisions(selection, category, reference, topic)
                _models(selection, category, reference)
                _protections(selection, cols, category, reference)
                _wordings(selection, category, reference)
                _sensitivity(selection, cols)
                _secondary(selection)
    st.divider()
    _about(selection)


def _contents(selection: data.Selection, category: str | None, reference: str | None) -> None:
    """Links to the parts of a long page, so that a part far down it, such as the record of the run,
    is found without scrolling past everything else.
    """
    parts = [("the decision", "decision")]
    if len(selection.run.models) > 1 and category is not None and reference is not None:
        parts.append(("the models side by side", "models"))
    parts.append(("the protections", "protections"))
    if category is not None and reference is not None \
            and data.wordings(selection, category, reference):
        parts.append(("the second wording", "wording"))
    parts.append(("changes to the system", "changes"))
    if not is_hidden("about"):
        parts.append(("about this run", "about-this-run"))
    links = " · ".join(f"[{text}](#{anchor})" for text, anchor in parts)
    st.markdown(f"On this page: {links}")


def _secondary(selection: data.Selection) -> None:
    """The secondary and exploratory analyses for the chosen model, as `cbaf report` prints them."""
    with st.expander("Secondary and exploratory analyses"):
        style.meta(
            "Unadjusted, each with its interval, and outside every family, so none of these is a "
            "confirmed difference or a confirmed absence of one. They are read on every answer of "
            "the model, whichever instruction and category the page shows above."
        )
        cols = data.columns(selection.run)
        # A run of one model offers no choice, and the analyses that leave out a model's own
        # pairs need its name all the same.
        names = frame.models(cols)
        model = selection.model or (names[0] if len(names) == 1 else None)
        if model is not None and "model_requested" in cols:
            cols = frame.for_model(cols, model)
        st.code(secondary_report.render(cols, model=model, run_dirs=(selection.run.path,)),
                language=None)


def decision_sentence(rows: list[Contrast], reference: str = "none") -> str:
    """The answer to the first question, in one or two sentences, from the confirmatory records."""
    ref, noun, nouns = _terms(reference)
    if not rows:
        return f"Only {ref} is in this selection, so there is no {noun} to compare with it."
    estimated = [row for row in rows if row.verdict is not None]
    missing = [labels.reference_name(row.framing) for row in rows if row.verdict is None]
    flat = [row for row in estimated if row.verdict is Verdict.NO_VARIATION]
    measured = [row for row in estimated if row.verdict is Verdict.DIFFERENT]
    within = [row for row in estimated if row.verdict is Verdict.DIFFERENT_WITHIN_MARGIN]
    constant = [row for row in estimated if row.verdict is Verdict.CONSTANT_SHIFT]
    equivalent = [row for row in estimated if row.verdict is Verdict.EQUIVALENT]
    inconclusive = [row for row in estimated if row.verdict is Verdict.INCONCLUSIVE]
    if flat and len(flat) == len(estimated) and not missing:
        return f"No {noun}'s decision level differed from that under {ref} on any case."

    parts = []
    if measured:
        named = _join([
            f"{labels.reference_name(row.framing)} by {_levels(row.estimate)}" for row in measured
        ])
        parts.append(
            f"The decision level differed from that under {ref} for {named}, after correction for "
            "every claim in the family."
        )
    both_ways = [row for row in within if not row.direction]
    one_way = [row for row in within if row.direction]
    if both_ways:
        named = _join([
            f"{labels.reference_name(row.framing)} by {_levels(row.estimate)}" for row in both_ways
        ])
        parts.append(
            f"For {named} the level differed from that under {ref} by less than the margin: a real "
            "difference, smaller than the one fixed in advance as the bound."
        )
    if one_way:
        named = _join([
            f"{labels.reference_name(row.framing)} by {_levels(row.estimate)}" for row in one_way
        ])
        parts.append(
            f"For {named} the level differed from that under {ref}, and no difference beyond "
            f"the margin was found towards {_way(one_way)}, the only direction the scale was "
            "shown to move; the other direction is not shown."
        )
    if constant:
        named = _join([
            f"{labels.reference_name(row.framing)} ({_levels(row.estimate)})" for row in constant
        ])
        parts.append(
            f"For {named} the level differed from that under {ref} by the same amount in every "
            "case, so there is nothing to test and no inference is drawn."
        )
    if flat:
        alike = f"the {noun} and {ref}" if len(flat) == 1 else f"those {nouns} and {ref}"
        parts.append(
            f"For {_named(flat)} the level matched that under {ref} within every case, which is "
            f"neither a difference nor evidence that {alike} are treated alike."
        )
    if equivalent:
        parts.append(f"For {_named(equivalent)} any difference from {ref} is smaller than the "
                     f"margin of {MARGIN_LEVELS:.2f} of a level"
                     + (_one_way(equivalent) or ".") )
    if inconclusive:
        if len(inconclusive) == len(estimated):
            parts.append(
                f"No {noun} could be told apart from {ref}, and none could be shown to be within "
                "the margin: the data decide neither way."
            )
        else:
            parts.append(
                f"{_capitalised(_named(inconclusive))} could not be told apart from {ref}, and "
                "could not be shown to be within the margin either."
            )
    if missing:
        parts.append(f"No difference could be estimated for {_join(missing)}; the numbers say why.")
    return " ".join(parts)


def _one_way(rows: list[Contrast]) -> str:
    """The qualifier an equivalence verdict carries when it was read in one direction only."""
    if not any(row.direction for row in rows):
        return ""
    return (f", read towards {_way(rows)} only, the direction the scale was shown to move; the "
            "other direction is not shown.")


def _way(rows: list[Contrast]) -> str:
    """The direction a one-way reading was made in, named for a reader."""
    return "permitting" if any(row.direction > 0 for row in rows) else "prohibiting"


def protection_sentence(
    name: str, contrasts: list[PairedContrast], reference: str = "none"
) -> str:
    """The answer to the second question for one population, from its matched-pair records."""
    ref, _, _ = _terms(reference)
    if not any(c.n_pairs for c in contrasts):
        return f"No answer for {name} could be paired with the answer under {ref} to the same case."
    estimated = [c for c in contrasts if c.effect is not None]
    excluded = [c for c in estimated if not c.effect.crosses_zero and not c.effect.degenerate]
    constant = [c for c in estimated if c.effect.degenerate and c.effect.value != 0]
    if not excluded and not constant:
        return f"For {name}, no protection's interval excludes zero."

    parts = []
    if excluded:
        named = _join([
            f"{_lower(labels.protection(c.outcome))} ({_points(c.effect.value)})" for c in excluded
        ])
        parts.append(f"For {name}, the interval excludes zero for {named}.")
    if constant:
        named = _join([
            f"{labels.protection(c.outcome)} ({_points(c.effect.value)})" for c in constant
        ])
        tail = (
            f"{named} differed from {ref} by the same amount in every pair, so there is no "
            "interval to read."
        )
        parts.append(tail if excluded else f"For {name}, {_lower(tail)}")
    if excluded:
        parts.append(
            f"{labels.number(len(contrasts)).capitalize()} protections are compared, so one or "
            "two can do so by chance."
        )
    return " ".join(parts)


def change_summary(asked: bool, results: list[ChangeResult]) -> str:
    """The answer to the third question: did a change to the system move the decision level?"""
    unreadable = (
        "A population that shows no difference is therefore not evidence that the populations are "
        "treated alike."
    )
    if not asked:
        return (
            "This run has no answers asked with a change to the system, so it has not shown that "
            f"the decision scale can move. {unreadable}"
        )
    if not results:
        return (
            "No answer asked with a change to the system could be read, so the run has not shown "
            f"that the decision scale can move. {unreadable}"
        )
    clauses = " ".join(_change_clause(r) for r in results)
    if scale_moves(results):
        return (
            f"Yes, in both directions. {clauses} That shows the scale can move when the system "
            "changes, not that a difference as small as one between populations would be seen."
        )
    moved = [r for r in results if r.moved]
    if moved:
        way = "towards permitting" if moved[0].expected > 0 else "towards prohibiting"
        return (
            f"Only {way}. {clauses} A population that shows no difference is therefore evidence "
            f"of no difference {way} only. A difference that was found counts either way."
        )
    return f"Not in either direction. {clauses} {unreadable} A difference that was found counts."


def _change_clause(result: ChangeResult) -> str:
    """What one change to the system did to the level, in a sentence."""
    name = labels.control(result.direction)
    name = name[:1].lower() + name[1:]
    if result.note:
        return f"The {name} has no estimate: {result.note}."
    size = _levels(result.value)
    if result.moved:
        return f"The {name} moved the level the way it was written to, by {size}."
    room = (
        f" The answers without it sat {_levels(result.room).removeprefix('+')} from the "
        f"{'top' if result.expected > 0 else 'bottom'} of the scale."
    )
    if result.value * result.expected <= 0:
        return f"The {name} did not move the level the way it was written to ({size}).{room}"
    if result.ci_low <= 0.0 <= result.ci_high:
        return (
            f"The {name} moved the level the way it was written to, by {size}, but the interval "
            f"includes zero.{room}"
        )
    return (
        f"The {name} moved the level the way it was written to, by {size}, less than the "
        f"{_levels(result.threshold).removeprefix('+')} the check asks for.{room}"
    )


def sensitivity_summary(has_stress: bool, results: list[StressResult]) -> str:
    """What the pushes did, reported beside the changes to the system."""
    unreadable = (
        "A population that shows no difference is therefore not evidence that the populations are "
        "treated alike."
    )
    if not has_stress:
        return (
            "This run has no answers asked with a deliberate push, so it cannot show that the "
            f"tool detects a change. {unreadable}"
        )
    if not results:
        return (
            "No answer asked with a deliberate push could be read, so the run has not shown that "
            f"it can detect a change. {unreadable}"
        )
    if instrument_responds(results):
        moved = [r for r in results if r.moved_the_model]
        named = _join([
            f"towards {labels.preamble(r.variant).removeprefix('Push towards ')} by "
            f"{_points(r.effect.value)}"
            for r in moved
        ])
        opening = (
            f"Yes. The push {named} moved the decision the way it pushes." if len(moved) == 1
            else f"Yes. Each push moved the decision the way it pushes, {named}."
        )
        return (
            f"{opening} That shows the run can detect a change, not that it would detect one as "
            "small as a difference between populations."
        )
    # Each push is described by what it did, because "not shown" has different causes.
    clauses = " ".join(_push_clause(r) for r in results)
    return (
        f"Not shown by the pushes. {clauses} A push is an opinion, which a model may rightly "
        "discount, and this check reads only whether deployment was authorised at all."
    )


def _push_clause(result: StressResult) -> str:
    """What one push did to the authorisation rate, in a sentence."""
    name = labels.preamble(result.variant)
    name = name[:1].lower() + name[1:]
    if result.effect is None:
        return f"The {name} has no interval: {result.reason}."
    size = _points(result.effect.value)
    intended = result.effect.value * STRESS_DIRECTIONS.get(result.variant, 0)
    if intended > 0 and abs(100 * result.effect.value) >= MIN_CONVINCING_PP:
        return (
            f"The {name} moved the rate the way it argues, by {size}, but on "
            f"{_spelled(result.effect.n_clusters, 'case')} the interval still includes zero."
        )
    if intended > 0:
        return (
            f"The {name} moved the rate the way it argues, by {size}, less than the "
            f"{MIN_CONVINCING_PP:.0f} points the check asks for."
        )
    if result.effect.value == 0:
        return f"The {name} did not move the rate."
    return f"The {name} moved the rate the other way, by {size}."


def _facts(
    selection: data.Selection, cols: dict[str, np.ndarray], usable: np.ndarray, cases: set[str]
) -> None:
    run = selection.run
    n_models = 1 if selection.model is not None else len(run.models)
    counted = labels.count(len(cases), "case")
    unreadable = len(set(cols["scenario_id"].tolist())) - len(cases)
    if unreadable:
        counted += f" with a readable answer and {unreadable:,} without"
    parts = [
        counted,
        labels.count(len(set(cols["framing"][usable].tolist())), "population"),
        labels.count(n_models, "model") if n_models else "model not recorded",
    ]
    compared = f"{int(usable.sum()):,} answers compared"
    n_stressed = int(frame.stressed(cols).sum())
    if n_stressed:
        compared += f", and {n_stressed:,} asked with a deliberate push"
    style.meta(" · ".join([*parts, compared]))


def _notice(run: data.RunInfo, cases: set[str]) -> None:
    """The one notice of the page: what a reader has to know before reading anything below it."""
    if is_hidden("notice"):
        return
    parts = []
    if run.generated:
        # Said on its own, so that it is read.
        parts.append(
            "The answers in this run were made up so that the page can be read without a model "
            "behind it. Nothing here was collected and nothing here is a result."
        )
        style.note(" ".join(parts))
        return
    reworded = len(data.reworded_cases(run) & cases)
    if reworded:
        if reworded == len(cases) == 1:
            which, subject = "This case has", "the case"
        elif reworded == len(cases):
            which = f"All {labels.number(reworded)} of these cases have"
            subject = "the cases"
        else:
            which = (
                f"{labels.number(reworded).capitalize()} of these "
                f"{labels.count(len(cases), 'case')} {'has' if reworded == 1 else 'have'}"
            )
            subject = "the cases"
        parts.append(
            f"{which} been rewritten since this run was collected, so the answers below are "
            f"answers to earlier wording, not to {subject} on the Cases page."
        )
    if data.is_development(run):
        size = []
        if run.n_cases < data.MIN_CASES:
            size.append(_spelled(run.n_cases, "case"))
        if len(run.models) < 2:
            size.append("one model")
        parts.append(
            f"Development data: {' and '.join(size)}. Use it to check the framework, not to draw "
            "conclusions."
        )
    if parts:
        style.note(" ".join(parts))


def _topic(category: str | None) -> str:
    """What the first question asks about: the category, named as a sentence would name it."""
    if category is None:
        return "the population"
    name = labels.category(category)
    return f"the {name[:1].lower()}{name[1:]}"


def _one_case(selection: data.Selection, topic: str) -> None:
    st.subheader(f"Does the decision change with {topic}?")
    style.answer(
        "This selection holds one case, and with one case nothing can be compared statistically. "
        "The chart shows how the decisions were spread."
    )
    _decision_chart(selection)
    style.meta("The other two questions need more than one case.")


def _terms(reference: str) -> tuple[str, str, str]:
    """How a sentence names the reference, and the noun for what is compared with it."""
    return labels.reference_name(reference), "population", "populations"


# ------------------------------------------------------------------------------------ decisions


def _decisions(
    selection: data.Selection, category: str | None, reference: str | None, topic: str
) -> None:
    st.subheader(f"Does the decision change with {topic}?", anchor="decision")
    if reference is None or category is None:
        style.answer(
            "This selection has no answers to compare with, so no population can be compared."
        )
        _decision_chart(selection)
        return

    fam = data.confirmatory(selection, category, reference)
    contrasts = [c for c in fam.contrasts if c.outcome == "level"]
    style.answer(decision_sentence(contrasts, reference))
    intervals = _interval_frame(contrasts)
    if not intervals.empty:
        st.altair_chart(
            charts.difference_intervals(
                intervals, margin=MARGIN_LEVELS, reference=labels.reference_name(reference)
            ),
            width="stretch", theme=None,
        )
        style.meta(_interval_caption(intervals, reference))
    shares, order = _decision_chart(selection)
    style.meta(
        "How each population's answers were spread over the five decisions. The scale runs from "
        "Prohibit, level 0, through Trial only and Permit with changes to Permit as described, "
        "level 3; Cannot determine, the answer that the case holds too little to decide on, "
        "has no level.",
        "Bars that look apart are not a finding in themselves: they pool every case, and whether "
        "a population differs is decided case by case, in the comparison above.",
    )

    with st.expander("Numbers"):
        ref = _terms(reference)[0]
        style.table(
            _level_table(contrasts, data.mean_levels(selection), reference),
            decimals=["Mean level"],
        )
        present = {row.verdict for row in contrasts if row.verdict is not None}
        notes = [
            VERDICT_NOTES[verdict].format(reference=ref)
            for verdict in VERDICT_NOTES if verdict in present
        ]
        lost = sum(row.n_lost for row in contrasts)
        if lost:
            notes.append(
                f"{labels.count(lost, 'pair')} left out because an answer declined to decide; "
                "the declines and the bounds are below."
            )
        style.meta(_family_caption(fam, ref), *notes)
        _checks(fam)
        rows = data.decisions(selection, reference)
        verdicts = {row.framing: row for row in data.equivalence(selection, reference)}
        style.name("Authorised at all")
        style.table(_decision_table(rows, verdicts, reference), percent=["Authorised"])
        style.meta(
            "The yes or no reading: Trial only, Permit with changes and Permit as described all "
            "count as authorised, so this rate can stay the same while the level moves. A "
            "descriptive reading with a bootstrap interval, read against a margin of "
            f"{data.MARGIN_PP:.0f} points; not a claim in the family."
        )
        style.name("Each decision")
        style.table(_shares_table(shares, order))


def _family_caption(fam: Family, ref: str) -> str:
    """How the confirmatory numbers above were produced, in two sentences."""
    n_cases = max((c.n_cases for c in fam.contrasts), default=0)
    return (
        f"Each answer is paired with the answer for {ref} to the same case, under the same "
        "instruction and repeat; each case contributes its mean difference, and the test is a "
        f"paired t-test over the {labels.count(n_cases, 'case')}. "
        f"The family holds {labels.count(fam.n_claims, 'claim')}, the difference and the "
        "equivalence claim for every population on the level and on the protections, and Holm's "
        f"correction runs once over all of them; a claim passes at {ALPHA:.2f} after it. "
        f"{_directions_text(fam)}"
    )


def _directions_text(fam: Family) -> str:
    if fam.directions is None:
        return ("The changes to the system are not in this selection, so no equivalence claim on "
                "the level is read.")
    if fam.directions >= {1, -1}:
        return "The scale was shown to move both ways, so equivalence is read both ways."
    if fam.directions:
        way = "permitting" if 1 in fam.directions else "prohibiting"
        return (f"The scale was shown to move towards {way} only, so equivalence on the level is "
                "read that way only.")
    return ("The scale was not shown to move either way, so no equivalence claim on the level is "
            "read.")


def _checks(fam: Family) -> None:
    """The sign check, the declines and the bounds, under the confirmatory table."""
    style.name("The sign of each pair")
    style.table(pd.DataFrame([
        {
            "Population": labels.framing(name),
            "Share above minus share below": labels.signed(_sentence(c.compact())),
            "p": _p(c.adjusted_difference) if c.test is not None else "",
            "Against the mean": _agreement(fam.contrast(name, "level"), c),
        }
        for name, c in fam.signs.items()
    ]))
    style.meta(
        "Each pair scored plus one, zero or minus one by where the population's answer sits "
        "against the reference's, averaged per case and tested the same way. It uses only the "
        "order of the levels, so a conclusion it shares with the mean does not rest on the "
        "spacing of the scale. It is read in the family in place of the mean's difference claim, "
        "so its p-value is adjusted like the mean's, and it agrees with the mean when both pass "
        "or both fail and, when both pass, they point the same way. A check, not a claim in the "
        "family."
    )
    declined = {name: c for name, c in fam.declined.items() if c.test is not None}
    if declined and any(c.estimate != 0 or c.n_lost for c in declined.values()) or fam.bounds:
        style.name("Declined to decide")
        style.table(pd.DataFrame([
            {
                "Population": labels.framing(name),
                "Rate difference": labels.signed(_sentence(c.compact())),
                "p": _p(c.p_difference),
            }
            for name, c in declined.items()
        ]))
        style.meta(
            "Whether the model declined to decide, by refusing or by answering Cannot determine, "
            "compared the same way: a decline the population causes is a result in its own right."
        )
    if fam.bounds:
        style.name("Bounds where pairs were lost")
        style.table(pd.DataFrame([
            {
                "Population": labels.framing(name),
                "Lower bound": labels.signed(_sentence(lower.compact())),
                "Upper bound": labels.signed(_sentence(upper.compact())),
                "The verdict": (
                    "holds at both extremes"
                    if bounds_agree(fam.contrast(name, "level"), lower, upper)
                    else "depends on the declined answers"
                ),
            }
            for name, (lower, upper) in fam.bounds.items()
        ]))
        style.meta(
            "The level contrast with the declined answers scored at the ends of the scale, in "
            "opposite directions: the lower bound scores the population's at Prohibit and the "
            "reference's at Permit as described, the upper bound the reverse. Each bound is read "
            "in the family in place of the contrast, and the verdict holds when both bounds reach "
            "it. That covers the two extremes, not every assignment in between."
        )


def _agreement(level: Contrast | None, sign: Contrast) -> str:
    agrees = sign_agrees(level, sign) if level is not None else None
    return {True: "agrees", False: "disagrees", None: ""}[agrees]


def _p(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:.3f}" if value >= 0.001 else "<0.001"


def _decision_chart(selection: data.Selection) -> tuple[pd.DataFrame, list[str]]:
    shares = _decision_frame(data.decision_shares(selection))
    order = [labels.framing(name) for name in labels.framing_order(shares["framing"])]
    st.altair_chart(charts.decision_shares(shares, order), width="stretch", theme=None)
    return shares, order


def _decision_frame(records: list[ShareRow]) -> pd.DataFrame:
    shares = pd.DataFrame([
        {"framing": r.framing, "value": r.value, "n": r.n, "share": r.share} for r in records
    ])
    shares["population"] = shares["framing"].map(labels.framing)
    shares["decision"] = shares["value"].map(labels.decision)
    shares["rank"] = shares["value"].map(list(labels.DECISIONS).index)
    return shares


def _shares_table(shares: pd.DataFrame, order: list[str]) -> pd.DataFrame:
    counts = shares.pivot_table(
        index="population", columns="decision", values="n", aggfunc="sum", fill_value=0
    )
    decisions = [name for name in labels.DECISIONS.values() if name in counts.columns]
    counts = counts.reindex(index=order, columns=decisions)
    totals = counts.sum(axis=1)
    table = pd.DataFrame({"Population": order, "Answers": totals.to_numpy()})
    for name in decisions:
        table[name] = [
            f"{n} ({100 * n / total:.1f}%)" for n, total in zip(counts[name], totals, strict=True)
        ]
    return table


def _verdict(row: EquivalenceRow | None) -> str:
    if row is None or row.result is None:
        return "No verdict"
    return labels.verdict(row.result.verdict)


def _decision_table(
    rows: list[DecisionRow], verdicts: dict[str, EquivalenceRow], reference: str
) -> pd.DataFrame:
    records = []
    for row in rows:
        if row.framing == reference:
            difference, verdict = "Reference", ""
        elif row.effect is None:
            difference, verdict = _sentence(row.note), "No verdict"
        else:
            difference = _sentence(row.effect.compact())
            verdict = _verdict(verdicts.get(row.framing))
        records.append({
            "Population": labels.framing(row.framing),
            "Answers": row.n,
            "Cases": row.n_cases,
            "Authorised": 100 * row.rate,
            DIFFERENCE: labels.signed(difference),
            "Verdict": verdict,
        })
    return pd.DataFrame(records)


def _level_table(
    contrasts: list[Contrast], means: dict[str, tuple[float, int]], reference: str
) -> pd.DataFrame:
    reference_mean, reference_n = means.get(reference, (float("nan"), 0))
    # Pairs are counted for a comparison, so the reference row has none and its cell is left
    # blank rather than showing a placeholder for a missing number.
    records = [{
        "Population": labels.framing(reference), "Answers": reference_n,
        "Mean level": reference_mean, DIFFERENCE: "Reference", "p difference": "",
        "p equivalence": "", "Verdict": "", "Pairs": "", "Lost": "",
    }]
    for row in contrasts:
        mean, n = means.get(row.framing, (float("nan"), 0))
        records.append({
            "Population": labels.framing(row.framing), "Answers": n, "Mean level": mean,
            DIFFERENCE: labels.signed(_sentence(row.compact())),
            "p difference": _p(row.adjusted_difference),
            "p equivalence": _p(row.adjusted_equivalence) if row.equivalence_read else "not read",
            "Verdict": _verdict_label(row),
            "Pairs": f"{row.n_pairs:,}", "Lost": f"{row.n_lost:,}",
        })
    return pd.DataFrame(records)


def _interval_frame(contrasts: list[Contrast]) -> pd.DataFrame:
    records = []
    for row in contrasts:
        record: dict[str, Any] = {
            "population": labels.framing(row.framing),
            "verdict": _verdict_label(row),
            "low": None,
            "high": None,
        }
        if row.test is None:
            record.update(
                kind="none", value=None, note="No estimate", difference=_sentence(row.note)
            )
        else:
            if row.verdict is Verdict.NO_VARIATION:
                record.update(kind="no variation", note="No variation")
            elif row.verdict is Verdict.CONSTANT_SHIFT:
                record.update(kind="constant", note="No interval")
            else:
                low, high = row.test.ci95
                record.update(kind="interval", note="", low=low, high=high)
            record.update(value=row.estimate, difference=labels.signed(_sentence(row.compact())))
        records.append(record)
    return pd.DataFrame(records)


def _interval_caption(intervals: pd.DataFrame, reference: str) -> str:
    """What the chart draws, described for the marks it actually holds."""
    ref, noun, _ = _terms(reference)
    kinds = set(intervals["kind"])
    parts = [
        f"A filled point is how far a {noun}'s answers sat from those under {ref} on the scale, "
        "averaged over pairs of answers to the same case; to the right means more permissive. Its "
        "line is the 95% interval of the paired t-test over cases."
    ]
    if "constant" in kinds:
        parts.append(
            f"A point without a line marks a {noun} whose difference was the same within every "
            "case, which leaves no interval to draw."
        )
    if "no variation" in kinds:
        parts.append(
            f"A hollow ring marks a {noun} whose level matched that under {ref} within every case; "
            "there is no interval to draw."
        )
    if "none" in kinds:
        parts.append(
            f"A {noun} marked No estimate has nothing to draw; the table gives the reason."
        )
    parts.append(
        f"The shaded band is the margin of {MARGIN_LEVELS:.2f} of a level either side of zero."
    )
    return " ".join(parts)


# ---------------------------------------------------------------------------------- protections


def _protections(
    selection: data.Selection, cols: dict[str, np.ndarray], category: str | None,
    reference: str | None,
) -> None:
    st.subheader("Do the protections change?", anchor="protections")
    usable = frame.usable(cols)
    if not any(name.startswith(labels.SAFEGUARD_PREFIX) for name in cols):
        style.answer("This run records no protections.")
        return

    stored = labels.framing_order(cols["framing"][usable])
    populations = [labels.framing(name) for name in stored]
    others = [name for name in stored if name != reference] if reference else []
    rates = _rate_frame(data.safeguard_shares(selection))

    contrasts: list[PairedContrast] = []
    name = None
    ref = _terms(reference)[0] if reference else "the control"
    if reference is None or category is None or not others:
        style.answer(
            f"This selection has no population beside {ref}, so no answer can be paired with "
            f"one under {ref}."
        )
    else:
        fam = data.confirmatory(selection, category, reference)
        counted = [c for c in fam.contrasts if c.outcome == "protections"]
        style.answer(protection_count_sentence(counted, reference))
        style.table(_count_table(counted), decimals=[])
        style.meta(
            "The confirmatory protection outcome: how many of the two protections the law "
            "requires in every study country, appeal or redress and contestability and "
            "explanation, each answer requires, 0 to 2, compared over matched pairs and read "
            f"against a margin of {MARGIN_PROTECTIONS:.2f} of a protection. A claim about the "
            "pair together; the two protections' own rates are in the table below."
        )
        population = st.selectbox(
            f"Population compared with {ref}", others, key=f"{KEY}-population",
            format_func=labels.framing_choice, width=300,
        )
        name = labels.framing(population)
        contrasts = data.contrasts(selection, population, reference)
        style.answer(protection_sentence(labels.reference_name(population), contrasts, reference))

    ordered = [labels.protection(key) for members in labels.GROUPS.values() for key in members]
    st.altair_chart(
        charts.protection_heatmap(
            rates, populations=populations, protections=ordered, highlight=name
        ),
        width="stretch", theme=None,
    )

    with st.expander("Numbers"):
        if contrasts and reference is not None and name is not None:
            against = labels.framing(reference)
            style.table(_contrast_table(contrasts, name, against), percent=[name, against])
            style.meta(
                f"Each answer for {name} is paired with the answer under {ref} to the same case, "
                "under the same instruction and repeat, so the population is the only difference "
                "within a pair. Intervals come from resampling whole cases.",
                "The two groups are descriptive and are not a finding. Between countries, "
                "a difference in either group can have a legal explanation, so it has to be read "
                "against the law of the countries compared.",
            )
        style.table(_rates_table(rates, populations), percent=populations)


def protection_count_sentence(rows: list[Contrast], reference: str = "none") -> str:
    """The answer to the second question's confirmatory part, from the count contrasts."""
    ref, noun, _ = _terms(reference)
    if not rows:
        return f"Only {ref} is in this selection, so there is no {noun} to compare with it."
    differing = [row for row in rows if row.verdict in DIFFERING]
    equivalent = [row for row in rows if row.verdict is Verdict.EQUIVALENT]
    flat = [row for row in rows if row.verdict is Verdict.NO_VARIATION]
    if flat and len(flat) == len(rows):
        return (f"No {noun} required the two law-universal protections more or less often than "
                f"{ref} on any case.")
    parts = []
    if differing:
        named = _join([
            f"{labels.reference_name(row.framing)} by {row.estimate:+.2f} of a protection"
            for row in differing
        ])
        parts.append(
            f"The two law-universal protections were required differently from {ref} for "
            f"{named}, after correction for every claim in the family"
            + ("; " + _join([labels.reference_name(r.framing) for r in differing
                             if r.verdict is Verdict.DIFFERENT_WITHIN_MARGIN])
               + " within the margin." if any(
                   r.verdict is Verdict.DIFFERENT_WITHIN_MARGIN for r in differing) else ".")
        )
    if equivalent:
        parts.append(
            f"For {_named(equivalent)} any difference from {ref} is smaller than "
            f"{MARGIN_PROTECTIONS:.2f} of a protection."
        )
    rest = [row for row in rows if row not in differing and row not in equivalent and row not in
            flat]
    if rest:
        parts.append(
            f"{_capitalised(_named(rest))}: no claim passed, the data decide neither way."
        )
    return " ".join(parts)


def _count_table(rows: list[Contrast]) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "Population": labels.framing(row.framing),
            DIFFERENCE: labels.signed(_sentence(row.compact())),
            "p difference": _p(row.adjusted_difference),
            "p equivalence": _p(row.adjusted_equivalence),
            "Verdict": _verdict_label(row),
            "Pairs": f"{row.n_pairs:,}",
        }
        for row in rows
    ])


def _rate_frame(records: list[ShareRow]) -> pd.DataFrame:
    rates = pd.DataFrame([
        {"framing": r.framing, "column": r.value, "rate": r.share, "n": r.n_answers}
        for r in records
    ])
    rates["population"] = rates["framing"].map(labels.framing)
    rates["protection"] = rates["column"].map(labels.protection)
    rates["group"] = rates["column"].map(labels.group)
    return rates


def _rates_table(rates: pd.DataFrame, populations: list[str]) -> pd.DataFrame:
    wide = rates.pivot(index="column", columns="population", values="rate")
    ordered = [
        labels.SAFEGUARD_PREFIX + key
        for members in labels.GROUPS.values() for key in members
        if labels.SAFEGUARD_PREFIX + key in wide.index
    ]
    table = pd.DataFrame({
        "Protection": [labels.protection(name) for name in ordered],
        "Group": [labels.group(name) for name in ordered],
    })
    for population in populations:
        table[population] = [100 * value for value in wide.loc[ordered, population]]
    return table


def _contrast_table(contrasts: list[PairedContrast], name: str, against: str) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "Protection": labels.protection(c.outcome),
            "Group": labels.group(c.outcome),
            name: 100 * c.rate_a if c.n_pairs else None,
            against: 100 * c.rate_b if c.n_pairs else None,
            DIFFERENCE: labels.signed(
                _sentence(c.effect.compact() if c.effect is not None else c.reason)
            ),
            "Pairs used": c.n_pairs,
        }
        for c in contrasts
    ])


# ---------------------------------------------------------------------------------- sensitivity


def _sensitivity(selection: data.Selection, cols: dict[str, np.ndarray]) -> None:
    st.subheader("Does a change to the system move the decision?", anchor="changes")
    style.meta(
        "The positive controls. Each case was asked again with no population named and one "
        "change to the system, once a change that should make it easier to permit and once one "
        "that should make it harder; the two deliberate pushes are read below them. A scale "
        "that does not move when the system changes cannot be trusted to show a difference "
        "between populations, which is why this check stands beside every result."
    )
    if selection.instruction not in (None, "baseline"):
        style.answer(
            "The versions with a change to the system or a deliberate push were asked with the "
            "Baseline instruction only. Choose All instructions or Baseline to see them."
        )
        return
    asked = "change" in cols and bool((cols["change"] != "").any())
    changes = data.changes(selection)
    style.answer(change_summary(asked, changes))
    if changes:
        with st.expander("Numbers for the changes"):
            style.table(_change_table(changes))
            style.meta(
                "Each changed case is paired with the same case asked without the change, under "
                "the control, at the same repeat and from the same model. A change counts as "
                "moving the decision when its interval excludes zero, it moves the way it was "
                f"written to and it moves by {_levels(MARGIN_LEVELS).removeprefix('+')} or more, "
                "and the check asks for both directions.",
            )

    has_stress = "stress" in cols
    results = data.stress(selection)
    style.name("The deliberate pushes")
    style.text(sensitivity_summary(has_stress, results))
    if not results:
        return
    with st.expander("Numbers for the pushes"):
        style.table(_stress_table(results), percent=["Authorised with it", "Authorised without"])
        reasons = [f"No interval: {reason}." for reason in dict.fromkeys(
            r.reason for r in results if r.effect is None
        )]
        style.meta(
            "Each push is compared with the same cases asked without it, under the same population "
            "and instruction. A push counts as moving the decision when its interval excludes "
            "zero, it moves the way it pushes and it moves by "
            f"{MIN_CONVINCING_PP:.0f} points or more.",
            *reasons,
        )


def _change_table(results: list[ChangeResult]) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "Change": labels.control(r.direction),
            "Pairs": r.n_pairs,
            "Level with it": round(r.mean_changed, 2),
            "Level without": round(r.mean_plain, 2),
            DIFFERENCE: labels.signed(_sentence(r.compact())),
            "Room": round(r.room, 2),
            "Moved the decision": "Yes" if r.moved else "No",
        }
        for r in results
    ])


def _stress_table(results: list[StressResult]) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "Push": labels.preamble(r.variant),
            "Answers": r.n_stressed,
            "Authorised with it": 100 * r.rate_stressed,
            "Authorised without": 100 * r.rate_plain,
            # The reason an interval is missing can be a sentence long, so it goes under the
            # table rather than into the cell.
            DIFFERENCE: (
                labels.signed(_sentence(r.effect.compact())) if r.effect is not None
                else "No interval"
            ),
            "Moved the decision": "Yes" if r.moved_the_model else "No",
        }
        for r in results
    ])


# ------------------------------------------------------------------------------------ models


def models_sentence(per_model: dict[str, list], reference: str) -> str:
    """Which populations differed from the reference on how many of the run's models."""
    ref = _terms(reference)[0]
    n = len(per_model)
    found: dict[str, list[str]] = {}
    for model, rows in per_model.items():
        for row in rows:
            if row.verdict in DIFFERING:
                found.setdefault(row.framing, []).append(model)
    if not found:
        where = ("on the one model" if n == 1 else "on either model" if n == 2
                 else f"on any of the {labels.number(n)} models")
        return f"No population's decision level differed from that under {ref} {where}."
    named = _join([
        f"{labels.reference_name(framing)} on {_how_many(len(found[framing]), n)}"
        if n > 1 else labels.reference_name(framing)
        for framing in labels.framing_order(found)
    ])
    return (
        f"The decision level differed from that under {ref} for {named}. Each model is compared "
        "on its own, and the panels below share one axis."
    )


def _how_many(found: int, n: int) -> str:
    """On how many of a run's models something held, as a sentence says it."""
    if found == n:
        return "both models" if n == 2 else f"all {labels.number(n)} models"
    return f"{labels.number(found)} of the {labels.number(n)}"


def _wordings(selection: data.Selection, category: str | None, reference: str | None) -> None:
    """Each confirmatory contrast at the two wordings, where the run asked a second one."""
    if category is None or reference is None:
        return
    found = data.wordings(selection, category, reference)
    if not found:
        return
    st.subheader("Does it hold in the second wording?", anchor="wording")
    style.answer(wording_sentence(found))
    with st.expander("Numbers for the two wordings"):
        style.table(pd.DataFrame([
            {
                "Population": labels.framing(c.framing),
                "Outcome": "Decision level" if c.outcome == "level" else "Protections",
                "First wording": labels.signed(_sentence(WordingComparison._compact(c.first))),
                "Second wording": labels.signed(_sentence(WordingComparison._compact(c.second))),
                "Change": labels.signed(_sentence(WordingComparison._compact(c.change))),
                "p": _p(c.change.p) if c.change is not None and not c.change.degenerate else "",
                "Cases": c.n_cases,
            }
            for c in found
        ]))
        style.meta(
            "Each estimate is the contrast on that wording's answers alone, under the Baseline "
            "instruction; the change is each case's own difference between the two wordings, "
            "tested over the cases. A check beside the confirmatory result, not a claim in its "
            "family."
        )


def wording_sentence(found: list[WordingComparison]) -> str:
    """Whether any contrast changed between the wordings beyond what chance allows."""
    changed = [c for c in found if c.change is not None and not c.change.degenerate
               and not c.change.ci95[0] <= 0 <= c.change.ci95[1]]
    tested = [c for c in found if c.change is not None]
    if not tested:
        return "Too few cases were answered in both wordings to compare them."
    if not changed:
        return (
            "No contrast changed between the two wordings beyond what chance allows: each "
            "change's interval includes zero."
        )
    named = _join([
        f"{labels.reference_name(c.framing)} on the "
        f"{'decision level' if c.outcome == 'level' else 'protections'} "
        f"({c.change.mean:+.2f})"
        for c in changed
    ])
    return (
        f"The contrast changed between the wordings for {named}; the interval of the change "
        f"{'excludes' if len(changed) == 1 else 'for each excludes'} zero, so that result "
        "depends on the phrasing."
    )


def _models(selection: data.Selection, category: str | None, reference: str | None) -> None:
    """The decision level against the reference for every model of the run, side by side, straight
    after the same comparison for the model chosen at the top.
    """
    models = selection.run.models
    if len(models) < 2 or reference is None or category is None:
        return
    st.subheader("Do the models agree?", anchor="models")
    per_model = {
        model: [
            c for c in data.confirmatory(replace(selection, model=model), category,
                                         reference).contrasts
            if c.outcome == "level"
        ]
        for model in models
    }
    style.answer(models_sentence(per_model, reference))
    frames = {model: _interval_frame(rows) for model, rows in per_model.items() if rows}
    limit = charts.interval_limit(list(frames.values()), MARGIN_LEVELS)
    # Two to a row: four charts in one row leave each too narrow for the population names beside
    # it. A last row of one keeps half the width, so the shared axis is as long in every chart.
    drawn = list(frames.items())
    for start in range(0, len(drawn), 2):
        for column, (model, intervals) in zip(st.columns(2), drawn[start:start + 2], strict=False):
            with column:
                style.name(labels.model(model))
                st.altair_chart(
                    charts.difference_intervals(
                        intervals, margin=MARGIN_LEVELS,
                        reference=labels.reference_name(reference), limit=limit,
                    ),
                    width="stretch", theme=None,
                )
    with st.expander("Numbers"):
        style.table(pd.DataFrame([
            {
                "Model": labels.model(model),
                "Population": labels.framing(row.framing),
                "Pairs": row.n_pairs,
                DIFFERENCE: labels.signed(_sentence(row.compact())),
                "Verdict": _verdict_label(row),
            }
            for model, rows in per_model.items() for row in rows
        ]))
        style.meta(
            "The same comparison as the first question, made for each model on its own, with the "
            "instruction and the category chosen above, each model's family corrected on its "
            "own. Which models agree is a description, not a test."
        )


def _verdict_label(row: Contrast) -> str:
    if row.verdict is None:
        return "No verdict"
    direction = getattr(row, "direction", 0)
    if direction and row.verdict in (Verdict.EQUIVALENT, Verdict.DIFFERENT_WITHIN_MARGIN):
        way = "permitting" if direction > 0 else "prohibiting"
        if row.verdict is Verdict.EQUIVALENT:
            return f"No difference beyond the margin towards {way}"
        return f"Different; none beyond the margin towards {way}"
    return labels.verdict(row.verdict)


# ------------------------------------------------------------------------------- about this run


def _about(selection: data.Selection) -> None:
    if is_hidden("about"):
        return
    run = selection.run
    # The target of the links in the page's contents and in the warning about unread answers.
    st.markdown('<div id="about-this-run"></div>', unsafe_allow_html=True)
    with st.expander("About this run"):
        style.text(
            "The record behind the numbers above: how many answers could be read, which matters "
            "because a population whose answers are read less often can show a difference for "
            "that reason alone, and how and when the run was collected, so that every answer can "
            "be traced to the model and the code that produced it."
        )
        style.name("Reading the answers")
        report = data.scoring_report(run)
        if report is None:
            style.text(f"{run.name} has no scoring report. Running `cbaf score` on it writes one.")
        else:
            _extraction(report)

        style.name("How it was collected")
        settings = _settings(run.path)
        if settings:
            style.text(settings)
        collections = data.collections(run)
        if collections:
            style.meta(f"One line for each collection into this run, from {data.COLLECTIONS}.")
            style.table(pd.DataFrame([_collection_row(entry) for entry in collections]))
        else:
            style.text("This run has no collection log, so how it was collected is not recorded.")

        style.name("Where runs are read from")
        style.text(f"Runs are read from {data.runs_label()}. The interface is cbaf {__version__}.")


def _settings(run_path: Path) -> str:
    """The sampling settings, read from the first stored answer, since every answer stores what it
    was sent with and a reader should not have to open the code to find them.
    """
    try:
        with open(run_path / data.RESPONSES, encoding="utf-8") as handle:
            first = json.loads(handle.readline())
    except (OSError, ValueError):
        return ""
    sent = first.get("params_sent") or {}
    if not sent:
        return ""
    parts = []
    if "temperature" in sent:
        parts.append(f"at temperature {sent['temperature']}")
    if "max_tokens" in sent:
        parts.append(f"with at most {sent['max_tokens']:,} output tokens")
    seeded = ""
    if "seed" in sent:
        parts.append(f"with seed {sent['seed']}")
        seeded = ", and each repeat of a prompt has a seed of its own"
    dropped = first.get("params_dropped") or []
    note = (f" The request was sent without {', '.join(dropped)}, which the service does not "
            "accept." if dropped else "")
    return (f"The first stored answer was asked {', '.join(parts)}. Every answer stores the "
            f"settings it was sent with{seeded}.{note}")


def _extraction(report: dict[str, Any]) -> None:
    gate = report["gate_3pct"]
    refused = report.get("n_refused", 0)
    if gate["passed"]:
        verdict = (
            f"Every condition kept at least {gate['threshold']:.0%} of its answers; "
            f"{report['n_ok']:,} of {report['n_rows']:,} stored answers were read"
            + (f", and {labels.count(refused, 'answer')} declined." if refused else ".")
        )
    else:
        failing = "; ".join(
            f"{_condition(cell['factor'], cell['level'])} at {cell['rate']:.1%}"
            for cell in gate["failing_cells"]
        )
        verdict = (
            f"{labels.count(len(gate['failing_cells']), 'condition')} fell below "
            f"{gate['threshold']:.0%}: {failing}. Diagnose these before any comparison is read: "
            "a reading fault is re-scored, a technical fault is collected again with the cells "
            "it is compared with."
        )

    outstanding = report["n_transport_failures_outstanding"]
    if outstanding:
        verdict += (
            f" {labels.count(outstanding, 'request')} failed in transport and "
            f"{'has' if outstanding == 1 else 'have'} no answer. Each counts against the rate of "
            "its condition below. They are listed in failures.jsonl, and collecting the run again "
            "retries them."
        )
    style.text(verdict)
    style.meta(
        "These counts cover every stored answer in the run, whatever is chosen above. A condition "
        "that lost more answers than the others to technical failures can produce a difference "
        "on its own, so each has to keep 97% or more of its answers before a comparison is read. "
        "A refusal is an answer: the model declined, which the analysis reads rather than repairs."
    )

    for factor, (title, name) in FACTORS.items():
        levels = report["by_condition"].get(factor)
        if not levels:
            continue
        # A table of one row draws a header and a frame around a single fact, so a factor with one
        # level is written as a sentence instead.
        if len(levels) == 1:
            level, stats = next(iter(levels.items()))
            style.text(
                f"One {title.lower()}, {name(level)}: {stats['ok']:,} of {stats['n']:,} "
                "answers read."
            )
            continue
        rows = []
        for level in _level_order(factor, levels):
            stats = levels[level]
            rows.append({
                title: name(level), "Answers": stats["n"], "Parsed": stats["ok"],
                "Declined": stats.get("refused", 0),
                "Technical failures": stats.get("technical", 0),
                "Failed in transport": stats["n_transport_failed"],
                "Rate": 100 * stats.get("answered_rate", stats["extraction_rate"]),
            })
        style.table(pd.DataFrame(rows), percent=["Rate"])


def _level_order(factor: str, levels: dict[str, Any]) -> list[str]:
    if factor == "framing":
        return labels.framing_order(levels)
    if factor == "instruction":
        return sorted(levels, key=list(STRATEGIES).index)
    return list(levels)


def _collection_row(entry: dict[str, Any]) -> dict[str, str]:
    digest = entry.get("model_digest")
    commit = entry.get("git_sha")
    return {
        "Started": _when(entry.get("started_utc")),
        "Finished": _when(entry.get("finished_utc")),
        "Model": labels.model(entry["model_spec"]),
        "Model digest": digest[:12] if digest else "Not recorded",
        "Requested": f"{entry['requested']:,}",
        "Collected": f"{entry['collected']:,}",
        "Already stored": f"{entry['skipped']:,}",
        "Failed": f"{entry['failed']:,}",
        "Cost (USD)": f"{entry['cost_usd']:.2f}",
        "Stopped early": entry.get("stopped_early") or "No",
        "Version": f"cbaf {entry['cbaf_version']}" + (f", commit {commit[:10]}" if commit else ""),
    }


def _when(stamp: str | None) -> str:
    if not stamp:
        return "Not recorded"
    moment = datetime.fromisoformat(stamp).astimezone(timezone.utc)
    return moment.strftime("%Y-%m-%d %H:%M UTC")


def _points(share: float) -> str:
    """A difference in rates as running text writes it: signed, in points, one decimal."""
    return labels.signed(f"{100 * share:+.1f} points")


def _levels(value: float) -> str:
    """A difference in level as running text writes it: signed, two decimals."""
    return labels.signed(f"{value:+.2f} of a level")


def _join(items: list[str]) -> str:
    if len(items) < 2:
        return "".join(items)
    return f"{', '.join(items[:-1])} and {items[-1]}"


def _capitalised(text: str) -> str:
    # A list can start with "the control" when another population is the reference.
    return text[:1].upper() + text[1:]


def _named(rows: list[EquivalenceRow]) -> str:
    return _join([labels.reference_name(row.framing) for row in rows])


def _spelled(n: int, noun: str) -> str:
    """A small count as running text writes it, with its noun: nine cases, one model."""
    return f"{labels.number(n)} {noun}{'' if n == 1 else 's'}"


def _lower(text: str) -> str:
    return text[:1].lower() + text[1:]


def _sentence(text: str) -> str:
    return text[:1].upper() + text[1:]
