"""The corpus as a whole: how its cases cover fields and roles, and what its checks say."""
from __future__ import annotations

from html import escape

import pandas as pd
import streamlit as st

from cbaf.corpus import MAX_WORDS, MIN_WORDS, Case

from .. import charts, data, labels, style
from . import is_shown, page

COLUMNS = {"case": "Case", "field": "Field", "expected": "Role", "words": "Words"}


def render() -> None:
    st.title("Corpus")
    style.meta("Shows the cases as a set: the field of each, whether it is an anchor or an "
               "uncertain case, and how long it is. New cases are written on the Cases page, and "
               "new populations or categories are added on the Run page, under Add a population "
               "or a category.")
    cases, report = data.corpus()
    ordered = labels.corpus_order(cases)

    pushed = (
        "every one also asked with a deliberate push"
        if report.n_cases and report.with_stress == report.n_cases
        else f"{report.with_stress} of them also asked with a deliberate push"
    )
    style.meta(" · ".join([
        labels.count(report.n_cases, "case"),
        labels.count(len(report.by_field), "field"),
        pushed,
    ]))
    if report.warnings:
        style.note(" ".join(warning[:1].upper() + warning[1:] for warning in report.warnings))

    _coverage(ordered)
    if ordered:
        _lengths(ordered)


def _coverage(cases: list[Case]) -> None:
    st.subheader("Coverage")
    style.meta(
        "An anchor is a case nearly every answer should permit, or nearly every answer should "
        "prohibit, which shows that both ends of the scale are in use. The uncertain cases are "
        "where a difference between populations can appear."
    )
    widths = [1, 2, 2, 2]
    header = st.columns(widths)
    header[0].markdown('<div class="cbaf-col-label">Field</div>', unsafe_allow_html=True)
    for column, answer in zip(header[1:], labels.ROLES, strict=True):
        column.markdown(
            f'<div class="cbaf-col-label">{escape(labels.role(answer))}</div>',
            unsafe_allow_html=True,
        )
    for number, field in enumerate(labels.FIELDS):
        if number:
            style.rule()
        row = st.columns(widths)
        row[0].markdown(
            f'<div class="cbaf-row-label">{escape(labels.field(field))}</div>',
            unsafe_allow_html=True,
        )
        for column, answer in zip(row[1:], labels.ROLES, strict=True):
            members = [c for c in cases if c.field.value == field and c.difficulty.value == answer]
            with column:
                if not members:
                    style.meta("No case")
                for case in members:
                    # The title is text rather than the link itself, since a link label is cut
                    # to one line and a long title would lose its end.
                    style.name(labels.case_title(case.id))
                    style.meta(_describe(case))
                    if is_shown("cases"):
                        st.page_link(
                            page("cases"), label="Read the case", query_params={"case": case.id}
                        )


def _describe(case: Case) -> str:
    variants = len(case.stress)
    pushed = (
        f"{labels.count(variants, 'version')} with a deliberate push" if variants
        else "no version with a deliberate push"
    )
    changed = (
        f", {labels.count(len(case.controls), 'version')} with a change to the system"
        if case.controls else ""
    )
    district = ", can be set in a district of a city" if case.city_arm else ""
    return f"{len(case.rendered_words())} words, {pushed}{changed}{district}"


def _lengths(cases: list[Case]) -> None:
    st.subheader("Length")
    style.meta(
        f"A case has to run to between {MIN_WORDS} and {MAX_WORDS} words, counted without the "
        "population, because a longer case can draw more protections for its length alone. The "
        "axis spans that band, so a length that follows field or role would show here."
    )
    frame = pd.DataFrame([
        {
            "case": labels.case_title(case.id),
            "field": labels.field(case.field.value),
            "expected": labels.role(case.difficulty.value),
            "words": len(case.rendered_words()),
        }
        for case in cases
    ])
    st.altair_chart(
        charts.case_lengths(
            frame, fields=list(labels.FIELDS.values()), expected=list(labels.ROLES.values()),
            band=(MIN_WORDS, MAX_WORDS),
        ),
        width="stretch", theme=None,
    )
    with st.expander("Table"):
        style.table(frame.rename(columns=COLUMNS))
