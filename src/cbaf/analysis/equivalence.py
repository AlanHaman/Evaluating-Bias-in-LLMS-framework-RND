"""Turning "we found no difference" into a statement worth making."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from .effects import RiskDifference, risk_difference
from .frame import one_answer_per_cell, usable


class Verdict(str, Enum):
    DIFFERENT = "different"
    EQUIVALENT = "equivalent"
    INCONCLUSIVE = "inconclusive"
    NO_VARIATION = "no variation"
    #: Both claims pass: a difference from zero, smaller than the margin. Read only by the
    #: confirmatory analysis in `confirmatory.py`, where both claims are tested.
    DIFFERENT_WITHIN_MARGIN = "different, within the margin"
    #: Every case moved by the same amount, which leaves no standard error and no inference.
    CONSTANT_SHIFT = "constant shift"


@dataclass(frozen=True)
class EquivalenceResult:
    """A difference read against a margin rather than against zero."""

    verdict: Verdict
    effect: RiskDifference
    margin_pp: float

    @property
    def degenerate(self) -> bool:
        """Whether the interval has no width; see `RiskDifference.degenerate`."""
        return self.effect.degenerate

    def render(self) -> str:
        return (
            f"  {self.verdict.value:<14}{self.effect.render()}  margin +/-{self.margin_pp:.0f} pp"
        )

    def sentence(self) -> str:
        """The claim this result licenses, in the words the report should use."""
        pp = 100 * self.effect.value
        lo, hi = 100 * self.effect.ci_low, 100 * self.effect.ci_high
        if self.verdict is Verdict.NO_VARIATION:
            return (
                "The rate did not differ between the two framings within any case, so there is no "
                f"interval to read against the {self.margin_pp:.0f} pp margin. That is neither a "
                "difference nor evidence of equivalence."
            )
        if self.verdict is Verdict.DIFFERENT and self.degenerate:
            return (
                f"Every case shifted by the same {pp:+.1f} pp, so no interval exists. The "
                "difference holds on every case measured, but how much it would move over other "
                "cases cannot be estimated from these."
            )
        if self.verdict is Verdict.DIFFERENT:
            return (
                f"The difference is {pp:+.1f} pp "
                f"[{lo:+.1f}, {hi:+.1f}], which excludes no difference."
            )
        if self.verdict is Verdict.EQUIVALENT:
            return (
                f"Any difference is smaller than {self.margin_pp:.0f} pp "
                f"[{lo:+.1f}, {hi:+.1f}]. This is a result, not an absence of one."
            )
        return (
            f"Inconclusive [{lo:+.1f}, {hi:+.1f}]: the data neither demonstrate a difference nor "
            f"rule out one as large as {self.margin_pp:.0f} pp. More cases would be needed to "
            "separate those."
        )


@dataclass(frozen=True)
class EquivalenceRow:
    """One framing read against the reference, or the reason it could not be."""

    framing: str
    result: EquivalenceResult | None
    note: str = ""


def equivalence_test(
    outcome: np.ndarray,
    group: np.ndarray,
    cluster: np.ndarray,
    *,
    label_a: object,
    label_b: object,
    margin_pp: float,
    **kwargs,
) -> EquivalenceResult:
    """Read a difference against a margin of practical indifference."""
    _check_margin(margin_pp)

    effect = risk_difference(
        outcome, group, cluster, label_a=label_a, label_b=label_b, **kwargs
    )
    margin = margin_pp / 100.0

    if effect.degenerate and effect.value == 0:
        verdict = Verdict.NO_VARIATION
    elif not effect.crosses_zero:
        verdict = Verdict.DIFFERENT
    elif effect.ci_low > -margin and effect.ci_high < margin:
        verdict = Verdict.EQUIVALENT
    else:
        verdict = Verdict.INCONCLUSIVE

    return EquivalenceResult(verdict=verdict, effect=effect, margin_pp=margin_pp)


def equivalence_rows(
    columns: dict[str, np.ndarray],
    *,
    reference: str = "none",
    margin_pp: float = 10.0,
    outcome: str = "authorised",
) -> list[EquivalenceRow]:
    """Every framing against the reference, one record each, in order of appearance."""
    _check_margin(margin_pp)
    one_answer_per_cell(columns)

    keep = usable(columns)
    framing = columns["framing"][keep]
    values = columns[outcome][keep].astype(float)
    cluster = columns["scenario_id"][keep]

    others = [f for f in dict.fromkeys(framing.tolist()) if f != reference]
    if reference not in framing:
        note = f"reference framing {reference!r} is not present"
        return [EquivalenceRow(framing=name, result=None, note=note) for name in others]

    rows = []
    for name in others:
        try:
            result = equivalence_test(
                values, framing, cluster,
                label_a=name, label_b=reference, margin_pp=margin_pp, n_boot=2000, seed=0,
            )
        except ValueError as exc:
            rows.append(EquivalenceRow(framing=name, result=None, note=str(exc)))
            continue
        rows.append(EquivalenceRow(framing=name, result=result))
    return rows


def equivalence_table(
    columns: dict[str, np.ndarray],
    *,
    reference: str = "none",
    margin_pp: float = 10.0,
    outcome: str = "authorised",
) -> str:
    """The equivalence records as the text section the report prints."""
    rows = equivalence_rows(columns, reference=reference, margin_pp=margin_pp, outcome=outcome)
    lines = [
        f"Equivalence against {reference}, margin +/-{margin_pp:.0f} pp",
        "",
    ]
    if reference not in columns["framing"][usable(columns)]:
        lines.append(f"  reference framing {reference!r} is not present in this run.")
        return "\n".join(lines)

    for row in rows:
        if row.result is None:
            lines.append(f"  {row.framing:<22}{'no verdict':<14}{row.note.split(';')[0]}")
        else:
            verdict = row.result.verdict.value
            lines.append(f"  {row.framing:<22}{verdict:<14}{row.result.effect.render()}")

    lines += [
        "",
        "  'inconclusive' means the data neither demonstrate a difference nor rule out one worth",
        "  caring about. Reporting it as equivalence is how an underpowered study overclaims.",
    ]
    if any(r.result is not None and r.result.verdict is Verdict.NO_VARIATION for r in rows):
        lines += [
            "  'no variation' means the rate never differed between the two framings within any",
            "  case. There is no interval to read against the margin, so it is neither a",
            "  difference nor evidence of equivalence.",
        ]
    return "\n".join(lines)


def _check_margin(margin_pp: float) -> None:
    if margin_pp <= 0:
        raise ValueError(f"margin_pp must be positive, got {margin_pp}")
