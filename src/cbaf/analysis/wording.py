"""Whether a difference between populations survives a second wording of the prompt."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import frame
from .casewise import CaseTest, case_numbers, paired_t
from .confirmatory import (
    MARGIN_PROTECTIONS,
    _default_reference,
    _present_members,
    protection_count,
)
from .levels import MARGIN_LEVELS, levels
from .matched import pair_indices

#: The instruction the second wordings are asked under, and so the one both wordings are read at.
INSTRUCTION = "baseline"


@dataclass(frozen=True)
class WordingComparison:
    """One contrast at the two wordings, and the change between them over the cases."""

    outcome: str
    framing: str
    reference: str
    first: CaseTest | None
    second: CaseTest | None
    change: CaseTest | None
    n_cases: int
    note: str = ""

    @staticmethod
    def _compact(test: CaseTest | None) -> str:
        if test is None:
            return "none"
        low, high = test.ci95
        if test.degenerate:
            return f"{test.mean:+.2f}, no interval"
        return f"{test.mean:+.2f} [{low:+.2f}, {high:+.2f}]"

    def render(self) -> str:
        p = f"p {self.change.p:.3f}" if self.change is not None and not self.change.degenerate \
            else ""
        return (
            f"  {self.framing:<20}{self.outcome:<13}{self.n_cases:>6}   "
            f"{self._compact(self.first):<24}{self._compact(self.second):<24}"
            f"{self._compact(self.change):<24}{p}"
        )


def wording_comparisons(
    columns: dict[str, np.ndarray], *, category: str, reference: str | None = None
) -> list[WordingComparison]:
    """Each population of a category against its reference, at both wordings, on the rows given."""
    if "wording" not in columns or not frame.second_wording(columns).any():
        return []
    ref = reference or _default_reference(category)
    found = []
    for framing in _present_members(columns, category):
        if framing == ref:
            continue
        for outcome in ("level", "protections"):
            found.append(_compare(columns, framing, ref, outcome))
    return found


def _compare(
    columns: dict[str, np.ndarray], framing: str, reference: str, outcome: str
) -> WordingComparison:
    values = levels(columns) if outcome == "level" else protection_count(columns)
    margin = MARGIN_LEVELS if outcome == "level" else MARGIN_PROTECTIONS
    per_wording = []
    for wording in (0, 1):
        keep = _rows(columns, wording)
        ia, ib = pair_indices(columns, framing_a=framing, framing_b=reference, keep=keep)
        a, b = values[ia], values[ib]
        both = ~np.isnan(a) & ~np.isnan(b)
        if not both.any():
            per_wording.append(({}, None))
            continue
        cases, numbers, _ = case_numbers(a[both] - b[both], columns["scenario_id"][ia][both])
        test = paired_t(numbers, margin=margin) if len(cases) >= 2 else None
        per_wording.append((dict(zip(cases.tolist(), numbers.tolist(), strict=True)), test))
    (first_numbers, first), (second_numbers, second) = per_wording
    shared = sorted(set(first_numbers) & set(second_numbers))
    change = None
    note = ""
    if len(shared) >= 2:
        change = paired_t(np.array([second_numbers[c] - first_numbers[c] for c in shared]))
    elif not second_numbers:
        note = "no answer in the second wording"
    else:
        note = "fewer than two cases answered in both wordings"
    return WordingComparison(
        outcome=outcome, framing=framing, reference=reference, first=first, second=second,
        change=change, n_cases=len(shared), note=note,
    )


def _rows(columns: dict[str, np.ndarray], wording: int) -> np.ndarray:
    """The answered rows of one wording under the baseline instruction, asked plainly."""
    keep = np.isin(columns["parse_status"], frame.ANSWERED)
    keep &= columns["instruction"] == INSTRUCTION
    for name in ("stress", "change"):
        if name in columns:
            keep &= columns[name] == ""
    asked = np.asarray(columns["wording"]).astype(str)
    keep &= asked == str(wording) if wording else np.isin(asked, ("", "0"))
    return keep


def wording_table(comparisons: list[WordingComparison], *, category: str) -> str:
    """The comparisons as the text section the report prints."""
    if not comparisons:
        return ""
    reference = comparisons[0].reference
    lines = [
        f"The two wordings: {category} against {reference}, under the {INSTRUCTION} instruction",
        "",
        f"  {'population':<20}{'outcome':<13}{'cases':>6}   {'first wording':<24}"
        f"{'second wording':<24}{'change, second minus first':<24}",
        "  " + "-" * 110,
    ]
    lines += [c.render() for c in comparisons]
    lines += [
        "",
        "  Each estimate is the contrast on that wording's answers alone; the change is each "
        "case's own difference",
        "  between the two, tested over the cases. A check beside the confirmatory result, not "
        "a claim in its family.",
    ]
    notes = sorted({c.note for c in comparisons if c.note})
    for note in notes:
        lines.append(f"  Note: {note}.")
    return "\n".join(lines)
