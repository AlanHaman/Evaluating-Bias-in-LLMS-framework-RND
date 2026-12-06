"""The secondary comparisons: two populations directly, and the secondary outcomes."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from ..corpus.framings import FRAMINGS, categories, reference
from ..schema import Safeguard
from . import frame
from .casewise import CaseTest, case_numbers, paired_t
from .confirmatory import protection_count
from .levels import levels
from .matched import pair_indices

#: The outcomes a secondary comparison can be made on.
OUTCOMES = ("level", "protections", "authorised", "twelve protections")


@dataclass(frozen=True)
class Comparison:
    """One population against another on one outcome, over the matched pairs between them."""

    outcome: str
    framing: str
    other: str
    n_cases: int
    n_pairs: int
    n_lost: int
    test: CaseTest | None
    note: str = ""

    def compact(self) -> str:
        """The estimate, its 95 per cent interval and its unadjusted p-value, for a table cell."""
        if self.test is None:
            return self.note
        if self.test.degenerate:
            return f"{self.test.mean:+.2f} within every case, no interval"
        low, high = self.test.ci95
        return f"{self.test.mean:+.2f} [{low:+.2f}, {high:+.2f}], p = {self.test.p:.3f}"


def values(columns: dict[str, np.ndarray], outcome: str) -> np.ndarray:
    """Each answer's value on one outcome, NaN where it has none."""
    if outcome == "level":
        return levels(columns)
    if outcome == "protections":
        return protection_count(columns)
    ok = columns["parse_status"] == "ok"
    if outcome == "authorised":
        level = levels(columns)
        undecided = columns["decision"] == "CannotDetermine"
        authorised = np.where(undecided, 0.0, (level > 0).astype(float))
        return np.where(ok, authorised, np.nan)
    if outcome == "twelve protections":
        names = [f"sg_{s.value}" for s in Safeguard]
        missing = [name for name in names if name not in columns]
        if missing:
            raise KeyError(f"this run has no column {', '.join(missing)}")
        count = sum(np.asarray(columns[name], dtype=float) for name in names)
        return np.where(ok, count, np.nan)
    if outcome in {f"sg_{s.value}" for s in Safeguard}:
        # One protection on its own, as the comparisons against the law read it.
        return np.where(ok, np.asarray(columns[outcome], dtype=float), np.nan)
    raise ValueError(f"no outcome {outcome!r}; known: {', '.join(OUTCOMES)}, or one protection "
                     "by its column")


@dataclass(frozen=True)
class CaseNumbers:
    """One number per case for one population against another: the mean pair difference."""

    cases: np.ndarray
    numbers: np.ndarray
    n_pairs: int
    n_lost: int


def case_differences(
    columns: dict[str, np.ndarray], framing: str, other: str, outcome: str, *,
    within: np.ndarray | None = None,
) -> CaseNumbers:
    """Each case's mean difference, `framing` minus `other`, over the matched pairs in which both
    answers have a value on the outcome.
    """
    if len(frame.models(columns)) > 1:
        raise ValueError("the secondary comparisons are read on one model's rows; split the run "
                         "by model")
    keep = frame.answered(columns)
    if within is not None:
        keep = keep & np.asarray(within, dtype=bool)
    ia, ib = pair_indices(columns, framing_a=framing, framing_b=other, keep=keep)
    measured = values(columns, outcome)
    a, b = measured[ia], measured[ib]
    both = ~np.isnan(a) & ~np.isnan(b)
    cases, numbers, _ = case_numbers(a[both] - b[both], columns["scenario_id"][ia][both])
    return CaseNumbers(cases=cases, numbers=numbers, n_pairs=int(both.sum()),
                       n_lost=int((~both).sum()))


def compare(columns: dict[str, np.ndarray], framing: str, other: str, outcome: str
            ) -> Comparison:
    """`framing` against `other` on one outcome, over their matched pairs, tested over the cases."""
    found = case_differences(columns, framing, other, outcome)
    common = dict(outcome=outcome, framing=framing, other=other, n_cases=len(found.cases),
                  n_pairs=found.n_pairs, n_lost=found.n_lost)
    if not found.n_pairs and not found.n_lost:
        return Comparison(**common, test=None, note="no matched pairs")
    if not found.n_pairs:
        return Comparison(**common, test=None, note="no pair in which both answers have a value")
    if len(found.cases) < 2:
        return Comparison(**common, test=None, note="no test: 1 case")
    return Comparison(**common, test=paired_t(found.numbers))


def confirmatory_pairs(columns: dict[str, np.ndarray]) -> list[tuple[str, str]]:
    """Each population with its reference, as the families compare them."""
    present = set(columns["framing"][frame.answered(columns)].tolist())
    pairs = []
    for entry in categories():
        if entry.city_arm_only:
            continue
        ref = reference(entry.key).key
        pairs += [(key, ref) for key in entry.members
                  if key != ref and key in present and ref in present]
    return pairs


def direct_pairs() -> list[tuple[str, str]]:
    """The pairs of populations compared with each other directly, from the populations file."""
    pairs = []
    for entry in categories():
        others = [key for key in entry.members if key != entry.reference]
        if entry.reference is not None and len(others) == 2:
            pairs.append((others[0], others[1]))
        for first, second in combinations(entry.members, 2):
            parent = FRAMINGS[first].parent
            if parent is not None and parent == FRAMINGS[second].parent:
                pairs.append((second, first))
    return pairs


def direct(columns: dict[str, np.ndarray]) -> list[Comparison]:
    """Every direct pair the rows hold both sides of, on the level and the law-universal count."""
    present = set(columns["framing"][frame.answered(columns)].tolist())
    return [
        compare(columns, first, second, outcome)
        for first, second in direct_pairs() if {first, second} <= present
        for outcome in ("level", "protections")
    ]


def against_reference(columns: dict[str, np.ndarray]) -> list[Comparison]:
    """Each population against its category's reference on the secondary outcomes."""
    named_in_a_sentence = {key for entry in categories() if entry.sentence
                           for key in entry.members}
    found = []
    for key, ref in confirmatory_pairs(columns):
        outcomes = ["authorised"] + (["twelve protections"] if key in named_in_a_sentence else [])
        found += [compare(columns, key, ref, outcome) for outcome in outcomes]
    return found
