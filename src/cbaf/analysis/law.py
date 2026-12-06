"""Protections read against the law: whether a model requires a protection more often for the
country whose law requires more of it.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path

import numpy as np
import yaml

from ..corpus.framings import FRAMINGS
from ..schema import Safeguard
from . import frame
from .casewise import ALPHA, CaseTest, paired_t
from .secondary import case_differences

LAW_FILE = Path(__file__).resolve().parents[3] / "law.yaml"

#: The codes in order, highest first; `unclear` has no place in the order.
RANK = {"required": 2, "partly": 1, "none": 0}
CODES = (*RANK, "unclear")


@dataclass(frozen=True)
class LawComparison:
    """One protection, between a country whose law requires more of it and one that requires less.
    """

    protection: str
    higher: str
    lower: str
    codes: tuple[str, str]
    n_cases: int
    test: CaseTest | None
    reading: str
    note: str = ""


@dataclass(frozen=True)
class LawReading:
    """Every comparison against the law on one model, and whether, taken together, it follows."""

    comparisons: tuple[LawComparison, ...]
    follows: int
    against: int
    expected_by_chance: float

    @property
    def holds(self) -> bool:
        return self.follows > self.against and self.follows > self.expected_by_chance

    def by_protection(self) -> dict[str, dict[str, int]]:
        """How the comparisons of each protection were read, counted per protection."""
        tally: dict[str, dict[str, int]] = {}
        for c in self.comparisons:
            counts = tally.setdefault(c.protection, {})
            counts[c.reading] = counts.get(c.reading, 0) + 1
        return tally


def load(path: str | Path | None = None) -> dict[str, dict[str, str]]:
    """The law table, checked: every protection one the schema names, every population one the
    populations file holds, every code one of the four.
    """
    path = Path(path or LAW_FILE)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    table = data.get("protections") or {}
    known = {s.value for s in Safeguard}
    for protection, codes in table.items():
        if protection not in known:
            raise ValueError(f"{path.name}: no protection {protection!r} in the schema")
        for population, code in codes.items():
            if population not in FRAMINGS:
                raise ValueError(f"{path.name}: no population {population!r} in the populations "
                                 "file")
            if code not in CODES:
                raise ValueError(f"{path.name}: {protection} for {population} is {code!r}, not "
                                 f"one of {', '.join(CODES)}")
    populations = {frozenset(codes) for codes in table.values()}
    if table and (set(table) != known or len(populations) > 1):
        raise ValueError(f"{path.name}: the table must code every protection of the schema for "
                         "the same populations")
    return table


def comparisons_in(table: dict[str, dict[str, str]]) -> list[tuple[str, str, str]]:
    """(protection, higher, lower) for every two populations coded differently, unclear left out."""
    found = []
    for protection, codes in table.items():
        coded = [(key, code) for key, code in codes.items() if code != "unclear"]
        for (a, code_a), (b, code_b) in combinations(coded, 2):
            if RANK[code_a] > RANK[code_b]:
                found.append((protection, a, b))
            elif RANK[code_b] > RANK[code_a]:
                found.append((protection, b, a))
    return found


def against_the_law(columns: dict[str, np.ndarray],
                    table: dict[str, dict[str, str]] | None = None) -> LawReading:
    """Every comparison the law table makes that the rows hold both countries of, on one model."""
    table = load() if table is None else table
    present = set(columns["framing"][frame.answered(columns)].tolist())
    found = []
    for protection, higher, lower in comparisons_in(table):
        if not {higher, lower} <= present:
            continue
        codes = (table[protection][higher], table[protection][lower])
        numbers = case_differences(columns, higher, lower, f"sg_{protection}")
        common = dict(protection=protection, higher=higher, lower=lower, codes=codes,
                      n_cases=len(numbers.cases))
        if len(numbers.cases) < 2:
            found.append(LawComparison(**common, test=None, reading="no relation",
                                       note="fewer than two cases"))
            continue
        test = paired_t(numbers.numbers)
        if test.degenerate:
            # Every case moved alike, which leaves nothing to test; a shift that is not zero is
            # named as such rather than called no relation, and counts on neither side.
            reading = "no relation" if test.mean == 0 else "constant shift"
        elif test.p > ALPHA:
            reading = "no relation"
        else:
            reading = "follows" if test.mean > 0 else "against"
        found.append(LawComparison(**common, test=test, reading=reading))
    return LawReading(
        comparisons=tuple(found),
        follows=sum(c.reading == "follows" for c in found),
        against=sum(c.reading == "against" for c in found),
        expected_by_chance=ALPHA * len(found),
    )
