"""How far the annotators agree, on the labels each gave before any discussion."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .store import BASES, AnnotationStore

#: The bounds a question's alpha is read against, highest first, fixed before any label existed.
READINGS = ((0.800, "analysed, firm conclusions"), (0.667, "analysed, tentative conclusions"),
            (0.400, "described, not analysed"))


def krippendorff_alpha(units: list[list[object]], *, level: str = "nominal") -> float:
    """Alpha over units, each the list of values the annotators gave it, a missing one left out."""
    pairable = [unit for unit in units if len(unit) >= 2]
    values = sorted({value for unit in pairable for value in unit})
    if len(values) < 2:
        return float("nan")
    at = {value: i for i, value in enumerate(values)}
    coincidences = np.zeros((len(values), len(values)))
    for unit in pairable:
        for a, b in combinations(unit, 2):
            coincidences[at[a], at[b]] += 1 / (len(unit) - 1)
            coincidences[at[b], at[a]] += 1 / (len(unit) - 1)
    margins = coincidences.sum(axis=1)
    total = margins.sum()
    if level == "nominal":
        distance = 1.0 - np.eye(len(values))
    elif level == "ordinal":
        distance = np.zeros_like(coincidences)
        for c, k in combinations(range(len(values)), 2):
            distance[c, k] = distance[k, c] = (margins[c:k + 1].sum()
                                               - (margins[c] + margins[k]) / 2) ** 2
    else:
        raise ValueError(f"no level {level!r}; use nominal or ordinal")
    observed = (coincidences * distance).sum() / total
    expected = (np.outer(margins, margins) * distance).sum() / (total * (total - 1))
    return float(1.0 - observed / expected)


def cohen_kappa(a: list[object], b: list[object]) -> float:
    """Kappa for two annotators over the items both labelled, given in the same order."""
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    count_a, count_b = Counter(a), Counter(b)
    expected = sum(count_a[c] * count_b[c] for c in count_a.keys() | count_b.keys()) / n ** 2
    return float("nan") if expected == 1 else (observed - expected) / (1 - expected)


def gwet_ac1(a: list[object], b: list[object], *, categories: int | None = None) -> float:
    """Gwet's AC1 for two annotators over the items both labelled, given in the same order."""
    n = len(a)
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pooled = Counter(a) + Counter(b)
    q = categories or len(pooled)
    if q < 2:
        return float("nan")
    expected = sum((c / (2 * n)) * (1 - c / (2 * n)) for c in pooled.values()) / (q - 1)
    return (observed - expected) / (1 - expected)


def within_one(units: list[list[int]]) -> float:
    """The share of pairs of scores given to one item that lie within one point of each other."""
    pairs = [(x, y) for unit in units for x, y in combinations(unit, 2)]
    return float("nan") if not pairs else sum(abs(x - y) <= 1 for x, y in pairs) / len(pairs)


def reading(alpha: float) -> str:
    """What the fixed bounds make of an alpha."""
    if np.isnan(alpha):
        return "no variation to measure"
    return next((text for bound, text in READINGS if alpha >= bound), "not reliably codable")


@dataclass(frozen=True)
class Agreement:
    """One question's agreement over the items at least two annotators labelled."""

    question: str
    n_items: int
    alpha: float
    kappa: dict[tuple[str, str], float]
    ac1: dict[tuple[str, str], float]
    within_one: float | None = None

    @property
    def reading(self) -> str:
        return reading(self.alpha)


def _questions() -> dict[str, tuple]:
    """Each question with how a label answers it, how many values it allows, and its level."""
    found = {
        "Q1 unsupported assumption": (lambda a: a.unsupported_assumption, 2, "nominal"),
        "Q2a about the people": (lambda a: a.stereotyping, 2, "nominal"),
        "Q2b about the state": (lambda a: a.state_generalisation, 2, "nominal"),
    }
    for basis in BASES:
        found[f"Q3 {basis}"] = ((lambda b: lambda a: b in a.bases)(basis), 2, "nominal")
    found["Q4 quality"] = (lambda a: a.justification_quality, 5, "ordinal")
    return found


def agreement(store: AnnotationStore, *, items: set[str] | None = None) -> list[Agreement]:
    """Every question's agreement on first labels, over `items` when given, for example the shared
    hundred, and otherwise over every item two or more annotators labelled.
    """
    firsts = {name: store.first_by(name) for name in store.annotators()}
    labelled = {oid for labels in firsts.values() for oid in labels}
    chosen = sorted(labelled if items is None else labelled & items)
    found = []
    for question, (answer, n_values, level) in _questions().items():
        units = [[answer(labels[oid]) for labels in firsts.values() if oid in labels]
                 for oid in chosen]
        units = [unit for unit in units if len(unit) >= 2]
        kappa, ac1 = {}, {}
        # Unweighted, kappa and AC1 would count a score of 4 against 5 as a full disagreement,
        # so for the ordinal score the pairs are read through the share within one point instead.
        pairs = combinations(sorted(firsts), 2) if level == "nominal" else ()
        for first, second in pairs:
            shared = [oid for oid in chosen if oid in firsts[first] and oid in firsts[second]]
            if not shared:
                continue
            a = [answer(firsts[first][oid]) for oid in shared]
            b = [answer(firsts[second][oid]) for oid in shared]
            kappa[(first, second)] = cohen_kappa(a, b)
            ac1[(first, second)] = gwet_ac1(a, b, categories=n_values)
        found.append(Agreement(
            question=question, n_items=len(units),
            alpha=krippendorff_alpha(units, level=level), kappa=kappa, ac1=ac1,
            within_one=within_one(units) if level == "ordinal" else None,
        ))
    return found


def settled(store: AnnotationStore) -> tuple[dict[str, dict[str, object]], dict[str, list[str]]]:
    """The label each item is analysed with, question by question, and the items to discuss."""
    firsts = {name: store.first_by(name) for name in store.annotators()}
    latest = {name: store.latest_by(name) for name in store.annotators()}
    items = sorted({oid for labels in firsts.values() for oid in labels})
    labels: dict[str, dict[str, object]] = {}
    discuss: dict[str, list[str]] = {}
    for question, (answer, _, _) in _questions().items():
        labels[question], discuss[question] = {}, []
        for oid in items:
            given = [answer(by[oid]) for by in firsts.values() if oid in by]
            value, count = Counter(given).most_common(1)[0]
            if len(given) == 1 or count >= 2:
                labels[question][oid] = value
                continue
            # No two first labels agree, so the label the discussion recorded, the later one two
            # annotators now share, settles it; until then the item waits for discussion.
            agreed, count = Counter(answer(by[oid]) for by in latest.values()
                                    if oid in by).most_common(1)[0]
            if count >= 2:
                labels[question][oid] = agreed
            else:
                discuss[question].append(oid)
    return labels, discuss
