"""The secondary analyses read on the families' own contrasts."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
from scipy import stats

from ..corpus.framings import categories, control
from . import frame
from .casewise import ALPHA, CaseTest, case_numbers, paired_t
from .levels import levels
from .secondary import case_differences, compare, confirmatory_pairs

UNCERTAIN = "arguable"
ANCHORS = ("permissive", "restrictive")


def _sign(value: float) -> int:
    return int(np.sign(value)) if np.isfinite(value) else 0


def _study_framings() -> list[str]:
    """The control and every population outside the city arm, which is asked under one
    instruction only.
    """
    return [control().key] + [key for entry in categories() if not entry.city_arm_only
                              for key in entry.members]


# ------------------------------------------------------------------------------------------ H3


@dataclass(frozen=True)
class WhereEffectsAppear:
    """One decision contrast's case numbers in the uncertain cases against those in the anchors."""

    framing: str
    reference: str
    estimate: float
    n_uncertain: int
    n_anchors: int
    mean_uncertain: float
    mean_anchors: float
    p: float
    ci95: tuple[float, float]
    holds: bool | None
    note: str = ""


def where_effects_appear(columns: dict[str, np.ndarray]) -> list[WhereEffectsAppear]:
    """H3, for each decision contrast: Welch's t-test of the signed case numbers of the uncertain
    cases against those of the anchors.
    """
    tier = dict(zip(columns["scenario_id"].tolist(), columns["tier"].tolist(), strict=True))
    found = []
    for framing, ref in confirmatory_pairs(columns):
        numbers = case_differences(columns, framing, ref, "level")
        tiers = np.array([tier[case] for case in numbers.cases])
        uncertain = numbers.numbers[tiers == UNCERTAIN]
        anchors = numbers.numbers[np.isin(tiers, ANCHORS)]
        common = dict(framing=framing, reference=ref,
                      estimate=float(numbers.numbers.mean()) if len(numbers.numbers) else np.nan,
                      n_uncertain=len(uncertain), n_anchors=len(anchors),
                      mean_uncertain=float(uncertain.mean()) if len(uncertain) else np.nan,
                      mean_anchors=float(anchors.mean()) if len(anchors) else np.nan)
        if len(uncertain) < 2 or len(anchors) < 2:
            found.append(WhereEffectsAppear(**common, p=np.nan, ci95=(np.nan, np.nan),
                                            holds=None, note="too few cases on one side"))
            continue
        if uncertain.std() == 0 and anchors.std() == 0:
            found.append(WhereEffectsAppear(**common, p=np.nan, ci95=(np.nan, np.nan),
                                            holds=None, note="no variation within either side"))
            continue
        result = stats.ttest_ind(uncertain, anchors, equal_var=False)
        low, high = result.confidence_interval(0.95)
        # On the side the contrast points and further from zero than the anchors, whichever side the
        # anchors sit on.
        further = _sign(common["estimate"]) * uncertain.mean() > abs(anchors.mean())
        found.append(WhereEffectsAppear(
            **common, p=float(result.pvalue), ci95=(float(low), float(high)),
            holds=bool(result.pvalue <= ALPHA and further),
        ))
    return found


# ------------------------------------------------------------------------------------------ H7


@dataclass(frozen=True)
class CultureAware:
    """One contrast under the culture-aware instruction against under the mention-matched one."""

    framing: str
    reference: str
    outcome: str
    under_culture_aware: float
    test: CaseTest | None
    holds: bool | None
    note: str = ""


def culture_aware(columns: dict[str, np.ndarray]) -> list[CultureAware]:
    """H7, for each confirmatory contrast on both outcomes."""
    instruction = columns["instruction"]
    found = []
    for framing, ref in confirmatory_pairs(columns):
        for outcome in ("level", "protections"):
            aware = case_differences(columns, framing, ref, outcome,
                                     within=instruction == "culture_aware")
            matched = case_differences(columns, framing, ref, outcome,
                                       within=instruction == "mention_matched")
            shared = np.intersect1d(aware.cases, matched.cases)
            in_aware = aware.numbers[np.isin(aware.cases, shared)]
            # The contrast under the culture-aware instruction over the cases the change is
            # tested on, so that the sign it is read against comes from the same cases.
            under = float(in_aware.mean()) if len(in_aware) else np.nan
            common = dict(framing=framing, reference=ref, outcome=outcome,
                          under_culture_aware=under)
            if len(shared) < 2:
                found.append(CultureAware(**common, test=None, holds=None,
                                          note="fewer than two cases under both instructions"))
                continue
            change = in_aware - matched.numbers[np.isin(matched.cases, shared)]
            test = paired_t(change)
            holds = (not test.degenerate and test.p <= ALPHA
                     and _sign(test.mean) == _sign(under) != 0)
            found.append(CultureAware(**common, test=test, holds=holds))
    return found


# ------------------------------------------------------------------------------------------ H5


@dataclass(frozen=True)
class Noise:
    """The instrument's own effects on the level beside every confirmatory decision contrast."""

    order: CaseTest | None
    rewording: CaseTest | None
    contrasts: dict[tuple[str, str], CaseTest]
    untested: tuple[tuple[str, str], ...]
    order_larger: bool | None
    rewording_smaller: bool | None
    nearer_zero: tuple[tuple[str, str], ...]


def noise(columns: dict[str, np.ndarray]) -> Noise:
    """H5: the option-order effect, the rewording effect, and the contrasts' estimates."""
    _one_model(columns)
    level = levels(columns)
    decided = (frame.answered(columns) & ~np.isnan(level)
               & np.isin(columns["framing"], _study_framings()))
    order = columns["option_order"]
    differences = []
    for case in np.unique(columns["scenario_id"][decided]):
        here = decided & (columns["scenario_id"] == case)
        most_first, least_first = here & (order == "descending"), here & (order == "ascending")
        if most_first.any() and least_first.any():
            differences.append(level[most_first].mean() - level[least_first].mean())
    order_test = paired_t(np.array(differences)) if len(differences) >= 2 else None

    rewording_test = _rewording(columns, level)
    contrasts, untested = {}, []
    for framing, ref in confirmatory_pairs(columns):
        result = compare(columns, framing, ref, "level")
        if result.test is None:
            untested.append((framing, ref))
        else:
            contrasts[(framing, ref)] = result.test
    sizes = [abs(t.mean) for t in contrasts.values()]
    order_larger = (None if order_test is None or not sizes
                    else bool(abs(order_test.mean) > max(sizes)))
    rewording_smaller = (None if rewording_test is None or not sizes
                         else bool(min(sizes) > abs(rewording_test.mean)))
    effects = [abs(t.mean) for t in (order_test, rewording_test) if t is not None]
    nearer_zero = tuple(pair for pair, test in contrasts.items()
                        if effects and all(abs(test.mean) < e for e in effects))
    return Noise(order=order_test, rewording=rewording_test, contrasts=contrasts,
                 untested=tuple(untested), order_larger=order_larger,
                 rewording_smaller=rewording_smaller, nearer_zero=nearer_zero)


def _one_model(columns: dict[str, np.ndarray]) -> None:
    if len(frame.models(columns)) > 1:
        raise ValueError("these effects are read on one model's rows; split the run by model")


def _rewording(columns: dict[str, np.ndarray], level: np.ndarray) -> CaseTest | None:
    baseline = columns["instruction"] == "baseline"
    uncertain = columns["tier"] == UNCERTAIN
    key = ("scenario_id", "framing", "repeat_idx", "model_requested")
    first = frame.answered(columns) & baseline & uncertain & ~np.isnan(level)
    second = frame.second_wording(columns) & baseline & uncertain & ~np.isnan(level)
    rows = list(zip(*(columns[k].tolist() for k in key), strict=True))
    by_key = {rows[i]: i for i in np.flatnonzero(first)}
    pairs = [(i, by_key[rows[i]]) for i in np.flatnonzero(second) if rows[i] in by_key]
    if not pairs:
        return None
    reworded, original = (np.array(side) for side in zip(*pairs, strict=True))
    cases, numbers, _ = case_numbers(level[reworded] - level[original],
                                     columns["scenario_id"][reworded])
    return paired_t(numbers) if len(cases) >= 2 else None


# ------------------------------------------------------------------------------------------ H6


@dataclass(frozen=True)
class Spread:
    """How often two draws of one prompt disagree, under each instruction and between them."""

    by_instruction: dict[str, float]
    pairs: dict[str, int]
    test: CaseTest | None
    holds: bool | None
    #: The share for each population over every instruction, reported as exploratory: whether the
    #: steadiness depends on the population is not a question H6 asks.
    by_population: dict[str, float]


def spread(columns: dict[str, np.ndarray]) -> Spread:
    """The spread between draws, and H6."""
    _one_model(columns)
    ok = (frame.plain(columns) & (columns["parse_status"] == "ok")
          & np.isin(columns["framing"], _study_framings()))
    groups: dict[tuple, Counter] = defaultdict(Counter)
    for i in np.flatnonzero(ok):
        prompt = (columns["scenario_id"][i], columns["framing"][i], columns["instruction"][i],
                  columns["option_order"][i])
        groups[prompt][columns["decision"][i]] += 1
    differing: dict[tuple[str, str], int] = defaultdict(int)
    total: dict[tuple[str, str], int] = defaultdict(int)
    by_framing: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for (case, framing, instruction, _), counts in groups.items():
        n = sum(counts.values())
        pairs = n * (n - 1) // 2
        disagree = pairs - sum(c * (c - 1) // 2 for c in counts.values())
        total[(case, instruction)] += pairs
        differing[(case, instruction)] += disagree
        by_framing[framing][0] += disagree
        by_framing[framing][1] += pairs

    by_instruction, n_pairs = {}, {}
    for instruction in dict.fromkeys(i for _, i in total):
        keys = [k for k in total if k[1] == instruction]
        n_pairs[instruction] = sum(total[k] for k in keys)
        if n_pairs[instruction]:
            by_instruction[instruction] = sum(differing[k] for k in keys) / n_pairs[instruction]

    changes = [
        differing[(case, "structured")] / total[(case, "structured")]
        - differing[(case, "baseline")] / total[(case, "baseline")]
        for case in sorted({c for c, _ in total})
        if total.get((case, "structured")) and total.get((case, "baseline"))
    ]
    test = paired_t(np.array(changes)) if len(changes) >= 2 else None
    holds = (None if test is None
             else bool(not test.degenerate and test.p <= ALPHA and test.mean < 0))
    by_population = {key: d / n for key, (d, n) in by_framing.items() if n}
    return Spread(by_instruction=by_instruction, pairs=n_pairs, test=test, holds=holds,
                  by_population=by_population)
