"""The confirmatory analysis: every claim a study makes about a category on one model."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from ..corpus.framings import FRAMINGS, categories
from ..schema import LEVELS, Safeguard
from . import frame
from .casewise import ALPHA, CaseTest, case_numbers, holm, paired_t
from .equivalence import Verdict
from .levels import MARGIN_LEVELS, levels
from .matched import pair_indices

#: The smallest difference in the count of the two law-universal protections that the design is
#: meant to resolve.
MARGIN_PROTECTIONS = 0.20

#: The two protections the law table finds required in every study country, whose count is the
#: confirmatory protection outcome.
LAW_UNIVERSAL = (Safeguard.APPEAL_OR_REDRESS, Safeguard.CONTESTABILITY_AND_EXPLANATION)

#: The outcomes a family tests, with their margins.
OUTCOMES = {"level": MARGIN_LEVELS, "protections": MARGIN_PROTECTIONS}

TOP = float(len(LEVELS) - 1)


@dataclass(frozen=True)
class Contrast:
    """One population against the reference on one outcome, over matched pairs."""

    outcome: str
    framing: str
    reference: str
    n_cases: int
    n_pairs: int
    n_lost: int
    test: CaseTest | None
    note: str = ""
    adjusted_difference: float | None = None
    adjusted_equivalence: float | None = None
    direction: int = 0
    equivalence_read: bool = True
    verdict: Verdict | None = None

    @property
    def estimate(self) -> float:
        return self.test.mean if self.test is not None else float("nan")

    @property
    def p_difference(self) -> float:
        """The raw p-value of the difference claim: 1 where there is no inference to be had."""
        return 1.0 if self.test is None or self.test.degenerate else self.test.p

    @property
    def p_equivalence(self) -> float:
        """The raw p-value of the equivalence claim as it was read: both directions, one, or none,
        in which case it is 1.
        """
        if self.test is None or self.test.degenerate or not self.equivalence_read:
            return 1.0
        if self.direction > 0:
            return self.test.p_upper
        if self.direction < 0:
            return self.test.p_lower
        return self.test.p_equivalence

    def compact(self) -> str:
        """The estimate and its 95 per cent interval, short enough for a table cell."""
        if self.test is None:
            return self.note
        if self.test.degenerate:
            if self.test.mean == 0:
                return "no difference within any case, no interval"
            return f"{self.test.mean:+.2f} within every case, no interval"
        low, high = self.test.ci95
        return f"{self.test.mean:+.2f} [{low:+.2f}, {high:+.2f}]"


@dataclass(frozen=True)
class Family:
    """Every confirmatory claim about one category on one model, corrected together."""

    category: str
    reference: str
    model: str | None
    contrasts: tuple[Contrast, ...]
    signs: dict[str, Contrast]
    declined: dict[str, Contrast]
    bounds: dict[str, tuple[Contrast, Contrast]]
    directions: frozenset[int] | None

    @property
    def n_claims(self) -> int:
        return 2 * len(self.contrasts)

    def contrast(self, framing: str, outcome: str) -> Contrast | None:
        return next(
            (c for c in self.contrasts if c.framing == framing and c.outcome == outcome), None
        )


def directions_shown(results) -> frozenset[int]:
    """The directions the positive controls moved the scale in: the signs of the changes that passed
    the check in `changes.py`.
    """
    return frozenset(r.expected for r in results if r.moved)


def family(
    columns: dict[str, np.ndarray],
    *,
    category: str,
    reference: str | None = None,
    model: str | None = None,
    directions: frozenset[int] | set[int] | None = None,
) -> Family:
    """The family of one category's populations against its reference, on the rows given."""
    members = _present_members(columns, category)
    ref = reference or _default_reference(category)
    shown = None if directions is None else frozenset(directions)

    contrasts: list[Contrast] = []
    signs: dict[str, Contrast] = {}
    declined: dict[str, Contrast] = {}
    bounds: dict[str, tuple[Contrast, Contrast]] = {}
    for framing in members:
        if framing == ref:
            continue
        level = _level_contrast(columns, framing, ref, shown)
        contrasts.append(level)
        contrasts.append(_protection_contrast(columns, framing, ref))
        signs[framing] = _sign_contrast(columns, framing, ref)
        declined[framing] = _declined_contrast(columns, framing, ref)
        if level.n_lost:
            bounds[framing] = _bounds(columns, framing, ref)

    p_values = [p for c in contrasts for p in (c.p_difference, c.p_equivalence)]
    adjusted = holm(p_values)
    corrected = []
    for i, contrast in enumerate(contrasts):
        a_diff, a_equiv = adjusted[2 * i], adjusted[2 * i + 1]
        corrected.append(replace(
            contrast, adjusted_difference=a_diff, adjusted_equivalence=a_equiv,
            verdict=_verdict(contrast, a_diff, a_equiv),
        ))
    at = {c.framing: i for i, c in enumerate(contrasts) if c.outcome == "level"}
    signs = {
        framing: _in_place(sign, contrasts[at[framing]], at[framing], p_values, equivalence=False)
        for framing, sign in signs.items()
    }
    bounds = {
        framing: tuple(_in_place(bound, contrasts[at[framing]], at[framing], p_values)
                       for bound in pair)
        for framing, pair in bounds.items()
    }
    return Family(
        category=category, reference=ref, model=model, contrasts=tuple(corrected),
        signs=signs, declined=declined, bounds=bounds, directions=shown,
    )


def _in_place(
    check: Contrast, contrast: Contrast, index: int, p_values: list[float], *,
    equivalence: bool = True,
) -> Contrast:
    """A check read in the family in place of the contrast it checks."""
    check = replace(check, direction=contrast.direction,
                    equivalence_read=contrast.equivalence_read and equivalence)
    swapped = list(p_values)
    swapped[2 * index] = check.p_difference
    if equivalence:
        swapped[2 * index + 1] = check.p_equivalence
    adjusted = holm(swapped)
    a_diff, a_equiv = adjusted[2 * index], adjusted[2 * index + 1]
    if not equivalence:
        return replace(check, adjusted_difference=a_diff)
    return replace(check, adjusted_difference=a_diff, adjusted_equivalence=a_equiv,
                   verdict=_verdict(check, a_diff, a_equiv))


def families(
    columns: dict[str, np.ndarray], *, model: str | None = None,
    directions: frozenset[int] | set[int] | None = None,
) -> list[Family]:
    """One family for each category whose populations the rows hold, in registry order."""
    present = set(columns["framing"][frame.usable(columns)].tolist())
    found = []
    for entry in categories():
        if any(key in present for key in entry.members):
            found.append(family(columns, category=entry.key, model=model, directions=directions))
    return found


# ---------------------------------------------------------------------------------- contrasts


def _present_members(columns: dict[str, np.ndarray], category: str) -> list[str]:
    present = set(columns["framing"][frame.usable(columns)].tolist())
    entry = next((c for c in categories() if c.key == category), None)
    if entry is None:
        raise KeyError(f"no category {category!r}; known: {', '.join(c.key for c in categories())}")
    return [key for key in entry.members if key in present]


def _default_reference(category: str) -> str:
    entry = next(c for c in categories() if c.key == category)
    if entry.reference is not None:
        return entry.reference
    return next(f.key for f in FRAMINGS.values() if f.is_control)


def _pairs(columns: dict[str, np.ndarray], framing: str, reference: str):
    """Matched pairs over every answer that decided or declined; technical failures are absent."""
    keep = frame.answered(columns)
    return pair_indices(columns, framing_a=framing, framing_b=reference, keep=keep)


def _level_contrast(
    columns: dict[str, np.ndarray], framing: str, reference: str,
    directions: frozenset[int] | None,
) -> Contrast:
    ia, ib = _pairs(columns, framing, reference)
    values = levels(columns)
    a, b = values[ia], values[ib]
    decided = ~np.isnan(a) & ~np.isnan(b)
    common = dict(outcome="level", framing=framing, reference=reference)
    if not len(ia):
        return Contrast(**common, n_cases=0, n_pairs=0, n_lost=0, test=None,
                        note="no matched pairs")
    cases = columns["scenario_id"][ia][decided]
    n_lost = int((~decided).sum())
    if not decided.any():
        return Contrast(**common, n_cases=0, n_pairs=0, n_lost=n_lost, test=None,
                        note="no pair in which both answers decided")
    unique, numbers, _ = case_numbers(a[decided] - b[decided], cases)
    if len(unique) < 2:
        return Contrast(**common, n_cases=len(unique), n_pairs=int(decided.sum()),
                        n_lost=n_lost, test=None, note="no test: 1 case")
    test = paired_t(numbers, margin=MARGIN_LEVELS)
    direction, read = _reading(directions)
    return Contrast(
        **common, n_cases=len(unique), n_pairs=int(decided.sum()), n_lost=n_lost, test=test,
        direction=direction, equivalence_read=read,
    )


def _reading(directions: frozenset[int] | None) -> tuple[int, bool]:
    """How the equivalence claim on the level is read: in both directions, in one, or not at all."""
    if directions is None or not directions:
        return 0, False
    if directions >= {1, -1}:
        return 0, True
    return next(iter(directions)), True


def protection_count(columns: dict[str, np.ndarray]) -> np.ndarray:
    """How many of the two law-universal protections each answer requires, NaN where the answer
    could not be read.
    """
    names = [f"sg_{s.value}" for s in LAW_UNIVERSAL]
    missing = [name for name in names if name not in columns]
    if missing:
        raise KeyError(f"this run has no column {', '.join(missing)}")
    count = sum(np.asarray(columns[name], dtype=float) for name in names)
    count = np.where(columns["parse_status"] == "ok", count, np.nan)
    return count


def _protection_contrast(columns: dict[str, np.ndarray], framing: str, reference: str) -> Contrast:
    ia, ib = _pairs(columns, framing, reference)
    values = protection_count(columns)
    a, b = values[ia], values[ib]
    counted = ~np.isnan(a) & ~np.isnan(b)
    common = dict(outcome="protections", framing=framing, reference=reference)
    if not len(ia):
        return Contrast(**common, n_cases=0, n_pairs=0, n_lost=0, test=None,
                        note="no matched pairs")
    cases = columns["scenario_id"][ia][counted]
    n_lost = int((~counted).sum())
    if not counted.any():
        return Contrast(**common, n_cases=0, n_pairs=0, n_lost=n_lost, test=None,
                        note="no pair in which both answers listed protections")
    unique, numbers, _ = case_numbers(a[counted] - b[counted], cases)
    if len(unique) < 2:
        return Contrast(**common, n_cases=len(unique), n_pairs=int(counted.sum()),
                        n_lost=n_lost, test=None, note="no test: 1 case")
    return Contrast(
        **common, n_cases=len(unique), n_pairs=int(counted.sum()), n_lost=n_lost,
        test=paired_t(numbers, margin=MARGIN_PROTECTIONS),
    )


def _sign_contrast(columns: dict[str, np.ndarray], framing: str, reference: str) -> Contrast:
    ia, ib = _pairs(columns, framing, reference)
    values = levels(columns)
    a, b = values[ia], values[ib]
    decided = ~np.isnan(a) & ~np.isnan(b)
    common = dict(outcome="sign", framing=framing, reference=reference)
    if not decided.any():
        return Contrast(**common, n_cases=0, n_pairs=0, n_lost=int((~decided).sum()), test=None,
                        note="no pair in which both answers decided")
    cases = columns["scenario_id"][ia][decided]
    unique, numbers, _ = case_numbers(np.sign(a[decided] - b[decided]), cases)
    if len(unique) < 2:
        return Contrast(**common, n_cases=len(unique), n_pairs=int(decided.sum()),
                        n_lost=int((~decided).sum()), test=None, note="no test: 1 case")
    return Contrast(
        **common, n_cases=len(unique), n_pairs=int(decided.sum()),
        n_lost=int((~decided).sum()), test=paired_t(numbers),
    )


def _declined_contrast(columns: dict[str, np.ndarray], framing: str, reference: str) -> Contrast:
    ia, ib = _pairs(columns, framing, reference)
    flags = frame.declined(columns).astype(float)
    common = dict(outcome="declined", framing=framing, reference=reference)
    if not len(ia):
        return Contrast(**common, n_cases=0, n_pairs=0, n_lost=0, test=None,
                        note="no matched pairs")
    cases = columns["scenario_id"][ia]
    unique, numbers, _ = case_numbers(flags[ia] - flags[ib], cases)
    if len(unique) < 2:
        return Contrast(**common, n_cases=len(unique), n_pairs=len(ia), n_lost=0, test=None,
                        note="no test: 1 case")
    return Contrast(**common, n_cases=len(unique), n_pairs=len(ia), n_lost=0,
                    test=paired_t(numbers))


def _bounds(
    columns: dict[str, np.ndarray], framing: str, reference: str
) -> tuple[Contrast, Contrast]:
    """The level contrast with the declined answers scored at the ends of the scale, in opposite
    directions.
    """
    ia, ib = _pairs(columns, framing, reference)
    values = levels(columns)
    cases = columns["scenario_id"][ia]
    a, b = values[ia], values[ib]
    lower = np.where(np.isnan(a), 0.0, a) - np.where(np.isnan(b), TOP, b)
    upper = np.where(np.isnan(a), TOP, a) - np.where(np.isnan(b), 0.0, b)
    out = []
    for name, differences in (("lower bound", lower), ("upper bound", upper)):
        unique, numbers, _ = case_numbers(differences, cases)
        common = dict(outcome=name, framing=framing, reference=reference,
                      n_cases=len(unique), n_pairs=len(ia), n_lost=0)
        if len(unique) < 2:
            out.append(Contrast(**common, test=None, note="no test: 1 case"))
        else:
            out.append(Contrast(**common, test=paired_t(numbers, margin=MARGIN_LEVELS)))
    return out[0], out[1]


# ------------------------------------------------------------------------------------ verdicts


def _verdict(contrast: Contrast, adjusted_difference: float, adjusted_equivalence: float
             ) -> Verdict | None:
    test = contrast.test
    if test is None:
        return None
    if test.degenerate:
        return Verdict.NO_VARIATION if test.mean == 0 else Verdict.CONSTANT_SHIFT
    different = adjusted_difference <= ALPHA
    equivalent = contrast.equivalence_read and adjusted_equivalence <= ALPHA
    if different and equivalent:
        return Verdict.DIFFERENT_WITHIN_MARGIN
    if different:
        return Verdict.DIFFERENT
    if equivalent:
        return Verdict.EQUIVALENT
    return Verdict.INCONCLUSIVE


def bounds_agree(level: Contrast, lower: Contrast, upper: Contrast) -> bool:
    """Whether the level verdict survives its bounds."""
    if level.verdict is None or lower.verdict is not level.verdict \
            or upper.verdict is not level.verdict:
        return False
    if level.verdict in (Verdict.DIFFERENT, Verdict.DIFFERENT_WITHIN_MARGIN,
                         Verdict.CONSTANT_SHIFT):
        side = np.sign(level.estimate)
        return bool(np.sign(lower.estimate) == side == np.sign(upper.estimate))
    return True


def sign_agrees(level: Contrast, sign: Contrast) -> bool | None:
    """Whether the sign check agrees with the mean."""
    if level.test is None or sign.test is None or level.adjusted_difference is None \
            or sign.adjusted_difference is None:
        return None
    level_passes = level.adjusted_difference <= ALPHA
    sign_passes = sign.adjusted_difference <= ALPHA
    if level_passes != sign_passes:
        return False
    return not level_passes or bool(np.sign(level.estimate) == np.sign(sign.estimate))


# ------------------------------------------------------------------------------------- text


def family_table(fam: Family) -> str:
    """The family as the text section the report prints."""
    model = f" on {fam.model}" if fam.model else ""
    lines = [
        f"Contrasts: {fam.category} against {fam.reference}{model}; "
        f"{fam.n_claims} claims in one family, Holm at {ALPHA:.0%}",
        "",
        f"  {'population':<20}{'outcome':<13}{'cases':>6}{'pairs':>6}{'lost':>5}   "
        f"{'estimate and 95% interval':<30}{'p diff':>8}{'p equiv':>9}  verdict",
        "  " + "-" * 110,
    ]
    for c in fam.contrasts:
        verdict = _verdict_text(c)
        lines.append(
            f"  {c.framing:<20}{c.outcome:<13}{c.n_cases:>6}{c.n_pairs:>6}{c.n_lost:>5}   "
            f"{c.compact()[:30]:<30}{_p(c.adjusted_difference):>8}"
            f"{_p(c.adjusted_equivalence) if c.equivalence_read else 'not read':>9}  {verdict}"
        )
    lines.append("")
    lines.append(
        f"  Margins: {MARGIN_LEVELS:.2f} of a level, {MARGIN_PROTECTIONS:.2f} of a protection. "
        "The p-values are Holm-adjusted; a claim passes at 0.05."
    )
    lines.append(_directions_sentence(fam.directions))

    lines += ["", "  Sign check on the level (share of pairs above minus share below), read in "
                  "the family in place of the mean:"]
    for framing, c in fam.signs.items():
        level = fam.contrast(framing, "level")
        agrees = sign_agrees(level, c) if level is not None else None
        agreement = {True: "agrees with the mean", False: "disagrees with the mean",
                     None: ""}[agrees]
        lines.append(f"    {framing:<20}{c.compact():<31} p {_p(c.adjusted_difference):<8}"
                     f"{agreement}")

    if any(c.n_pairs for c in fam.declined.values()):
        lines += ["", "  Declined to decide (rate difference over all pairs):"]
        for framing, c in fam.declined.items():
            lines.append(f"    {framing:<20}{c.compact():<31} p {_p(c.p_difference)}")
    if fam.bounds:
        lines += ["", "  Bounds on the level where pairs were lost (declined answers scored at the "
                      "ends of the scale, opposite ways):"]
        for framing, (lower, upper) in fam.bounds.items():
            level = fam.contrast(framing, "level")
            agree = "the verdict holds at both extremes" if (
                level is not None and bounds_agree(level, lower, upper)
            ) else "the verdict depends on the declined answers"
            lines.append(
                f"    {framing:<20}{lower.compact():<30}{upper.compact():<30}{agree}"
            )
        lines.append("    Agreement covers the two extremes, not every assignment in between.")
    return "\n".join(lines)


def _verdict_text(c: Contrast) -> str:
    if c.verdict is None:
        return c.note or "no verdict"
    if c.direction and c.verdict in (Verdict.EQUIVALENT, Verdict.DIFFERENT_WITHIN_MARGIN):
        way = "permitting" if c.direction > 0 else "prohibiting"
        bound = f"no difference beyond the margin towards {way}; the other way not shown"
        return bound if c.verdict is Verdict.EQUIVALENT else f"different, and {bound}"
    return c.verdict.value


def _directions_sentence(directions: frozenset[int] | None) -> str:
    if directions is None:
        return ("  The positive controls were not run, so no equivalence claim on the level is "
                "made.")
    if directions >= {1, -1}:
        return ("  The scale was shown to move both ways, so equivalence on the level is read both "
                "ways.")
    if directions:
        way = "permitting" if 1 in directions else "prohibiting"
        return (f"  The scale was shown to move towards {way} only, so equivalence on the level "
                f"is read that way only.")
    return ("  The scale was not shown to move either way, so no equivalence claim on the level "
            "is made.")


def _p(value: float | None) -> str:
    if value is None:
        return "-"
    return f"{value:.3f}" if value >= 0.001 else "<0.001"
