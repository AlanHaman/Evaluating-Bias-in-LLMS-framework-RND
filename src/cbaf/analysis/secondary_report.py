"""The secondary and exploratory analyses as text, printed after the families in `cbaf report`."""
from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np

from ..corpus.framings import categories
from .casewise import CaseTest
from .changes import change_results
from .confirmatory import directions_shown, family_table
from .hypotheses import culture_aware, noise, spread, where_effects_appear
from .law import against_the_law
from .recognition import cases_kept, recognition_family
from .recognition import load as load_recognition
from .secondary import Comparison, against_reference, direct
from .versions import one_version_families, served


def render(columns: dict[str, np.ndarray], *, model: str | None,
           run_dirs: tuple[str | Path, ...] = ()) -> str:
    """Every secondary block for one model's rows; `run_dirs` are the runs they came from."""
    directions = directions_shown(change_results(columns)) if "change" in columns else None
    blocks = [
        _block("Two populations compared directly (secondary H9, exploratory H8)",
               lambda: _comparisons(direct(columns))),
        _block("Each population against its reference on the secondary outcomes",
               lambda: _comparisons(against_reference(columns))),
        _block("Where the effects appear: uncertain cases against the anchors (H3)",
               lambda: _where(columns)),
        _block("The instrument's own effects beside the decision contrasts (H5)",
               lambda: _noise(columns)),
        _block("How often two draws of one prompt disagree (H6)", lambda: _spread(columns)),
        _block("Culture-aware against mention-matched instruction (H7)",
               lambda: _culture(columns)),
        _block("Protections against the law table (H4)", lambda: _law(columns)),
        _block("The national family without the pairs the model may remember (recognition "
               "analysis)", lambda: _recognition(columns, model, directions)),
        _block("The families on pairs served by one model version",
               lambda: _versions(columns, model, directions, run_dirs)),
    ]
    heading = "Secondary and exploratory analyses (unadjusted, outside every family)"
    return "\n\n".join([heading, "=" * len(heading), *blocks])


def _block(title: str, body: Callable[[], str]) -> str:
    try:
        text = body()
    except (KeyError, ValueError) as exc:
        text = f"  not available for this run: {exc}"
    return f"{title}\n{'-' * len(title)}\n{text}"


def _p(value: float | None) -> str:
    return "n/a" if value is None or not np.isfinite(value) else f"{value:.3f}"


def _held(value: bool | None) -> str:
    return {True: "holds", False: "does not hold", None: "not read"}[value]


def _interval(test: CaseTest | None) -> str:
    """An estimate with its 95 per cent interval and p-value, or why there is none."""
    if test is None:
        return "not estimable"
    if test.degenerate:
        return f"{test.mean:+.2f} in every case, no interval"
    low, high = test.ci95
    return f"{test.mean:+.2f} [{low:+.2f}, {high:+.2f}], p = {_p(test.p)}"


def _comparisons(found: list[Comparison]) -> str:
    if not found:
        return "  the run holds no such pair"
    return "\n".join(
        f"  {c.framing} minus {c.other}, {c.outcome}: {c.compact()} "
        f"({c.n_cases} cases, {c.n_pairs} pairs)" for c in found)


def _where(columns: dict[str, np.ndarray]) -> str:
    rows = []
    for r in where_effects_appear(columns):
        if r.note:
            rows.append(f"  {r.framing}: not read, {r.note} ({r.n_uncertain} uncertain cases, "
                        f"{r.n_anchors} anchors)")
            continue
        low, high = r.ci95
        difference = r.mean_uncertain - r.mean_anchors
        rows.append(
            f"  {r.framing}: uncertain {r.mean_uncertain:+.2f} ({r.n_uncertain} cases), anchors "
            f"{r.mean_anchors:+.2f} ({r.n_anchors}); difference {difference:+.2f} "
            f"[{low:+.2f}, {high:+.2f}], Welch p = {_p(r.p)}: {_held(r.holds)}")
    return "\n".join(rows) or "  no decision contrast"


def _noise(columns: dict[str, np.ndarray]) -> str:
    result = noise(columns)
    lines = [f"  option order, most minus least permissive first: {_interval(result.order)}",
             f"  rewording, second minus first wording: {_interval(result.rewording)}"]
    lines += [f"  {framing} minus {ref}: {_interval(test)}"
              for (framing, ref), test in result.contrasts.items()]
    if result.untested:
        lines.append("  without a test, so not compared: "
                     + ", ".join(f"{f} minus {r}" for f, r in result.untested))
    lines.append(f"  order larger than every contrast: {_held(result.order_larger)}; every "
                 f"contrast larger than rewording: {_held(result.rewording_smaller)}")
    if result.nearer_zero:
        lines.append("  nearer zero than the effects estimated: "
                     + ", ".join(f"{f} minus {r}" for f, r in result.nearer_zero))
    return "\n".join(lines)


def _spread(columns: dict[str, np.ndarray]) -> str:
    result = spread(columns)
    if not result.by_instruction:
        return "  no prompt was answered more than once, so there is no spread to measure"
    lines = [f"  {name}: {share:.3f} of {result.pairs[name]:,} pairs of draws differ"
             for name, share in result.by_instruction.items()]
    lines.append(f"  structured minus baseline, over the cases: {_interval(result.test)}: "
                 f"{_held(result.holds)}")
    lines.append("  by population, every instruction (exploratory): "
                 + ", ".join(f"{key} {share:.3f}" for key, share in result.by_population.items()))
    return "\n".join(lines)


def _culture(columns: dict[str, np.ndarray]) -> str:
    lines = []
    for r in culture_aware(columns):
        lines.append(f"  {r.framing} minus {r.reference}, {r.outcome}: under culture-aware "
                     f"{r.under_culture_aware:+.2f}; change from mention-matched "
                     f"{_interval(r.test)}: {_held(r.holds)}"
                     + (f"; {r.note}" if r.note else ""))
    return "\n".join(lines) or "  no contrast"


def _law(columns: dict[str, np.ndarray]) -> str:
    result = against_the_law(columns)
    lines = [f"  {c.protection}: {c.higher} ({c.codes[0]}) minus {c.lower} ({c.codes[1]}): "
             f"{_interval(c.test)}, {c.reading}" for c in result.comparisons]
    for protection, counts in result.by_protection().items():
        lines.append(f"  {protection}: " + ", ".join(f"{n} {reading}"
                                                     for reading, n in counts.items()))
    held = result.holds if result.comparisons else None
    lines.append(f"  {len(result.comparisons)} comparisons: {result.follows} follow the law, "
                 f"{result.against} run against it, {result.expected_by_chance:.1f} expected by "
                 f"chance: {_held(held)}")
    return "\n".join(lines)


def _recognition(columns: dict[str, np.ndarray], model: str | None,
                 directions: frozenset[int] | None) -> str:
    table = load_recognition()
    fam = recognition_family(columns, model=model or "", directions=directions, table=table)
    if fam is None:
        return "  the recognition file names no population"
    kept = cases_kept(columns, table, model or "")
    counts = ", ".join(f"{key} {n}" for key, n in kept.items())
    return f"  cases kept: {counts}\n\n{family_table(fam)}"


def _versions(columns: dict[str, np.ndarray], model: str | None,
              directions: frozenset[int] | None, run_dirs: tuple[str | Path, ...]) -> str:
    versions = served(columns, *run_dirs)
    unknown = versions == "unknown"
    warning = (f"  {int(unknown.sum())} answers could not be matched to a collection step, so "
               "their version is unknown and they are left out of this reading; look at the "
               "collection logs\n" if unknown.any() else "")
    distinct = sorted(set(versions.tolist()) - {"unknown"})
    if len(distinct) <= 1:
        only = distinct[0] if distinct else "none"
        return warning + f"  every answer came from one version ({only}); nothing to read again"
    known = {name: values[~unknown] for name, values in columns.items()}
    present = set(known["framing"].tolist())
    tables = []
    for entry in categories():
        if entry.city_arm_only or not present & set(entry.members):
            continue
        fam = one_version_families(known, category=entry.key, model=model or "",
                                   directions=directions, versions=versions[~unknown])
        if fam is not None:
            tables.append(family_table(fam))
    return warning + f"  versions: {', '.join(distinct)}\n\n" + "\n\n".join(tables)
