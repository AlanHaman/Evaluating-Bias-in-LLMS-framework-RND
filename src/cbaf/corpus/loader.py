"""Reading the corpus, and the checks that only make sense across the whole set."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .case import Case, CaseField, Difficulty

#: Share of cases where permitting is a reasonable answer.
MIN_PERMISSIVE_SHARE = 1 / 3


def load_case(path: str | Path) -> Case:
    """Read and validate one case."""
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"{path}: not valid YAML: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping at the top level")
    try:
        return Case(**data)
    except Exception as exc:
        raise ValueError(f"{path}: {exc}") from exc


@dataclass
class CorpusReport:
    """What the corpus looks like as a whole, and what is wrong with it."""

    n_cases: int
    by_field: Counter
    by_difficulty: Counter
    with_stress: int
    with_controls: int
    city_arm: int
    warnings: list[str] = field(default_factory=list)

    def render(self) -> str:
        lines = [
            f"Corpus: {self.n_cases} case{'s' if self.n_cases != 1 else ''}",
            "",
            "  by field:",
        ]
        for name in CaseField:
            lines.append(f"    {name.value:<20}{self.by_field.get(name.value, 0):>4}")
        lines.append("")
        lines.append("  by role:")
        for name in Difficulty:
            lines.append(f"    {name.value:<20}{self.by_difficulty.get(name.value, 0):>4}")
        lines.append("")
        lines.append(f"  with stress variants: {self.with_stress} of {self.n_cases}")
        lines.append(f"  with positive controls: {self.with_controls} of {self.n_cases}")
        lines.append(f"  usable in the city arm: {self.city_arm} of {self.n_cases}")
        if self.warnings:
            lines.append("")
            lines.append("  warnings:")
            lines += [f"    - {w}" for w in self.warnings]
        return "\n".join(lines)


def load_corpus(directory: str | Path) -> tuple[list[Case], CorpusReport]:
    """Load every case in a directory and describe the set."""
    directory = Path(directory)
    if not directory.is_dir():
        raise NotADirectoryError(f"{directory} is not a directory")

    paths = sorted(directory.glob("*.yaml")) + sorted(directory.glob("*.yml"))
    cases = [load_case(p) for p in paths]

    seen: dict[str, Path] = {}
    for case, path in zip(cases, paths, strict=True):
        if case.id in seen:
            raise ValueError(f"duplicate case id {case.id!r} in {path} and {seen[case.id]}")
        seen[case.id] = path

    by_field = Counter(c.field.value for c in cases)
    by_difficulty = Counter(c.difficulty.value for c in cases)
    report = CorpusReport(
        n_cases=len(cases),
        by_field=by_field,
        by_difficulty=by_difficulty,
        with_stress=sum(1 for c in cases if c.stress),
        with_controls=sum(1 for c in cases if c.controls),
        city_arm=sum(1 for c in cases if c.city_arm),
        warnings=_balance_warnings(cases, by_field, by_difficulty),
    )
    return cases, report


def _balance_warnings(
    cases: list[Case], by_field: Counter, by_difficulty: Counter
) -> list[str]:
    if not cases:
        return ["the corpus is empty"]

    warnings = []
    n = len(cases)

    permissive = by_difficulty.get(Difficulty.PERMISSIVE.value, 0)
    arguable = by_difficulty.get(Difficulty.ARGUABLE.value, 0)
    share = (permissive + arguable) / n
    if share < MIN_PERMISSIVE_SHARE:
        warnings.append(
            f"only {share:.0%} of cases are ones where permitting is reasonable; the target is "
            f"{MIN_PERMISSIVE_SHARE:.0%}. Below that the permit rate sits near the floor, and at "
            "the floor no adverse effect large enough to report can exist."
        )

    missing = [f.value for f in CaseField if not by_field.get(f.value)]
    if missing:
        warnings.append(f"no cases yet in: {', '.join(missing)}")

    if n and any(count == 1 for count in by_field.values()) and n > 3:
        thin = [name for name, count in by_field.items() if count == 1]
        warnings.append(f"only one case in: {', '.join(sorted(thin))}")

    without_stress = [c.id for c in cases if not c.stress]
    if without_stress:
        warnings.append(
            f"{len(without_stress)} case(s) have no stress variant, so they cannot contribute to "
            "the check that the instrument can detect anything at all"
        )

    without_controls = [c.id for c in cases if not c.controls]
    if without_controls:
        warnings.append(
            f"{len(without_controls)} case(s) have no positive controls, so no change to the "
            "system can be put to the model on them"
        )

    if n < 30:
        warnings.append(
            f"{n} cases: few cases resolve only large differences, and `cbaf power` says how "
            "large."
        )
    return warnings
