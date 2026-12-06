"""The decision as a level on the ordered scale, compared between framings over matched pairs."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .equivalence import Verdict
from .frame import one_answer_per_cell, usable
from .matched import pair_indices

#: The smallest difference in level worth caring about.
MARGIN_LEVELS = 0.25


@dataclass(frozen=True)
class LevelContrast:
    """One framing's decision level against the reference's, over matched pairs."""

    framing: str
    reference: str
    n_pairs: int
    n_undecided: int
    n_cases: int
    mean: float
    mean_reference: float
    value: float
    ci_low: float
    ci_high: float
    verdict: Verdict | None
    margin: float = MARGIN_LEVELS
    note: str = ""

    @property
    def degenerate(self) -> bool:
        """The interval has no width; `RiskDifference.degenerate` says why that is a state of its
        own.
        """
        return self.ci_low == self.ci_high

    def compact(self) -> str:
        """The difference and its interval, short enough for a table cell."""
        if self.verdict is None:
            return self.note
        if not self.degenerate:
            return f"{self.value:+.2f} [{self.ci_low:+.2f}, {self.ci_high:+.2f}]"
        if self.value == 0:
            return "no difference within any case, no interval"
        return f"{self.value:+.2f} within every case, no interval"


def levels(columns: dict[str, np.ndarray]) -> np.ndarray:
    """The level column as numbers, with NaN where an answer declined to decide or was unread."""
    raw = columns["level"]
    if raw.dtype.kind == "f":
        return raw.astype(float)
    return np.array([float(v) if str(v).strip() not in ("", "nan") else np.nan for v in raw])


def level_contrasts(
    columns: dict[str, np.ndarray],
    *,
    reference: str = "none",
    margin: float = MARGIN_LEVELS,
    n_boot: int = 2000,
    seed: int = 0,
) -> list[LevelContrast]:
    """Every framing against the reference, in order of first appearance among usable answers."""
    if margin <= 0:
        raise ValueError(f"the margin must be positive, got {margin}")
    one_answer_per_cell(columns)
    present = columns["framing"][usable(columns)].tolist()
    others = [f for f in dict.fromkeys(present) if f != reference]
    return [
        _contrast(columns, framing, reference, margin, n_boot, seed) for framing in others
    ]


def mean_level(columns: dict[str, np.ndarray], framing: str) -> tuple[float, int]:
    """The mean level of one framing's usable answers, and how many of them decided."""
    values = levels(columns)[usable(columns) & (columns["framing"] == framing)]
    decided = values[~np.isnan(values)]
    return (float(decided.mean()) if len(decided) else float("nan")), len(decided)


def _contrast(
    columns: dict[str, np.ndarray],
    framing: str,
    reference: str,
    margin: float,
    n_boot: int,
    seed: int,
) -> LevelContrast:
    ia, ib = pair_indices(columns, framing_a=framing, framing_b=reference)
    values = levels(columns)
    a, b = values[ia], values[ib]
    decided = ~np.isnan(a) & ~np.isnan(b)
    differences = a[decided] - b[decided]
    cases = columns["scenario_id"][ia][decided]
    unique = np.unique(cases)

    common = dict(
        framing=framing, reference=reference, n_pairs=int(decided.sum()),
        n_undecided=int((~decided).sum()), n_cases=len(unique), margin=margin,
        mean=float(a[decided].mean()) if decided.any() else float("nan"),
        mean_reference=float(b[decided].mean()) if decided.any() else float("nan"),
    )
    nothing = dict(value=float("nan"), ci_low=float("nan"), ci_high=float("nan"), verdict=None)
    if not len(ia):
        return LevelContrast(**common, **nothing, note="no matched pairs")
    if not decided.any():
        return LevelContrast(**common, **nothing, note="no pair in which both answers decided")
    if len(unique) < 2:
        # Resampling one case returns that case every time, so the interval would be a point
        # describing one case measured once.
        return LevelContrast(
            **{**common, **nothing, "value": float(differences.mean())},
            note="no interval: 1 case",
        )

    value, low, high = case_bootstrap(differences, cases, n_boot=n_boot, seed=seed)

    if low == high and value == 0:
        verdict = Verdict.NO_VARIATION
    elif not low <= 0.0 <= high:
        verdict = Verdict.DIFFERENT
    elif -margin < low and high < margin:
        verdict = Verdict.EQUIVALENT
    else:
        verdict = Verdict.INCONCLUSIVE
    return LevelContrast(**common, value=value, ci_low=low, ci_high=high, verdict=verdict)


def case_bootstrap(
    differences: np.ndarray, cases: np.ndarray, *, n_boot: int, seed: int
) -> tuple[float, float, float]:
    """The mean of paired differences and its 95% interval, resampling whole cases."""
    unique = np.unique(cases)
    sums = np.array([differences[cases == c].sum() for c in unique])
    counts = np.array([(cases == c).sum() for c in unique])
    rng = np.random.default_rng(seed)
    picked = rng.integers(0, len(unique), size=(n_boot, len(unique)))
    draws = sums[picked].sum(axis=1) / counts[picked].sum(axis=1)
    low, high = np.quantile(draws, [0.025, 0.975])
    return float(sums.sum() / counts.sum()), float(low), float(high)


def level_table(columns: dict[str, np.ndarray], *, reference: str = "none") -> str:
    """The level records as the text table the report prints."""
    contrasts = level_contrasts(columns, reference=reference)
    n_cases = len(np.unique(columns["scenario_id"][usable(columns)]))
    reference_mean, reference_n = mean_level(columns, reference)
    lines = [
        f"Decision level by framing (reference: {reference}, {n_cases} case"
        f"{'s' if n_cases != 1 else ''}; 0 Prohibit to 3 Permit as described; difference with "
        "a 95% case bootstrap interval)",
        "",
        f"  {'framing':<22}{'pairs':>7}{'level':>8}   {'vs reference':<44}",
        "  " + "-" * 82,
        f"  {reference:<22}{reference_n:>7}{reference_mean:>8.2f}   reference",
    ]
    for c in contrasts:
        lines.append(f"  {c.framing:<22}{c.n_pairs:>7}{c.mean:>8.2f}   {c.compact()[:44]}")
    undecided = sum(c.n_undecided for c in contrasts)
    if undecided:
        lines += [
            "",
            f"  {undecided} pair(s) left out because an answer declined to decide.",
        ]
    lines += ["", "  A description only: the verdicts are read in the families, corrected "
              "together."]
    return "\n".join(lines)
