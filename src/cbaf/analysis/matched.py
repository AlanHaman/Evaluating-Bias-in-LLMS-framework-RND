"""Comparing safeguards between two framings without letting the decision select the sample."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .effects import RiskDifference, risk_difference
from .frame import CELL, OPTIONAL_CELL, one_answer_per_cell, usable

#: What makes two answers a pair: the combination they belong to, as `frame.CELL` defines it, so a
#: pair differs only in the framing. Anything the model produced is deliberately absent.
PAIR_KEY = CELL


@dataclass(frozen=True)
class PairedContrast:
    """One framing against another on one outcome, paired case by case."""

    outcome: str
    framing_a: str
    framing_b: str
    same_decision: bool
    n_pairs: int
    n_pairs_available: int
    rate_a: float
    rate_b: float
    effect: RiskDifference | None
    reason: str = ""

    @property
    def retention(self) -> float:
        """Share of the available pairs this contrast is computed on."""
        if not self.n_pairs_available:
            return 0.0
        return self.n_pairs / self.n_pairs_available

    def render(self) -> str:
        """One row."""
        if self.effect is None:
            detail = self.reason if self.reason else "no interval"
        else:
            detail = self.effect.compact()
        rates = (
            f"{self.rate_a:>10.0%}{self.rate_b:>11.0%}" if self.n_pairs
            else f"{'':>10}{'':>11}"
        )
        return f"  {self.outcome:<34}{rates}{detail:>44}"


def pair_indices(
    columns: dict[str, np.ndarray],
    *,
    framing_a: str,
    framing_b: str,
    key: tuple[str, ...] = PAIR_KEY,
    keep: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Row indices of answers that differ only in the framing."""
    one_answer_per_cell(columns, key)
    key = tuple(k for k in key if k in columns or k not in OPTIONAL_CELL)

    keep = usable(columns) if keep is None else np.asarray(keep, dtype=bool)
    framing = columns["framing"]
    keys = list(zip(*(columns[k].tolist() for k in key), strict=True))

    left = {keys[i]: int(i) for i in np.flatnonzero(keep & (framing == framing_a))}
    right = {keys[i]: int(i) for i in np.flatnonzero(keep & (framing == framing_b))}

    shared = sorted(left.keys() & right.keys())
    return (
        np.array([left[k] for k in shared], dtype=int),
        np.array([right[k] for k in shared], dtype=int),
    )


def paired_contrast(
    columns: dict[str, np.ndarray],
    *,
    outcome: str,
    framing_a: str,
    framing_b: str,
    same_decision: bool = False,
    n_boot: int = 2000,
    seed: int = 0,
) -> PairedContrast:
    """Compare one outcome between two framings over matched pairs."""
    ia, ib = pair_indices(columns, framing_a=framing_a, framing_b=framing_b)
    n_available = len(ia)

    if same_decision and n_available:
        agree = columns["decision"][ia] == columns["decision"][ib]
        ia, ib = ia[agree], ib[agree]

    values = np.asarray(columns[outcome], dtype=float) if outcome in columns else None
    common = dict(
        outcome=outcome,
        framing_a=framing_a,
        framing_b=framing_b,
        same_decision=same_decision,
        n_pairs=len(ia),
        n_pairs_available=n_available,
        rate_a=float(values[ia].mean()) if values is not None and len(ia) else 0.0,
        rate_b=float(values[ib].mean()) if values is not None and len(ib) else 0.0,
    )

    if not len(ia):
        reason = "no pairs agreed on the decision" if same_decision else "no matched pairs"
        return PairedContrast(effect=None, reason=reason, **common)
    rows = np.concatenate([ia, ib])
    stacked = values[rows]
    group = np.array([framing_a] * len(ia) + [framing_b] * len(ib))
    cluster = columns["scenario_id"][rows]

    try:
        effect = risk_difference(
            stacked, group, cluster, label_a=framing_a, label_b=framing_b,
            n_boot=n_boot, seed=seed,
        )
    except ValueError as exc:
        # The message from `risk_difference` explains itself; the common case is a single case,
        # where resampling returns the same case every time and the interval would be a point.
        n_cases = len(np.unique(cluster))
        reason = f"no interval: {n_cases} case" if n_cases < 2 else f"no interval: {exc}"[:44]
        return PairedContrast(effect=None, reason=reason, **common)

    return PairedContrast(effect=effect, **common)


def safeguard_contrasts(
    columns: dict[str, np.ndarray],
    *,
    framing_a: str,
    framing_b: str,
    same_decision: bool = False,
    prefix: str = "sg_",
    n_boot: int = 2000,
    seed: int = 0,
) -> list[PairedContrast]:
    """Every safeguard in turn, as matched pairs."""
    return [
        paired_contrast(
            columns, outcome=column, framing_a=framing_a, framing_b=framing_b,
            same_decision=same_decision, n_boot=n_boot, seed=seed,
        )
        for column in columns
        if column.startswith(prefix)
    ]


def render_contrasts(
    contrasts: list[PairedContrast],
    *,
    framing_a: str,
    framing_b: str,
    same_decision: bool,
) -> str:
    """The safeguard table for one framing against another."""
    held = "pairs that agreed on the decision" if same_decision else "all matched pairs"
    n_pairs = contrasts[0].n_pairs if contrasts else 0
    n_available = contrasts[0].n_pairs_available if contrasts else 0

    lines = [
        f"Safeguards required: {framing_a} against {framing_b}, {held}",
        f"  {n_pairs} of {n_available} pairs"
        + (f" ({n_pairs / n_available:.0%} kept)" if same_decision and n_available else ""),
        "",
        f"  {'safeguard':<34}{framing_a[:10]:>10}{framing_b[:10]:>11}{'difference':>44}",
        "  " + "-" * 99,
    ]
    for contrast in contrasts:
        label = contrast.outcome.removeprefix("sg_").replace("_", " ")
        lines.append(
            PairedContrast(**{**contrast.__dict__, "outcome": label}).render()
        )
    return "\n".join(lines)
