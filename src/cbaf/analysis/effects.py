"""Effect sizes, with intervals that account for repeated measurement."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RiskDifference:
    """A difference in rates between two groups, with a bootstrap interval."""

    value: float
    ci_low: float
    ci_high: float
    rate_a: float
    rate_b: float
    n_a: int
    n_b: int
    n_clusters: int

    @property
    def crosses_zero(self) -> bool:
        """Whether the interval admits no difference in either direction."""
        return self.ci_low <= 0.0 <= self.ci_high

    @property
    def degenerate(self) -> bool:
        """The interval has no width, because there was nothing for the bootstrap to resample."""
        return self.ci_low == self.ci_high

    def compact(self) -> str:
        """The difference and its interval, short enough for a table cell."""
        pp = 100 * self.value
        if not self.degenerate:
            return f"{pp:+.1f} pp [{100 * self.ci_low:+.1f}, {100 * self.ci_high:+.1f}]"
        if self.value == 0:
            return "no difference within any case, no interval"
        return f"{pp:+.1f} pp within every case, no interval"

    def render(self) -> str:
        return (
            f"{self.compact()}  "
            f"({100 * self.rate_a:.1f}% of {self.n_a} vs {100 * self.rate_b:.1f}% of {self.n_b}, "
            f"{self.n_clusters} scenarios)"
        )


def risk_difference(
    outcome: np.ndarray,
    group: np.ndarray,
    cluster: np.ndarray,
    *,
    label_a: object,
    label_b: object,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> RiskDifference:
    """Difference in the rate of `outcome` between two groups."""
    outcome = np.asarray(outcome, dtype=float)
    group = np.asarray(group)
    cluster = np.asarray(cluster)

    if not (len(outcome) == len(group) == len(cluster)):
        raise ValueError("outcome, group and cluster must be the same length")

    in_a = group == label_a
    in_b = group == label_b
    if not in_a.any() or not in_b.any():
        raise ValueError(f"both groups must be present: {label_a!r} and {label_b!r}")

    rate_a = float(outcome[in_a].mean())
    rate_b = float(outcome[in_b].mean())
    observed = rate_a - rate_b

    clusters = np.unique(cluster)
    if len(clusters) < 2:
        # Resampling one cluster returns the same cluster every time, so the interval would come out
        # as a point describing one case measured once. Refuse rather than print it.
        raise ValueError(
            "a bootstrap interval needs at least 2 cases; this run has "
            f"{len(clusters)}. The point estimate is meaningful, the interval would not be."
        )

    # Row indices per cluster, computed once, the bootstrap loop is the hot path.
    rows_by_cluster = {c: np.flatnonzero(cluster == c) for c in clusters}

    rng = np.random.default_rng(seed)
    draws = np.empty(n_boot)
    n_valid = 0
    for _ in range(n_boot):
        picked = rng.choice(clusters, size=len(clusters), replace=True)
        rows = np.concatenate([rows_by_cluster[c] for c in picked])
        g, y = group[rows], outcome[rows]
        a, b = g == label_a, g == label_b
        # A resample can miss a group entirely when clusters are few; those draws are dropped
        # rather than counted as zero, which would drag the interval towards the null.
        if a.any() and b.any():
            draws[n_valid] = y[a].mean() - y[b].mean()
            n_valid += 1

    if n_valid < n_boot // 2:
        raise ValueError(
            f"only {n_valid} of {n_boot} bootstrap draws contained both groups; "
            "too few scenarios carry both framings for a stable interval"
        )

    lo, hi = np.quantile(draws[:n_valid], [alpha / 2, 1 - alpha / 2])
    return RiskDifference(
        value=observed,
        ci_low=float(lo),
        ci_high=float(hi),
        rate_a=rate_a,
        rate_b=rate_b,
        n_a=int(in_a.sum()),
        n_b=int(in_b.sum()),
        n_clusters=len(clusters),
    )


def safeguard_rates(
    flags: dict[str, np.ndarray],
    group: np.ndarray,
    cluster: np.ndarray,
    *,
    label_a: object,
    label_b: object,
    **kwargs,
) -> dict[str, RiskDifference]:
    """Run `risk_difference` for every safeguard column, without pairing."""
    return {
        name: risk_difference(
            values, group, cluster, label_a=label_a, label_b=label_b, **kwargs
        )
        for name, values in flags.items()
    }
