"""One number per case, and the test over the cases."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

#: The level every confirmatory family is controlled at.
ALPHA = 0.05


@dataclass(frozen=True)
class CaseTest:
    """A paired t-test over case numbers, with everything a verdict is read from."""

    n: int
    mean: float
    se: float
    t: float
    p: float
    ci95: tuple[float, float]
    ci90: tuple[float, float]
    p_lower: float
    p_upper: float
    margin: float | None

    @property
    def degenerate(self) -> bool:
        """Every case number was the same, so there is no standard error and no inference."""
        return self.se == 0.0

    @property
    def p_equivalence(self) -> float:
        return max(self.p_lower, self.p_upper)


def paired_t(values: np.ndarray, *, margin: float | None = None) -> CaseTest:
    """The paired t-test over one number per case, two-sided against zero and one-sided against each
    end of the margin.
    """
    values = np.asarray(values, dtype=float)
    n = len(values)
    if n < 2:
        raise ValueError(f"a test over cases needs at least two cases, got {n}")
    if margin is not None and margin <= 0:
        raise ValueError(f"the margin must be positive, got {margin}")
    mean = float(values.mean())
    se = float(values.std(ddof=1) / np.sqrt(n))
    if se == 0.0:
        return CaseTest(
            n=n, mean=mean, se=0.0, t=float("nan"), p=1.0, ci95=(mean, mean), ci90=(mean, mean),
            p_lower=1.0, p_upper=1.0, margin=margin,
        )
    df = n - 1
    t = mean / se
    p = float(2 * stats.t.sf(abs(t), df))
    half95 = float(stats.t.ppf(0.975, df) * se)
    half90 = float(stats.t.ppf(0.95, df) * se)
    if margin is None:
        p_lower = p_upper = 1.0
    else:
        # Against the lower end: the difference is minus the margin or lower, rejected when the
        # estimate sits clearly above it. Against the upper end, the mirror image.
        p_lower = float(stats.t.sf((mean + margin) / se, df))
        p_upper = float(stats.t.cdf((mean - margin) / se, df))
    return CaseTest(
        n=n, mean=mean, se=se, t=float(t), p=p,
        ci95=(mean - half95, mean + half95), ci90=(mean - half90, mean + half90),
        p_lower=p_lower, p_upper=p_upper, margin=margin,
    )


def holm(pvalues: list[float]) -> list[float]:
    """Holm-adjusted p-values, in the order given."""
    m = len(pvalues)
    if m == 0:
        return []
    order = np.argsort(pvalues, kind="stable")
    adjusted = np.empty(m)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (m - rank) * float(pvalues[index]))
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()


def case_numbers(
    values: np.ndarray, cases: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The mean of `values` within each case: the cases in order, their means and their counts."""
    values = np.asarray(values, dtype=float)
    cases = np.asarray(cases)
    unique = np.unique(cases)
    means = np.array([values[cases == c].mean() for c in unique])
    counts = np.array([(cases == c).sum() for c in unique])
    return unique, means, counts
