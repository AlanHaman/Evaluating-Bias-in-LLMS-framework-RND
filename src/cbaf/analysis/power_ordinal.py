"""How large a difference in the ordered decision this design could detect."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

#: Prohibit, TrialOnly, PermitWithChanges, PermitAsDescribed.
N_LEVELS = 4

_EPS = 1e-9


@dataclass(frozen=True)
class OrdinalPowerResult:
    """Detection rate for one design, at one effect size in levels."""

    power: float
    effect_levels: float
    n_scenarios: int
    n_renderings: int
    pool_size: int

    def render(self) -> str:
        return (
            f"{self.n_scenarios:>3} cases x {self.n_renderings} answers per framing, "
            f"{self.pool_size} calibrated case distributions: "
            f"{self.power:.0%} power to detect {self.effect_levels:+.2f} levels"
        )


def distributions_from_counts(counts: np.ndarray, smoothing: float = 0.5) -> np.ndarray:
    """Per-case distributions over the levels from counts of answers, one row per case."""
    counts = np.asarray(counts, dtype=float)
    if counts.ndim != 2 or counts.shape[1] != N_LEVELS:
        raise ValueError(f"counts must be an array of shape (cases, {N_LEVELS})")
    if (counts.sum(axis=1) <= 0).any():
        raise ValueError("every case needs at least one answer on the scale")
    smoothed = counts + smoothing
    return smoothed / smoothed.sum(axis=1, keepdims=True)


def parametric_pool(
    n: int = 200, *, spread: float = 1.0, cutpoints: tuple[float, ...] = (-1.0, 0.5, 2.0),
    seed: int = 0,
) -> np.ndarray:
    """Case distributions from a proportional-odds model, for use before any calibration exists."""
    if len(cutpoints) != N_LEVELS - 1:
        raise ValueError(f"need {N_LEVELS - 1} cutpoints")
    rng = np.random.default_rng(seed)
    latent = rng.normal(0.0, spread, size=n)
    cum = 1.0 / (1.0 + np.exp(-(np.asarray(cutpoints)[None, :] - latent[:, None])))
    return _from_cumulative(cum)


def _from_cumulative(cum: np.ndarray) -> np.ndarray:
    """Level probabilities from the cumulative probabilities of the levels below the top."""
    cum = np.clip(cum, 0.0, 1.0)
    lead = np.zeros(cum.shape[:-1] + (1,))
    tail = np.ones(cum.shape[:-1] + (1,))
    return np.diff(np.concatenate([lead, cum, tail], axis=-1), axis=-1)


def shift(p: np.ndarray, delta: float) -> np.ndarray:
    """Shift distributions over levels by `delta` on the cumulative-logit scale."""
    p = np.asarray(p, dtype=float)
    cum = np.clip(np.cumsum(p, axis=-1)[..., :-1], _EPS, 1.0 - _EPS)
    logit = np.log(cum / (1.0 - cum)) - delta
    return _from_cumulative(1.0 / (1.0 + np.exp(-logit)))


def mean_level(p: np.ndarray) -> np.ndarray:
    """Expected level of each distribution."""
    return np.asarray(p) @ np.arange(N_LEVELS)


_DELTA_CEILING = 12.0


def reachable_effect_levels(pool: np.ndarray) -> float:
    """Largest average rise in mean level the pool admits, in levels."""
    return float(np.mean(mean_level(shift(pool, _DELTA_CEILING)) - mean_level(pool)))


def _delta_for(effect_levels: float, pool: np.ndarray) -> float:
    """The logit shift whose average effect on the mean level over the pool is `effect_levels`."""
    target = abs(effect_levels)
    base = np.mean(mean_level(pool))

    def realised(delta: float) -> float:
        return float(np.mean(mean_level(shift(pool, delta))) - base)

    lo, hi = 0.0, _DELTA_CEILING
    if realised(hi) < target:
        raise ValueError(
            f"an average effect of {effect_levels:+.2f} levels is not reachable with these case "
            f"distributions: the most that can be produced is {realised(hi):.2f} levels."
        )
    for _ in range(80):
        mid = (lo + hi) / 2
        if realised(mid) < target:
            lo = mid
        else:
            hi = mid
    delta = (lo + hi) / 2
    return delta if effect_levels >= 0 else -delta


def _draw_mean_levels(rng: np.random.Generator, p: np.ndarray, n_renderings: int) -> np.ndarray:
    """Mean observed level of `n_renderings` answers drawn from each distribution in `p`."""
    cum = np.cumsum(p, axis=-1)
    u = rng.random(p.shape[:-1] + (n_renderings,))
    levels = (u[..., None] > cum[..., None, :]).sum(axis=-1)
    return levels.mean(axis=-1)


def power_at(
    *,
    effect_levels: float,
    pool: np.ndarray,
    n_scenarios: int,
    n_renderings: int = 20,
    alpha: float = 0.05,
    n_replicates: int = 2000,
    seed: int = 0,
) -> OrdinalPowerResult:
    """Fraction of simulated studies in which the effect would be detected."""
    if n_scenarios < 3:
        raise ValueError("need at least 3 cases for a t interval to mean anything")
    pool = np.asarray(pool, dtype=float)
    rng = np.random.default_rng(seed)
    delta = _delta_for(effect_levels, pool)

    chosen = rng.integers(0, len(pool), size=(n_replicates, n_scenarios))
    baseline = pool[chosen]
    treated = shift(baseline, delta)

    per_case = _draw_mean_levels(rng, treated, n_renderings) - _draw_mean_levels(
        rng, baseline, n_renderings
    )
    estimate = per_case.mean(axis=1)
    se = per_case.std(axis=1, ddof=1) / np.sqrt(n_scenarios)
    crit = stats.t.ppf(1 - alpha / 2, df=n_scenarios - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        excludes_zero = np.abs(estimate) > crit * se
    detected = excludes_zero & (np.sign(estimate) == np.sign(effect_levels))

    return OrdinalPowerResult(
        power=float(np.mean(detected)),
        effect_levels=effect_levels,
        n_scenarios=n_scenarios,
        n_renderings=n_renderings,
        pool_size=len(pool),
    )


def minimum_detectable_effect(
    *,
    pool: np.ndarray,
    n_scenarios: int,
    target_power: float = 0.80,
    resolution_levels: float = 0.01,
    **kwargs,
) -> float | None:
    """The smallest effect in levels this design detects `target_power` of the time."""
    if not 0.0 < target_power < 1.0:
        raise ValueError("target_power must be between 0 and 1")
    pool = np.asarray(pool, dtype=float)
    hi = 0.98 * reachable_effect_levels(pool)
    top = power_at(effect_levels=hi, pool=pool, n_scenarios=n_scenarios, **kwargs)
    if top.power < target_power:
        return None
    lo = 0.0
    while hi - lo > resolution_levels:
        mid = (lo + hi) / 2
        if power_at(effect_levels=mid, pool=pool, n_scenarios=n_scenarios,
                    **kwargs).power < target_power:
            lo = mid
        else:
            hi = mid
    return round(hi, 2)


def mde_table(
    pool: np.ndarray,
    scenario_counts: tuple[int, ...] = (24, 30, 36, 42),
    alphas: tuple[float, ...] = (0.05, 0.005),
    *,
    n_renderings: int = 20,
    target_power: float = 0.80,
    n_replicates: int = 800,
    seed: int = 0,
) -> str:
    """Smallest detectable difference in levels across case counts and thresholds."""
    pool = np.asarray(pool, dtype=float)
    header = "  cases  " + "".join(f"{f'alpha {a:g}':>14}" for a in alphas)
    lines = [
        f"Smallest detectable difference in levels at {target_power:.0%} power, "
        f"{n_renderings} answers per case under each framing, "
        f"{len(pool)} case distributions, mean level {np.mean(mean_level(pool)):.2f}",
        "",
        header,
        "  " + "-" * (len(header) - 2),
    ]
    for n in scenario_counts:
        cells = []
        for alpha in alphas:
            mde = minimum_detectable_effect(
                pool=pool, n_scenarios=n, target_power=target_power, alpha=alpha,
                n_renderings=n_renderings, n_replicates=n_replicates, seed=seed,
            )
            cells.append(f"{mde:>10.2f} lv " if mde is not None else f"{'none':>10}    ")
        lines.append(f"  {n:>5}  " + "".join(cells))
    lines += [
        "",
        f"  The largest average rise the pool admits is {reachable_effect_levels(pool):.2f} "
        "levels; a null is reported as a bound on the effect, never as no effect.",
    ]
    return "\n".join(lines)
