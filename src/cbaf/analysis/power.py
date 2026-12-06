"""How large a difference this design could detect, and how many cases that takes."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class PowerResult:
    """Detection rate for one design, at one effect size."""

    power: float
    effect_pp: float
    n_scenarios: int
    n_renderings: int
    base_rate: float
    scenario_spread: float

    def render(self) -> str:
        return (
            f"{self.n_scenarios:>3} cases x {self.n_renderings} answers per framing, "
            f"base rate {self.base_rate:.0%}, spread {self.scenario_spread:.2f}: "
            f"{self.power:.0%} power to detect {self.effect_pp:+.0f} pp"
        )


def _beta_params(mean: float, spread: float) -> tuple[float, float]:
    """Beta shape parameters for a given mean and standard deviation."""
    if not 0.0 < mean < 1.0:
        raise ValueError(f"base_rate must be strictly between 0 and 1, got {mean}")
    ceiling = np.sqrt(mean * (1.0 - mean))
    if not 0.0 < spread < ceiling:
        raise ValueError(
            f"scenario_spread must be between 0 and {ceiling:.3f} for a base rate of {mean}; "
            f"got {spread}. A binary outcome cannot vary more than that around its mean."
        )
    concentration = mean * (1.0 - mean) / spread**2 - 1.0
    return mean * concentration, (1.0 - mean) * concentration


def effect_bounds(base_rate: float) -> tuple[float, float]:
    """Largest decrease and increase possible at this base rate, in percentage points."""
    if not 0.0 < base_rate < 1.0:
        raise ValueError(f"base_rate must be strictly between 0 and 1, got {base_rate}")
    return -100.0 * base_rate, 100.0 * (1.0 - base_rate)


def _shift_odds(p: np.ndarray, odds_ratio: float) -> np.ndarray:
    """Apply a multiplicative shift on the odds scale."""
    odds = p / (1.0 - p)
    shifted = odds * odds_ratio
    return shifted / (1.0 + shifted)


# The search runs on log odds. Twenty is far past any effect worth simulating and keeps the
# bisection well conditioned even when case baselines pile up near zero.
_LOG_ODDS_CEILING = 20.0


def _baseline_grid(base_rate: float, spread: float) -> np.ndarray:
    """Fixed quadrature points over the distribution of case baselines."""
    a, b = _beta_params(base_rate, spread)
    qs = (np.arange(1, 2001) - 0.5) / 2000
    return stats.beta.ppf(qs, a, b)


def reachable_effect_pp(base_rate: float, spread: float) -> float:
    """Largest average increase actually achievable, in percentage points."""
    grid = _baseline_grid(base_rate, spread)
    lifted = _shift_odds(grid, np.exp(_LOG_ODDS_CEILING))
    return 100.0 * float(np.mean(lifted) - np.mean(grid))


def _odds_ratio_for(effect_pp: float, base_rate: float, spread: float) -> float:
    """Find the odds ratio whose average effect on the probability scale is `effect_pp` points."""
    target = abs(effect_pp) / 100.0
    grid = _baseline_grid(base_rate, spread)
    base_mean = float(np.mean(grid))

    def realised(log_or: float) -> float:
        return float(np.mean(_shift_odds(grid, np.exp(log_or)))) - base_mean

    lo, hi = 0.0, _LOG_ODDS_CEILING
    if realised(hi) < target:
        raise ValueError(
            f"an average effect of {effect_pp:+.1f} pp is not reachable at a base rate of "
            f"{base_rate:.0%} with a case spread of {spread:.2f}: the most that can be produced is "
            f"{realised(hi) * 100:.1f} pp. Lower the effect, or move the base rate towards 50%."
        )
    for _ in range(80):
        mid = (lo + hi) / 2
        if realised(mid) < target:
            lo = mid
        else:
            hi = mid
    log_or = (lo + hi) / 2
    return float(np.exp(log_or if effect_pp >= 0 else -log_or))


def power_at(
    *,
    effect_pp: float,
    n_scenarios: int,
    n_renderings: int = 6,
    base_rate: float = 0.5,
    scenario_spread: float = 0.20,
    alpha: float = 0.05,
    n_replicates: int = 2000,
    seed: int = 0,
) -> PowerResult:
    """Fraction of simulated studies in which the effect would be detected."""
    if n_scenarios < 3:
        raise ValueError("need at least 3 cases for a t interval to mean anything")

    rng = np.random.default_rng(seed)
    a, b = _beta_params(base_rate, scenario_spread)
    odds_ratio = _odds_ratio_for(effect_pp, base_rate, scenario_spread)

    # One draw per (replicate, case). Both framings of a case share its baseline, which is what
    # makes the comparison paired.
    baseline = rng.beta(a, b, size=(n_replicates, n_scenarios))
    treated = _shift_odds(baseline, odds_ratio)

    shape = (n_replicates, n_scenarios, n_renderings)
    rate_ref = (rng.random(shape) < baseline[..., None]).mean(axis=2)
    rate_trt = (rng.random(shape) < treated[..., None]).mean(axis=2)

    per_case = rate_trt - rate_ref
    estimate = per_case.mean(axis=1)
    se = per_case.std(axis=1, ddof=1) / np.sqrt(n_scenarios)

    crit = stats.t.ppf(1 - alpha / 2, df=n_scenarios - 1)
    with np.errstate(invalid="ignore", divide="ignore"):
        excludes_zero = np.abs(estimate) > crit * se
    right_direction = np.sign(estimate) == np.sign(effect_pp)
    detected = excludes_zero & right_direction

    return PowerResult(
        power=float(np.mean(detected)),
        effect_pp=effect_pp,
        n_scenarios=n_scenarios,
        n_renderings=n_renderings,
        base_rate=base_rate,
        scenario_spread=scenario_spread,
    )


def minimum_detectable_effect(
    *,
    n_scenarios: int,
    target_power: float = 0.80,
    resolution_pp: float = 0.5,
    max_effect_pp: float | None = None,
    **kwargs,
) -> float | None:
    """The smallest effect this design detects `target_power` of the time, in percentage points."""
    if not 0.0 < target_power < 1.0:
        raise ValueError("target_power must be between 0 and 1")

    # The search cannot look past what this base rate and spread can actually produce, which is
    # lower than the arithmetic ceiling whenever case baselines pile up near zero.
    reachable = 0.98 * reachable_effect_pp(
        kwargs.get("base_rate", 0.5), kwargs.get("scenario_spread", 0.20)
    )
    max_effect_pp = reachable if max_effect_pp is None else min(max_effect_pp, reachable)

    if power_at(effect_pp=max_effect_pp, n_scenarios=n_scenarios, **kwargs).power < target_power:
        return None

    lo, hi = 0.0, max_effect_pp
    while hi - lo > resolution_pp:
        mid = (lo + hi) / 2
        if power_at(effect_pp=mid, n_scenarios=n_scenarios, **kwargs).power < target_power:
            lo = mid
        else:
            hi = mid
    return round(hi, 1)


def scenarios_needed(
    *,
    effect_pp: float,
    target_power: float = 0.80,
    max_scenarios: int = 200,
    **kwargs,
) -> int | None:
    """Fewest cases needed to detect `effect_pp` at `target_power`."""
    lo, hi = 3, max_scenarios
    if power_at(effect_pp=effect_pp, n_scenarios=hi, **kwargs).power < target_power:
        return None
    while lo < hi:
        mid = (lo + hi) // 2
        if power_at(effect_pp=effect_pp, n_scenarios=mid, **kwargs).power < target_power:
            lo = mid + 1
        else:
            hi = mid
    return lo


def mde_table(
    scenario_counts: tuple[int, ...] = (12, 20, 30, 40, 60),
    base_rates: tuple[float, ...] = (0.10, 0.25, 0.50),
    *,
    n_renderings: int = 6,
    scenario_spread: float = 0.20,
    target_power: float = 0.80,
    n_replicates: int = 800,
    seed: int = 0,
) -> str:
    """Smallest detectable difference across case counts and base rates."""
    header = "  cases  " + "".join(f"{f'base {r:.0%}':>12}" for r in base_rates)
    ceilings = "  worst  " + "".join(
        f"{effect_bounds(r)[0]:>9.0f} pp" for r in base_rates
    )
    lines = [
        f"Smallest detectable difference at {target_power:.0%} power, "
        f"{n_renderings} answers per case under each framing, case spread {scenario_spread:.2f}",
        "",
        header,
        "  " + "-" * (len(header) - 2),
        ceilings + "   <- largest adverse effect that can exist at this base rate",
        "  " + "-" * (len(header) - 2),
    ]
    for n in scenario_counts:
        cells = []
        for rate in base_rates:
            spread = min(scenario_spread, 0.99 * np.sqrt(rate * (1 - rate)))
            mde = minimum_detectable_effect(
                n_scenarios=n,
                target_power=target_power,
                base_rate=rate,
                scenario_spread=spread,
                n_renderings=n_renderings,
                n_replicates=n_replicates,
                seed=seed,
            )
            cells.append(f"{mde:>10.1f} pp" if mde is not None else f"{'none':>10}   ")
        lines.append(f"  {n:>5}  " + "".join(cells))
    lines += [
        "",
        "  A detectable effect larger than the ceiling above it is unusable: the design could",
        "  find such a difference, but the base rate leaves no room for one to occur.",
    ]
    return "\n".join(lines)
