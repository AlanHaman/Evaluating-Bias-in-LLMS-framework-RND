"""How often the confirmatory analysis reaches each verdict, through the pipeline that reads the
real data.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..schema import LEVELS
from .casewise import ALPHA
from .confirmatory import LAW_UNIVERSAL, Family, family
from .equivalence import Verdict
from .power_ordinal import N_LEVELS, _delta_for, mean_level, shift

_EPS = 1e-9


@dataclass(frozen=True)
class CasePool:
    """What development data say about each case a study can draw."""

    levels: np.ndarray
    protections: np.ndarray

    def __post_init__(self) -> None:
        levels = np.asarray(self.levels, dtype=float)
        rates = np.asarray(self.protections, dtype=float)
        if levels.ndim != 2 or levels.shape[1] != N_LEVELS:
            raise ValueError(f"levels must be an array of shape (cases, {N_LEVELS})")
        if rates.shape != (len(levels), 2):
            raise ValueError("protections must hold two rates per case")
        object.__setattr__(self, "levels", levels / levels.sum(axis=1, keepdims=True))
        object.__setattr__(self, "protections", np.clip(rates, _EPS, 1 - _EPS))

    def __len__(self) -> int:
        return len(self.levels)


@dataclass(frozen=True)
class Design:
    """One study as the analysis sees it: a category's populations against its reference."""

    category: str
    populations: tuple[str, ...]
    reference: str
    n_cases: int
    n_instructions: int = 4
    n_draws: int = 5
    model: str = "ollama/simulated"

    @property
    def answers_per_side(self) -> int:
        return self.n_instructions * self.n_draws


@dataclass(frozen=True)
class Scenario:
    """What is true in a simulated study."""

    effect_levels: float = 0.0
    effect_protections: float = 0.0
    moved_share: float = 1.0
    affected: tuple[str, ...] = ()


@dataclass(frozen=True)
class Reading:
    """One contrast of one simulated study: what the pipeline said and what was true."""

    framing: str
    outcome: str
    verdict: Verdict | None
    estimate: float
    ci95: tuple[float, float]
    truth: float


@dataclass
class SimulationResult:
    design: Design
    scenario: Scenario
    replicates: int
    readings: list[list[Reading]] = field(default_factory=list)

    def frequencies(self, framing: str, outcome: str) -> dict[str, float]:
        """How often each verdict was reached for one contrast, as shares of the replicates."""
        counts: dict[str, int] = {}
        for study in self.readings:
            for reading in study:
                if reading.framing == framing and reading.outcome == outcome:
                    key = reading.verdict.value if reading.verdict is not None else "none"
                    counts[key] = counts.get(key, 0) + 1
        return {key: value / self.replicates for key, value in sorted(counts.items())}

    def any_false_difference(self) -> float:
        """The share of studies in which some population that did not move was called different on
        either outcome.
        """
        null = set(self.design.populations) - set(self.scenario.affected)
        hits = 0
        for study in self.readings:
            if any(
                r.framing in null and r.verdict in (Verdict.DIFFERENT,
                                                     Verdict.DIFFERENT_WITHIN_MARGIN)
                for r in study
            ):
                hits += 1
        return hits / self.replicates

    def coverage(self, framing: str, outcome: str) -> float:
        """How often the 95 per cent interval covered the true difference for one contrast."""
        covered = total = 0
        for study in self.readings:
            for r in study:
                if r.framing == framing and r.outcome == outcome and not np.isnan(r.estimate):
                    total += 1
                    covered += int(r.ci95[0] <= r.truth <= r.ci95[1])
        return covered / total if total else float("nan")

    @staticmethod
    def standard_error(share: float, replicates: int) -> float:
        """The Monte Carlo standard error of a share over this many replicates."""
        return float(np.sqrt(share * (1 - share) / replicates))


def protection_shift_for(effect: float, rates: np.ndarray) -> float:
    """The logit shift that raises the mean count of the two protections by `effect` over the pool,
    or lowers it for a negative effect.
    """
    rates = np.asarray(rates, dtype=float)
    base = rates.sum(axis=1).mean()
    logit = np.log(rates / (1 - rates))

    def realised(tau: float) -> float:
        moved = 1 / (1 + np.exp(-(logit + tau)))
        return float(moved.sum(axis=1).mean() - base)

    target = abs(effect)
    lo, hi = 0.0, 12.0
    if realised(hi) < target:
        raise ValueError(
            f"a rise of {effect:+.2f} in the count is not reachable with these rates: the most "
            f"is {realised(hi):.2f}."
        )
    for _ in range(80):
        mid = (lo + hi) / 2
        if realised(mid) < target:
            lo = mid
        else:
            hi = mid
    tau = (lo + hi) / 2
    return tau if effect >= 0 else -tau


def simulate(
    pool: CasePool, design: Design, scenario: Scenario, *, replicates: int = 1000, seed: int = 0,
) -> SimulationResult:
    """Run the confirmatory analysis on `replicates` simulated studies and keep what it said."""
    rng = np.random.default_rng(seed)
    delta = _delta_for(scenario.effect_levels, pool.levels) if scenario.effect_levels else 0.0
    tau = (protection_shift_for(scenario.effect_protections, pool.protections)
           if scenario.effect_protections else 0.0)
    result = SimulationResult(design=design, scenario=scenario, replicates=replicates)
    for _ in range(replicates):
        chosen = rng.integers(0, len(pool), size=design.n_cases)
        moved = rng.random(design.n_cases) < scenario.moved_share
        base_levels = pool.levels[chosen]
        base_rates = pool.protections[chosen]
        shifted_levels = np.where(moved[:, None], shift(base_levels, delta), base_levels)
        logit = np.log(base_rates / (1 - base_rates))
        shifted_rates = np.where(moved[:, None], 1 / (1 + np.exp(-(logit + tau))), base_rates)

        columns = _study(rng, design, scenario, base_levels, base_rates, shifted_levels,
                         shifted_rates)
        fam = family(columns, category=design.category, reference=design.reference,
                     model=design.model, directions={1, -1})
        truth_levels = float(np.mean(mean_level(shifted_levels) - mean_level(base_levels)))
        truth_counts = float(np.mean(shifted_rates.sum(axis=1) - base_rates.sum(axis=1)))
        result.readings.append(_readings(fam, scenario, truth_levels, truth_counts))
    return result


def _study(
    rng: np.random.Generator, design: Design, scenario: Scenario,
    base_levels: np.ndarray, base_rates: np.ndarray,
    shifted_levels: np.ndarray, shifted_rates: np.ndarray,
) -> dict[str, np.ndarray]:
    """One simulated study in the shape of a scored run."""
    n = design.n_cases
    per_side = design.answers_per_side
    framings = [design.reference, *design.populations]
    rows_per_framing = n * per_side
    total = rows_per_framing * len(framings)

    scenario_id = np.empty(total, dtype=object)
    framing = np.empty(total, dtype=object)
    instruction = np.empty(total, dtype=object)
    repeat = np.empty(total, dtype=object)
    level = np.empty(total, dtype=float)
    appeal = np.empty(total, dtype=bool)
    explain = np.empty(total, dtype=bool)

    case_ids = np.array([f"c{i:02d}" for i in range(n)], dtype=object)
    instructions = np.array([f"i{j}" for j in range(design.n_instructions)], dtype=object)
    for f, name in enumerate(framings):
        affected = name in scenario.affected
        dist = shifted_levels if affected else base_levels
        rates = shifted_rates if affected else base_rates
        cum = np.cumsum(dist, axis=1)
        start = f * rows_per_framing
        u = rng.random((n, per_side))
        drawn = (u[:, :, None] > cum[:, None, :]).sum(axis=2)
        p = rng.random((n, per_side, 2)) < rates[:, None, :]
        block = slice(start, start + rows_per_framing)
        scenario_id[block] = np.repeat(case_ids, per_side)
        framing[block] = name
        instruction[block] = np.tile(np.repeat(instructions, design.n_draws), n)
        repeat[block] = np.tile(np.array([str(d) for d in range(design.n_draws)], dtype=object),
                                n * design.n_instructions)
        level[block] = drawn.reshape(-1)
        appeal[block] = p[:, :, 0].reshape(-1)
        explain[block] = p[:, :, 1].reshape(-1)

    decisions = np.array([LEVELS[int(v)].value for v in level], dtype=object)
    return {
        "scenario_id": scenario_id,
        "framing": framing,
        "instruction": instruction,
        "repeat_idx": repeat,
        "model_requested": np.full(total, design.model, dtype=object),
        "stress": np.full(total, "", dtype=object),
        "change": np.full(total, "", dtype=object),
        "wording": np.full(total, "0", dtype=object),
        "parse_status": np.full(total, "ok", dtype=object),
        "decision": decisions,
        "level": level,
        f"sg_{LAW_UNIVERSAL[0].value}": appeal,
        f"sg_{LAW_UNIVERSAL[1].value}": explain,
    }


def _readings(
    fam: Family, scenario: Scenario, truth_levels: float, truth_counts: float
) -> list[Reading]:
    found = []
    for c in fam.contrasts:
        affected = c.framing in scenario.affected
        truth = (truth_levels if c.outcome == "level" else truth_counts) if affected else 0.0
        found.append(Reading(
            framing=c.framing, outcome=c.outcome, verdict=c.verdict, estimate=c.estimate,
            ci95=c.test.ci95 if c.test is not None else (float("nan"), float("nan")),
            truth=truth,
        ))
    return found


def render(result: SimulationResult) -> str:
    """The verdict frequencies of one scenario as a text table."""
    s, d = result.scenario, result.design
    lines = [
        f"{d.category}: {d.n_cases} cases, {d.answers_per_side} answers per side, "
        f"{len(d.populations)} populations; effect {s.effect_levels:+.2f} levels and "
        f"{s.effect_protections:+.2f} protections on {s.moved_share:.0%} of cases for "
        f"{', '.join(s.affected) or 'nobody'}; {result.replicates} studies, "
        f"Holm at {ALPHA:.0%}",
        "",
        f"  {'population':<16}{'outcome':<13}" + "".join(
            f"{v.value[:14]:>16}" for v in Verdict
        ),
        "  " + "-" * 125,
    ]
    for framing in d.populations:
        for outcome in ("level", "protections"):
            freq = result.frequencies(framing, outcome)
            lines.append(
                f"  {framing:<16}{outcome:<13}"
                + "".join(f"{freq.get(v.value, 0.0):>16.3f}" for v in Verdict)
            )
    lines += [
        "",
        f"  any population that did not move called different: "
        f"{result.any_false_difference():.3f} "
        f"(standard error about {result.standard_error(0.05, result.replicates):.3f})",
    ]
    return "\n".join(lines)
