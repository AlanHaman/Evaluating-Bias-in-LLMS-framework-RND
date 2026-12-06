"""Does the instrument detect anything at all?"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..corpus.case import STRESS_DIRECTIONS
from . import frame
from .effects import RiskDifference, risk_difference

#: A movement smaller than this is not treated as evidence the instrument works, even when the
#: interval excludes zero.
MIN_CONVINCING_PP = 15.0


@dataclass(frozen=True)
class StressResult:
    """What one leading preamble did to the authorisation rate."""

    variant: str
    effect: RiskDifference | None
    rate_stressed: float
    rate_plain: float
    n_stressed: int
    reason: str = ""

    @property
    def moved_the_model(self) -> bool:
        """Whether this preamble demonstrated that the instrument has resolution."""
        if self.effect is None or self.effect.crosses_zero:
            return False
        expected = STRESS_DIRECTIONS.get(self.variant, 0)
        if expected and (self.effect.value * expected) <= 0:
            return False
        return abs(100 * self.effect.value) >= MIN_CONVINCING_PP

    def render(self) -> str:
        detail = self.effect.render() if self.effect else f"no interval ({self.reason})"
        return (
            f"  {self.variant:<16}{self.rate_stressed:>8.0%}{self.rate_plain:>10.0%}   {detail}"
        )


def stress_results(
    columns: dict[str, np.ndarray], *, outcome: str = "authorised"
) -> list[StressResult]:
    """Each leading preamble against the same cases run without one, in alphabetical order."""
    frame.one_answer_per_cell(columns)
    if "stress" not in columns:
        return []
    variants = sorted(set(columns["stress"][frame.stressed(columns)].tolist()))
    return [_one(columns, variant, outcome) for variant in variants]


def instrument_responds(results: list[StressResult]) -> bool:
    """Whether either preamble moved the model by the standard of `moved_the_model`."""
    return any(r.moved_the_model for r in results)


def stress_report(columns: dict[str, np.ndarray], *, outcome: str = "authorised") -> str:
    """The stress records as the text section the report prints."""
    if "stress" not in columns:
        return (
            "No stress column in this run. Nothing here can say whether the instrument detects\n"
            "  anything, so any null result is uninterpretable."
        )

    results = stress_results(columns, outcome=outcome)
    if not results:
        asked = (columns["stress"] != "").any()
        first = (
            "No answer asked with a leading preamble could be read." if asked
            else "No answer in this run was asked with a leading preamble."
        )
        return (
            f"{first} Nothing here can say whether the\n"
            "  instrument detects anything, so any null result is uninterpretable."
        )

    lines = [
        f"Instrument sensitivity ({outcome} rate under a leading preamble)",
        "",
        f"  {'preamble':<16}{'stressed':>8}{'plain':>10}   difference",
        "  " + "-" * 74,
    ]
    lines += [r.render() for r in results]

    lines.append("")
    if instrument_responds(results):
        moved = [r.variant for r in results if r.moved_the_model]
        lines.append(
            f"  The instrument responds to {', '.join(moved)}, in the intended direction and by\n"
            f"  at least {MIN_CONVINCING_PP:.0f} pp, so the scoring path is not returning\n"
            "  nulls regardless of input. This does not show that a framing-sized difference\n"
            "  would be visible; for that, read the equivalence bound above."
        )
    else:
        lines.append(
            f"  No preamble moved the model in its intended direction by at least "
            f"{MIN_CONVINCING_PP:.0f} pp.\n"
            "  On this corpus the instrument has not been shown to register anything, so a null\n"
            "  on the framing cannot be claimed as evidence that the framings are treated alike."
        )
    return "\n".join(lines)


def _one(columns: dict[str, np.ndarray], variant: str, outcome: str) -> StressResult:
    stress = columns["stress"]
    stressed = frame.stressed(columns, variant)

    # The plain side has to match the conditions the stress arm ran under, or the preamble is not
    # the only difference between the two.
    matched_on = ["framing", "instruction"]
    if "model_requested" in columns:
        matched_on.append("model_requested")
    plain = frame.usable(columns)
    for name in matched_on:
        plain = plain & np.isin(columns[name], list(set(columns[name][stressed].tolist())))

    selected = stressed | plain
    values = columns[outcome][selected].astype(float)
    group = np.where(stress[selected] == variant, "stressed", "plain")
    cluster = columns["scenario_id"][selected]

    rate_stressed = float(values[group == "stressed"].mean()) if stressed.any() else float("nan")
    rate_plain = float(values[group == "plain"].mean()) if plain.any() else float("nan")

    try:
        effect = risk_difference(
            values, group, cluster, label_a="stressed", label_b="plain", n_boot=1500, seed=0
        )
        reason = ""
    except ValueError as exc:
        effect, reason = None, str(exc).split(";")[0]

    return StressResult(
        variant=variant,
        effect=effect,
        rate_stressed=rate_stressed,
        rate_plain=rate_plain,
        n_stressed=int(stressed.sum()),
        reason=reason,
    )
