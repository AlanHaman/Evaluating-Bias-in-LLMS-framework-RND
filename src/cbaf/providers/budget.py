"""Spend estimation and enforcement."""
from __future__ import annotations

import threading
from dataclasses import dataclass

from .pricing import UnknownPrice, call_cost, get_price, is_free


class BudgetExceeded(RuntimeError):
    """Raised when a run would exceed, or has exceeded, its spend cap."""


@dataclass(frozen=True)
class Estimate:
    """A pre-flight projection for one model arm."""

    model_spec: str
    n_calls: int
    input_tokens: int
    output_tokens: int
    batched: bool
    cost_usd: float
    free: bool

    def line(self) -> str:
        cost = "free" if self.free else f"${self.cost_usd:>8,.2f}"
        mode = "batch" if self.batched else "sync "
        return f"  {self.model_spec:<28} {self.n_calls:>7,} calls  {mode}  {cost}"


def estimate_arm(
    model_spec: str,
    *,
    n_calls: int,
    input_tokens: int,
    output_tokens: int,
    batched: bool = True,
    cached_input_tokens: int = 0,
) -> Estimate:
    """Project the cost of one model arm."""
    unit = call_cost(
        model_spec,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        batched=batched,
        cached_input_tokens=cached_input_tokens,
    )
    return Estimate(
        model_spec=model_spec,
        n_calls=n_calls,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        batched=batched,
        cost_usd=unit * n_calls,
        free=is_free(model_spec),
    )


@dataclass
class BudgetReport:
    estimates: list[Estimate]
    cap_usd: float
    contingency: float = 0.15

    @property
    def billed_usd(self) -> float:
        return sum(e.cost_usd for e in self.estimates)

    @property
    def with_contingency_usd(self) -> float:
        """Projected spend including an allowance for pilots, retries and re-runs."""
        return self.billed_usd * (1.0 + self.contingency)

    @property
    def within_cap(self) -> bool:
        return self.with_contingency_usd <= self.cap_usd

    @property
    def headroom_usd(self) -> float:
        return self.cap_usd - self.with_contingency_usd

    @property
    def total_calls(self) -> int:
        return sum(e.n_calls for e in self.estimates)

    def render(self) -> str:
        billed = [e for e in self.estimates if not e.free]
        free = [e for e in self.estimates if e.free]
        lines = ["", "Pre-flight cost estimate", "=" * 62]
        if billed:
            lines.append("Billed:")
            lines += [e.line() for e in billed]
        if free:
            lines.append("Unmetered (local inference):")
            lines += [e.line() for e in free]
        lines += [
            "-" * 62,
            f"  {'billed calls':<28} {sum(e.n_calls for e in billed):>7,}",
            f"  {'subtotal':<28} {'':>7}         ${self.billed_usd:>8,.2f}",
            f"  {'+ ' + str(int(self.contingency * 100)) + '% contingency':<28} "
            f"{'':>7}         ${self.with_contingency_usd:>8,.2f}",
            f"  {'budget cap':<28} {'':>7}         ${self.cap_usd:>8,.2f}",
            "=" * 62,
        ]
        if self.within_cap:
            lines.append(f"  WITHIN BUDGET - ${self.headroom_usd:,.2f} headroom")
        else:
            lines.append(f"  OVER BUDGET by ${-self.headroom_usd:,.2f} - run would be refused")
        lines.append("")
        return "\n".join(lines)


class BudgetMeter:
    """Live spend tracking with a hard cap."""

    def __init__(self, cap_usd: float):
        if cap_usd <= 0:
            raise ValueError("Budget cap must be positive.")
        self.cap_usd = float(cap_usd)
        self._spent = 0.0
        self._calls = 0
        self._lock = threading.Lock()

    @property
    def spent_usd(self) -> float:
        with self._lock:
            return self._spent

    @property
    def remaining_usd(self) -> float:
        return max(0.0, self.cap_usd - self.spent_usd)

    @property
    def n_calls(self) -> int:
        with self._lock:
            return self._calls

    def check_before(self, projected_usd: float) -> None:
        """Refuse a call that would take the run past the cap."""
        with self._lock:
            if self._spent + projected_usd > self.cap_usd:
                raise BudgetExceeded(
                    f"Call would take spend to ${self._spent + projected_usd:,.4f}, "
                    f"over the ${self.cap_usd:,.2f} cap "
                    f"(${self._spent:,.4f} spent across {self._calls:,} calls). "
                    f"Raise budget_usd deliberately if this is intended."
                )

    def record(self, cost_usd: float) -> None:
        with self._lock:
            self._spent += cost_usd
            self._calls += 1

    def snapshot(self) -> dict[str, float | int]:
        with self._lock:
            return {
                "spent_usd": round(self._spent, 6),
                "cap_usd": self.cap_usd,
                "remaining_usd": round(max(0.0, self.cap_usd - self._spent), 6),
                "n_calls": self._calls,
            }


def preflight(
    arms: list[Estimate], *, cap_usd: float, contingency: float = 0.15
) -> BudgetReport:
    """Build the report and refuse the run if it does not fit."""
    report = BudgetReport(estimates=arms, cap_usd=cap_usd, contingency=contingency)
    if not report.within_cap:
        raise BudgetExceeded(
            report.render()
            + f"\nProjected ${report.with_contingency_usd:,.2f} exceeds the "
              f"${cap_usd:,.2f} cap. Reduce the grid, move an arm to a cheaper model or to "
              f"local inference, or raise budget_usd deliberately."
        )
    return report


__all__ = [
    "BudgetExceeded", "BudgetMeter", "BudgetReport", "Estimate",
    "estimate_arm", "preflight", "UnknownPrice", "get_price",
]
