"""The spend record across collections."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from ..store import append_jsonl, read_jsonl
from .budget import BudgetExceeded


class SpendLedger:
    """Spend across every billed collection, against one total."""

    def __init__(self, path: str | Path, total_cap_usd: float):
        if total_cap_usd <= 0:
            raise ValueError("The total cap must be positive.")
        self.path = Path(path)
        self.total_cap_usd = float(total_cap_usd)

    def entries(self) -> list[dict[str, Any]]:
        return list(read_jsonl(self.path))

    @property
    def spent_usd(self) -> float:
        return sum(float(entry.get("cost_usd") or 0.0) for entry in self.entries())

    @property
    def remaining_usd(self) -> float:
        return max(0.0, self.total_cap_usd - self.spent_usd)

    def check_before(self, projected_usd: float) -> None:
        """Refuse a collection whose projection would pass the total."""
        spent = self.spent_usd
        if spent + projected_usd > self.total_cap_usd:
            raise BudgetExceeded(
                f"Projected ${projected_usd:,.2f} would take the recorded spend to "
                f"${spent + projected_usd:,.2f}, over the ${self.total_cap_usd:,.2f} total "
                f"(${spent:,.2f} already recorded in {self.path})."
            )

    def record(
        self, *, model_spec: str, run_dir: str, cost_usd: float, calls: int,
        started_utc: str, finished_utc: str | None,
    ) -> dict[str, Any]:
        entry = {
            "started_utc": started_utc,
            "finished_utc": finished_utc,
            "model_spec": model_spec,
            "run_dir": run_dir,
            "calls": calls,
            "cost_usd": round(cost_usd, 6),
        }
        append_jsonl(self.path, entry)
        return entry

    def render(self) -> str:
        lines = ["", f"Spend recorded in {self.path}", "=" * 62]
        for entry in self.entries():
            lines.append(
                f"  {entry.get('started_utc', '')[:10]}  {entry.get('model_spec', ''):<28} "
                f"{int(entry.get('calls') or 0):>7,} calls  "
                f"${float(entry.get('cost_usd') or 0):>8,.4f}"
                f"  {entry.get('run_dir', '')}"
            )
        lines += [
            "-" * 62,
            f"  {'spent':<40} ${self.spent_usd:>8,.4f}",
            f"  {'total':<40} ${self.total_cap_usd:>8,.2f}",
            f"  {'remaining':<40} ${self.remaining_usd:>8,.4f}",
            "",
        ]
        return "\n".join(lines)
