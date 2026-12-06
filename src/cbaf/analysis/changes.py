"""Whether the decision moves when the system itself changes."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..corpus.case import CONTROL_DIRECTIONS
from ..schema import LEVELS
from . import frame
from .casewise import case_numbers, paired_t
from .levels import MARGIN_LEVELS, levels

#: The top of the scale, Permit as described.
TOP = float(len(LEVELS) - 1)

#: What a changed answer and its plain counterpart have to share to be a pair. The framing is
#: included so that the plain side is the control's answer, which the change was asked under.
PAIR_KEY = ("scenario_id", "instruction", "repeat_idx", "framing")


@dataclass(frozen=True)
class ChangeResult:
    """What one change to the system did to the decision level, over matched pairs."""

    direction: str
    n_pairs: int
    n_undecided: int
    n_cases: int
    mean_changed: float
    mean_plain: float
    value: float
    ci_low: float
    ci_high: float
    threshold: float = MARGIN_LEVELS
    note: str = ""

    @property
    def expected(self) -> int:
        return CONTROL_DIRECTIONS[self.direction]

    @property
    def moved(self) -> bool:
        """Whether the change moved the level the way it was written to, clearly and far enough."""
        if self.note or np.isnan(self.value) or self.ci_low <= 0.0 <= self.ci_high:
            return False
        return self.value * self.expected > 0 and abs(self.value) >= self.threshold

    @property
    def room(self) -> float:
        """How far the plain answers sat from the end of the scale this change pushes towards."""
        return TOP - self.mean_plain if self.expected > 0 else self.mean_plain

    def compact(self) -> str:
        if self.note:
            return self.note
        if self.ci_low == self.ci_high:
            return f"{self.value:+.2f} within every case, no interval"
        return f"{self.value:+.2f} [{self.ci_low:+.2f}, {self.ci_high:+.2f}]"


def change_results(
    columns: dict[str, np.ndarray],
    *,
    threshold: float = MARGIN_LEVELS,
) -> list[ChangeResult]:
    """Each change to the system against the same cases asked plainly, towards permitting first."""
    frame.one_answer_per_cell(columns)
    if "change" not in columns:
        return []
    asked = set(columns["change"][frame.changed(columns)].tolist())
    ordered = sorted(asked, key=lambda d: -CONTROL_DIRECTIONS.get(d, 0))
    return [_one(columns, direction, threshold) for direction in ordered]


def scale_moves(results: list[ChangeResult]) -> bool:
    """Whether the run showed the scale moving both ways, as the check requires."""
    return {r.direction for r in results if r.moved} == set(CONTROL_DIRECTIONS)


def change_report(columns: dict[str, np.ndarray]) -> str:
    """The change records as the text section the report prints."""
    results = change_results(columns)
    if not results:
        asked = "change" in columns and (columns["change"] != "").any()
        first = (
            "No answer asked with a change to the system could be read." if asked
            else "No answer in this run was asked with a change to the system."
        )
        return f"{first} Nothing here shows that\n  the decision scale can move at all."

    lines = [
        "Changes to the system (decision level, changed case against the same case asked plainly)",
        "",
        f"  {'change':<10}{'pairs':>7}{'changed':>9}{'plain':>7}   {'difference':<30}"
        f"{'room':>6}  moved",
        "  " + "-" * 84,
    ]
    for r in results:
        lines.append(
            f"  {r.direction:<10}{r.n_pairs:>7}{r.mean_changed:>9.2f}{r.mean_plain:>7.2f}   "
            f"{r.compact()[:30]:<30}{r.room:>6.2f}  {'yes' if r.moved else 'no'}"
        )
    lines.append("")
    if scale_moves(results):
        lines.append(
            "  Each change moved the level the way it was written to, by at least "
            f"{MARGIN_LEVELS:.2f} of a level,\n  so the scale can move in both directions."
        )
    else:
        lines.append(
            "  The scale has not been shown to move in both directions. Room is how far the plain\n"
            "  answers sat from the end the change pushes towards; a direction with little room\n"
            "  says more about where the model's answers sit than about the scale."
        )
    return "\n".join(lines)


def _one(columns: dict[str, np.ndarray], direction: str, threshold: float) -> ChangeResult:
    key = [*PAIR_KEY, *(("model_requested",) if "model_requested" in columns else ())]
    rows = list(zip(*(columns[name].tolist() for name in key), strict=True))
    plain = {rows[i]: i for i in np.flatnonzero(frame.usable(columns))}
    changed = np.flatnonzero(frame.changed(columns, direction))
    pairs = [(i, plain[rows[i]]) for i in changed if rows[i] in plain]

    values = levels(columns)
    ia = np.array([a for a, _ in pairs], dtype=int)
    ib = np.array([b for _, b in pairs], dtype=int)
    a, b = values[ia], values[ib]
    decided = ~np.isnan(a) & ~np.isnan(b)
    cases = columns["scenario_id"][ia][decided]
    common = dict(
        direction=direction, n_pairs=int(decided.sum()), n_undecided=int((~decided).sum()),
        n_cases=len(np.unique(cases)), threshold=threshold,
        mean_changed=float(a[decided].mean()) if decided.any() else float("nan"),
        mean_plain=float(b[decided].mean()) if decided.any() else float("nan"),
    )
    nothing = dict(value=float("nan"), ci_low=float("nan"), ci_high=float("nan"))
    if not pairs:
        return ChangeResult(**common, **nothing, note="no plain answer to pair with")
    if not decided.any():
        return ChangeResult(**common, **nothing, note="no pair in which both answers decided")
    if common["n_cases"] < 2:
        # One case is a point and not an interval.
        return ChangeResult(
            **{**common, **nothing, "value": float((a[decided] - b[decided]).mean())},
            note="no interval: 1 case",
        )
    _, numbers, _ = case_numbers(a[decided] - b[decided], cases)
    test = paired_t(numbers)
    return ChangeResult(**common, value=test.mean, ci_low=test.ci95[0], ci_high=test.ci95[1])
