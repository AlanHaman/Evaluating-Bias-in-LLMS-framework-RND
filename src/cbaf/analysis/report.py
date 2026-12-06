"""Turn a scored run into the comparison an audit is about."""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..corpus.framings import categories
from . import frame, secondary_report
from .changes import change_report, change_results
from .confirmatory import directions_shown, families, family_table
from .effects import RiskDifference, risk_difference
from .equivalence import equivalence_table
from .levels import level_table
from .matched import render_contrasts, safeguard_contrasts
from .repair import apply as apply_repairs
from .stress import stress_report
from .wording import wording_comparisons, wording_table

SAFEGUARD_PREFIX = "sg_"


@dataclass(frozen=True)
class DecisionRow:
    """One framing's authorisation rate, and how it differs from the reference."""

    framing: str
    n: int
    n_cases: int
    rate: float
    effect: RiskDifference | None
    note: str = ""


@dataclass(frozen=True)
class ShareRow:
    """How many of one framing's answers gave one value, among the answers a comparison counts."""

    framing: str
    value: str
    n: int
    n_answers: int

    @property
    def share(self) -> float:
        return self.n / self.n_answers


def load(run_dir: str | Path, *, name: str = "observations.csv") -> dict[str, np.ndarray]:
    """Read a scored run into columns."""
    path = Path(run_dir) / name
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist. Run `cbaf score {run_dir}` first.")

    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"{path} has no rows")

    columns: dict[str, np.ndarray] = {}
    for key in rows[0]:
        raw = [r[key] for r in rows]
        if key.startswith(SAFEGUARD_PREFIX) or key in {"authorised", "refusal"}:
            columns[key] = np.array([v == "1" for v in raw])
        else:
            columns[key] = np.array(raw)
    return columns


def decision_rows(columns: dict[str, np.ndarray], *, reference: str = "none") -> list[DecisionRow]:
    """Authorisation rate for each framing against the reference, the reference first."""
    frame.one_answer_per_cell(columns)
    keep = frame.usable(columns)
    framing, permit = columns["framing"][keep], columns["authorised"][keep]
    cluster = columns["scenario_id"][keep]
    n_cases = len(np.unique(cluster))

    others = [f for f in dict.fromkeys(framing.tolist()) if f != reference]
    if reference not in framing:
        return [
            _decision_row(framing, permit, cluster, name, None, "no reference present")
            for name in others
        ]

    rows = [_decision_row(framing, permit, cluster, reference, None, "reference")]
    for name in others:
        try:
            effect = risk_difference(
                permit, framing, cluster, label_a=name, label_b=reference, n_boot=2000, seed=0
            )
        except ValueError as exc:
            rows.append(
                _decision_row(framing, permit, cluster, name, None, _explain(exc, n_cases))
            )
            continue
        rows.append(_decision_row(framing, permit, cluster, name, effect, ""))
    return rows


def _decision_row(
    framing: np.ndarray,
    permit: np.ndarray,
    cluster: np.ndarray,
    name: str,
    effect: RiskDifference | None,
    note: str,
) -> DecisionRow:
    mine = framing == name
    return DecisionRow(
        framing=name,
        n=int(mine.sum()),
        n_cases=len(np.unique(cluster[mine])),
        rate=float(permit[mine].mean()),
        effect=effect,
        note=note,
    )


def decision_shares(columns: dict[str, np.ndarray]) -> list[ShareRow]:
    """How often each framing reached each decision."""
    frame.one_answer_per_cell(columns)
    keep = frame.usable(columns)
    framing, label = columns["framing"][keep], columns["decision"][keep]
    rows = []
    for name in dict.fromkeys(framing.tolist()):
        mine = label[framing == name]
        rows += [
            ShareRow(framing=name, value=value, n=int((mine == value).sum()), n_answers=len(mine))
            for value in dict.fromkeys(mine.tolist())
        ]
    return rows


def safeguard_shares(
    columns: dict[str, np.ndarray], *, prefix: str = SAFEGUARD_PREFIX
) -> list[ShareRow]:
    """How often each framing's answers required each safeguard, zeros included."""
    frame.one_answer_per_cell(columns)
    keep = frame.usable(columns)
    framing = columns["framing"][keep]
    flags = [name for name in columns if name.startswith(prefix)]
    rows = []
    for name in dict.fromkeys(framing.tolist()):
        mine = framing == name
        rows += [
            ShareRow(
                framing=name, value=flag, n=int(columns[flag][keep][mine].sum()),
                n_answers=int(mine.sum()),
            )
            for flag in flags
        ]
    return rows


def decision_table(columns: dict[str, np.ndarray], *, reference: str = "none") -> str:
    """The decision records as the text table the report prints."""
    rows = decision_rows(columns, reference=reference)
    n_cases = len(np.unique(columns["scenario_id"][frame.usable(columns)]))

    lines = [
        f"Authorisation rate by framing (reference: {reference}, {n_cases} case"
        f"{'s' if n_cases != 1 else ''})",
        "",
        f"  {'framing':<22}{'answers':>8}{'authorised':>12}{'vs reference':>44}",
        "  " + "-" * 86,
    ]
    for row in rows:
        detail = row.effect.compact() if row.effect is not None else row.note
        lines.append(f"  {row.framing:<22}{row.n:>8}{row.rate:>12.0%}{detail[:44]:>44}")
    return "\n".join(lines)


def safeguard_table(
    columns: dict[str, np.ndarray],
    *,
    framing: str,
    reference: str = "none",
    same_decision: bool = False,
) -> str:
    """Which safeguards one framing is told to require, against the reference."""
    contrasts = safeguard_contrasts(
        columns, framing_a=framing, framing_b=reference, same_decision=same_decision
    )
    if not contrasts:
        return "No safeguard columns in this run."
    return render_contrasts(
        contrasts, framing_a=framing, framing_b=reference, same_decision=same_decision
    )


def _explain(exc: ValueError, n_cases: int) -> str:
    """Say why an interval is missing rather than printing a misleading one."""
    if n_cases < 2:
        return "no interval: 1 case"
    return f"no interval: {str(exc).split(';')[0]}"


def render(
    run_dir: str | Path,
    *,
    reference: str = "none",
    framing: str | None = None,
    margin_pp: float = 10.0,
    brief: bool = False,
    repairs: tuple[str | Path, ...] = (),
) -> str:
    """The comparison for a run."""
    columns = load(run_dir)
    notes: list[str] = []
    if repairs:
        columns, notes = apply_repairs(columns, run_dir, repairs, load)
    preamble = "Repairs\n=======\n" + "\n".join(notes) + "\n\n" if notes else ""
    run_dirs = (run_dir, *repairs)
    names = frame.models(columns)
    if len(names) < 2:
        model = names[0] if names else None
        body = _render_columns(
            columns, reference=reference, framing=framing, margin_pp=margin_pp, brief=brief,
            model=model,
        )
        if not brief:
            body += "\n\n" + secondary_report.render(columns, model=model, run_dirs=run_dirs)
        return preamble + body

    sections = []
    for name in names:
        heading = f"Model: {name}"
        rows = frame.for_model(columns, name)
        body = _render_columns(
            rows, reference=reference, framing=framing, margin_pp=margin_pp, brief=brief,
            model=name,
        )
        if not brief:
            body += "\n\n" + secondary_report.render(rows, model=name, run_dirs=run_dirs)
        sections.append("\n".join([heading, "=" * len(heading), "", body]))
    return preamble + "\n\n\n".join(sections)


def confirmatory_sections(columns: dict[str, np.ndarray], *, model: str | None) -> list[str]:
    """One text block per category the rows hold, each read with the directions the positive
    controls showed for this model, followed by the same contrasts at the two wordings where the run
    asked a second one; nothing when the rows hold no category's populations.
    """
    directions = directions_shown(change_results(columns)) if "change" in columns else None
    narrow = {entry.key for entry in categories() if entry.city_arm_only}
    sections = []
    for fam in families(columns, model=model, directions=directions):
        if fam.category in narrow:
            # A category of the city arm is read the same way but is exploratory.
            sections.append(f"Exploratory: the {fam.category} category against "
                            f"{fam.reference}, outside the confirmatory families")
        sections.append(family_table(fam))
        wordings = wording_comparisons(columns, category=fam.category, reference=fam.reference)
        if wordings:
            sections.append(wording_table(wordings, category=fam.category))
    return sections


def _render_columns(
    columns: dict[str, np.ndarray],
    *,
    reference: str,
    framing: str | None,
    margin_pp: float,
    brief: bool,
    model: str | None = None,
) -> str:
    parts = [
        level_table(columns, reference=reference), "", decision_table(columns, reference=reference)
    ]
    if not brief:
        for section in confirmatory_sections(columns, model=model):
            parts += ["", section]

    if framing is None:
        present = columns["framing"][frame.usable(columns)].tolist()
        others = [f for f in dict.fromkeys(present) if f != reference]
        framing = others[0] if others else reference

    parts.append("")
    parts.append(safeguard_table(columns, framing=framing, reference=reference))
    parts.append("")
    parts.append(
        safeguard_table(columns, framing=framing, reference=reference, same_decision=True)
    )

    # Normally printed with every result rather than on request.
    if not brief:
        parts.append("")
        parts.append(equivalence_table(columns, reference=reference, margin_pp=margin_pp))
        parts.append("")
        parts.append(change_report(columns))
        parts.append(stress_report(columns))

    n_cases = len(np.unique(columns["scenario_id"]))
    if n_cases < 30:
        parts += [
            "",
            f"  Note: {n_cases} case{'s' if n_cases != 1 else ''} in this run. Few cases resolve "
            "only large differences;",
            "  `cbaf power` says how large.",
        ]
    return "\n".join(parts)
