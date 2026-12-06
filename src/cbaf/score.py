"""Scoring: stored responses in, one analysis row out."""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from .providers.record import provenance_columns
from .scoring import extract
from .store import FAILURES, ResponseStore, read_jsonl, write_json_atomic


def score_response(resp) -> dict[str, Any]:
    """One stored response to one observation row."""
    ext = extract(resp.text, parsed=resp.parsed, stop_reason=resp.stop_reason)
    row: dict[str, Any] = {}
    row.update(resp.cell or {})                       # design columns: framing, scenario, ...
    row.update(provenance_columns(resp))
    row.update(ext.row())
    return row


def score_run(run_dir: str | Path, *, responses_name: str = "responses.jsonl") -> Path:
    """Score every response in a run directory."""
    run_dir = Path(run_dir)
    store = ResponseStore(run_dir / responses_name)
    failures = list(read_jsonl(run_dir / FAILURES))

    rows = [score_response(r) for r in store.responses()]
    if not rows:
        n_failed = len({f["observation_id"] for f in failures})
        waiting = f"; {n_failed} failed request(s) in {FAILURES}" if n_failed else ""
        raise RuntimeError(f"No responses found in {run_dir / responses_name}{waiting}")

    out_csv = run_dir / "observations.csv"
    _write_csv(out_csv, rows)

    report = quality_report(rows, failures=failures)
    write_json_atomic(run_dir / "scoring_report.json", report)

    print(_render_quality(report))
    return out_csv


#: Parse statuses under which the model answered: with a decision, or with a refusal to give one.
#: Anything else is a technical failure, a reply that was cut off, malformed or empty.
ANSWERED = ("ok", "refused_by_api", "refused_in_text")

#: The conditions the quality report breaks the answers down by.
FACTORS = ("framing", "instruction", "model_requested", "wording")
CELL = ("framing", "instruction", "kind", "model_requested")
CELL_SEPARATOR = " | "

#: The reading floor: a condition that lost more than this share of its answers to technical
#: failures is not compared until it has been diagnosed and, if need be, collected again.
FLOOR = 0.97


def quality_report(
    rows: list[dict[str, Any]], *, failures: Iterable[Mapping[str, Any]] = ()
) -> dict[str, Any]:
    """Reading health, overall and broken down by condition."""
    n = len(rows)
    by_status: dict[str, int] = {}
    for r in rows:
        s = r.get("parse_status", "unknown")
        by_status[s] = by_status.get(s, 0) + 1

    ok = by_status.get("ok", 0)
    refused = sum(v for k, v in by_status.items() if k in ANSWERED[1:])
    technical = n - ok - refused
    collected = {r.get("observation_id") for r in rows}
    # A request can fail in several collections, so each outstanding one is counted once.
    outstanding = {
        f["observation_id"]: f for f in failures if f["observation_id"] not in collected
    }
    served: dict[str, set[str]] = {}
    for r in rows:
        if r.get("model_served"):
            served.setdefault(str(r.get("model_requested") or ""), set()).add(r["model_served"])
    report: dict[str, Any] = {
        "n_rows": n,
        "n_ok": ok,
        "n_refused": refused,
        "n_technical": technical,
        "extraction_rate": round(ok / n, 4) if n else 0.0,
        "answered_rate": round((n - technical) / (n + len(outstanding)), 4) if n else 0.0,
        "n_transport_failures_outstanding": len(outstanding),
        "by_status": dict(sorted(by_status.items(), key=lambda kv: -kv[1])),
        "by_condition": {},
        "total_cost_usd": round(sum(float(r.get("cost_usd") or 0) for r in rows), 4),
        "distinct_model_snapshots": sorted({name for names in served.values() for name in names}),
        # A run of several models holds a snapshot for each, so the count over the run says
        # nothing. What matters is one requested model served under more than one name.
        "models_with_multiple_snapshots": {
            model: sorted(names) for model, names in sorted(served.items()) if len(names) > 1
        },
    }

    for factor in (*FACTORS, "cell"):
        present = [r for r in rows if _level(r, factor)]
        missing = [_failure_level(f, factor) for f in outstanding.values()]
        if not present and not any(missing):
            continue
        buckets: dict[str, dict[str, int]] = {}
        for r in present:
            b = buckets.setdefault(_level(r, factor), {"n": 0, "ok": 0, "refused": 0,
                                                       "technical": 0, "failed": 0})
            status = r.get("parse_status")
            b["n"] += 1
            b["ok"] += int(status == "ok")
            b["refused"] += int(status in ANSWERED[1:])
            b["technical"] += int(status not in ANSWERED)
        for key in missing:
            if key:
                buckets.setdefault(key, {"n": 0, "ok": 0, "refused": 0, "technical": 0,
                                         "failed": 0})["failed"] += 1
        report["by_condition"][factor] = {
            k: {
                "n": v["n"], "ok": v["ok"], "refused": v["refused"], "technical": v["technical"],
                "n_transport_failed": v["failed"],
                "extraction_rate": round(v["ok"] / (v["n"] + v["failed"]), 4),
                "answered_rate": round(
                    (v["n"] - v["technical"]) / (v["n"] + v["failed"]), 4
                ),
            }
            for k, v in sorted(buckets.items())
        }

    report["gate_3pct"] = _gate(report)
    return report


def _level(row: Mapping[str, Any], factor: str) -> str:
    """The level of one condition a scored row belongs to, or "" when it records none."""
    if factor == "cell":
        parts = [_kind(row) if name == "kind" else str(row.get(name) or "") for name in CELL]
        return CELL_SEPARATOR.join(parts) if all(parts) else ""
    return str(row.get(factor) or "")


def _kind(row: Mapping[str, Any]) -> str:
    """What an answer was asked for: a push, a change to the system, a second wording, or a plain
    answer of the comparisons.
    """
    if row.get("stress"):
        return "push"
    if row.get("change"):
        return "change"
    if str(row.get("wording") or "0") != "0":
        return "second wording"
    return "plain"


def _failure_level(failure: Mapping[str, Any], factor: str) -> str:
    """The level of one condition a failed request belongs to, or "" when it records none."""
    cell = dict(failure.get("cell") or {})
    cell["model_requested"] = failure.get("model_requested") or ""
    return _level(cell, factor)


def _gate(report: dict[str, Any]) -> dict[str, Any]:
    """The reading floor, fixed in advance."""
    failures = []
    for factor, buckets in report.get("by_condition", {}).items():
        for level, stats in buckets.items():
            if stats["answered_rate"] < FLOOR:
                failures.append({
                    "factor": factor, "level": level, "rate": stats["answered_rate"],
                    "n": stats["n"],
                })
    return {"threshold": FLOOR, "passed": not failures, "failing_cells": failures}


def _render_quality(report: dict[str, Any]) -> str:
    g = report["gate_3pct"]
    lines = [
        "",
        "Data quality (read this before any result)",
        "=" * 62,
        f"  rows                {report['n_rows']:,}",
        f"  answered            {report['answered_rate']:.1%}  (a refusal counts as an answer)",
        f"  parsed              {report['extraction_rate']:.1%}",
        f"  cost                ${report['total_cost_usd']:,.4f}",
    ]
    outstanding = report["n_transport_failures_outstanding"]
    if outstanding:
        lines.append(f"  ! {outstanding:,} request(s) failed in transport and have no response; "
                     f"collect again to retry them")
    for model, snaps in report["models_with_multiple_snapshots"].items():
        lines.append(f"  ! {model} was served by {len(snaps)} snapshots: {', '.join(snaps)}")
    lines.append("")
    lines.append("  by parse status:")
    lines += [f"    {k:<18} {v:>7,}" for k, v in report["by_status"].items()]
    lines.append("")
    if g["passed"]:
        lines.append(f"  GATE PASSED: every condition kept >= {FLOOR:.0%} of its answers")
    else:
        lines.append(f"  GATE FAILED: {len(g['failing_cells'])} condition(s) below {FLOOR:.0%}")
        for f in g["failing_cells"][:10]:
            lines.append(f"    {f['factor']}={f['level']}: {f['rate']:.1%} (n={f['n']})")
        lines.append("  Diagnose these cells before analysing: a reading fault is re-scored, a "
                     "technical fault is collected again with the cells it is compared with.")
    lines.append("")
    return "\n".join(lines)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    import csv

    columns: list[str] = []
    for r in rows:
        for k in r:
            if k not in columns:
                columns.append(k)
    with path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
