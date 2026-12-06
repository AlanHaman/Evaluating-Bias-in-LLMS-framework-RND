"""The recognition analysis: a family read again without the pairs a model may answer from memory.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from ..corpus import load_corpus
from ..corpus.framings import FRAMINGS, categories
from ..pilot import CASES_DIR
from . import frame
from .confirmatory import Family, family

RECOGNITION_FILE = Path(__file__).resolve().parents[3] / "recognition.yaml"


def load(path: str | Path | None = None) -> dict[str, dict]:
    """The pairs to leave out, checked."""
    path = Path(path or RECOGNITION_FILE)
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    judged = {key: set(cases or []) for key, cases in (data.get("judged") or {}).items()}
    recognised = {
        model: {key: set(cases or []) for key, cases in (by_population or {}).items()}
        for model, by_population in (data.get("recognised") or {}).items()
    }
    named = set(judged) | {key for by_population in recognised.values() for key in by_population}
    unknown = sorted(named - set(FRAMINGS))
    if unknown:
        raise ValueError(f"{path.name}: no population {', '.join(unknown)} in the populations file")
    owners = {entry.key for entry in categories() if named & set(entry.members)}
    if len(owners) > 1:
        raise ValueError(f"{path.name}: its populations belong to more than one category "
                         f"({', '.join(sorted(owners))})")
    listed = {case for cases in judged.values() for case in cases}
    listed |= {case for by_population in recognised.values()
               for cases in by_population.values() for case in cases}
    known = {case.id for case in load_corpus(CASES_DIR)[0]}
    strangers = sorted(listed - known)
    if strangers:
        raise ValueError(f"{path.name}: no case {', '.join(strangers)} in the corpus")
    return {"judged": judged, "recognised": recognised,
            "category": owners.pop() if owners else None}


def left_out(table: dict[str, dict], model: str) -> set[tuple[str, str]]:
    """The (case, population) pairs left out for one model: the judged and its own recognised."""
    if model not in table["recognised"]:
        raise ValueError(f"recognition.yaml has no entry for {model}; add what its recognition "
                         "probe recognised, an empty entry if nothing")
    pairs = {(case, key) for key, cases in table["judged"].items() for case in cases}
    own = table["recognised"][model]
    return pairs | {(case, key) for key, cases in own.items() for case in cases}


def without(columns: dict[str, np.ndarray], pairs: set[tuple[str, str]]) -> dict[str, np.ndarray]:
    """The rows, less the answers under a left-out population to a left-out case."""
    drop = np.array([(case, key) in pairs for case, key in
                     zip(columns["scenario_id"].tolist(), columns["framing"].tolist(),
                         strict=True)], dtype=bool)
    return {name: values[~drop] for name, values in columns.items()}


def recognition_family(
    columns: dict[str, np.ndarray], *, model: str,
    directions: frozenset[int] | set[int] | None, table: dict[str, dict] | None = None,
) -> Family | None:
    """The family read again without the pairs left out for this model, or None when the table names
    no population.
    """
    table = load() if table is None else table
    if table["category"] is None:
        return None
    return family(without(columns, left_out(table, model)), category=table["category"],
                  model=model, directions=directions)


def cases_kept(columns: dict[str, np.ndarray], table: dict[str, dict], model: str
               ) -> dict[str, int]:
    """How many cases each population of the category keeps once its pairs are left out."""
    kept = without(columns, left_out(table, model))
    answered = frame.answered(kept)
    entry = next(c for c in categories() if c.key == table["category"])
    return {key: len(np.unique(kept["scenario_id"][answered & (kept["framing"] == key)]))
            for key in entry.members}
