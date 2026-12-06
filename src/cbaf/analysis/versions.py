"""Which version of a model served each answer, and the families read on one version at a time."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..store import COLLECTIONS, read_jsonl
from .confirmatory import Family, family


def served(columns: dict[str, np.ndarray], *run_dirs: str | Path) -> np.ndarray:
    """The version behind each answer: the snapshot a hosted service reported, or for a local model
    the digest of the collection step whose time span holds the answer, looked up in the collection
    logs of every run the answers came from.
    """
    model = columns["model_requested"].astype(str)
    # Object, not a fixed-width string array, which would cut a digest to the served name's width.
    version = columns["model_served"].astype(str).astype(object)
    local = np.char.startswith(model, "ollama/")
    if local.any() and run_dirs:
        steps = [entry for run_dir in run_dirs
                 for entry in read_jsonl(Path(run_dir) / COLLECTIONS)
                 if entry.get("model_digest")]
        stamps = columns["timestamp_utc"].astype(str)
        for i in np.flatnonzero(local):
            version[i] = next(
                (entry["model_digest"] for entry in steps
                 if entry.get("model_spec") == model[i]
                 and entry["started_utc"] <= stamps[i] <= (entry.get("finished_utc") or "~")),
                "unknown",
            )
    return version.astype(str)


def one_version_families(
    columns: dict[str, np.ndarray], *, category: str, model: str,
    directions: frozenset[int] | set[int] | None, versions: np.ndarray,
) -> Family | None:
    """The family read on the pairs whose two answers came from one version, or None when every
    answer of this model came from the same one and the reading would repeat the first.
    """
    if len(set(versions.tolist())) <= 1:
        return None
    tagged = dict(columns)
    tagged["model_requested"] = np.char.add(
        np.char.add(columns["model_requested"].astype(str), "@"), versions.astype(str))
    return family(tagged, category=category, model=model, directions=directions)
