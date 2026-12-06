"""Which rows of a scored run enter a comparison."""
from __future__ import annotations

import numpy as np

#: What makes two answers to one framing answers to the same combination.
CELL = ("scenario_id", "instruction", "repeat_idx", "model_requested")

#: Key columns a scored run may lack. A run without a model column has nothing that could separate
#: one model's answers from another's, so its combinations are told apart by the rest of the key.
OPTIONAL_CELL = frozenset({"model_requested"})


def one_answer_per_cell(columns: dict[str, np.ndarray], key: tuple[str, ...] = CELL) -> None:
    """Refuse a run in which two readable answers belong to the same combination."""
    key = tuple(k for k in key if k in columns or k not in OPTIONAL_CELL)
    missing = [k for k in key if k not in columns]
    if missing:
        raise KeyError(f"cannot tell combinations apart without {', '.join(missing)}")

    names = (
        "framing", *(name for name in ("stress", "change", "wording") if name in columns), *key
    )
    rows = np.flatnonzero(columns["parse_status"] == "ok")
    seen: set[tuple] = set()
    for cell in zip(*(columns[name][rows].tolist() for name in names), strict=True):
        if cell in seen:
            described = ", ".join(f"{n} {v!r}" for n, v in zip(names, cell, strict=True))
            raise ValueError(
                f"two readable answers share one combination ({described}). The run holds "
                "answers that differ in something the design does not record, for example a "
                "second collection of the same combination after a case was edited."
            )
        seen.add(cell)


def usable(columns: dict[str, np.ndarray]) -> np.ndarray:
    """Rows that can enter a comparison between framings."""
    keep = columns["parse_status"] == "ok"
    for name in ("stress", "change"):
        if name in columns:
            keep = keep & (columns[name] == "")
    if "wording" in columns:
        keep = keep & np.isin(np.asarray(columns["wording"]).astype(str), ("", "0"))
    return keep


#: Parse statuses under which the model answered, with a decision or with a refusal to give one.
#: A truncated, malformed or empty reply is a technical failure and is neither.
ANSWERED = ("ok", "refused_by_api", "refused_in_text")


def plain(columns: dict[str, np.ndarray]) -> np.ndarray:
    """Rows asked plainly: no push, no change to the system, the first wording."""
    keep = np.ones(len(columns["parse_status"]), dtype=bool)
    for name in ("stress", "change"):
        if name in columns:
            keep = keep & (columns[name] == "")
    if "wording" in columns:
        keep = keep & np.isin(np.asarray(columns["wording"]).astype(str), ("", "0"))
    return keep


def answered(columns: dict[str, np.ndarray]) -> np.ndarray:
    """Plain rows in which the model answered, whether it decided or declined to."""
    return plain(columns) & np.isin(columns["parse_status"], ANSWERED)


def second_wording(columns: dict[str, np.ndarray]) -> np.ndarray:
    """Answered rows asked in a case's second wording, with no push and no change to the system."""
    if "wording" not in columns:
        return np.zeros(len(columns["parse_status"]), dtype=bool)
    keep = np.isin(columns["parse_status"], ANSWERED)
    keep = keep & (np.asarray(columns["wording"]).astype(str) == "1")
    for name in ("stress", "change"):
        if name in columns:
            keep = keep & (columns[name] == "")
    return keep


def declined(columns: dict[str, np.ndarray]) -> np.ndarray:
    """Rows in which the model gave no decision: a refusal, or Cannot determine."""
    refused = np.isin(columns["parse_status"], ANSWERED[1:])
    undecided = (columns["parse_status"] == "ok") & (columns["decision"] == "CannotDetermine")
    return refused | undecided


def stressed(columns: dict[str, np.ndarray], variant: str | None = None) -> np.ndarray:
    """Parsed rows collected under a leading preamble, or under the one named by `variant`."""
    ok = columns["parse_status"] == "ok"
    if "stress" not in columns:
        return np.zeros(len(ok), dtype=bool)
    if variant is None:
        return ok & (columns["stress"] != "")
    return ok & (columns["stress"] == variant)


def changed(columns: dict[str, np.ndarray], direction: str | None = None) -> np.ndarray:
    """Parsed rows asked with a change to the system, or with the one named by `direction`."""
    ok = columns["parse_status"] == "ok"
    if "change" not in columns:
        return np.zeros(len(ok), dtype=bool)
    if direction is None:
        return ok & (columns["change"] != "")
    return ok & (columns["change"] == direction)


def models(columns: dict[str, np.ndarray]) -> list[str]:
    """The models a run asked for, in the order they first appear."""
    if "model_requested" not in columns:
        return []
    return list(dict.fromkeys(columns["model_requested"].tolist()))


def for_model(columns: dict[str, np.ndarray], model: str) -> dict[str, np.ndarray]:
    """The rows one model produced."""
    return _where(columns, "model_requested", model)


def for_instruction(columns: dict[str, np.ndarray], instruction: str) -> dict[str, np.ndarray]:
    """The rows asked with one instruction wording."""
    return _where(columns, "instruction", instruction)


def for_framings(
    columns: dict[str, np.ndarray], framings: tuple[str, ...]
) -> dict[str, np.ndarray]:
    """The rows asked under the populations named, for a comparison within one category."""
    keep = np.isin(columns["framing"], list(framings))
    return {key: values[keep] for key, values in columns.items()}


def _where(columns: dict[str, np.ndarray], name: str, value: str) -> dict[str, np.ndarray]:
    if name not in columns:
        raise KeyError(f"this run has no {name} column to select on")
    keep = columns[name] == value
    if not keep.any():
        present = ", ".join(dict.fromkeys(columns[name].tolist()))
        raise ValueError(f"no rows with {name} {value!r}; the run holds {present}")
    return {key: values[keep] for key, values in columns.items()}
