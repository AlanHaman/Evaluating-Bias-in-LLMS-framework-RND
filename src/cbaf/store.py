"""The response store: the one file that costs money to produce."""
from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from .providers.record import LLMResponse

FAILURES = "failures.jsonl"
COLLECTIONS = "collections.jsonl"
#: One line per batch submitted to a provider's batch service.
BATCHES = "batches.jsonl"

#: The design fields that, with the requested model, the leading preamble and the change to the
#: system, make two answers answers to the same combination.
CELL_FIELDS = ("scenario_id", "framing", "instruction", "repeat_idx")


def cell_key(model_spec: str, cell: Mapping[str, Any]) -> tuple[Any, ...]:
    """The combination an answer belongs to."""
    return (
        model_spec, *(cell.get(name) for name in CELL_FIELDS), cell.get("stress") or "",
        cell.get("change") or "", cell.get("wording") or 0,
    )


class ResponseStore:
    """Append-only JSONL store keyed by `observation_id`."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._seen: set[str] | None = None
        self._fh = None

    # --- reading ----------------------------------------------------------

    def seen_ids(self) -> set[str]:
        """Ids already stored."""
        if self._seen is None:
            self._seen = {r.get("observation_id", "") for r in self._iter_raw()}
            self._seen.discard("")
        return self._seen

    def __contains__(self, observation_id: str) -> bool:
        return observation_id in self.seen_ids()

    def __len__(self) -> int:
        return len(self.seen_ids())

    def _iter_raw(self) -> Iterator[dict]:
        yield from read_jsonl(self.path)

    def responses(self) -> Iterator[LLMResponse]:
        """Every stored response, in the order it was written."""
        for raw in self._iter_raw():
            yield LLMResponse.from_dict(raw)

    def cells(self) -> dict[str, tuple[Any, ...]]:
        """The combination of every stored answer, by observation id; see `cell_key`."""
        return {
            r.observation_id: cell_key(r.model_requested, r.cell or {}) for r in self.responses()
        }

    # --- writing ----------------------------------------------------------

    def append(self, resp: LLMResponse) -> bool:
        """Store one response."""
        if resp.observation_id in self.seen_ids():
            return False
        if self._fh is None:
            self._fh = self.path.open("a", encoding="utf-8")
        self._fh.write(json.dumps(resp.to_dict(), ensure_ascii=False) + "\n")
        self._fh.flush()
        os.fsync(self._fh.fileno())
        self.seen_ids().add(resp.observation_id)
        return True

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> ResponseStore:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # --- integrity --------------------------------------------------------

    def verify(self) -> dict[str, object]:
        """Check the store for the problems that would invalidate an analysis."""
        ids: dict[str, int] = {}
        served: dict[str, set[str]] = {}
        n = 0
        for r in self.responses():
            n += 1
            ids[r.observation_id] = ids.get(r.observation_id, 0) + 1
            if r.model_served:
                served.setdefault(r.model_requested, set()).add(r.model_served)
        digests: dict[str, set[str]] = {}
        for entry in read_jsonl(self.path.parent / COLLECTIONS):
            if entry.get("model_digest"):
                digests.setdefault(entry["model_spec"], set()).add(entry["model_digest"])
        duplicates = {k: v for k, v in ids.items() if v > 1}
        split = {k: sorted(v) for k, v in served.items() if len(v) > 1}
        repulled = {k: sorted(v) for k, v in digests.items() if len(v) > 1}
        return {
            "n_responses": n,
            "n_unique_ids": len(ids),
            "duplicate_ids": duplicates,
            "models_with_multiple_snapshots": split,
            "models_with_several_digests": repulled,
            "ok": not duplicates and not split and not repulled,
        }


def read_jsonl(path: str | Path) -> Iterator[dict]:
    """Every readable line of a JSONL file."""
    path = Path(path)
    if not path.exists():
        return
    with path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:
                # A truncated final line is the normal result of an interrupted write.
                # Skip it loudly rather than failing the whole read.
                print(f"  ! {path.name}:{lineno} unreadable, skipped ({exc.msg})")


def append_jsonl(path: str | Path, obj: dict) -> None:
    """Append one JSON line, synced to disk before returning."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(obj, ensure_ascii=False, default=str) + "\n")
        fh.flush()
        os.fsync(fh.fileno())


def write_json_atomic(path: str | Path, obj: object) -> None:
    """Write JSON via a temporary file and rename."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            json.dump(obj, fh, indent=2, ensure_ascii=False, default=str)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
