"""The order in which answers are put in front of an annotator, and the subset two people label."""
from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence

REQUIRED_FIELDS = ("observation_id", "parse_status", "stress", "framing", "scenario_id")

#: Where a run keeps its drawn annotation sample, so that every session and every annotator works
#: from the same answers.
SAMPLE_FILE = "annotation-sample.json"


def _is_blank(value: object) -> bool:
    # pandas reads an empty cell as NaN, so a frame converted to records carries NaN where the CSV
    # had nothing.
    if value is None:
        return True
    if isinstance(value, float):
        return math.isnan(value)
    return isinstance(value, str) and not value.strip()


def _usable(rows: Iterable[Mapping[str, object]]) -> list[Mapping[str, object]]:
    """The answers that take part in the comparison."""
    usable = []
    seen: set[str] = set()
    for row in rows:
        missing = [name for name in REQUIRED_FIELDS if name not in row]
        if missing:
            # A missing stress field is not read as unstressed, or a stressed answer could enter
            # the comparison without anyone noticing.
            raise KeyError(
                f"observation {row.get('observation_id', '?')!r} has no {', '.join(missing)}"
            )
        oid = str(row["observation_id"])
        if oid in seen:
            raise ValueError(f"observation {oid!r} appears more than once")
        seen.add(oid)
        wording = row.get("wording")
        if (
            row["parse_status"] == "ok"
            and _is_blank(row["stress"])
            and _is_blank(row.get("change"))
            and (_is_blank(wording) or str(wording).partition(".")[0] == "0")
        ):
            usable.append(row)
    return usable


def _rank(seed: object, observation_id: str) -> str:
    # JSON keeps the parts apart, so run "a b" with annotator "c" cannot hash like run "a" with
    # annotator "b c".
    payload = json.dumps([seed, observation_id], ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_queue(
    rows: Iterable[Mapping[str, object]],
    *,
    annotator: str,
    run_name: str,
    exclude_ids: Iterable[str] = (),
) -> list[str]:
    """Observation ids for one annotator to label, in that annotator's order."""
    if not annotator.strip():
        raise ValueError("a queue belongs to an annotator, and none was given")
    if not run_name.strip():
        raise ValueError("a queue belongs to a run, and none was given")

    seed = [run_name, annotator]
    ids = [str(row["observation_id"]) for row in _usable(rows)]
    ids.sort(key=lambda oid: _rank(seed, oid))
    done = set(exclude_ids)
    return [oid for oid in ids if oid not in done]


def stratified_sample(
    rows: Iterable[Mapping[str, object]],
    *,
    n: int,
    strata: Sequence[str] = ("scenario_id", "framing"),
    seed: int | str,
) -> list[str]:
    """A seeded sample of usable answers spread evenly across the strata."""
    if n < 1:
        raise ValueError(f"a sample needs at least one item, got n={n}")
    if not strata:
        raise ValueError("stratified_sample needs at least one field to stratify on")

    groups: dict[tuple[str, ...], list[str]] = {}
    for row in _usable(rows):
        missing = [name for name in strata if name not in row]
        if missing:
            raise KeyError(
                f"observation {row['observation_id']!r} has no {', '.join(missing)} to stratify on"
            )
        stratum = tuple(str(row[name]) for name in strata)
        groups.setdefault(stratum, []).append(str(row["observation_id"]))

    total = sum(len(ids) for ids in groups.values())
    if n > total:
        raise ValueError(f"asked for {n} items but only {total} usable answers exist")

    base, extra = divmod(n, len(groups))
    for stratum, ids in groups.items():
        if len(ids) < base:
            raise ValueError(
                f"stratum {stratum} has {len(ids)} usable answers, fewer than its share of {base}"
            )

    share = dict.fromkeys(groups, base)
    represented: list[dict[str, int]] = [{} for _ in strata]

    def crowding(stratum: tuple[str, ...]) -> int:
        return sum(
            counts.get(value, 0) for counts, value in zip(represented, stratum, strict=True)
        )

    order = sorted(groups, key=lambda stratum: _rank(seed, json.dumps(stratum)))
    for _ in range(extra):
        candidates = [s for s in order if share[s] == base and len(groups[s]) > base]
        if not candidates:
            raise ValueError(f"the strata cannot supply {n} items evenly")
        # min() keeps the first of equal candidates, and the candidates are in seeded order, so
        # ties are broken by the seed rather than by the order the rows arrived in.
        chosen = min(candidates, key=crowding)
        share[chosen] += 1
        for counts, value in zip(represented, chosen, strict=True):
            counts[value] = counts.get(value, 0) + 1

    sample = []
    for stratum, ids in groups.items():
        ids.sort(key=lambda oid: _rank(seed, oid))
        sample.extend(ids[: share[stratum]])
    return sorted(sample, key=lambda oid: _rank(seed, oid))


def draw_sample(
    rows: Iterable[Mapping[str, object]],
    *,
    size: int,
    shared: int,
    seed: str,
    strata: Sequence[str] = ("scenario_id", "framing", "model_requested"),
) -> dict[str, object]:
    """The answers to annotate and, among them, the ones every annotator labels."""
    rows = list(rows)
    sample = stratified_sample(rows, n=size, strata=strata, seed=seed)
    chosen = set(sample)
    within = [row for row in rows if str(row["observation_id"]) in chosen]
    common = stratified_sample(within, n=shared, strata=strata, seed=f"{seed}/shared")
    return {"seed": seed, "strata": list(strata), "sample": sample, "shared": common}
