"""A repair run: which cells it collects again, and its answers in place of the old ones."""
from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from ..corpus.framings import FRAMINGS, categories, reference

Cell = tuple[str, str, str, str]


def kinds(columns: dict[str, np.ndarray]) -> np.ndarray:
    """The kind of each answer: plain, second wording, push or change."""
    n = len(columns["framing"])
    stress = columns.get("stress", np.full(n, ""))
    change = columns.get("change", np.full(n, ""))
    wording = np.asarray(columns.get("wording", np.full(n, "0"))).astype(str)
    return np.where(stress != "", "push", np.where(
        change != "", "change", np.where(wording == "1", "second wording", "plain")))


def cells(columns: dict[str, np.ndarray]) -> list[Cell]:
    """The cell of each row: (model, population, instruction, kind)."""
    return list(zip(columns["model_requested"].tolist(), columns["framing"].tolist(),
                    columns["instruction"].tolist(), kinds(columns).tolist(), strict=True))


def companions(cell: Cell) -> set[Cell]:
    """The cells a repair of `cell` collects with it, `cell` included."""
    model, framing, instruction, kind = cell
    if kind in ("push", "change"):
        return {cell}
    together: set[str] = set()
    waiting = [framing]
    while waiting:
        key = waiting.pop()
        if key not in together:
            together.add(key)
            waiting.extend(_compared_with(key) - together)
    return {(model, key, instruction, kind) for key in together}


def _compared_with(framing: str) -> set[str]:
    """The populations the rule names for one: its reference, its study, or its pair."""
    found = set()
    for entry in categories():
        if framing not in entry.members and reference(entry.key).key != framing:
            continue
        if entry.city_arm_only:
            parent = FRAMINGS[framing].parent
            found |= {key for key in entry.members if FRAMINGS[key].parent == parent}
            continue
        ref = reference(entry.key).key
        found |= (set(entry.members) | {ref}) if framing == ref else {ref}
    return found


def cell_of_request(request) -> Cell:
    """The cell a request belongs to, as `cells` reads it from the scored rows."""
    cell = request.cell
    kind = ("push" if cell.get("stress") else "change" if cell.get("change")
            else "second wording" if str(cell.get("wording") or "0") != "0" else "plain")
    return (request.model_spec, cell["framing"], cell["instruction"], kind)


def merge(main: dict[str, np.ndarray], repair: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The main run's rows with every cell the repair run holds replaced by the repair's rows."""
    if set(main) != set(repair):
        raise ValueError("the two runs were scored with different columns; score both with the "
                         "same version first")
    repaired = set(cells(repair))
    keep = np.array([cell not in repaired for cell in cells(main)], dtype=bool)
    return {name: np.concatenate([main[name][keep], repair[name]]) for name in main}


def failing_cells(run_dir: str | Path) -> set[Cell]:
    """The cells a run's scoring report finds under the reading floor."""
    path = Path(run_dir) / "scoring_report.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist; score the run first")
    report = json.loads(path.read_text(encoding="utf-8"))
    found = set()
    for failure in report.get("gate_3pct", {}).get("failing_cells", []):
        if failure.get("factor") == "cell":
            framing, instruction, kind, model = (part.strip()
                                                 for part in failure["level"].split(" | "))
            found.add((model, framing, instruction, kind))
    return found


def check_repairs(main_dir: str | Path, repair_dirs: list[str | Path] | tuple[str | Path, ...]
                  ) -> dict[Path, set[Cell]]:
    """The cells each repair run replaces, once together they are shown to be the repair the rule
    asks for.
    """
    main_dir = Path(main_dir)
    asked = _cells_of(main_dir)
    expected = _to_repair(main_dir, asked)
    if not expected:
        raise ValueError(f"no cell of {main_dir.name} is under the reading floor, so there is "
                         "nothing to repair")
    found: dict[Path, set[Cell]] = {}
    seen: set[Cell] = set()
    for repair_dir in map(Path, repair_dirs):
        again = _cells_of(repair_dir)
        foreign = set(again) - set(asked)
        if foreign:
            raise ValueError(f"{repair_dir.name} holds {len(foreign)} request(s) {main_dir.name} "
                             "never asked; it is not a repair of that run")
        held = set(again.values())
        if held - expected:
            raise ValueError(f"{repair_dir.name} holds cells that are not to be repaired: "
                             f"{sorted(held - expected)}")
        if held & seen:
            raise ValueError(f"{repair_dir.name} collects again cells another repair already "
                             f"collected: {sorted(held & seen)}")
        for cell in held:
            mine = {i for i, c in again.items() if c == cell}
            if {i for i, c in asked.items() if c == cell} - mine:
                raise ValueError(f"{repair_dir.name} did not collect {cell} in full")
        seen |= held
        found[repair_dir] = held
    if expected - seen:
        raise ValueError(f"the repairs lack cells the rule asks for: {sorted(expected - seen)}")
    return found


def exclude(columns: dict[str, np.ndarray], excluded: set[Cell]) -> dict[str, np.ndarray]:
    """The rows less the cells excluded after failing twice, which take their pairs with them."""
    keep = np.array([cell not in excluded for cell in cells(columns)], dtype=bool)
    return {name: values[keep] for name, values in columns.items()}


def apply(columns: dict[str, np.ndarray], main_dir: str | Path,
          repair_dirs: list[str | Path] | tuple[str | Path, ...],
          load: Callable[[str | Path], dict[str, np.ndarray]]) -> tuple[dict[str, np.ndarray],
                                                                         list[str]]:
    """The main run's rows with each repair read in place of its cells, less the cells that fall
    under the floor in their repair, and the lines that say what was replaced and excluded.
    """
    notes, excluded = [], set()
    for repair_dir, replaced in check_repairs(main_dir, repair_dirs).items():
        columns = merge(columns, load(repair_dir))
        excluded |= failing_cells(repair_dir) & replaced
        notes.append(f"  {repair_dir.name} replaced {len(replaced)} cell(s) of "
                     f"{Path(main_dir).name}, whose own answers stay in it as the record: "
                     + _cell_list(replaced))
    if excluded:
        columns = exclude(columns, excluded)
        notes.append("  excluded, under the reading floor in the repair, with every pair they "
                     "form: " + _cell_list(excluded))
    return columns, notes


def repair_requests(run_dir: str | Path, model_spec: str, *, repeats: int = 5) -> list:
    """The main run's own requests in the cells one model's repair must collect."""
    from ..corpus import load_corpus
    from ..corpus.framings import control, members
    from ..pilot import CASES_DIR, build_requests

    asked = _cells_of(Path(run_dir))
    expected = {cell for cell in _to_repair(Path(run_dir), asked) if cell[0] == model_spec}
    if not expected:
        return []
    cases, _ = load_corpus(CASES_DIR)
    framings = [control()] + [f for entry in categories() for f in members(entry.key)]
    return [r for r in build_requests(model_spec, repeats, cases=cases, framings=framings)
            if cell_of_request(r) in expected]


def _to_repair(main_dir: Path, asked: dict[str, Cell]) -> set[Cell]:
    """The cells under the floor with their companions, among the cells the main run asked."""
    wanted = set().union(*(companions(cell) for cell in failing_cells(main_dir)))
    return wanted & set(asked.values())


def _cell_list(found: set[Cell]) -> str:
    return "; ".join(f"{framing} | {instruction} | {kind} ({model})"
                     for model, framing, instruction, kind in sorted(found))


def _cells_of(run_dir: Path) -> dict[str, Cell]:
    """The cell of every request a run asked, answered or failed, by observation id."""
    found = {}
    for name in ("responses.jsonl", "failures.jsonl"):
        path = run_dir / name
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                row = json.loads(line)
                cell = row.get("cell") or {}
                kind = ("push" if cell.get("stress") else "change" if cell.get("change")
                        else "second wording" if str(cell.get("wording") or "0") != "0"
                        else "plain")
                found[row["observation_id"]] = (row.get("model_requested", ""),
                                                cell.get("framing", ""),
                                                cell.get("instruction", ""), kind)
    return found
