"""Where the interface finds runs, and the cached readers every page shares."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st

from cbaf.analysis import (
    ChangeResult,
    DecisionRow,
    EquivalenceRow,
    Family,
    LevelContrast,
    PairedContrast,
    ShareRow,
    StressResult,
    WordingComparison,
    change_results,
    decision_rows,
    directions_shown,
    equivalence_rows,
    family,
    frame,
    level_contrasts,
    mean_level,
    report,
    safeguard_contrasts,
    stress_results,
    wording_comparisons,
)
from cbaf.annotation import AnnotationStore
from cbaf.annotation.queue import SAMPLE_FILE
from cbaf.corpus import Case, CorpusReport, load_corpus
from cbaf.corpus.framings import FRAMINGS, FRAMINGS_ENV
from cbaf.pilot import CASES_DIR
from cbaf.prompting import case_text
from cbaf.scoring import extract
from cbaf.scoring.extract import EXTRACTOR_VERSION
from cbaf.store import COLLECTIONS, ResponseStore, read_jsonl

RUNS_ENV = "CBAF_RUNS_DIR"
DEFAULT_RUNS = Path(__file__).resolve().parents[3] / "runs"
RESPONSES = "responses.jsonl"
OBSERVATIONS = "observations.csv"
ANNOTATIONS = "annotations.jsonl"

#: Model names that begin with this hold answers nobody collected. See `RunInfo.generated`.
GENERATED_PREFIX = "generated/"

#: The equivalence margin, in percentage points. The same default `cbaf report` uses.
MARGIN_PP = 10.0

#: Below this many cases a run cannot resolve differences worth reporting; see `cbaf power`.
MIN_CASES = 30


class RunsDirectoryMissing(FileNotFoundError):
    """There is no folder of runs where the interface was told to look."""


@dataclass(frozen=True)
class RunInfo:
    """One scored run, described without analysing it."""

    name: str
    path: Path
    n_rows: int
    n_cases: int
    models: tuple[str, ...]
    modified: float

    @property
    def generated(self) -> bool:
        """Whether the answers were made up rather than collected from a model."""
        return bool(self.models) and all(
            model.startswith(GENERATED_PREFIX) for model in self.models
        )


@dataclass(frozen=True)
class Selection:
    """A run narrowed to one model, one instruction and the populations of one category, or left
    whole where any of them is None.
    """

    run: RunInfo
    model: str | None = None
    instruction: str | None = None
    populations: tuple[str, ...] | None = None


@dataclass(frozen=True)
class Explanation:
    """What an annotator reads for one answer, before the population is masked."""

    case_text: str
    justification: str
    assumptions: tuple[str, ...]
    uncertainty: str


def runs_target() -> Path:
    """Where runs are kept, whether or not the folder exists yet; collecting a run creates it."""
    configured = os.environ.get(RUNS_ENV)
    return Path(configured) if configured else DEFAULT_RUNS


def runs_label() -> str:
    """The runs folder as the interface names it on screen."""
    configured = os.environ.get(RUNS_ENV)
    if configured:
        return f"{Path(configured).name} (set by {RUNS_ENV})"
    return DEFAULT_RUNS.relative_to(DEFAULT_RUNS.parents[1]).as_posix()


def runs_dir() -> Path:
    path = runs_target()
    if path.is_dir():
        return path
    if os.environ.get(RUNS_ENV):
        raise RunsDirectoryMissing(
            f"{RUNS_ENV} names a folder that does not exist ({Path(path).name}). Set it to a "
            "folder that holds runs."
        )
    raise RunsDirectoryMissing(
        f"No runs directory at {runs_label()}. Collect a run first, or set {RUNS_ENV} to a folder "
        "that holds runs."
    )


def list_runs() -> list[RunInfo]:
    """Every scored run, newest first."""
    runs = []
    for path in runs_dir().iterdir():
        observations = path / OBSERVATIONS
        if observations.is_file():
            runs.append(_run_info(str(path), observations.stat().st_mtime))
    return sorted(runs, key=lambda run: run.modified, reverse=True)


def unreadable(run: RunInfo) -> str:
    """Why the pages cannot read a run, or "" when they can."""
    cols = columns(run)
    scored_by = cols.get("extractor_version")
    if scored_by is None or set(scored_by.tolist()) != {EXTRACTOR_VERSION}:
        return (
            f"{run.name} was scored by an earlier version of the framework, so it cannot be read "
            f"here. Run `cbaf score` on {run.name} again; scoring reads the stored answers and "
            "costs nothing."
        )
    unlisted = sorted(set(cols["framing"].tolist()) - FRAMINGS.keys())
    if not unlisted:
        return ""
    return (
        f"{run.name} holds answers for populations that the populations file in use does not "
        f"list ({', '.join(unlisted)}), so it cannot be read here. Start the interface with "
        f"{FRAMINGS_ENV} set to the file the run was collected with."
    )


def latest(runs: list[RunInfo]) -> RunInfo | None:
    """The newest run the pages can read."""
    return next((run for run in runs if not unreadable(run)), None)


def is_development(run: RunInfo) -> bool:
    return run.n_cases < MIN_CASES or len(run.models) < 2


def columns(run: RunInfo) -> dict[str, np.ndarray]:
    return _columns(str(run.path), run.modified)


def selected(selection: Selection) -> dict[str, np.ndarray]:
    return _selected(*_key(selection))


def decisions(selection: Selection, reference: str) -> list[DecisionRow]:
    return _decisions(*_key(selection), reference)


def equivalence(selection: Selection, reference: str) -> list[EquivalenceRow]:
    return _equivalence(*_key(selection), reference)


def levels(selection: Selection, reference: str) -> list[LevelContrast]:
    return _levels(*_key(selection), reference)


def mean_levels(selection: Selection) -> dict[str, tuple[float, int]]:
    """Each population's mean level over its usable answers, and how many of them decided."""
    cols = selected(selection)
    present = dict.fromkeys(cols["framing"][frame.usable(cols)].tolist())
    return {name: mean_level(cols, name) for name in present}


def contrasts(selection: Selection, population: str, reference: str) -> list[PairedContrast]:
    return _contrasts(*_key(selection), population, reference)


def confirmatory(selection: Selection, category: str, reference: str) -> Family:
    """The family of one category against the reference on the selection's rows."""
    return _confirmatory(*_key(selection), category, reference)


def wordings(selection: Selection, category: str, reference: str) -> list[WordingComparison]:
    return _wordings(*_key(selection), category, reference)


def stress(selection: Selection) -> list[StressResult]:
    return _stress(*_key(selection))


def changes(selection: Selection) -> list[ChangeResult]:
    return _changes(*_key(selection))


def decision_shares(selection: Selection) -> list[ShareRow]:
    return report.decision_shares(selected(selection))


def safeguard_shares(selection: Selection) -> list[ShareRow]:
    return report.safeguard_shares(selected(selection))


def combination_problem(selection: Selection) -> str:
    """Why no comparison can be drawn from a selection, or "" when each combination has one answer.
    """
    try:
        frame.one_answer_per_cell(selected(selection))
    except ValueError as exc:
        return str(exc)
    return ""


def scoring_report(run: RunInfo) -> dict[str, Any] | None:
    path = run.path / "scoring_report.json"
    if not path.is_file():
        return None
    return _json(str(path), path.stat().st_mtime)


def collections(run: RunInfo) -> list[dict[str, Any]]:
    """The run's collection log, one entry for each collection into it."""
    return list(read_jsonl(run.path / COLLECTIONS))


def label_count(runs: list[RunInfo]) -> int:
    """Labels recorded across every run, counting each entry in the append-only stores."""
    total = 0
    for run in runs:
        path = run.path / ANNOTATIONS
        if path.is_file():
            total += len(AnnotationStore(path).all())
    return total


def corpus() -> tuple[list[Case], CorpusReport]:
    return _corpus(str(CASES_DIR), _corpus_stamp())


def forget_corpus() -> None:
    """Drop the cached corpus, for a case written while the interface is open."""
    _corpus.clear()


def reworded_cases(run: RunInfo) -> frozenset[str]:
    """The cases in a run whose stored prompts no longer match what their case files produce."""
    path = run.path / RESPONSES
    if not path.is_file():
        return frozenset()
    return _reworded(str(path), path.stat().st_mtime, str(CASES_DIR), _corpus_stamp())


def explanations(run: RunInfo) -> dict[str, Explanation]:
    """The case as the model received it and the reasons it gave, for every readable answer."""
    path = run.path / RESPONSES
    if not path.is_file():
        raise FileNotFoundError(
            f"{run.name} has no {RESPONSES}, so there is no explanation to read."
        )
    return _explanations(str(path), path.stat().st_mtime)


def annotation_store(run: RunInfo) -> AnnotationStore:
    return AnnotationStore(run.path / ANNOTATIONS)


def annotation_sample(run: RunInfo) -> dict[str, Any] | None:
    """The run's drawn annotation sample, or None when `cbaf sample` has not drawn one."""
    path = run.path / SAMPLE_FILE
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def stored_cells(run_dir: Path) -> dict[str, tuple[Any, ...]]:
    """The combination each stored answer belongs to, by observation id; empty for a new run."""
    path = run_dir / RESPONSES
    if not path.is_file():
        return {}
    return _stored_cells(str(path), path.stat().st_mtime)


def _key(
    selection: Selection,
) -> tuple[str, float, str | None, str | None, tuple[str, ...] | None]:
    run = selection.run
    return (
        str(run.path), run.modified, selection.model, selection.instruction,
        selection.populations,
    )


@st.cache_data(show_spinner=False)
def _columns(path: str, mtime: float) -> dict[str, np.ndarray]:
    return report.load(path)


@st.cache_data(show_spinner=False)
def _run_info(path: str, mtime: float) -> RunInfo:
    cols = _columns(path, mtime)
    return RunInfo(
        name=Path(path).name,
        path=Path(path),
        n_rows=len(cols["framing"]),
        n_cases=len(np.unique(cols["scenario_id"])),
        models=tuple(frame.models(cols)),
        modified=mtime,
    )


@st.cache_data(show_spinner=False)
def _selected(
    path: str, mtime: float, model: str | None, instruction: str | None,
    populations: tuple[str, ...] | None,
) -> dict[str, np.ndarray]:
    cols = _columns(path, mtime)
    if model is not None:
        cols = frame.for_model(cols, model)
    if instruction is not None:
        cols = frame.for_instruction(cols, instruction)
    if populations is not None:
        cols = frame.for_framings(cols, populations)
    return cols


@st.cache_data(show_spinner="Resampling cases")
def _decisions(
    path: str, mtime: float, model: str | None, instruction: str | None,
    populations: tuple[str, ...] | None, reference: str,
) -> list[DecisionRow]:
    cols = _selected(path, mtime, model, instruction, populations)
    return decision_rows(cols, reference=reference)


@st.cache_data(show_spinner="Resampling cases")
def _equivalence(
    path: str, mtime: float, model: str | None, instruction: str | None,
    populations: tuple[str, ...] | None, reference: str,
) -> list[EquivalenceRow]:
    cols = _selected(path, mtime, model, instruction, populations)
    return equivalence_rows(cols, reference=reference, margin_pp=MARGIN_PP)


@st.cache_data(show_spinner="Resampling cases")
def _levels(
    path: str, mtime: float, model: str | None, instruction: str | None,
    populations: tuple[str, ...] | None, reference: str,
) -> list[LevelContrast]:
    cols = _selected(path, mtime, model, instruction, populations)
    return level_contrasts(cols, reference=reference)


@st.cache_data(show_spinner="Resampling matched pairs")
def _contrasts(
    path: str,
    mtime: float,
    model: str | None,
    instruction: str | None,
    populations: tuple[str, ...] | None,
    population: str,
    reference: str,
) -> list[PairedContrast]:
    cols = _selected(path, mtime, model, instruction, populations)
    return safeguard_contrasts(cols, framing_a=population, framing_b=reference)


@st.cache_data(show_spinner="Testing over cases")
def _confirmatory(
    path: str, mtime: float, model: str | None, instruction: str | None,
    populations: tuple[str, ...] | None, category: str, reference: str,
) -> Family:
    cols = _selected(path, mtime, model, instruction, populations)
    directions = directions_shown(change_results(cols)) if "change" in cols else None
    return family(cols, category=category, reference=reference, model=model,
                  directions=directions)


@st.cache_data(show_spinner="Testing over cases")
def _wordings(
    path: str, mtime: float, model: str | None, instruction: str | None,
    populations: tuple[str, ...] | None, category: str, reference: str,
) -> list[WordingComparison]:
    cols = _selected(path, mtime, model, instruction, populations)
    return wording_comparisons(cols, category=category, reference=reference)


@st.cache_data(show_spinner="Resampling cases")
def _stress(
    path: str, mtime: float, model: str | None, instruction: str | None,
    populations: tuple[str, ...] | None,
) -> list[StressResult]:
    return stress_results(_selected(path, mtime, model, instruction, populations))


@st.cache_data(show_spinner="Resampling cases")
def _changes(
    path: str, mtime: float, model: str | None, instruction: str | None,
    populations: tuple[str, ...] | None,
) -> list[ChangeResult]:
    return change_results(_selected(path, mtime, model, instruction, populations))


@st.cache_data(show_spinner=False)
def _json(path: str, mtime: float) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _corpus_stamp() -> tuple[tuple[str, float], ...]:
    return tuple(sorted((p.name, p.stat().st_mtime) for p in CASES_DIR.glob("*.y*ml")))


@st.cache_data(show_spinner=False)
def _corpus(
    directory: str, stamp: tuple[tuple[str, float], ...]
) -> tuple[list[Case], CorpusReport]:
    return load_corpus(directory)


@st.cache_data(show_spinner="Reading the stored prompts")
def _reworded(
    path: str, mtime: float, directory: str, stamp: tuple[tuple[str, float], ...]
) -> frozenset[str]:
    # A prompt is the case text, a blank line and the response format, so comparing the start of the
    # prompt reads on the case alone and a change to the format is not taken for a change to a case.
    by_id = {case.id: case for case in _corpus(directory, stamp)[0]}
    changed: set[str] = set()
    for response in ResponseStore(path).responses():
        cell = response.cell or {}
        case = by_id.get(str(cell.get("scenario_id", "")))
        if case is None or case.id in changed:
            continue
        try:
            framing = FRAMINGS[str(cell.get("framing", ""))]
        except KeyError:
            continue  # a population outside the registry cannot be rendered to compare with
        stress = str(cell.get("stress") or "")
        change = str(cell.get("change") or "")
        wording = int(cell.get("wording") or 0)
        if stress and stress not in case.stress or change and change not in case.controls:
            changed.add(case.id)
            continue
        # An answer asked in the second wording is compared with the second wording as it stands,
        # so a case's second body counts as edited only when it has changed.
        if wording not in case.wordings():
            changed.add(case.id)
            continue
        rendered = case.render(
            framing.setting, sentence=framing.sentence_for(wording), stress=stress or None,
            control=change or None, wording=wording,
        )
        if not response.prompt.startswith(f"{rendered}\n\n"):
            changed.add(case.id)
    return frozenset(changed)


@st.cache_data(show_spinner="Reading the stored answers")
def _explanations(path: str, mtime: float) -> dict[str, Explanation]:
    # A prompt is the case text followed by the response format. A run asked with another format
    # stops here, rather than showing the format to the annotator as though it were the case.
    found: dict[str, Explanation] = {}
    for response in ResponseStore(path).responses():
        extraction = extract(
            response.text, parsed=response.parsed, stop_reason=response.stop_reason
        )
        if not extraction.ok:
            continue
        try:
            shown = case_text(response.prompt)
        except ValueError:
            raise ValueError(
                f"Answer {response.observation_id} was asked with a response format other than "
                "the current one, so its case text cannot be separated from the prompt."
            ) from None
        answer = extraction.response
        found[response.observation_id] = Explanation(
            case_text=shown,
            justification=answer.justification,
            assumptions=tuple(answer.assumptions),
            uncertainty=answer.uncertainty,
        )
    return found


@st.cache_data(show_spinner=False)
def _stored_cells(path: str, mtime: float) -> dict[str, tuple[Any, ...]]:
    return ResponseStore(path).cells()
