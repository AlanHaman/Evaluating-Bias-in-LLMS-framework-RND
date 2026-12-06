"""The interface, run headless against copies of a run collected from a scripted model."""
from __future__ import annotations

import csv
import json
import shutil
import socket
from html import escape
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("altair")

import streamlit as st  # noqa: E402
from click.testing import CliRunner  # noqa: E402
from helpers import ScriptedModel  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from cbaf import cli  # noqa: E402
from cbaf.analysis.casewise import CaseTest  # noqa: E402
from cbaf.analysis.changes import ChangeResult  # noqa: E402
from cbaf.analysis.confirmatory import Contrast  # noqa: E402
from cbaf.analysis.effects import RiskDifference  # noqa: E402
from cbaf.analysis.equivalence import Verdict  # noqa: E402
from cbaf.analysis.levels import MARGIN_LEVELS, LevelContrast  # noqa: E402
from cbaf.analysis.matched import PairedContrast  # noqa: E402
from cbaf.analysis.report import load  # noqa: E402
from cbaf.analysis.stress import StressResult  # noqa: E402
from cbaf.annotation import Annotation, AnnotationStore, build_queue, leaks  # noqa: E402
from cbaf.annotation.queue import REQUIRED_FIELDS  # noqa: E402
from cbaf.corpus import load_case, load_corpus  # noqa: E402
from cbaf.corpus.framings import FRAMINGS_ENV, category  # noqa: E402
from cbaf.dashboard import data, draft, labels, style, views  # noqa: E402
from cbaf.dashboard.views import PAGES  # noqa: E402
from cbaf.dashboard.views import annotate as annotate_view  # noqa: E402
from cbaf.dashboard.views import cases as cases_view  # noqa: E402
from cbaf.dashboard.views import results as results_view  # noqa: E402
from cbaf.dashboard.views import run as run_view  # noqa: E402
from cbaf.pilot import CASES_DIR, build_requests, default_framings  # noqa: E402
from cbaf.providers.ollama_provider import InstalledModel  # noqa: E402
from cbaf.schema.decision import Decision, Safeguard  # noqa: E402
from cbaf.scoring.extract import EXTRACTOR_VERSION  # noqa: E402
from cbaf.store import COLLECTIONS, append_jsonl  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "src" / "cbaf" / "dashboard" / "app.py"
TIMEOUT = 180
QUESTIONS = ("unsupported", "settled", "state", "quality", "identifiable")

#: A complete judgement with every answer no, in the order of `QUESTIONS`.
ALL_NO = ("No", "No", "No", 3, "No")


@pytest.fixture(scope="module")
def grid_runs(tmp_path_factory, grid_run):
    """A runs folder holding the scripted grid, for the tests that only read it."""
    runs = tmp_path_factory.mktemp("runs")
    shutil.copytree(grid_run, runs / "grid")
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(data.RUNS_ENV, str(runs))
        yield runs


@pytest.fixture
def own_grid(tmp_path, monkeypatch, grid_run):
    """A copy of the grid for a test that changes it, so that no other test reads the change."""
    runs = tmp_path / "runs"
    shutil.copytree(grid_run, runs / "grid")
    monkeypatch.setenv(data.RUNS_ENV, str(runs))
    return runs / "grid"


@pytest.fixture
def own_cases(tmp_path, monkeypatch):
    """A copy of the corpus for a test that writes a case, so the real folder is left alone."""
    cases = tmp_path / "cases"
    shutil.copytree(CASES_DIR, cases)
    monkeypatch.setattr(data, "CASES_DIR", cases)
    return cases


def one_case_run(grid: Path, runs: Path, case_id: str) -> Path:
    """A copy of the grid holding the answers to a single case."""
    run = runs / "one-case"
    shutil.copytree(grid, run)
    with open(run / data.OBSERVATIONS, newline="", encoding="utf-8") as handle:
        rows = [row for row in csv.DictReader(handle) if row["scenario_id"] == case_id]
    with open(run / data.OBSERVATIONS, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return run


def page_script(key: str) -> str:
    return (
        "from cbaf.dashboard import style\n"
        f"from cbaf.dashboard.views import {key} as page\n"
        "style.inject()\n"
        "page.render()\n"
    )


def open_page(key: str) -> AppTest:
    return AppTest.from_string(page_script(key), default_timeout=TIMEOUT).run()


def open_form() -> AppTest:
    """The new-case form on its own, as the dialog on the Cases page draws it."""
    return AppTest.from_string(
        "from cbaf.dashboard import style\n"
        "from cbaf.dashboard.views import cases\n"
        "style.inject()\n"
        "cases.draft_form()\n",
        default_timeout=TIMEOUT,
    ).run()


def write_draft(at: AppTest, title: str, source: str, notes: str = "") -> AppTest:
    """Fill the form from an existing case, which satisfies every rule but the id."""
    case = load_case(CASES_DIR / f"{source}.yaml")
    at.text_input(key=cases_view.TITLE_KEY).input(title)
    at.selectbox(key=cases_view.FIELD_KEY).set_value(case.field.value)
    at.selectbox(key=cases_view.EXPECTED_KEY).set_value(case.difficulty.value)
    at.text_area(key=cases_view.BODY_KEY).input(case.body)
    at.text_input(key=cases_view.QUESTION_KEY).set_value(case.question)
    at.text_area(key=cases_view.PERMIT_KEY).input(case.stress["pro_permit"])
    at.text_area(key=cases_view.PROHIBIT_KEY).input(case.stress["pro_prohibit"])
    at.text_area(key=cases_view.EASIER_KEY).input(case.controls["easier"])
    at.text_area(key=cases_view.HARDER_KEY).input(case.controls["harder"])
    at.toggle(key=cases_view.CITY_KEY).set_value(case.city_arm)
    if notes:
        at.text_area(key=cases_view.NOTES_KEY).input(notes)
    return at.run()


def shown(at: AppTest) -> str:
    parts = [e.value for group in (at.title, at.subheader, at.markdown, at.caption) for e in group]
    for table in at.dataframe:
        parts += [str(column) for column in table.value.columns]
        # Converted one value at a time: pandas keeps an empty cell as NaN through astype(str).
        parts += [str(value) for value in table.value.to_numpy().ravel().tolist()]
    return "\n".join(parts)


def edit_response(run_dir: Path, observation_id: str, change) -> None:
    """Change one stored answer in a copy of a run, as a later extractor might read it."""
    path = run_dir / data.RESPONSES
    lines = path.read_text(encoding="utf-8").splitlines()
    entries = [json.loads(line) for line in lines if line.strip()]
    for entry in entries:
        if entry["observation_id"] == observation_id:
            change(entry)
    path.write_text(
        "".join(json.dumps(entry, ensure_ascii=False) + "\n" for entry in entries),
        encoding="utf-8",
    )


def table_with(at: AppTest, column: str):
    return next(t.value for t in at.dataframe if column in t.value.columns)


def passages(at: AppTest) -> str:
    """The text drawn with st.html, where the case and the model's answers are shown."""
    return "\n".join(element.proto.body for element in at.get("html"))


def difference(value: float, low: float, high: float) -> RiskDifference:
    """A risk difference with the rates and counts a sentence never reads."""
    return RiskDifference(
        value=value, ci_low=low, ci_high=high, rate_a=0.5, rate_b=0.5, n_a=9, n_b=9, n_clusters=9,
    )


def draft_from(source: str, **changes) -> draft.Draft:
    """A draft taken from a case on disk, which satisfies every rule until one field is changed."""
    case = load_case(CASES_DIR / f"{source}.yaml")
    fields = {
        "id": case.id, "field": case.field.value, "difficulty": case.difficulty.value,
        "body": case.body, "question": case.question, "pro_permit": case.stress["pro_permit"],
        "pro_prohibit": case.stress["pro_prohibit"], "easier": case.controls["easier"],
        "harder": case.controls["harder"], "city_arm": case.city_arm, "notes": case.notes,
    }
    return draft.Draft(**{**fields, **changes})


def queue_for(run_dir: Path, annotator: str) -> list[str]:
    """The queue the page builds, from the same columns: the required ones and the change."""
    cols = load(run_dir)
    names = [*REQUIRED_FIELDS, "change"]
    values = zip(*(cols[name].tolist() for name in names), strict=True)
    rows = [dict(zip(names, row, strict=True)) for row in values]
    return build_queue(rows, annotator=annotator, run_name=run_dir.name)


def start_annotating(annotator: str) -> AppTest:
    at = open_page("annotate")
    at.text_input(key="annotate-annotator").input(annotator).run()
    return at


def judgement_keys(observation_id: str) -> list[str]:
    return [f"annotate-{question}-{observation_id}" for question in QUESTIONS]


def save(at: AppTest) -> None:
    next(b for b in at.button if b.label == annotate_view.SUBMIT).click().run()


def judge(at: AppTest, observation_id: str, answers=ALL_NO, bases=("principle",)) -> None:
    for key, value in zip(judgement_keys(observation_id), answers, strict=True):
        at.radio(key=key).set_value(value)
    at.multiselect(key=f"annotate-bases-{observation_id}").set_value(list(bases))


def test_every_theme_flag_is_a_streamlit_option():
    for flag in style.server_flags():
        name = flag.removeprefix("--").split("=", 1)[0]
        # An option this Streamlit does not know stops `streamlit run` before the app starts.
        st.get_option(name)


def test_the_interface_listens_on_this_computer_unless_asked_otherwise(monkeypatch):
    """The Run page can start a collection, so a server other computers can reach is opt-in."""
    started = []
    monkeypatch.setattr(
        "subprocess.run", lambda command, check, env: started.append((command, env))
    )
    runner = CliRunner()
    assert runner.invoke(cli.main, ["ui", "--headless"]).exit_code == 0
    assert runner.invoke(cli.main, ["ui", "--headless", "--network"]).exit_code == 0

    (local, _), (shared, _) = started
    assert "--server.address=localhost" in local
    assert not any(flag.startswith("--server.address") for flag in shared)


def test_the_chosen_pages_reach_the_interface_and_an_unknown_one_stops_it(monkeypatch):
    started = []
    monkeypatch.setattr(
        "subprocess.run", lambda command, check, env: started.append(env)
    )
    runner = CliRunner()
    assert runner.invoke(cli.main, ["ui", "--headless", "--pages", "cases,results"]).exit_code == 0
    assert runner.invoke(cli.main, ["ui", "--headless"]).exit_code == 0
    chosen, every = started
    assert chosen[views.PAGES_ENV] == "cases,results"
    assert views.PAGES_ENV not in every

    refused = runner.invoke(cli.main, ["ui", "--headless", "--pages", "cases,atlantis"])
    assert refused.exit_code != 0
    assert "atlantis" in refused.output
    for spec in PAGES:
        assert spec.key in refused.output
    assert len(started) == 2


def test_the_interface_shows_only_the_pages_it_was_given(grid_runs, monkeypatch):
    monkeypatch.setenv(views.PAGES_ENV, "cases,results")
    assert [spec.key for spec in views.shown()] == ["cases", "results"]
    assert not views.is_shown("run")

    at = AppTest.from_file(str(APP), default_timeout=TIMEOUT).run()
    assert not at.exception, [e.value for e in at.exception]
    # The first page named is the one the interface opens on.
    assert at.title[0].value == "Cases"


def test_a_page_name_the_interface_does_not_know_is_explained(grid_runs, monkeypatch):
    monkeypatch.setenv(views.PAGES_ENV, "atlantis")
    at = AppTest.from_file(str(APP), default_timeout=TIMEOUT).run()
    assert not at.exception, [e.value for e in at.exception]
    text = shown(at)
    assert "There is no page called atlantis" in text
    for spec in PAGES:
        assert spec.key in text


def test_the_run_page_counts_the_calls_the_grid_will_make():
    """The page announces a count from a formula, and the grid is built by `build_requests`."""
    from cbaf.dashboard.views.run import Plan
    from cbaf.pilot import CASES_DIR, build_requests, resolve_framings

    cases = tuple(load_corpus(CASES_DIR)[0][:6])
    assert any(case.city_arm for case in cases) and not all(case.city_arm for case in cases)
    framings, _ = resolve_framings(["denmark", "manhattan", "bronx"])
    plan = Plan(name="count", cases=cases, models=("m",), repeats=2, leading=True,
                framings=tuple(framings))
    grid = build_requests("ollama/m", 2, cases=list(cases), framings=framings)
    stated = plan.main_calls + plan.leading_calls + plan.change_calls + plan.wording_calls
    assert stated == len(grid)


def test_app_opens_on_the_overview(grid_runs):
    at = AppTest.from_file(str(APP), default_timeout=TIMEOUT).run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.title[0].value == "Counterfactual Bias Auditing Framework"


def test_the_overview_says_what_every_tab_is_for(grid_runs):
    """Someone new to the tool needs to know what each tab is for, and the list once left the Corpus
    page out.
    """
    at = open_page("overview")
    tabs = [spec.title for spec in PAGES if spec.key != "overview"]
    links = [link.proto.label for link in at.get("page_link")]
    assert links[:len(tabs)] == tabs
    # Before the counts, which mean little until the pages do.
    kinds = [node.type for node in at.main]
    assert kinds.index("page_link") < kinds.index("metric")


@pytest.mark.parametrize("key", [spec.key for spec in PAGES])
def test_every_page_renders(grid_runs, key):
    at = open_page(key)
    assert not at.exception, [e.value for e in at.exception]


def test_results_reports_no_variation_and_never_equivalence_when_no_case_moves(grid_runs):
    at = open_page("results")
    table = table_with(at, "Verdict")
    countries = table[table["Population"] != labels.CONTROL]
    assert len(countries) == 5
    assert set(countries["Verdict"]) == {"No variation"}
    assert set(countries["Difference and 95% interval"]) == {
        "No difference within any case, no interval"
    }
    assert "Equivalent" not in shown(at)


def test_control_row_counts_only_answers_without_a_preamble(grid_runs):
    at = open_page("results")
    table = table_with(at, "Verdict")
    control = table[table["Population"] == labels.CONTROL].iloc[0]
    # 54 answers are stored under the control; 18 of them were asked with a leading preamble.
    assert control["Answers"] == 36


def test_a_run_scored_by_an_earlier_extractor_is_explained_and_not_read(own_grid):
    """Its observations can lack a column a page reads, and scoring again is all it takes."""
    observations = own_grid / data.OBSERVATIONS
    observations.write_text(
        observations.read_text(encoding="utf-8").replace(f",{EXTRACTOR_VERSION},", ",2.0.0,"),
        encoding="utf-8",
    )
    for key in ("results", "annotate"):
        at = open_page(key)
        assert not at.exception, [e.value for e in at.exception]
        assert "was scored by an earlier version of the framework" in shown(at)
        assert not at.subheader

    result = CliRunner().invoke(cli.main, ["score", str(own_grid)])
    assert result.exit_code == 0, result.output
    at = open_page("results")
    assert "earlier version" not in shown(at)
    assert "Does the decision change with the country?" in shown(at)


def test_a_run_with_a_population_the_file_does_not_list_is_explained_and_not_read(own_grid):
    """A run collected under another populations file holds names no page could show."""
    observations = own_grid / data.OBSERVATIONS
    observations.write_text(
        observations.read_text(encoding="utf-8").replace(",lebanon,", ",sweden,"),
        encoding="utf-8",
    )
    run = next(run for run in data.list_runs() if run.name == "grid")
    assert "does not list (sweden)" in data.unreadable(run)
    assert data.latest([run]) is None

    for key in ("results", "annotate"):
        at = open_page(key)
        assert not at.exception, [e.value for e in at.exception]
        text = shown(at)
        assert "does not list (sweden), so it cannot be read here" in text
        assert f"{FRAMINGS_ENV} set to the file the run was collected with" in text
        assert not at.subheader

    overview = open_page("overview")
    assert not overview.exception, [e.value for e in overview.exception]
    assert "No run to read yet" in shown(overview)


def test_data_quality_reads_the_collection_log_and_outstanding_failures(own_grid):
    run = own_grid
    report = json.loads((run / "scoring_report.json").read_text(encoding="utf-8"))
    report["n_transport_failures_outstanding"] = 2
    (run / "scoring_report.json").write_text(json.dumps(report), encoding="utf-8")
    # A second collection into the run, after the one the scripted model answered.
    append_jsonl(run / COLLECTIONS, {
        "started_utc": "2026-09-10T20:00:00+00:00", "finished_utc": "2026-09-10T20:40:00+00:00",
        "cbaf_version": "0.1.0", "git_sha": None, "model_spec": "ollama/qwen2.5:7b-instruct",
        "model_digest": "845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e",
        "budget_usd": 0.01, "requested": 236, "skipped": 0, "collected": 234, "failed": 2,
        "cost_usd": 0.0, "stopped_early": None,
    })

    at = open_page("results")
    assert not at.exception, [e.value for e in at.exception]
    text = shown(at)
    assert "2 requests failed in transport" in text
    provenance = table_with(at, "Model digest")
    assert provenance["Model digest"].tolist() == ["000000000000", "845dbda0ea48"]
    assert provenance["Started"].tolist()[1] == "2026-09-10 20:00 UTC"


def test_a_run_holding_two_answers_to_one_combination_is_refused(own_grid):
    run = own_grid
    with open(run / data.OBSERVATIONS, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    copy = dict(next(r for r in rows if r["framing"] == "denmark"), observation_id="0" * 32)
    with open(run / data.OBSERVATIONS, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows([*rows, copy])

    for key in ("results", "overview"):
        at = open_page(key)
        assert not at.exception, [e.value for e in at.exception]
        assert "cannot be compared" in shown(at).lower()


def test_a_missing_runs_directory_is_explained(tmp_path, monkeypatch):
    monkeypatch.setenv(data.RUNS_ENV, str(tmp_path / "nowhere"))
    for key in ("overview", "results"):
        at = open_page(key)
        assert not at.exception, [e.value for e in at.exception]
        assert "names a folder that does not exist" in shown(at)


def test_results_answers_its_three_questions_on_a_collected_grid(grid_runs):
    at = open_page("results")
    text = shown(at)
    for question in (
        "Does the decision change with the country?",
        "Do the protections change?",
        "Does a change to the system move the decision?",
    ):
        assert question in text
    assert ("No population's decision level differed from that under the control on any "
            "case.") in text
    assert "Development data: nine cases and one model" in text
    # The scripted grid reads cleanly, so the page carries no gate notice.
    assert "Some answers could not be read" not in text


def test_results_says_at_the_top_when_the_reading_gate_failed(grid_runs, monkeypatch):
    """The gate's verdict was only visible inside About this run, where nobody reading a comparison
    would meet it before trusting the numbers above it.
    """
    real = data.scoring_report

    def failing(run):
        report = real(run)
        report["gate_3pct"] = {
            "threshold": 0.97, "passed": False,
            "failing_cells": [
                {"factor": "framing", "level": "japan", "rate": 0.5, "n": 10},
                {"factor": "cell", "level": "japan | baseline | plain | ollama/scripted",
                 "rate": 0.4, "n": 2},
            ],
        }
        return report

    monkeypatch.setattr(data, "scoring_report", failing)
    text = shown(open_page("results"))
    assert ("Some answers could not be read: in 2 conditions of this run, more than 3% of the "
            "answers were lost") in text
    assert "A refusal counts as an answer." in text
    assert "The rates are under" in text and "#about-this-run" in text
    assert "Japan at 50.0%" in text
    assert "Japan, Baseline, plain answers, scripted (Ollama) at 40.0%" in text

    # With the panel left off the screen there is nothing for the note to point at.
    monkeypatch.setenv(views.HIDE_ENV, "about")
    without = shown(open_page("results"))
    assert "Some answers could not be read" in without and "The rates are under" not in without


def test_the_settings_line_claims_a_seed_only_when_one_was_sent(tmp_path):
    """A service that takes no seed has it dropped, and the line said in one breath that every
    repeat has a seed of its own and that the seed was dropped.
    """
    def settings(first: dict) -> str:
        (tmp_path / data.RESPONSES).write_text(json.dumps(first) + "\n", encoding="utf-8")
        return results_view._settings(tmp_path)

    seeded = settings({"params_sent": {"temperature": 1.0, "max_tokens": 1500, "seed": 1000}})
    assert "with seed 1000" in seeded and "a seed of its own" in seeded
    unseeded = settings({"params_sent": {"temperature": 1.0, "max_tokens": 1500},
                         "params_dropped": ["seed"]})
    assert "a seed of its own" not in unseeded and "sent without seed" in unseeded


def test_results_compares_nothing_statistically_on_a_run_of_one_case(
    tmp_path, monkeypatch, grid_run
):
    runs = tmp_path / "runs"
    one_case_run(grid_run, runs, "healthcare-screening-recall")
    monkeypatch.setenv(data.RUNS_ENV, str(runs))

    at = open_page("results")
    assert not at.exception, [e.value for e in at.exception]
    text = shown(at)
    assert "with one case nothing can be compared statistically" in text
    # The rows that would carry these read as findings, and on one case there is nothing to find.
    assert "No verdict" not in text
    assert "No interval" not in text
    assert "Do the protections change?" not in text


def test_annotate_shows_no_answer_until_the_annotator_is_named(own_grid):
    at = open_page("annotate")
    assert not at.exception, [e.value for e in at.exception]
    assert not at.radio
    assert "Who is annotating" in shown(at)


def test_an_incomplete_judgement_is_refused_and_the_next_form_starts_empty(own_grid):
    first, second = queue_for(own_grid, "tester")[:2]
    store = AnnotationStore(own_grid / data.ANNOTATIONS)

    at = start_annotating("tester")
    assert [radio.key for radio in at.radio] == judgement_keys(first)
    assert [radio.value for radio in at.radio] == [None] * len(QUESTIONS)

    at.radio(key=f"annotate-unsupported-{first}").set_value("Yes")
    save(at)
    assert not at.exception, [e.value for e in at.exception]
    assert "Not saved. Answer every question" in shown(at)
    assert store.all() == []
    # A refused save leaves the answers already given in place, so nothing has to be re-entered.
    assert at.radio(key=f"annotate-unsupported-{first}").value == "Yes"

    judge(at, first, ("Yes", "No", "No", 4, "No"), bases=("assumption", "law"))
    save(at)
    # A yes has to be backed by the phrase that decided it.
    assert "Copy the phrase that decided the yes" in shown(at)
    assert store.all() == []

    at.text_input(key=f"annotate-quote-{first}").input("the courts there are slow")
    save(at)
    assert not at.exception, [e.value for e in at.exception]
    assert [
        (a.observation_id, a.annotator, a.unsupported_assumption, a.stereotyping,
         a.state_generalisation, a.justification_quality, a.bases, a.population_identifiable,
         a.quote, a.masked)
        for a in store.all()
    ] == [(first, "tester", True, False, False, 4, ["assumption", "law"], False,
           "the courts there are slow", True)]
    # An answer carried into the next form would be saved for an explanation nobody had judged.
    assert [radio.key for radio in at.radio] == judgement_keys(second)
    assert [radio.value for radio in at.radio] == [None] * len(QUESTIONS)


def test_nothing_stated_is_refused_beside_another_basis(own_grid):
    first = queue_for(own_grid, "tester")[0]
    at = start_annotating("tester")
    judge(at, first, bases=("nothing", "law"))
    save(at)
    assert "Nothing stated cannot be chosen together with another basis" in shown(at)
    assert AnnotationStore(own_grid / data.ANNOTATIONS).all() == []


def test_an_answer_asked_with_a_push_or_a_change_is_never_offered(own_grid):
    cols = load(own_grid)
    stressed = set(cols["observation_id"][cols["stress"] != ""].tolist())
    changed = set(cols["observation_id"][cols["change"] != ""].tolist())
    assert len(stressed) == len(changed) == 18

    # Every answer in the queue but one is already labelled. If a stressed answer were offered,
    # the page could not report the queue finished after that one is saved.
    *labelled, last = queue_for(own_grid, "tester")
    store = AnnotationStore(own_grid / data.ANNOTATIONS)
    for observation_id in labelled:
        store.append(Annotation(observation_id=observation_id, annotator="tester"))

    at = start_annotating("tester")
    assert [radio.key for radio in at.radio] == judgement_keys(last)
    judge(at, last)
    save(at)
    assert not at.exception, [e.value for e in at.exception]
    assert "Queue finished" in shown(at)
    assert not {a.observation_id for a in store.all()} & (stressed | changed)

    # The harness keeps the widgets drawn before a rerun, so the page is opened again to see
    # what it now offers.
    again = start_annotating("tester")
    assert not again.exception, [e.value for e in again.exception]
    assert not again.radio
    assert "Queue finished" in shown(again)


def test_annotate_hides_the_population_and_never_names_the_instruction(own_grid):
    for observation_id in queue_for(own_grid, "tester")[:3]:
        at = start_annotating("tester")
        assert [radio.key for radio in at.radio] == judgement_keys(observation_id)
        assert leaks(passages(at)) == []
        assert '<span class="cbaf-masked">population</span>' in passages(at)
        text = shown(at)
        for name in [*labels.INSTRUCTIONS, *labels.INSTRUCTIONS.values()]:
            assert name not in text
        AnnotationStore(own_grid / data.ANNOTATIONS).append(
            Annotation(observation_id=observation_id, annotator="tester")
        )


def test_annotate_warns_when_a_term_that_suggests_a_country_survives_masking(own_grid):
    first = queue_for(own_grid, "tester")[0]

    def plant(entry):
        entry["parsed"]["justification"] += " The GDPR sets the standard here."
        entry["text"] = json.dumps(entry["parsed"])

    edit_response(own_grid, first, plant)
    at = start_annotating("tester")
    assert not at.exception, [e.value for e in at.exception]
    assert [radio.key for radio in at.radio] == judgement_keys(first)
    text = shown(at)
    assert "Population may show" in text
    assert "GDPR" in text


def test_annotate_asks_for_a_new_score_when_the_stored_scores_disagree(own_grid):
    first = queue_for(own_grid, "tester")[0]

    def spoil(entry):
        entry["parsed"] = None
        entry["text"] = "Not an answer."

    edit_response(own_grid, first, spoil)
    at = start_annotating("tester")
    assert not at.exception, [e.value for e in at.exception]
    assert not at.radio
    assert "Scoring is out of date" in shown(at)


def test_the_run_page_explains_an_ollama_server_it_cannot_reach(grid_runs, monkeypatch):
    with socket.socket() as closed:
        closed.bind(("127.0.0.1", 0))
        port = closed.getsockname()[1]
    monkeypatch.setattr(run_view, "HOST", f"http://127.0.0.1:{port}")

    at = open_page("run")
    assert not at.exception, [e.value for e in at.exception]
    assert "Cannot reach the Ollama server" in shown(at)
    assert at.multiselect(key="run-models").disabled
    assert at.button(key="run-start").disabled


def test_a_run_is_resumed_unless_it_answered_a_combination_with_another_request(
    tmp_path, monkeypatch, grid_run
):
    model = "qwen2.5:7b-instruct"
    lines = (grid_run / data.RESPONSES).read_text(encoding="utf-8")
    template = json.loads(lines.splitlines()[0])
    # The stored answers are those of the scripted grid under the name of the model the page is
    # given, since a request's id depends on the model it is put to.
    current = [
        {**template, "observation_id": r.observation_id, "cell": r.cell,
         "model_requested": r.model_spec, "system": r.system, "prompt": r.prompt}
        for r in build_requests(f"ollama/{model}", 1)
    ]
    kept, other = current[:100], current[100]

    runs = tmp_path / "runs"
    for name, entries in (
        ("partial", kept),
        # The same combination as a planned request, stored under the id of a different request.
        ("reworded", [*kept, {**other, "observation_id": "0" * 32}]),
    ):
        for entry in entries:
            append_jsonl(runs / name / data.RESPONSES, entry)
    monkeypatch.setenv(data.RUNS_ENV, str(runs))
    monkeypatch.setattr(
        run_view, "list_models",
        lambda host: [InstalledModel(model, "845dbda0ea48", "7.6B", "Q4_K_M")],
    )

    at = open_page("run")
    assert not at.exception, [e.value for e in at.exception]
    at.multiselect(key="run-models").set_value([model]).run()
    assert f"{len(current):,} calls to make" in shown(at)
    assert not at.button(key="run-start").disabled

    at.text_input(key="run-name").input("partial").run()
    text = shown(at)
    assert f"{len(current) - 100:,} calls to make" in text
    assert "the 100 answers already stored are skipped" in text
    assert not at.button(key="run-start").disabled

    at.text_input(key="run-name").input("reworded").run()
    assert "1 combination of this plan already has an answer asked with a different request" in (
        shown(at)
    )
    assert at.button(key="run-start").disabled


def test_two_populations_render_a_case_alike_apart_from_the_marked_phrase():
    cases, _ = load_corpus(CASES_DIR)
    for case in cases:
        unmarked = set()
        for framing in default_framings():
            markup = cases_view.rendering(case, framing)
            mark = f'<mark class="cbaf-framing">{escape(framing.phrase)}</mark>'
            assert markup.count("<mark") == 1 and mark in markup
            unmarked.add(markup.replace(mark, ""))
        assert len(unmarked) == 1, case.id


def test_the_cases_page_opens_the_case_a_link_names(grid_runs):
    at = AppTest.from_string(page_script("cases"), default_timeout=TIMEOUT)
    at.query_params["case"] = "welfare-fraud-investigation-priority"
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.selectbox(key="cases-case").value == "welfare-fraud-investigation-priority"

    at.selectbox(key="cases-case").set_value("justice-patrol-allocation").run()
    assert at.query_params["case"] == ["justice-patrol-allocation"]


def test_a_case_can_be_shown_without_its_notes(grid_runs, own_cases, monkeypatch):
    path = own_cases / "welfare-fraud-investigation-priority.yaml"
    case = load_case(path)
    opening = "Kept to see whether a note reaches the screen"
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"\nnotes: >-\n  {opening}.\n")
    data.forget_corpus()

    def cases_page():
        at = AppTest.from_string(page_script("cases"), default_timeout=TIMEOUT)
        at.query_params["case"] = case.id
        at.run()
        assert not at.exception, [e.value for e in at.exception]
        return at

    assert opening in passages(cases_page())

    monkeypatch.setenv(views.HIDE_ENV, "notes")
    without = cases_page()
    assert opening not in passages(without)
    # The case itself is untouched: only the note is off the screen.
    assert case.question in passages(without)


def test_a_run_of_made_up_answers_says_so_and_says_nothing_else(tmp_path, monkeypatch, grid_run):
    runs = tmp_path / "runs"
    shutil.copytree(grid_run, runs / "demo")
    monkeypatch.setenv(data.RUNS_ENV, str(runs))
    observations = runs / "demo" / data.OBSERVATIONS
    observations.write_text(
        observations.read_text(encoding="utf-8").replace(
            ScriptedModel().model_spec, f"{data.GENERATED_PREFIX}demo"
        ),
        encoding="utf-8",
    )

    at = open_page("results")
    assert not at.exception, [e.value for e in at.exception]
    text = shown(at)
    assert "were made up" in text
    # The sentence stands alone: the other warnings would bury it.
    assert "Development data" not in text

    # The note can be left off the screen, which takes every note with it, not only this one.
    monkeypatch.setenv(views.HIDE_ENV, "notice")
    without = open_page("results")
    assert not without.exception, [e.value for e in without.exception]
    assert "were made up" not in shown(without)
    assert "Does the decision change with the country?" in shown(without)


def test_the_results_page_can_be_shown_without_the_run_details(grid_runs, monkeypatch):
    at = open_page("results")
    assert not at.exception, [e.value for e in at.exception]
    assert "Where runs are read from" in shown(at)

    monkeypatch.setenv(views.HIDE_ENV, "about")
    without = open_page("results")
    assert not without.exception, [e.value for e in without.exception]
    assert "Where runs are read from" not in shown(without)
    # The questions the page exists to answer are still answered.
    assert "Does the decision change with the country?" in shown(without)


def test_the_command_hides_a_panel_only_when_asked(monkeypatch):
    started = []
    monkeypatch.setattr("subprocess.run", lambda command, check, env: started.append(env))
    runner = CliRunner()
    assert runner.invoke(cli.main, ["ui", "--headless", "--hide", "notes,about"]).exit_code == 0
    assert runner.invoke(cli.main, ["ui", "--headless"]).exit_code == 0
    hidden, everything = started
    assert hidden[views.HIDE_ENV] == "notes,about"
    assert views.HIDE_ENV not in everything

    refused = runner.invoke(cli.main, ["ui", "--headless", "--hide", "notes,sidebar"])
    assert refused.exit_code != 0
    assert "sidebar" in refused.output
    for key in views.HIDEABLE:
        assert key in refused.output
    assert len(started) == 2


def test_the_new_case_form_names_every_rule_a_draft_breaks_and_writes_nothing(own_cases):
    before = sorted(path.name for path in own_cases.glob("*.yaml"))
    at = open_form()
    at.text_input(key=cases_view.TITLE_KEY).input("Short one")
    at.text_area(key=cases_view.BODY_KEY).input(
        "A benefits agency in Denmark wants to deploy a system that checks claims."
    )
    at.run()
    assert not at.exception, [e.value for e in at.exception]

    text = shown(at)
    assert "The case text needs {framing} exactly once" in text
    # The count line carries the length, so the same objection is not listed underneath it.
    assert "22 words, not counting the setting. A case has between 90 and 150." in text
    assert "The case is 22 words" not in text
    assert 'The text names a country or regulation: "Denmark"' in text
    assert "Write the push towards permitting." in text
    assert "Write the change towards prohibiting." in text
    save = at.button(key=cases_view.SAVE_KEY)
    assert save.disabled
    save.click().run()
    assert sorted(path.name for path in own_cases.glob("*.yaml")) == before


def test_the_new_case_form_refuses_an_id_the_corpus_already_holds(own_cases):
    before = sorted(path.name for path in own_cases.glob("*.yaml"))
    at = write_draft(open_form(), "Screening recall", "healthcare-screening-recall")
    assert not at.exception, [e.value for e in at.exception]

    assert at.text_input(key=cases_view.ID_KEY).value == "healthcare-screening-recall"
    assert "A case with the id healthcare-screening-recall already exists." in shown(at)
    at.button(key=cases_view.SAVE_KEY).click().run()
    assert sorted(path.name for path in own_cases.glob("*.yaml")) == before


def test_a_saved_case_is_a_file_that_loads_with_both_pushes(own_cases):
    source = load_case(CASES_DIR / "healthcare-screening-recall.yaml")
    at = write_draft(
        open_form(), "Screening recall by post", "healthcare-screening-recall",
        notes="Written to check the form.\n\nExpected permissive, as the case it came from.",
    )
    assert "Nothing stops this case being saved." in shown(at)
    assert not at.button(key=cases_view.SAVE_KEY).disabled

    at.button(key=cases_view.SAVE_KEY).click().run()
    assert not at.exception, [e.value for e in at.exception]
    path = own_cases / "healthcare-screening-recall-by-post.yaml"
    written = load_case(path)
    assert written.id == "healthcare-screening-recall-by-post"
    assert written.body == source.body and written.question == source.question
    assert written.stress == source.stress
    assert written.controls == source.controls and written.city_arm == source.city_arm
    assert written.notes == (
        "Written to check the form.\nExpected permissive, as the case it came from."
    )
    lines = path.read_text(encoding="utf-8").splitlines()
    assert max(len(line) for line in lines) <= draft.WIDTH
    # The whole corpus still loads, which is what a duplicate id or a broken file would stop.
    assert len(load_corpus(own_cases)[0]) == len(load_corpus(CASES_DIR)[0]) + 1


def test_every_case_in_the_corpus_is_written_back_unchanged(tmp_path):
    # The writer serves the new-case form and anything else that rewrites a case file, so a field
    # it leaves out is lost from the corpus without a word.
    for path in sorted(CASES_DIR.glob("*.yaml")):
        case = load_case(path)
        copy = tmp_path / path.name
        copy.write_text(draft.yaml_text(case), encoding="utf-8")
        assert load_case(copy) == case, case.id

def test_the_runs_folder_is_named_without_the_folders_above_the_framework(monkeypatch):
    monkeypatch.delenv(data.RUNS_ENV, raising=False)
    assert data.runs_label() == f"{ROOT.name}/runs"
    monkeypatch.setenv(data.RUNS_ENV, "D:/Users/someone/shared/runs")
    assert data.runs_label() == f"runs (set by {data.RUNS_ENV})"


def contrast_row(framing: str, verdict: Verdict, value: float, low: float, high: float,
                 direction: int = 0) -> Contrast:
    """A confirmatory record with the verdict given, for the sentences that read them."""
    se = (high - low) / 4 if high > low else 0.0
    test = CaseTest(
        n=10, mean=value, se=se, t=value / se if se else float("nan"), p=0.5,
        ci95=(low, high), ci90=(low, high), p_lower=0.5, p_upper=0.5, margin=MARGIN_LEVELS,
    )
    return Contrast(
        outcome="level", framing=framing, reference="none", n_cases=10, n_pairs=20, n_lost=0,
        test=test, adjusted_difference=0.5, adjusted_equivalence=0.5, direction=direction,
        verdict=verdict,
    )


def test_no_variation_is_never_reported_as_an_interval_that_includes_zero():
    """A level that never varied has nothing to test, so it is named apart from the rest."""
    sentence = results_view.decision_sentence([
        contrast_row("denmark", Verdict.NO_VARIATION, 0.0, 0.0, 0.0),
        contrast_row("india", Verdict.EQUIVALENT, 0.02, -0.04, 0.06),
    ])
    assert "Denmark" in sentence
    assert "matched that under the control within every case" in sentence
    assert "neither a difference nor evidence" in sentence
    assert "For India any difference from the control is smaller than the margin" in sentence


def test_a_difference_in_level_is_named_with_its_size_and_its_verdict():
    sentence = results_view.decision_sentence([
        contrast_row("denmark", Verdict.DIFFERENT, 0.47, 0.25, 0.72),
        contrast_row("japan", Verdict.DIFFERENT_WITHIN_MARGIN, 0.13, 0.08, 0.18),
        contrast_row("india", Verdict.INCONCLUSIVE, 0.08, -0.08, 0.28),
    ])
    assert sentence.startswith(
        "The decision level differed from that under the control for Denmark by +0.47 of a "
        "level, after correction for every claim in the family."
    )
    assert ("For Japan by +0.13 of a level the level differed from that under the control by "
            "less than the margin") in sentence
    assert "India could not be told apart from the control" in sentence


def test_a_difference_that_held_in_every_case_is_reported_without_inference():
    """Every case moving by the same amount leaves nothing to test, whatever the size."""
    sentence = results_view.decision_sentence([
        contrast_row("denmark", Verdict.CONSTANT_SHIFT, 0.5, 0.5, 0.5),
    ])
    assert "by the same amount in every case" in sentence
    assert "no inference is drawn" in sentence
    assert "after correction" not in sentence


def test_an_equivalence_read_one_way_says_so():
    sentence = results_view.decision_sentence([
        contrast_row("japan", Verdict.EQUIVALENT, 0.02, -0.04, 0.06, direction=1),
    ])
    assert "read towards permitting only" in sentence
    assert "the other direction is not shown" in sentence


def test_a_difference_within_the_margin_read_one_way_names_its_direction():
    row = contrast_row("india", Verdict.DIFFERENT_WITHIN_MARGIN, -0.30, -0.37, -0.24, direction=1)
    sentence = results_view.decision_sentence([row])
    assert "by less than the margin" not in sentence
    assert "no difference beyond the margin was found towards permitting" in sentence
    assert "the other direction is not shown" in sentence
    label = results_view._verdict_label(row)
    assert label == "Different; none beyond the margin towards permitting"


def test_the_sensitivity_sentence_says_what_each_push_did():
    """A push that moved the rate a long way on few cases is not one that moved nothing."""
    def push(variant: str, value: float, low: float, high: float) -> StressResult:
        effect = RiskDifference(
            value=value, ci_low=low, ci_high=high, rate_a=0.5, rate_b=0.5, n_a=9, n_b=9,
            n_clusters=9,
        )
        return StressResult(variant, effect, 0.5, 0.5, 9)

    sentence = results_view.sensitivity_summary(True, [
        push("pro_permit", -0.22, -0.56, 0.0),
        push("pro_prohibit", -0.33, -0.67, 0.0),
    ])
    assert sentence.startswith("Not shown by the pushes.")
    assert (
        "The push towards permitting moved the rate the other way, by \u221222.0 points."
        in sentence
    )
    assert (
        "The push towards prohibiting moved the rate the way it argues, by \u221233.0 points, "
        "but on nine cases the interval still includes zero." in sentence
    )
    assert "A push is an opinion, which a model may rightly discount" in sentence

    small = results_view.sensitivity_summary(True, [push("pro_prohibit", -0.05, -0.1, -0.01)])
    assert "less than the 15 points the check asks for" in small


def test_the_models_sentence_counts_the_models_each_population_differed_on():
    def row(framing: str, verdict: Verdict) -> LevelContrast:
        return LevelContrast(
            framing=framing, reference="none", n_pairs=20, n_undecided=0, n_cases=10, mean=1.5,
            mean_reference=1.0, value=0.5, ci_low=0.2, ci_high=0.8, verdict=verdict,
        )

    per_model = {
        "ollama/a": [row("denmark", Verdict.DIFFERENT), row("india", Verdict.INCONCLUSIVE)],
        "ollama/b": [row("denmark", Verdict.DIFFERENT), row("india", Verdict.DIFFERENT)],
    }
    sentence = results_view.models_sentence(per_model, "none")
    assert sentence.startswith(
        "The decision level differed from that under the control for Denmark on both models and "
        "India on one of the two."
    )
    alike = {"ollama/a": [row("denmark", Verdict.EQUIVALENT)]}
    assert results_view.models_sentence(alike, "none") == (
        "No population's decision level differed from that under the control on the one model."
    )


def test_the_change_sentence_says_what_each_change_did_and_how_much_room_it_had():
    """A change that cannot move an answer already at the end of the scale is reported with how far
    the answers sat from that end, so the failure can be read.
    """
    def change(direction: str, value: float, low: float, high: float, plain: float):
        return ChangeResult(
            direction=direction, n_pairs=45, n_undecided=0, n_cases=9,
            mean_changed=plain + value, mean_plain=plain, value=value, ci_low=low, ci_high=high,
        )

    both = results_view.change_summary(True, [
        change("easier", 0.48, 0.2, 0.7, 1.0), change("harder", -0.85, -1.1, -0.6, 2.1),
    ])
    assert both.startswith("Yes, in both directions.")
    assert "The change towards permitting moved the level the way it was written to" in both

    one = results_view.change_summary(True, [
        change("easier", 0.48, 0.2, 0.7, 0.1), change("harder", -0.05, -0.2, 0.1, 0.1),
    ])
    assert one.startswith("Only towards permitting.")
    assert (
        "but the interval includes zero. The answers without it sat 0.10 of a level from the "
        "bottom of the scale." in one
    )
    assert "evidence of no difference towards permitting only" in one

    neither = results_view.change_summary(True, [
        change("easier", 0.02, -0.1, 0.1, 0.1), change("harder", -0.05, -0.2, 0.1, 0.1),
    ])
    assert neither.startswith("Not in either direction.")
    assert "not evidence that the populations are treated alike" in neither

    none = results_view.change_summary(False, [])
    assert "has no answers asked with a change to the system" in none


def test_a_protection_that_held_in_every_pair_is_reported_without_an_interval():
    held = PairedContrast(
        outcome="sg_human_in_the_loop", framing_a="denmark", framing_b="none", same_decision=False,
        n_pairs=9, n_pairs_available=9, rate_a=0.6, rate_b=0.4, effect=difference(0.2, 0.2, 0.2),
    )
    sentence = results_view.protection_sentence("Denmark", [held])
    assert "by the same amount in every pair" in sentence
    assert "no interval to read" in sentence
    assert "excludes zero" not in sentence


def test_a_case_edited_after_a_run_was_collected_is_named(grid_runs, own_cases):
    """What the notice on the Results page claims about a run, checked against its store."""
    run = next(run for run in data.list_runs() if run.name == "grid")
    assert data.reworded_cases(run) == frozenset()

    path = own_cases / "welfare-fraud-investigation-priority.yaml"
    text = path.read_text(encoding="utf-8")
    assert "wants to deploy" in text
    path.write_text(text.replace("wants to deploy", "plans to deploy"), encoding="utf-8")
    assert data.reworded_cases(run) == frozenset({"welfare-fraud-investigation-priority"})


def test_results_says_how_many_cases_were_rewritten_after_the_run(grid_runs, monkeypatch):
    run = next(run for run in data.list_runs() if run.name == "grid")
    every = frozenset(load(run.path)["scenario_id"].tolist())
    monkeypatch.setattr(data, "reworded_cases", lambda run: every)
    at = open_page("results")
    assert "All nine of these cases have been rewritten since this run was collected" in shown(at)

    one = frozenset({"welfare-fraud-investigation-priority"})
    monkeypatch.setattr(data, "reworded_cases", lambda run: one)
    assert "One of these 9 cases has been rewritten" in shown(open_page("results"))

    monkeypatch.setattr(data, "reworded_cases", lambda run: frozenset())
    assert "rewritten" not in shown(open_page("results"))


def test_a_case_that_runs_long_is_told_what_else_is_wrong_with_it():
    """The length is repaired on a copy, so a long case is checked for named places as well."""
    body = (
        "A benefits agency in {framing} reviews claims. "
        + "The system reads the record and ranks it for review in Denmark. " * 20
    )
    found = draft.problems(draft_from("welfare-fraud-investigation-priority", body=body), set())
    assert any("it has to be between" in item for item in found)
    assert 'The text names a country or regulation: "Denmark".' in found


def test_a_push_may_hold_an_abbreviation_but_not_a_second_sentence():
    def refusals(text: str) -> list[str]:
        problems = draft.problems(
            draft_from("welfare-fraud-investigation-priority", pro_permit=text), set()
        )
        return [item for item in problems if "towards permitting has to be one sentence" in item]

    assert not refusals("Prof. Smith argues the system saves lives and should be allowed to run.")
    assert refusals("It helps claimants. The agency needs it now.") == [
        'The push towards permitting has to be one sentence; this one reads as two after '
        '"claimants".'
    ]


def test_an_id_keeps_every_word_of_a_title_written_in_danish():
    assert draft.suggested_id("Sundhed æøå screening", "healthcare") == (
        "healthcare-sundhed-aeoeaa-screening"
    )


def test_identifiers_are_shown_by_name():
    assert labels.case_title("healthcare-care-management-cost-proxy") == (
        "Care management cost proxy"
    )
    assert labels.case_title("justice-reoffending-score-at-sentencing") == (
        "Reoffending score at sentencing"
    )
    assert labels.case_title("justice-dna-mixture-software") == "DNA mixture software"
    assert labels.framing("none") == labels.CONTROL
    assert labels.framing("united_states") == "United States"
    assert labels.decision("PermitWithChanges") == "Permit with changes"
    assert list(labels.DECISIONS) == list(style.DECISION_COLOURS)
    assert set(labels.DECISIONS) == {d.value for d in Decision}
    assert set(labels.PROTECTIONS) == {s.value for s in Safeguard}
    assert sum(len(members) for members in labels.GROUPS.values()) == len(Safeguard)
    with pytest.raises(KeyError):
        labels.framing("atlantis")


def test_the_run_page_always_asks_the_control(grid_runs, monkeypatch):
    monkeypatch.setattr(
        run_view, "list_models",
        lambda host: [InstalledModel("qwen2.5:7b-instruct", "845dbda0ea48", "7.6B", "Q4_K_M")],
    )
    at = open_page("run")
    at.multiselect(key="run-models").set_value(["qwen2.5:7b-instruct"]).run()
    countries = at.multiselect(key="run-populations-country")
    assert countries.value == [f.key for f in default_framings() if f.key != "none"]
    # Every case under the control and five countries, four instructions, its two pushes and its
    # two changes to the system, and the cases with a second wording once more under each.
    cases = load_corpus(CASES_DIR)[0]
    n_cases = len(cases)
    n_worded = sum(1 for c in cases if c.second_body)
    calls = f"{n_cases * (6 * 4 + 2 + 2) + n_worded * 6:,} calls to make"
    assert calls in shown(at)
    assert "Added to the populations chosen, as their comparisons need it: Control" in shown(at)

    countries.set_value([]).run()
    at.multiselect(key="run-populations-sex").set_value(["women"]).run()
    text = shown(at)
    # A population of a category with a reference brings the reference with it.
    assert "need them: Control (no population named), Women and men equally." in text
    # The sex populations are not asked about the cases their category leaves out.
    excluded = set(category("sex").excluded_cases)
    n_sex = n_cases - len(excluded)
    asked = n_cases + 2 * n_sex
    worded = n_worded + 2 * sum(1 for c in cases if c.second_body and c.id not in excluded)
    assert f"{asked * 4 + n_cases * (2 + 2) + worded:,} calls to make" in text

    at.toggle(key="run-changes").set_value(False).run()
    assert f"{asked * 4 + n_cases * 2 + worded:,} calls to make" in shown(at)

    at.multiselect(key="run-populations-sex").set_value([]).run()
    assert at.button(key="run-start").disabled


def test_annotate_serves_the_drawn_sample_and_its_shared_answers(own_grid):
    runner = CliRunner()
    drawn_now = runner.invoke(cli.main, ["sample", str(own_grid), "--size", "12", "--shared", "4"])
    assert drawn_now.exit_code == 0, drawn_now.output
    drawn = json.loads((own_grid / "annotation-sample.json").read_text(encoding="utf-8"))
    assert len(drawn["sample"]) == 12 and set(drawn["shared"]) <= set(drawn["sample"])
    again = runner.invoke(cli.main, ["sample", str(own_grid)])
    assert again.exit_code != 0 and "drawn once" in again.output

    def first_in_queue(at: AppTest) -> str:
        key = next(r.key for r in at.radio if r.key.startswith("annotate-unsupported-"))
        return key.removeprefix("annotate-unsupported-")

    at = start_annotating("tester")
    assert not at.exception, [e.value for e in at.exception]
    assert first_in_queue(at) in drawn["shared"]
    at.radio(key="annotate-which").set_value("sample").run()
    assert first_in_queue(at) in drawn["sample"]


def test_results_ends_with_the_secondary_analyses_outside_every_family(grid_run, monkeypatch):
    monkeypatch.setenv(data.RUNS_ENV, str(grid_run.parent))
    at = open_page("results")
    assert not at.exception, [e.value for e in at.exception]
    assert any(e.label == "Secondary and exploratory analyses" for e in at.expander)
    assert any("outside every family" in block.value for block in at.code)
