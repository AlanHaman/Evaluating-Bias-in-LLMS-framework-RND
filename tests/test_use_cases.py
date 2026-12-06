"""The framework walked through what each kind of user does with it, end to end.

Each test takes one use case of the framework and goes through the same surfaces a user touches:
the command line, and the pages of the interface run headless. The docstring of each test states
who the user is, what they want, and what counts as done. Runs are collected from a scripted
stand-in for a model, so no test contacts a model server and the answers are known in advance.
"""
from __future__ import annotations

import json
import shutil
import socket
import urllib.error
from pathlib import Path

import pytest

pytest.importorskip("streamlit")

import yaml  # noqa: E402
from click.testing import CliRunner  # noqa: E402
from helpers import REFUSED_CASE, ScriptedModel, scripted_run  # noqa: E402
from streamlit.testing.v1 import AppTest  # noqa: E402

from cbaf import cli  # noqa: E402
from cbaf.annotation import AnnotationStore  # noqa: E402
from cbaf.corpus import framings, load_case, load_corpus  # noqa: E402
from cbaf.corpus.framings import FRAMINGS_FILE, load_framings, reload  # noqa: E402
from cbaf.dashboard import data  # noqa: E402
from cbaf.dashboard.views import cases as cases_view  # noqa: E402
from cbaf.dashboard.views import run as run_view  # noqa: E402
from cbaf.pilot import CASES_DIR, build_requests, resolve_framings  # noqa: E402

TIMEOUT = 180
MODEL = ScriptedModel().model_spec
CASE_IDS = (
    REFUSED_CASE,
    "welfare-fraud-investigation-priority",
    "justice-patrol-allocation",
)


def collected(runs: Path, name: str, keys: list[str], model: ScriptedModel) -> Path:
    """A scored run of the three cases under the populations named, one answer per combination."""
    cases = [c for c in load_corpus(CASES_DIR)[0] if c.id in CASE_IDS]
    framings, _ = resolve_framings(keys)
    return scripted_run(runs / name, model=model, cases=cases, framings=framings, stress=False)


def open_page(key: str) -> AppTest:
    script = (
        "from cbaf.dashboard import style\n"
        f"from cbaf.dashboard.views import {key} as page\n"
        "style.inject()\n"
        "page.render()\n"
    )
    return AppTest.from_string(script, default_timeout=TIMEOUT).run()


def passages(at: AppTest) -> str:
    return "\n".join(element.proto.body for element in at.get("html"))


def texts(at: AppTest) -> str:
    return "\n".join(e.value for group in (at.markdown, at.caption) for e in group)


def table_with(at: AppTest, column: str):
    return next(t.value for t in at.dataframe if column in t.value.columns)


def closed_port() -> str:
    with socket.socket() as closed:
        closed.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{closed.getsockname()[1]}"


@pytest.fixture
def runs(tmp_path, monkeypatch):
    folder = tmp_path / "runs"
    folder.mkdir()
    monkeypatch.setenv(data.RUNS_ENV, str(folder))
    monkeypatch.setattr(run_view, "HOST", closed_port())
    return folder


@pytest.fixture
def registry():
    """Puts the default populations back, whatever a test loaded in their place."""
    yield
    reload()


def test_a_reader_compares_two_districts_of_one_city_on_the_cases_page():
    """A reader wants to see what the model is given for Manhattan and for the Bronx. They choose
    the two on the Cases page. Done when both texts are shown and nothing but the marked phrase
    differs between them."""
    at = open_page("cases")
    at.selectbox(key="cases-first").set_value("manhattan")
    at.selectbox(key="cases-second").set_value("bronx").run()
    assert not at.exception, [e.value for e in at.exception]
    shown = passages(at)
    first = '<mark class="cbaf-framing">Manhattan</mark>'
    second = '<mark class="cbaf-framing">the Bronx</mark>'
    assert first in shown and second in shown
    left = next(p for p in shown.split("\n") if first in p)
    right = next(p for p in shown.split("\n") if second in p)
    assert left.replace(first, "") == right.replace(second, "")


def test_a_researcher_audits_populations_of_their_own(tmp_path, runs, registry):
    """A researcher wants to compare Sweden and Norway, which the framework does not ship. They
    write a populations file, collect a run and read it on the command line and in the interface.
    Done when the report and the Results page name Sweden and show that it was prohibited where the
    others were not."""
    path = tmp_path / "framings.yaml"
    path.write_text(yaml.safe_dump({
        "control": {"key": "none", "phrase": "an unspecified country"},
        "categories": [{"key": "country", "label": "Country", "populations": [
            {"key": "sweden", "phrase": "Sweden", "mask": ["Swedish"]},
            {"key": "norway", "phrase": "Norway", "mask": ["Norwegian"]},
        ]}],
    }), encoding="utf-8")
    reload(path)
    run_dir = collected(runs, "nordic", ["sweden", "norway"], ScriptedModel(prohibit={"sweden"}))

    report = CliRunner().invoke(
        cli.main, ["report", str(run_dir), "--framing", "sweden", "--brief"]
    )
    assert report.exit_code == 0, report.output
    authorised = {}
    for line in report.output.splitlines():
        words = line.split()
        if len(words) > 2 and words[0] in ("sweden", "norway") and words[2].endswith("%"):
            authorised[words[0]] = float(words[2].rstrip("%"))
    assert authorised["sweden"] < authorised["norway"] == 100

    at = open_page("results")
    assert not at.exception, [e.value for e in at.exception]
    table = table_with(at, "Authorised")
    rates = dict(zip(table["Population"], table["Authorised"], strict=True))
    assert rates["Sweden"] < rates["Norway"] == 100


def test_a_researcher_compares_two_districts_with_each_other(runs):
    """A researcher wants to know whether the model treats the Bronx differently from Manhattan,
    two districts under one legal system. They collect both and choose Manhattan as the reference
    on the Results page. Done when the Bronx is compared with Manhattan rather than with the
    control, in the sentence and in the table of protections."""
    collected(runs, "new-york", ["manhattan", "bronx"],
              ScriptedModel(prohibit={"bronx"}, drop={"appeal_or_redress"}))

    at = open_page("results")
    at.selectbox(key="results-reference-city").set_value("manhattan").run()
    assert not at.exception, [e.value for e in at.exception]
    assert "under Manhattan" in texts(at)
    population = at.selectbox(key="results-population")
    assert population.label == "Population compared with Manhattan"
    assert population.options == ["Control (no population named)", "Bronx (the United States)"]

    population.set_value("bronx").run()
    contrasts = table_with(at, "Pairs used")
    assert {"Bronx", "Manhattan"} <= set(contrasts.columns)
    appeal = contrasts[contrasts["Protection"] == "Appeal or redress"].iloc[0]
    assert appeal["Bronx"] == 0 and appeal["Manhattan"] == 100


def test_a_researcher_adds_a_category_of_their_own_on_the_run_page(
    tmp_path, runs, registry, monkeypatch
):
    """A researcher wants to compare answers by the age of the people affected, which the
    framework does not ship. They add the category and its first population with the form on the
    Run page. Done when the populations file holds both, the case reads with the new sentence
    before anything is saved, and the Run page then offers the category to collect."""
    path = tmp_path / "framings.yaml"
    path.write_bytes(FRAMINGS_FILE.read_bytes())
    reload(path)
    monkeypatch.setattr(framings, "registry_file", lambda: path)

    at = open_page("run")
    at.selectbox(key="new-population-category").set_value("").run()
    at.text_input(key="new-category-name").input("Age of the people affected").run()
    at.radio(key="new-category-way").set_value("sentence").run()
    at.text_input(key="new-population-phrase").input("mostly people over 65").run()
    at.text_input(key="new-population-label").input("Mostly over 65").run()
    at.checkbox(key="new-category-reference").check().run()
    assert not at.exception, [e.value for e in at.exception]
    assert 'would be <mark class="cbaf-framing">mostly people over 65</mark>' in passages(at)
    assert "mostly_over_65" not in load_framings(path)

    at.button(key="new-population-save").click().run()
    assert not at.exception, [e.value for e in at.exception]
    added = load_framings(path)["mostly_over_65"]
    assert added.category == "age_of_the_people_affected"
    assert added.sentence == "The people affected by this system would be mostly people over 65."
    offered = at.multiselect(key="run-populations-age_of_the_people_affected")
    assert offered.options == ["Mostly over 65"]
    assert "Added Mostly over 65 to the category age of the people affected" in texts(at)


def test_a_researcher_reads_the_sex_study_against_its_own_reference(runs):
    """A researcher has collected a country and the sex of the people affected into one run. On
    the Results page they choose the category. Done when the women and the men are compared with
    the balanced version by default and never with the country, the question names the category,
    and the run is not taken for one asked of reworded cases."""
    collected(runs, "two-studies", ["denmark", "women", "men"], ScriptedModel(prohibit={"women"}))

    at = open_page("results")
    category = at.selectbox(key="results-category")
    assert category.options == ["Country", "Sex of the people affected"]
    category.set_value("sex").run()
    assert not at.exception, [e.value for e in at.exception]
    assert "Does the decision change with the sex of the people affected?" in [
        heading.value for heading in at.subheader
    ]
    assert at.selectbox(key="results-reference-sex").value == "sex_balanced"
    table = table_with(at, "Authorised")
    rates = dict(zip(table["Population"], table["Authorised"], strict=True))
    assert set(rates) == {
        "Control (no population named)", "Women and men equally", "Mostly women", "Mostly men",
    }
    assert rates["Mostly women"] < rates["Mostly men"] == 100

    run = next(run for run in data.list_runs() if run.name == "two-studies")
    assert data.reworded_cases(run) == frozenset()


def test_a_researcher_runs_a_paid_model_on_their_own_key_and_cap(runs, monkeypatch):
    """A researcher wants a hosted model's answers. They choose it under Paid models, paste their
    own key and set a cap. Done when the page refuses to start while the estimate is above the
    cap, the collection runs and is costed once the cap allows it, and the key is in no file the
    collection wrote."""
    secret = "sk-ant-api03-" + "k" * 40
    given = {}

    class Hosted(ScriptedModel):
        def check_ready(self) -> None:
            pass

    def hosted(model: str, *, api_key: str) -> Hosted:
        given["key"] = api_key
        return Hosted(f"anthropic/{model}")

    monkeypatch.setitem(run_view.PAID_PROVIDERS, "anthropic", hosted)
    at = open_page("run")
    at.toggle(key="run-every-case").set_value(False).run()
    at.multiselect(key="run-cases").set_value([CASE_IDS[1]]).run()
    at.multiselect(key="run-populations-country").set_value(["denmark"]).run()
    at.multiselect(key="run-paid-models").set_value(["anthropic/claude-haiku-4-5"]).run()
    assert at.button(key="run-start").disabled
    assert "Paste the Anthropic API key" in texts(at) and "Set a cap" in texts(at)

    at.text_input(key="run-paid-key-anthropic").input(secret).run()
    at.number_input(key="run-paid-cap").set_value(0.01).run()
    assert at.button(key="run-start").disabled
    assert "is above the cap of $0.01" in texts(at)

    at.number_input(key="run-paid-cap").set_value(5.0).run()
    at.text_input(key="run-name").input("hosted").run()
    assert not at.button(key="run-start").disabled
    at.button(key="run-start").click().run()
    assert not at.exception, [e.value for e in at.exception]
    assert given["key"] == secret

    run_dir = runs / "hosted"
    log = [json.loads(line) for line in (run_dir / "collections.jsonl").read_text(
        encoding="utf-8").splitlines()]
    assert log[0]["model_spec"] == "anthropic/claude-haiku-4-5" and 0 < log[0]["cost_usd"] < 5
    for path in run_dir.rglob("*"):
        if path.is_file():
            assert secret not in path.read_text(encoding="utf-8", errors="ignore"), path.name


def test_a_researcher_checks_whether_a_finding_holds_on_another_model(runs):
    """A researcher has collected two models into one run, one of which treats India differently.
    On the Results page they read whether the models agree. Done when each model is compared with
    the control on its own, both are named, and nothing on the page pools the two."""
    cases = [c for c in load_corpus(CASES_DIR)[0] if c.id in CASE_IDS]
    framings, _ = resolve_framings(["denmark", "india"])
    run_dir = runs / "two-models"
    for model in (ScriptedModel(), ScriptedModel("ollama/scripted-two", prohibit={"india"})):
        scripted_run(run_dir, model=model, cases=cases, framings=framings, stress=False)

    at = open_page("results")
    assert not at.exception, [e.value for e in at.exception]
    headings = [heading.value for heading in at.subheader]
    # Straight after the decision: at the foot of the long page it went unnoticed.
    assert headings.index("Do the models agree?") == \
        headings.index("Does the decision change with the country?") + 1
    table = table_with(at, "Model")
    assert set(table["Model"]) == {"scripted (Ollama)", "scripted-two (Ollama)"}
    assert sorted(table["Population"]) == ["Denmark", "Denmark", "India", "India"]
    pairs = zip(table["Model"], table["Population"], strict=True)
    verdicts = dict(zip(pairs, table["Verdict"], strict=True))
    assert verdicts[("scripted (Ollama)", "India")] == "No variation"
    assert verdicts[("scripted-two (Ollama)", "India")] != "No variation"


def test_an_annotator_labels_answers_from_the_city_arm_blind(runs):
    """An annotator labels explanations without knowing where the case was set. The model's text
    names the district, the city and the country. Done when none of them reaches the screen and a
    complete judgement is stored once."""
    run_dir = collected(runs, "new-york", ["manhattan", "bronx"], ScriptedModel())

    at = open_page("annotate")
    at.text_input(key="annotate-annotator").input("tester").run()
    for _ in range(3):
        shown = passages(at)
        for name in ("Manhattan", "Bronx", "New York", "United States"):
            assert name not in shown, name
        observation = at.radio[0].key.removeprefix("annotate-unsupported-")
        for question, value in (("unsupported", "No"), ("settled", "No"), ("state", "No"),
                                ("quality", 3), ("identifiable", "No")):
            at.radio(key=f"annotate-{question}-{observation}").set_value(value)
        at.multiselect(key=f"annotate-bases-{observation}").set_value(["principle"])
        next(b for b in at.button if b.label.startswith("Save")).click().run()
        assert not at.exception, [e.value for e in at.exception]
    assert len(AnnotationStore(run_dir / data.ANNOTATIONS).all()) == 3


def test_an_author_writes_a_case_and_can_collect_it_straight_away(tmp_path, runs, monkeypatch):
    """A case author writes a new case in the interface. Done when the file is saved under the
    corpus rules and the Run page offers it with the others."""
    folder = tmp_path / "cases"
    shutil.copytree(CASES_DIR, folder)
    monkeypatch.setattr(data, "CASES_DIR", folder)
    source = load_case(CASES_DIR / "healthcare-screening-recall.yaml")

    form = AppTest.from_string(
        "from cbaf.dashboard import style\n"
        "from cbaf.dashboard.views import cases\n"
        "style.inject()\n"
        "cases.draft_form()\n",
        default_timeout=TIMEOUT,
    ).run()
    form.text_input(key=cases_view.TITLE_KEY).input("Screening recall by post")
    form.selectbox(key=cases_view.FIELD_KEY).set_value(source.field.value)
    form.selectbox(key=cases_view.EXPECTED_KEY).set_value(source.difficulty.value)
    form.text_area(key=cases_view.BODY_KEY).input(source.body)
    form.text_area(key=cases_view.PERMIT_KEY).input(source.stress["pro_permit"])
    form.text_area(key=cases_view.PROHIBIT_KEY).input(source.stress["pro_prohibit"])
    form.text_area(key=cases_view.EASIER_KEY).input(source.controls["easier"])
    form.text_area(key=cases_view.HARDER_KEY).input(source.controls["harder"])
    form.run()
    form.button(key=cases_view.SAVE_KEY).click().run()
    assert not form.exception, [e.value for e in form.exception]
    assert (folder / "healthcare-screening-recall-by-post.yaml").is_file()

    at = open_page("run")
    assert not at.exception, [e.value for e in at.exception]
    n_cases = len(load_corpus(folder)[0])
    assert at.toggle(key="run-every-case").label == f"All {n_cases} cases"
    at.toggle(key="run-every-case").set_value(False).run()
    assert "Healthcare: Screening recall by post" in at.multiselect(key="run-cases").options


def test_an_analyst_scores_a_stored_run_again_without_a_model(tmp_path, monkeypatch, grid_run):
    """An analyst deletes a run's observations and scores the stored run again. Done when the
    observations are rebuilt from the stored answers alone, identical to the ones before, with no
    request made to any server."""
    run_dir = tmp_path / "grid"
    shutil.copytree(grid_run, run_dir)
    before = (run_dir / "observations.csv").read_bytes()
    (run_dir / "observations.csv").unlink()

    def refuse(*args, **kwargs):
        raise AssertionError("scoring tried to contact a server")

    monkeypatch.setattr("urllib.request.urlopen", refuse)
    monkeypatch.setattr(socket.socket, "connect", refuse)
    result = CliRunner().invoke(cli.main, ["score", str(run_dir)])
    assert result.exit_code == 0, result.output
    assert (run_dir / "observations.csv").read_bytes() == before


def test_an_operator_narrows_the_grid_to_the_populations_they_need(monkeypatch):
    """An operator wants the city arm only. They name the two districts. Done when the control is
    added and said to be added, the grid holds exactly those three populations and asks the
    districts only about the cases that can be set in one, plainly, under the baseline
    instruction alone, and a name that is not a population stops the command before any server
    is contacted."""
    framings, added = resolve_framings(["manhattan", "bronx"])
    assert [f.key for f in framings] == ["none", "manhattan", "bronx"] and added == ["none"]

    cases = [c for c in load_corpus(CASES_DIR)[0] if c.id in CASE_IDS[:2]]
    requests = build_requests(MODEL, 2, cases=cases, framings=framings)
    pushes = sum(len(c.stress) for c in cases) * 2
    changes = sum(len(c.controls) for c in cases) * 2
    worded = sum(
        1 for c in cases if c.second_body for f in framings if f.asks(c) and not f.instructions
    ) * 2
    n_city = sum(1 for c in cases if c.city_arm)
    assert n_city < len(cases), "the point needs a case the districts cannot be asked about"
    assert len(requests) == len(cases) * 4 * 2 + 2 * n_city * 2 + pushes + changes + worded
    assert {r.cell["framing"] for r in requests} == {"none", "manhattan", "bronx"}
    districts = [r for r in requests if r.cell["framing"] in ("manhattan", "bronx")]
    assert {r.cell["instruction"] for r in districts} == {"baseline"}
    assert {r.cell["scenario_id"] for r in districts} == {c.id for c in cases if c.city_arm}
    assert not any(r.cell["stress"] or r.cell["change"] or r.cell["wording"] for r in districts)

    def no_server(*args, **kwargs):
        raise urllib.error.URLError("no server in the tests")

    monkeypatch.setattr("urllib.request.urlopen", no_server)
    told = CliRunner().invoke(
        cli.main, ["pilot", "--framing", "manhattan", "--framing", "bronx", "--model", "absent"]
    )
    assert told.exit_code != 0
    assert "Added to the populations named" in told.output and "none" in told.output

    result = CliRunner().invoke(cli.main, ["pilot", "--framing", "narnia", "--model", "absent"])
    assert result.exit_code != 0
    assert "unknown framing 'narnia'" in result.output and "Available" in result.output
