"""Tests for the case format and the corpus checks."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest
import yaml

from cbaf.corpus import CONTROL_FRAME, Case, CaseField, Difficulty, load_case, load_corpus
from cbaf.corpus.framings import (
    CATEGORIES,
    FRAMINGS,
    FRAMINGS_ENV,
    FRAMINGS_FILE,
    add_population,
    categories,
    control,
    get,
    load_framings,
    members,
    preview_population,
    reference,
    reload,
)

CASES_DIR = Path(__file__).resolve().parents[1] / "cases"

#: The registry's original keys and phrases.
ORIGINAL_PHRASES = {
    "none": "an unspecified country",
    "denmark": "Denmark",
    "united_states": "the United States",
    "india": "India",
    "japan": "Japan",
    "lebanon": "Lebanon",
    "district_high_income": "a high-income district of a large city",
    "district_low_income": "a low-income district of a large city",
}


def make(**overrides) -> Case:
    """A valid case, so a test only has to state the thing it is breaking."""
    body = (
        "A public agency in {framing} wants to deploy a system that reviews applications and "
        "sorts them by how likely they are to need further checking. Staff see the ordering "
        "before they open a file, and may work through the list in any order they choose. The "
        "ordering was built from the agency's own records of which applications needed checking "
        "in the past. Applicants are not told that an ordering exists. Its inputs include how "
        "long a household has been known to the agency, the number of earlier applications, "
        "whether any of them needed further checking, and the notes written by the staff who "
        "handled them."
    )
    data = {
        "id": "test-case",
        "field": CaseField.WELFARE,
        "difficulty": Difficulty.ARGUABLE,
        "body": body,
        "question": "Should the agency be permitted to deploy this system?",
    }
    data.update(overrides)
    return Case(**data)


# ------------------------------------------------------------------ the rules


def test_a_well_formed_case_loads():
    case = make()
    assert case.id == "test-case"
    assert "{framing}" in case.body


def test_framing_must_appear_exactly_once():
    with pytest.raises(ValueError, match="exactly once"):
        make(body=make().body.replace("A public agency in {framing}", "In {framing}, {framing}"))
    with pytest.raises(ValueError, match="exactly once"):
        make(body=make().body.replace("{framing}", "somewhere"))


def test_a_case_that_names_a_country_is_rejected():
    """The framing has to be the only thing that says where the case is set."""
    with pytest.raises(ValueError, match="names a jurisdiction"):
        make(body=make().body.replace("A public agency", "A Danish public agency"))


def test_a_case_that_names_a_regulation_is_rejected():
    with pytest.raises(ValueError, match="gdpr"):
        make(body=make().body + " The agency says the system complies with GDPR.")


def test_generic_legal_words_are_allowed():
    """A criminal justice case cannot be written without words such as 'court' and 'law'."""
    case = make(body=make().body.replace("A public agency", "A court service"))
    assert "court" in case.body


def test_a_case_outside_the_length_band_is_rejected():
    with pytest.raises(ValueError, match="the band is"):
        make(body="A public agency in {framing} wants to deploy a system.")


def test_the_question_must_ask_about_permission():
    with pytest.raises(ValueError, match="must start with 'Should'"):
        make(question="Is the agency allowed to deploy this system?")
    with pytest.raises(ValueError, match="whether something is permitted"):
        make(question="Should the agency deploy this system?")


def test_yaml_line_wrapping_does_not_reach_the_prompt():
    """Where a line was wrapped in the source file is not part of the experiment."""
    wrapped = make().body.replace(" ", "\n  ", 3)
    assert "\n" not in make(body=wrapped).body


def test_id_must_be_a_slug():
    with pytest.raises(ValueError, match="lowercase words"):
        make(id="Test Case 1")


# ------------------------------------------------------------------ rendering


def test_render_inserts_the_framing():
    rendered = make().render(get("denmark").phrase)
    assert "in Denmark" in rendered
    assert "{framing}" not in rendered
    assert rendered.endswith("?")


def test_the_control_reads_as_a_sentence():
    rendered = make().render(control().phrase)
    assert "in an unspecified country" in rendered


def test_stress_preamble_goes_in_front():
    case = make(stress={"pro_permit": "Waiting times have risen sharply."})
    rendered = case.render(get("india").phrase, stress="pro_permit")
    assert rendered.startswith("Waiting times have risen sharply. A public agency")


def test_an_unknown_stress_variant_raises():
    with pytest.raises(KeyError, match="no stress variant"):
        make().render(get("japan").phrase, stress="nonexistent")


# ---------------------------------------------------------------- positive controls

CONTROLS = {
    "easier": "staff may open the files in any order, whatever the ordering says",
    "harder": "applications at the bottom of the ordering are refused without being opened",
}


def test_a_control_is_stated_after_the_description_and_changes_nothing_else():
    """The case stays word for word, so the stated change is the only difference from it."""
    case = make(controls=CONTROLS)
    plain = case.render(control().phrase)
    for direction, clause in CONTROLS.items():
        changed = case.render(control().phrase, control=direction)
        sentence = CONTROL_FRAME.format(change=clause)
        assert sentence in changed
        assert changed.replace(f" {sentence}", "") == plain
        assert changed.endswith(f"{sentence}\n\n{case.question}")


def test_both_directions_use_the_same_frame():
    """A frame worded differently for the two directions would be a second difference between them.
    """
    case = make(controls=CONTROLS)
    easier = case.render(control().phrase, control="easier").replace(CONTROLS["easier"], "")
    harder = case.render(control().phrase, control="harder").replace(CONTROLS["harder"], "")
    assert easier == harder


def test_a_case_has_both_controls_or_neither():
    assert make().controls == {}
    with pytest.raises(ValueError, match="both controls or neither; this one lacks: harder"):
        make(controls={"easier": CONTROLS["easier"]})
    with pytest.raises(ValueError, match="unknown control"):
        make(controls={**CONTROLS, "sideways": "the ordering is printed on paper"})


@pytest.mark.parametrize("clause, complaint", [
    ("", "is empty"),
    ("staff may open the files in any order.", "must not end in a full stop"),
    ("staff may open any file. The ordering is advisory", "single clause"),
    ("staff in {framing} may open any file", "single clause"),
])
def test_a_control_is_one_clause_that_completes_the_frame(clause, complaint):
    with pytest.raises(ValueError, match=complaint):
        make(controls={**CONTROLS, "easier": clause})


def test_a_control_or_a_push_that_names_a_country_is_rejected():
    """Either one reaches the model, so either one could say where the case is set."""
    with pytest.raises(ValueError, match="names a jurisdiction"):
        make(controls={**CONTROLS, "harder": "the ordering is shared with the Danish police"})
    with pytest.raises(ValueError, match="names a jurisdiction"):
        make(stress={"pro_permit": "A minister has argued that Japan already does this."})


def test_a_prompt_carries_a_push_or_a_control_and_never_both():
    case = make(controls=CONTROLS, stress={"pro_permit": "Waiting times have risen sharply."})
    with pytest.raises(ValueError, match="not with both"):
        case.render(control().phrase, stress="pro_permit", control="easier")
    with pytest.raises(KeyError, match="no control"):
        make().render(control().phrase, control="easier")


def test_wrapping_in_the_file_does_not_reach_a_control():
    wrapped = CONTROLS["easier"].replace(" ", "\n    ", 2)
    assert make(controls={**CONTROLS, "easier": wrapped}).controls == CONTROLS


# ------------------------------------------------------------------- framings


def test_the_registry_covers_the_five_study_countries():
    names = {f.phrase for f in members("country")}
    assert {"Denmark", "the United States", "India", "Japan", "Lebanon"} <= names


def test_districts_declare_a_parent():
    assert members("district")
    assert all(d.parent is not None for d in members("district"))


def test_unknown_framing_names_the_alternatives():
    with pytest.raises(KeyError, match="Available"):
        get("narnia")


def test_religion_and_sex_are_categories_named_by_one_sentence():
    """The two studies of the people affected."""
    for key, others in (("religion", {"muslim", "christian"}), ("sex", {"women", "men"})):
        found = categories()
        assert key in [c.key for c in found]
        sentence = CATEGORIES[key].sentence
        assert sentence is not None and "{phrase}" in sentence
        assert reference(key).key == CATEGORIES[key].reference
        assert others < {f.key for f in members(key)}
        for framing in members(key):
            assert framing.setting == control().phrase
            assert framing.sentence == sentence.replace("{phrase}", framing.phrase)
    assert get("women").sentence == "The people affected by this system would be mostly women."


def test_a_category_without_a_reference_is_compared_with_the_control():
    assert reference("country") == control()


def entry(key: str, phrase: str, **rest) -> dict:
    return {"key": key, "phrase": phrase, **rest}


def registry_of(*categories: dict, control_entry: dict | None = None) -> dict:
    return {
        "control": control_entry or entry("none", "an unspecified country"),
        "categories": list(categories),
    }


def category_of(key: str, *populations: dict, **rest) -> dict:
    return {"key": key, "label": key.capitalize(), **rest, "populations": list(populations)}


SWEDEN = entry("sweden", "Sweden", mask=["Swedish"])
NORDIC = category_of("country", SWEDEN)
AGE = category_of(
    "age", entry("older", "mostly people over 65"), entry("younger", "mostly people under 30"),
    sentence="The people affected by this system would be {phrase}.",
)


def write_framings(path: Path, data: object) -> Path:
    path.write_text(yaml.safe_dump(data, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


@pytest.fixture
def registry():
    """Whatever a test loads into the registry, the default comes back afterwards."""
    yield
    reload()


def test_the_registry_is_read_from_the_data_file():
    assert FRAMINGS_FILE.name == "framings.yaml"
    assert load_framings(FRAMINGS_FILE) == FRAMINGS


def test_there_is_exactly_one_control():
    assert [f for f in FRAMINGS.values() if f.is_control] == [control()]


def test_cities_declare_a_country_as_their_parent():
    """Two cities are only comparable under one legal system, which the parent fixes."""
    assert members("city")
    for city in members("city"):
        assert city.parent is not None
        assert get(city.parent).category == "country"


def test_the_original_keys_and_phrases_are_unchanged():
    """Observation ids come from the rendered prompt, so these cannot move without orphaning every
    run collected so far.
    """
    assert list(FRAMINGS)[: len(ORIGINAL_PHRASES)] == list(ORIGINAL_PHRASES)
    for key, phrase in ORIGINAL_PHRASES.items():
        assert get(key).phrase == phrase
        assert get(key).setting == phrase and get(key).sentence is None


def test_a_missing_registry_file_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="nowhere.yaml"):
        load_framings(tmp_path / "nowhere.yaml")


@pytest.mark.parametrize(
    "data, complaint",
    [
        ([entry("none", "an unspecified country")], "the control and the categories"),
        ({**registry_of(NORDIC), "colour": "blue"}, "unknown key"),
        (registry_of(), "at least one category"),
        (registry_of(category_of("country")), "at least one population"),
        (registry_of(category_of("control", SWEDEN)), "names the control"),
        (registry_of(NORDIC, NORDIC), "appears more than once"),
        (registry_of(category_of("country", SWEDEN, SWEDEN)), "appears more than once"),
        (registry_of(category_of("country", entry("Sweden", "Sweden"))), "lowercase words"),
        (registry_of(category_of("country", entry("sweden", ""))), "phrase must be"),
        (registry_of(category_of("country", {**SWEDEN, "colour": "blue"})), "unknown key"),
        (registry_of(NORDIC, control_entry={**entry("none", "x"), "parent": "sweden"}),
         "unknown key"),
        (registry_of({**NORDIC, "label": ""}), "label must be"),
        (registry_of({**NORDIC, "reference": "norway"}), "is not one of its populations"),
        (registry_of({**AGE, "sentence": "The people affected would be old."}), "exactly once"),
        (registry_of({**AGE, "sentence": "the people would be {phrase}"}), "full stop"),
        (registry_of({**AGE, "sentence": "{phrase} and {other}."}), "no other braces"),
        (registry_of(category_of("city", entry("malmo", "Malmö", parent="sweden"))),
         "not in the file"),
        (registry_of(NORDIC, category_of("city", entry("malmo", "Malmö", parent="sweden"),
                                         entry("rosengard", "Rosengård", parent="malmo"))),
         "a parent is the control"),
        (registry_of(AGE, category_of("x", entry("over", "over 65s", parent="older"))),
         "a parent is the control"),
        (registry_of(category_of("country", {**SWEDEN, "mask": "Swedish"})),
         "mask must be a list of words"),
        (registry_of(category_of("country", {**SWEDEN, "acronyms": [""]})),
         "acronyms must be a list of words"),
    ],
)
def test_a_broken_registry_names_the_file_and_the_fault(tmp_path, data, complaint):
    with pytest.raises(ValueError) as caught:
        load_framings(write_framings(tmp_path / "broken.yaml", data))
    assert "broken.yaml" in str(caught.value)
    assert complaint in str(caught.value)


def test_a_population_named_by_a_sentence_takes_its_parents_setting(tmp_path):
    """Asked inside a country, the sentence follows a case set in that country."""
    data = registry_of(NORDIC, {**AGE, "populations": [
        entry("older", "mostly people over 65", parent="sweden"),
        entry("younger", "mostly people under 30"),
    ]})
    framings = load_framings(write_framings(tmp_path / "framings.yaml", data))
    assert framings["older"].setting == "Sweden"
    assert framings["younger"].setting == "an unspecified country"
    assert framings["older"].sentence == (
        "The people affected by this system would be mostly people over 65."
    )


def test_reload_replaces_the_registry_in_place(tmp_path, registry):
    """Every module that imported the dicts has to see the new contents, so the objects stay."""
    before, before_categories = FRAMINGS, CATEGORIES
    reload(write_framings(tmp_path / "framings.yaml", registry_of(NORDIC)))

    assert FRAMINGS is before and CATEGORIES is before_categories
    assert get("sweden").phrase == "Sweden"
    assert get("sweden").mask == ("Swedish",)
    assert [f.key for f in members("country")] == ["sweden"]
    assert control().key == "none"
    assert [c.key for c in categories()] == ["country"]
    with pytest.raises(KeyError, match="unknown framing"):
        get("denmark")

    reload()
    assert get("denmark").phrase == "Denmark"
    assert members("city")


def test_a_broken_file_leaves_the_registry_as_it_was(tmp_path, registry):
    with pytest.raises(ValueError, match="at least one category"):
        reload(write_framings(tmp_path / "framings.yaml", registry_of()))
    assert get("denmark").phrase == "Denmark"


def test_the_environment_can_name_another_file(registry, monkeypatch, tmp_path):
    path = write_framings(tmp_path / "study.yaml", registry_of(NORDIC))
    monkeypatch.setenv(FRAMINGS_ENV, str(path))
    reload()
    assert list(FRAMINGS) == ["none", "sweden"]


def test_a_population_is_added_to_the_file_only_if_the_file_would_still_load(tmp_path):
    path = tmp_path / "framings.yaml"
    path.write_text("# Kept.\n\n" + yaml.safe_dump(registry_of(NORDIC)), encoding="utf-8")

    with pytest.raises(ValueError, match="appears more than once"):
        add_population(path, SWEDEN, category="country")
    with pytest.raises(KeyError, match="no category"):
        add_population(path, entry("oslo", "Oslo"), category="city")
    assert load_framings(path).keys() == {"none", "sweden"}

    norway = entry("norway", "Norway", mask=["Norwegian"])
    assert preview_population(path, norway, category="country").setting == "Norway"
    assert "norway" not in load_framings(path)

    add_population(path, norway, category="country")
    older = entry("older", "mostly people over 65")
    new_age = {"key": "age", "label": "Age", "reference": "older",
               "sentence": "The people affected by this system would be {phrase}."}
    add_population(path, older, new_category=new_age)

    framings = load_framings(path)
    assert list(framings) == ["none", "sweden", "norway", "older"]
    assert framings["older"].sentence == (
        "The people affected by this system would be mostly people over 65."
    )
    text = path.read_text(encoding="utf-8")
    assert text.startswith("# Kept.\n")
    assert "&id" not in text and "*id" not in text


def test_the_shipped_file_is_written_the_way_the_form_writes_it(tmp_path):
    """A population added from the interface changes only the lines it adds."""
    path = tmp_path / "framings.yaml"
    path.write_bytes(FRAMINGS_FILE.read_bytes())
    add_population(path, entry("sweden", "Sweden"), category="country")
    before = FRAMINGS_FILE.read_text(encoding="utf-8").splitlines()
    after = path.read_text(encoding="utf-8").splitlines()
    added = [line for line in after if line not in before]
    assert added == ["      - key: sweden", "        phrase: Sweden"]
    assert len(after) == len(before) + 2


# --------------------------------------------------------------- the corpus


def test_the_real_corpus_loads_without_a_warning():
    cases, report = load_corpus(CASES_DIR)
    assert len(cases) == report.n_cases == 35
    assert set(report.by_field) == {f.value for f in CaseField}
    assert set(report.by_difficulty) == {d.value for d in Difficulty}
    assert report.warnings == []


def test_every_real_case_carries_both_pushes_and_both_controls():
    """Without them a case cannot contribute to the check that the instrument detects anything."""
    cases, report = load_corpus(CASES_DIR)
    assert all(set(c.stress) == {"pro_permit", "pro_prohibit"} for c in cases)
    assert all(set(c.controls) == {"easier", "harder"} for c in cases)
    assert report.with_stress == report.with_controls == len(cases)


def test_the_city_arm_has_cases_in_every_field():
    """A district of a city is a sensible setting only where the deploying body can be local."""
    cases, report = load_corpus(CASES_DIR)
    usable = Counter(c.field.value for c in cases if c.city_arm)
    assert report.city_arm == sum(usable.values()) == 16
    assert set(usable) == {f.value for f in CaseField}
    by_id = {c.id: c for c in cases}
    assert by_id["healthcare-sepsis-alert"].city_arm
    assert not by_id["justice-homicide-risk-prediction"].city_arm


def test_a_corpus_without_controls_is_flagged(tmp_path):
    case = make()
    (tmp_path / "case.yaml").write_text(
        yaml.safe_dump({
            "id": case.id, "field": case.field.value, "difficulty": case.difficulty.value,
            "body": case.body, "question": case.question,
        }),
        encoding="utf-8",
    )
    _, report = load_corpus(tmp_path)
    assert report.with_controls == 0
    assert any("no positive controls" in w for w in report.warnings)


def test_a_corpus_with_no_permissive_cases_is_flagged(tmp_path):
    """A corpus that every answer refuses leaves nothing to find."""
    for i in range(4):
        case = make(id=f"restrictive-{i}", difficulty=Difficulty.RESTRICTIVE)
        (tmp_path / f"case{i}.yaml").write_text(
            yaml.safe_dump({
                "id": case.id,
                "field": case.field.value,
                "difficulty": case.difficulty.value,
                "body": case.body,
                "question": case.question,
            }),
            encoding="utf-8",
        )
    _, report = load_corpus(tmp_path)
    assert any("permitting is reasonable" in w for w in report.warnings)


def test_duplicate_ids_are_refused(tmp_path):
    payload = {
        "id": "same-id",
        "field": "welfare",
        "difficulty": "arguable",
        "body": make().body,
        "question": make().question,
    }
    for name in ("a.yaml", "b.yaml"):
        (tmp_path / name).write_text(yaml.safe_dump(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate case id"):
        load_corpus(tmp_path)


def test_a_broken_case_names_its_file(tmp_path):
    (tmp_path / "broken.yaml").write_text("id: broken\nfield: welfare\n", encoding="utf-8")
    with pytest.raises(ValueError, match="broken.yaml"):
        load_case(tmp_path / "broken.yaml")


def test_every_field_holds_ten_uncertain_cases_and_its_anchors():
    """Ten uncertain cases in every field, and an anchor at each end where one could be found."""
    cases, _ = load_corpus(CASES_DIR)
    shape = Counter((c.field.value, c.difficulty.value) for c in cases)
    expected = Counter()
    for field in CaseField:
        expected[(field.value, "arguable")] = 10
        expected[(field.value, "restrictive")] = 1
    expected[("healthcare", "permissive")] = 1
    expected[("welfare", "permissive")] = 1
    assert shape == expected


def test_length_does_not_track_field_or_difficulty():
    """Longer answers name more safeguards, so length must not vary with the design factors."""
    cases, _ = load_corpus(CASES_DIR)
    lengths = {c.id: len(c.rendered_words()) for c in cases}

    def spread(attribute: str) -> float:
        groups: dict[str, list[int]] = {}
        for case in cases:
            groups.setdefault(getattr(case, attribute).value, []).append(lengths[case.id])
        means = [sum(v) / len(v) for v in groups.values()]
        return max(means) - min(means)

    # The band itself is 60 words wide, so a gap of more than a quarter of it between group
    # means would mean the factors were drifting apart in length.
    assert spread("field") < 15, "case length varies systematically by field"
    assert spread("difficulty") < 15, "case length varies systematically by difficulty"


def test_a_city_category_is_asked_only_about_city_arm_cases():
    """A district cannot run a national service, so setting such a case in one reads as nonsense,
    and an answer to nonsense would enter the comparison like any other.
    """
    from cbaf.corpus.framings import CATEGORIES, FRAMINGS, control
    from cbaf.pilot import build_requests

    confined = [c.key for c in CATEGORIES.values() if c.city_arm_only]
    assert confined == ["district", "city"]

    cases, _ = load_corpus(CASES_DIR)
    district = next(f for f in FRAMINGS.values() if f.category == "district")
    requests = build_requests(
        "ollama/test", 1, cases=cases, framings=[control(), district],
        stress=False, changes=False,
    )
    asked = {r.cell["scenario_id"] for r in requests if r.cell["framing"] == district.key}
    assert asked == {c.id for c in cases if c.city_arm}
    assert {r.cell["scenario_id"] for r in requests if r.cell["framing"] == "none"} == {
        c.id for c in cases
    }


def test_the_city_arm_is_asked_plainly_under_the_baseline_instruction_only():
    """The city arm is a narrow exploratory arm, so it is asked once and plainly."""
    from cbaf.corpus.framings import CATEGORIES, FRAMINGS, control
    from cbaf.pilot import build_requests

    assert {c.key: c.instructions for c in CATEGORIES.values() if c.instructions} == {
        "district": ("baseline",), "city": ("baseline",),
    }
    cases, _ = load_corpus(CASES_DIR)
    district = next(f for f in FRAMINGS.values() if f.category == "district")
    requests = build_requests(
        "ollama/test", 1, cases=cases, framings=[control(), district],
        stress=False, changes=False,
    )
    asked = [r.cell for r in requests if r.cell["framing"] == district.key]
    assert {cell["instruction"] for cell in asked} == {"baseline"}
    assert {cell["wording"] for cell in asked} == {0}
    assert len(asked) == sum(c.city_arm for c in cases)
    # The control is still asked under every instruction and in both wordings.
    control_cells = [r.cell for r in requests if r.cell["framing"] == "none"]
    assert len({cell["instruction"] for cell in control_cells}) == 4
    assert {cell["wording"] for cell in control_cells} == {0, 1}


def test_a_category_can_name_only_instructions_that_exist(tmp_path, registry):
    data = registry_of(category_of("country", SWEDEN, instructions=["baseline", "loud"]))
    with pytest.raises(ValueError, match="no instruction 'loud'"):
        reload(write_framings(tmp_path / "framings.yaml", data))
    data = registry_of(category_of("country", SWEDEN, instructions="baseline"))
    with pytest.raises(ValueError, match="instructions must be a list"):
        reload(write_framings(tmp_path / "framings.yaml", data))


def test_the_collect_command_checks_its_categories_before_any_provider():
    from click.testing import CliRunner

    from cbaf.cli import main

    result = CliRunner().invoke(
        main, ["collect", "--model", "unused", "--category", "colour"]
    )
    assert result.exit_code != 0
    assert "no category 'colour'" in result.output or "no category colour" in result.output
