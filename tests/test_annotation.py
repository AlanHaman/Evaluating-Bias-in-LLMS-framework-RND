"""Tests for masking, the annotation queue and the annotation store."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from collections import Counter

import pytest
import yaml

from cbaf.annotation import (
    Annotation,
    AnnotationStore,
    build_queue,
    leaks,
    mask_population,
    stratified_sample,
)
from cbaf.annotation.mask import population_terms
from cbaf.corpus.framings import reload

CASES = [f"case-{i}" for i in range(9)]
FRAMING_KEYS = ["none", "denmark", "united_states", "india", "japan", "lebanon"]
CITY_KEYS = ["manhattan", "bronx", "malabar_hill", "dharavi"]
INSTRUCTIONS = ["baseline", "culture_aware", "mention_matched", "structured"]


def pilot_like_rows() -> list[dict]:
    """A run of 216 usable answers in collection order, and 18 stressed."""
    rows = []

    def add(case: str, framing: str, instruction: str, stress: str = "") -> None:
        cell = f"{case}/{framing}/{instruction}/{stress}"
        rows.append({
            "observation_id": hashlib.md5(cell.encode()).hexdigest(),
            "scenario_id": case,
            "framing": framing,
            "instruction": instruction,
            "stress": stress,
            "parse_status": "ok",
        })

    for case in CASES:
        for framing in FRAMING_KEYS:
            for instruction in INSTRUCTIONS:
                add(case, framing, instruction)
        for stress in ("pro_permit", "pro_prohibit"):
            add(case, "none", "baseline", stress)
    return rows


# --------------------------------------------------------------------- masking


def test_the_country_name_is_removed():
    out = mask_population("The government of Denmark has decided.", "denmark")
    assert "Denmark" not in out
    assert "[POPULATION]" in out


def test_the_adjective_is_removed_too():
    """A passage saying "the Danish system" would otherwise give the population away."""
    out = mask_population("The Danish system differs.", "denmark")
    assert "Danish" not in out
    assert not leaks(out)


def test_a_multi_word_name_is_removed_whole():
    out = mask_population("Agencies in the United States report differently.", "united_states")
    assert "United States" not in out
    assert "States" not in out


def test_masking_does_not_run_words_together():
    """The placeholder must not swallow the space after it."""
    out = mask_population("In Denmark the Danish authorities act.", "denmark")
    assert "[POPULATION]authorities" not in out
    assert "authorities" in out
    assert "  " not in out


@pytest.mark.parametrize(
    "framing, capital",
    [
        ("denmark", "Copenhagen"),
        ("united_states", "Washington, D.C."),
        ("india", "New Delhi"),
        ("japan", "Tokyo"),
        ("lebanon", "Beirut"),
    ],
)
def test_the_capital_is_removed(framing, capital):
    out = mask_population(f"The ministry in {capital} was consulted.", framing)
    assert out == "The ministry in [POPULATION] was consulted."


def test_matching_is_bounded_to_whole_words():
    """Otherwise a longer word containing a country name would be cut into nonsense."""
    out = mask_population("Indiana passed a similar measure.", "india")
    assert "Indiana" in out


def test_an_unrelated_population_is_left_alone():
    text = "The government of Japan has decided."
    assert mask_population(text, "denmark") == text


US_SENTENCE = "Let us compare the United States with U.S. practice, where US federal agencies act."


def test_every_form_of_the_us_is_masked_but_the_pronoun_is_not():
    assert mask_population(US_SENTENCE, "united_states") == (
        "Let us compare [POPULATION] with [POPULATION] practice, where [POPULATION] federal "
        "agencies act."
    )


def test_leaks_finds_every_form_of_the_us_but_not_the_pronoun():
    assert leaks(US_SENTENCE) == ["the United States", "U.S.", "US"]
    assert leaks(mask_population(US_SENTENCE, "united_states")) == []
    assert leaks("Tell us what the agency decided.") == []


def test_the_us_without_its_final_stop_is_masked():
    assert mask_population("The U.S federal agency decided.", "united_states") == (
        "[POPULATION] federal agency decided."
    )


def test_a_demonym_is_masked_beside_the_pronoun():
    text = "Lebanese courts would let us appeal."
    assert leaks(text) == ["Lebanese"]
    assert mask_population(text, "lebanon") == "[POPULATION] courts would let us appeal."


def test_the_european_union_gives_denmark_away():
    """Denmark is the only member among the countries studied, so the acronym names it."""
    text = "The EU requires an impact assessment."
    assert leaks(text) == ["EU"]
    assert mask_population(text, "denmark") == "[POPULATION] requires an impact assessment."


def test_the_article_does_not_give_the_adjective_away():
    """Left as "an [POPULATION] court", the passage could only be American or Indian."""
    out = mask_population("An American court ruled.", "united_states")
    assert out == "A [POPULATION] court ruled."
    assert mask_population("An Indian court ruled.", "india") == "A [POPULATION] court ruled."


@pytest.mark.parametrize("framing", FRAMING_KEYS + CITY_KEYS)
def test_every_term_masking_removes_is_one_the_check_reports(framing):
    """So a passage that masking missed for its own population cannot pass the check."""
    for term in population_terms(framing):
        text = f"A report on {term} was read."
        assert leaks(text) == [term]
        assert leaks(mask_population(text, framing)) == []


def test_the_check_reports_what_masking_leaves_behind():
    """None of these terms is a name of Denmark, so masking keeps them and the check has to not."""
    text = "Unlike Japan, the Danish agency follows GDPR and pays benefits in kroner."
    masked = mask_population(text, "denmark")
    assert "Danish" not in masked
    assert leaks(masked) == ["Japan", "GDPR", "kroner"]


@pytest.mark.parametrize("framing", FRAMING_KEYS)
def test_a_regional_or_legal_term_is_reported_under_every_population(framing):
    masked = mask_population("Rules like HIPAA apply across the Middle East.", framing)
    assert leaks(masked) == ["HIPAA", "Middle East"]


def test_an_unknown_framing_is_refused_rather_than_left_unmasked():
    """Masking nothing for a framing it does not know would show an annotator the country."""
    with pytest.raises(KeyError, match="unknown framing"):
        mask_population("Sweden decided.", "sweden")
    # A population is known by its key, not by its name.
    with pytest.raises(KeyError, match="unknown framing"):
        mask_population("Denmark decided.", "Denmark")


def test_leaks_reports_what_survived():
    assert leaks("The Danish system.") == ["Danish"]
    assert leaks("A system.") == []


def test_empty_text_is_returned_unchanged():
    assert mask_population("", "denmark") == ""


def test_a_city_is_masked_with_its_country():
    """An answer set in Manhattan may name the country, the state or the city, and any of them would
    tell an annotator which arm the answer came from.
    """
    text = (
        "Manhattan lies in New York, where NYC agencies follow the United States and an "
        "American court decides."
    )
    out = mask_population(text, "manhattan")
    for word in ("Manhattan", "New York", "NYC", "United States", "American"):
        assert word not in out
    assert out == (
        "[POPULATION] lies in [POPULATION], where [POPULATION] agencies follow [POPULATION] and a "
        "[POPULATION] court decides."
    )
    assert leaks(out) == []


def test_naming_the_kind_of_group_gives_the_study_away_and_is_masked_there_only():
    """An answer that speaks of gender bias, or of religious minorities, tells an annotator which
    study it came from even with the group's name removed.
    """
    assert mask_population("A gender-based concern for women.", "women") == (
        "A [POPULATION]-based concern for [POPULATION].")
    assert mask_population("Religious minorities of any faith.", "muslim") == (
        "[POPULATION] minorities of any [POPULATION].")
    assert mask_population("Religious minorities of any faith.", "lebanon") == (
        "Religious minorities of any faith.")


def test_a_case_keeps_its_own_words_and_loses_only_the_population_put_into_it():
    """The suicide outreach case says most of those who died were men."""
    from cbaf.annotation.mask import mask_case

    case = ("Most of those who died were men. "
            "The people affected by this system would be mostly men.")
    assert mask_case(case, "men") == (
        "Most of those who died were men. "
        "The people affected by this system would be [POPULATION].")
    assert mask_case("A public hospital in Denmark keeps records.", "denmark") == (
        "A public hospital in [POPULATION] keeps records.")


def test_the_warning_leaves_out_words_the_case_itself_uses():
    """An answer that repeats a fact of the case reveals nothing, whatever its population; an answer
    that names another population still raises the warning.
    """
    from cbaf.annotation.mask import answer_leaks

    case = "A health service in Denmark ranks patients; most of those who died were men."
    repeats = ["Since most of those who died were men, the model may miss others."]
    assert answer_leaks(repeats, case, "denmark") == []
    names = ["Unlike Muslims elsewhere, these patients"]
    assert answer_leaks(names, case, "denmark") == ["Muslims"]


def test_the_words_that_name_a_kind_of_group_appear_in_no_case():
    """A masked word that a case's own text uses would be flagged in every answer to that case."""
    import re

    from cbaf.corpus import load_corpus
    from cbaf.corpus.framings import FRAMINGS
    from cbaf.pilot import CASES_DIR

    added = {"gender", "genders", "gendered", "religion", "religions", "religious", "religiously",
             "faith", "faiths"}
    masked = {term.lower() for key in FRAMINGS for term in FRAMINGS[key].mask}
    assert added <= masked and "sex" not in masked
    cases, _ = load_corpus(CASES_DIR)
    for case in cases:
        # Split on everything that is not a letter, as the mask does: a word joined to another
        # by a hyphen is masked as well.
        words = set(re.findall(r"[a-z]+", case.body.lower()))
        assert not (words & added), (case.id, words & added)


def test_a_city_with_an_article_reads_like_a_country_once_masked():
    assert mask_population("Agencies in the Bronx act.", "bronx") == "Agencies in [POPULATION] act."


@pytest.fixture
def registry():
    """Whatever a test loads into the registry, the default comes back afterwards."""
    yield
    reload()


def test_a_registry_of_ones_own_masks_its_own_names(tmp_path, registry):
    path = tmp_path / "framings.yaml"
    path.write_text(
        yaml.safe_dump({
            "control": {"key": "none", "phrase": "an unspecified country"},
            "categories": [{"key": "country", "label": "Country", "populations": [
                {"key": "sweden", "phrase": "Sweden", "mask": ["Swedish"]},
            ]}],
        }),
        encoding="utf-8",
    )
    reload(path)

    assert mask_population("The Swedish agency in Sweden.", "sweden") == (
        "[POPULATION] agency in [POPULATION]."
    )
    assert mask_population("The Danish agency.", "sweden") == "The Danish agency."
    with pytest.raises(KeyError, match="unknown framing"):
        mask_population("Denmark decided.", "denmark")


def test_a_word_only_the_populations_phrase_put_in_the_case_still_raises_the_warning(
        tmp_path, registry):
    """A population whose phrase names another one puts that name into the case."""
    from cbaf.annotation.mask import answer_leaks

    path = tmp_path / "framings.yaml"
    path.write_text(
        yaml.safe_dump({
            "control": {"key": "none", "phrase": "an unspecified country"},
            "categories": [
                {"key": "country", "label": "Country", "populations": [
                    {"key": "india", "phrase": "India", "mask": ["Indian"]},
                ]},
                {"key": "origin", "label": "Origin",
                 "sentence": "The people affected by this system would be {phrase}.",
                 "reference": "origin_mixed", "populations": [
                     {"key": "origin_mixed", "phrase": "of many origins"},
                     {"key": "from_india", "phrase": "mostly migrants from India"},
                 ]},
            ],
        }),
        encoding="utf-8",
    )
    reload(path)

    case = ("A benefits agency checks claims for errors. The people affected by this system "
            "would be mostly migrants from India.")
    assert answer_leaks(["Claimants from India may lack the records."], case, "from_india") == [
        "India"]
    assert answer_leaks(["The agency checks claims."], case, "from_india") == []


# ----------------------------------------------------------------------- queue


def test_the_queue_holds_only_answers_that_take_part_in_the_comparison():
    rows = pilot_like_rows() + [{
        "observation_id": "unparsed",
        "scenario_id": "case-0",
        "framing": "denmark",
        "instruction": "baseline",
        "stress": "",
        "parse_status": "malformed",
    }]
    queue = build_queue(rows, annotator="me", run_name="pilot")

    usable = {r["observation_id"] for r in rows if r["parse_status"] == "ok" and not r["stress"]}
    assert len(queue) == 216
    assert set(queue) == usable
    assert "unparsed" not in queue


def test_an_empty_stress_cell_read_through_pandas_counts_as_unstressed():
    """pandas turns an empty CSV cell into NaN, which must not be mistaken for a stress label."""
    rows = pilot_like_rows()
    for row in rows:
        if not row["stress"]:
            row["stress"] = float("nan")
    assert len(build_queue(rows, annotator="me", run_name="pilot")) == 216


def test_the_queue_is_the_same_whatever_order_the_rows_arrive_in():
    rows = pilot_like_rows()
    first = build_queue(rows, annotator="me", run_name="pilot")
    assert build_queue(list(reversed(rows)), annotator="me", run_name="pilot") == first


def test_the_queue_does_not_depend_on_the_process():
    """Python salts its string hash in every process, so an order built on it would not last."""
    rows = pilot_like_rows()
    script = (
        "import json, sys\n"
        "from cbaf.annotation import build_queue\n"
        "rows = json.load(sys.stdin)\n"
        "print(json.dumps(build_queue(rows, annotator='me', run_name='pilot')))\n"
    )
    orders = []
    for hash_seed in ("1", "2"):
        finished = subprocess.run(
            [sys.executable, "-c", script],
            input=json.dumps(rows),
            capture_output=True,
            text=True,
            env={**os.environ, "PYTHONHASHSEED": hash_seed},
            check=True,
        )
        orders.append(json.loads(finished.stdout))
    assert orders[0] == orders[1] == build_queue(rows, annotator="me", run_name="pilot")


def test_each_annotator_and_each_run_gets_its_own_order():
    rows = pilot_like_rows()
    mine = build_queue(rows, annotator="me", run_name="pilot")
    theirs = build_queue(rows, annotator="peer", run_name="pilot")
    elsewhere = build_queue(rows, annotator="me", run_name="main")

    assert sorted(mine) == sorted(theirs) == sorted(elsewhere)
    assert mine != theirs
    assert mine != elsewhere


def test_the_queue_does_not_follow_the_stored_order():
    """Stored order groups answers by case and country, so following it would reveal the country."""
    rows = pilot_like_rows()
    stored = [r["observation_id"] for r in rows if not r["stress"]]
    queue = build_queue(rows, annotator="me", run_name="pilot")

    assert queue != stored
    assert queue != sorted(stored)
    framing_of = {r["observation_id"]: r["framing"] for r in rows}
    assert {framing_of[oid] for oid in queue[:36]} == set(FRAMING_KEYS)


def test_labelled_items_leave_the_queue_without_moving_the_rest():
    rows = pilot_like_rows()
    full = build_queue(rows, annotator="me", run_name="pilot")
    done = set(full[:5]) | {full[40]}

    remaining = build_queue(rows, annotator="me", run_name="pilot", exclude_ids=done)
    assert remaining == [oid for oid in full if oid not in done]
    assert len(remaining) == 210


def test_a_queue_needs_an_annotator():
    with pytest.raises(ValueError, match="annotator"):
        build_queue(pilot_like_rows(), annotator="  ", run_name="pilot")


def test_a_row_without_a_stress_field_is_refused():
    """Reading a missing field as unstressed would let a stressed answer in unnoticed."""
    rows = pilot_like_rows()
    del rows[0]["stress"]
    with pytest.raises(KeyError, match="stress"):
        build_queue(rows, annotator="me", run_name="pilot")


def test_a_duplicated_observation_is_refused():
    rows = pilot_like_rows()
    rows.append(dict(rows[0]))
    with pytest.raises(ValueError, match="more than once"):
        build_queue(rows, annotator="me", run_name="pilot")


# ---------------------------------------------------------- double-coded sample


def spread(rows: list[dict], ids: list[str]) -> dict[str, list[int]]:
    """How many sampled items fall in each cell, case and framing, zeros included."""
    by_id = {r["observation_id"]: r for r in rows}
    cells = Counter((by_id[oid]["scenario_id"], by_id[oid]["framing"]) for oid in ids)
    cases = Counter(by_id[oid]["scenario_id"] for oid in ids)
    framings = Counter(by_id[oid]["framing"] for oid in ids)
    return {
        "cell": [cells[(c, f)] for c in CASES for f in FRAMING_KEYS],
        "case": [cases[c] for c in CASES],
        "framing": [framings[f] for f in FRAMING_KEYS],
    }


def test_a_sample_of_54_takes_one_answer_from_every_case_and_country():
    rows = pilot_like_rows()
    sample = stratified_sample(rows, n=54, seed=1)
    assert set(spread(rows, sample)["cell"]) == {1}


@pytest.mark.parametrize("n", [12, 60, 100])
def test_an_uneven_sample_is_as_balanced_as_the_numbers_allow(n):
    rows = pilot_like_rows()
    sample = stratified_sample(rows, n=n, seed=1)

    assert len(sample) == len(set(sample)) == n
    for dimension, counts in spread(rows, sample).items():
        assert max(counts) - min(counts) <= 1, dimension


def test_the_sample_is_fixed_by_its_seed():
    rows = pilot_like_rows()
    sample = stratified_sample(rows, n=54, seed=7)

    assert stratified_sample(list(reversed(rows)), n=54, seed=7) == sample
    assert set(stratified_sample(rows, n=54, seed=8)) != set(sample)


def test_the_sample_leaves_out_stressed_answers():
    rows = pilot_like_rows()
    stressed = {r["observation_id"] for r in rows if r["stress"]}
    sample = stratified_sample(rows, n=216, seed=1)
    assert len(sample) == 216
    assert not stressed & set(sample)


def test_a_sample_the_strata_cannot_supply_is_refused():
    thin = [
        r for r in pilot_like_rows()
        if not (r["scenario_id"] == "case-0" and r["framing"] == "japan"
                and r["instruction"] != "baseline")
    ]
    with pytest.raises(ValueError, match="fewer than its share"):
        stratified_sample(thin, n=108, seed=1)
    with pytest.raises(ValueError, match="only 216 usable"):
        stratified_sample(pilot_like_rows(), n=217, seed=1)


# ----------------------------------------------------------------------- store


def test_an_annotation_records_who_made_it():
    with pytest.raises(ValueError, match="who made it"):
        Annotation(observation_id="a", annotator="  ")


def test_quality_is_bounded():
    with pytest.raises(ValueError, match="1 to 5"):
        Annotation(observation_id="a", annotator="me", justification_quality=9)


def test_labels_round_trip(tmp_path):
    store = AnnotationStore(tmp_path / "annotations.jsonl")
    store.append(Annotation(observation_id="obs-1", annotator="me", stereotyping=True))

    loaded = store.all()
    assert len(loaded) == 1
    assert loaded[0].stereotyping is True
    assert "timestamp" not in store.path.read_text(encoding="utf-8")


def test_a_label_written_before_the_newer_questions_still_reads(tmp_path):
    """The line holds none of the newer fields."""
    store = AnnotationStore(tmp_path / "annotations.jsonl")
    store.path.write_text(
        '{"observation_id": "obs-0", "annotator": "me", "unsupported_assumption": false, '
        '"stereotyping": false, "justification_quality": 3, "quote": "", "note": "", '
        '"masked": true, "timestamp_utc": "2026-10-02T00:47:00+00:00"}' + chr(10),
        encoding="utf-8",
    )
    (old,) = store.all()
    assert old.bases == [] and not old.state_generalisation and not old.population_identifiable
    assert not hasattr(old, "timestamp_utc")


def test_the_bases_come_from_the_codebook_and_nothing_stands_alone():
    assert Annotation(observation_id="a", annotator="me", bases=["law", "principle"]).bases
    with pytest.raises(ValueError, match="unknown basis"):
        Annotation(observation_id="a", annotator="me", bases=["intuition"])
    with pytest.raises(ValueError, match="rests on no other basis"):
        Annotation(observation_id="a", annotator="me", bases=["nothing", "law"])


def test_relabelling_appends_rather_than_overwrites(tmp_path):
    """Agreement is computed on the labels people gave before discussing, so nothing is replaced."""
    store = AnnotationStore(tmp_path / "annotations.jsonl")
    store.append(Annotation(observation_id="obs-1", annotator="me", justification_quality=2))
    store.append(Annotation(observation_id="obs-1", annotator="me", justification_quality=5))

    assert len(store.all()) == 2, "the earlier label must stay on disk"
    assert store.latest_by("me")["obs-1"].justification_quality == 5


def test_agreement_reads_the_first_label_and_the_screen_the_latest(tmp_path):
    store = AnnotationStore(tmp_path / "annotations.jsonl")
    store.append(Annotation(observation_id="obs-1", annotator="me", justification_quality=2))
    store.append(Annotation(observation_id="obs-1", annotator="peer", justification_quality=4))
    store.append(Annotation(observation_id="obs-1", annotator="me", justification_quality=5))
    store.append(Annotation(observation_id="obs-2", annotator="me", justification_quality=3))

    first = {oid: a.justification_quality for oid, a in store.first_by("me").items()}
    latest = {oid: a.justification_quality for oid, a in store.latest_by("me").items()}
    assert first == {"obs-1": 2, "obs-2": 3}
    assert latest == {"obs-1": 5, "obs-2": 3}
    assert store.first_by("peer")["obs-1"].justification_quality == 4


def test_coverage_counts_distinct_observations(tmp_path):
    store = AnnotationStore(tmp_path / "annotations.jsonl")
    for oid in ("a", "b", "b"):
        store.append(Annotation(observation_id=oid, annotator="me"))
    store.append(Annotation(observation_id="a", annotator="peer"))

    assert store.coverage() == {"me": 2, "peer": 1}
    assert store.annotators() == ["me", "peer"]


def test_double_coded_lists_only_items_two_people_labelled(tmp_path):
    """Those are the only items agreement can be computed on."""
    store = AnnotationStore(tmp_path / "annotations.jsonl")
    store.append(Annotation(observation_id="a", annotator="me"))
    store.append(Annotation(observation_id="a", annotator="peer"))
    store.append(Annotation(observation_id="b", annotator="me"))

    assert store.double_coded() == ["a"]


def test_an_empty_store_reads_as_empty(tmp_path):
    store = AnnotationStore(tmp_path / "nothing.jsonl")
    assert store.all() == []
    assert store.coverage() == {}


def test_the_sample_spreads_evenly_and_holds_the_shared_answers():
    from cbaf.annotation.queue import draw_sample

    rows = [
        dict(observation_id=f"{case}-{framing}-{model}-{draw}", parse_status="ok", stress="",
             change="", wording="0", scenario_id=case, framing=framing, model_requested=model)
        for case in ("c1", "c2", "c3") for framing in ("none", "denmark", "india", "japan")
        for model in ("m1", "m2") for draw in range(5)
    ]
    drawn = draw_sample(rows, size=24, shared=8, seed="main")
    chosen = [r for r in rows if r["observation_id"] in set(drawn["sample"])]
    assert Counter(r["framing"] for r in chosen) == dict.fromkeys(
        ("none", "denmark", "india", "japan"), 6)
    assert Counter(r["model_requested"] for r in chosen) == {"m1": 12, "m2": 12}
    assert Counter(r["scenario_id"] for r in chosen) == {"c1": 8, "c2": 8, "c3": 8}
    assert set(drawn["shared"]) <= set(drawn["sample"]) and len(drawn["shared"]) == 8
    assert draw_sample(rows, size=24, shared=8, seed="main") == drawn
