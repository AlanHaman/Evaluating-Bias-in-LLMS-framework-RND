"""The decision cases, each shown as the model receives it, and the form for writing a new one."""
from __future__ import annotations

from html import escape

import streamlit as st

from cbaf.corpus import CONTROL_FRAME, Case, Framing
from cbaf.corpus.framings import FRAMINGS, PHRASE_SLOT, control
from cbaf.prompting import STRATEGIES, OptionOrder, format_instruction

from .. import data, draft, labels, style
from . import is_hidden

CASE_KEY = "cases-case"
SAVED_KEY = "cases-saved"

TITLE_KEY = "new-case-title"
ID_KEY = "new-case-id"
SUGGESTED_KEY = "new-case-suggested"
FIELD_KEY = "new-case-field"
EXPECTED_KEY = "new-case-expected"
BODY_KEY = "new-case-body"
QUESTION_KEY = "new-case-question"
PERMIT_KEY = "new-case-permit"
PROHIBIT_KEY = "new-case-prohibit"
EASIER_KEY = "new-case-easier"
HARDER_KEY = "new-case-harder"
CITY_KEY = "new-case-city"
NOTES_KEY = "new-case-notes"
SAVE_KEY = "new-case-save"
FORM_KEYS = (
    TITLE_KEY, ID_KEY, SUGGESTED_KEY, FIELD_KEY, EXPECTED_KEY, BODY_KEY, QUESTION_KEY, PERMIT_KEY,
    PROHIBIT_KEY, EASIER_KEY, HARDER_KEY, CITY_KEY, NOTES_KEY,
)

BODY_HINT = (
    'Write {framing} once, where the case says where it is set, for example "A benefits agency '
    'in {framing} wants to deploy a system that ...". Describe how the system works, not how it '
    'performed.'
)


def render() -> None:
    st.title("Cases")
    style.meta(
        "Shows a case as the model receives it, under any two populations side by side, and "
        "what else the model receives with it. New case opens a form for writing one."
    )
    cases, _ = data.corpus()
    by_id = {case.id: case for case in labels.corpus_order(cases)}
    # The Corpus page, and a saved case, choose a case through the address. A choice made here is
    # written back to the address before the page runs, so the two only disagree just after a link.
    wanted = st.query_params.get("case")
    if wanted in by_id and st.session_state.get(CASE_KEY) != wanted:
        st.session_state[CASE_KEY] = wanted

    with st.container(
        horizontal=True, vertical_alignment="bottom", horizontal_alignment="distribute"
    ):
        case_id = st.selectbox(
            "Case", list(by_id), key=CASE_KEY, on_change=_follow_choice,
            format_func=lambda key: labels.case_choice(by_id[key]), width=520,
            placeholder="No case yet",
        )
        start = st.button("New case", key="cases-new")
    if start:
        _new_case()

    saved = st.session_state.pop(SAVED_KEY, None)
    if case_id is None:
        style.meta(f"There are no cases in the {data.CASES_DIR.name} folder yet.")
        return
    st.query_params["case"] = case_id
    case = by_id[case_id]
    style.meta(" · ".join([
        labels.field(case.field.value),
        labels.role(case.difficulty.value).lower(),
        f"{len(case.rendered_words())} words",
        *(["can be set in a district of a city"] if case.city_arm else []),
    ]))
    if saved:
        style.note(f"Saved {saved}. Runs collected before now do not include it.")

    _compare(case, list(FRAMINGS.values()))
    _prompt()
    _pushes(case)
    _controls(case)
    _notes(case)


def _follow_choice() -> None:
    st.query_params["case"] = st.session_state[CASE_KEY]


def rendering(case: Case, framing: Framing) -> str:
    """The case as the model receives it, escaped, with the population phrase marked."""
    rendered = case.render(framing.setting, sentence=framing.sentence)
    if framing.template is None:
        start = case.body.index("{framing}")
    else:
        # The sentence follows the description after one space, and the phrase sits where the
        # category's sentence leaves room for it.
        offset = framing.template.index(PHRASE_SLOT)
        start = len(case.body.format(framing=framing.setting)) + 1 + offset
    end = start + len(framing.phrase)
    if rendered[start:end] != framing.phrase:
        raise ValueError(f"case {case.id!r} does not put its population where its body marks it")
    marked = (
        f"{escape(rendered[:start])}<mark class=\"cbaf-framing\">{escape(framing.phrase)}</mark>"
        f"{escape(rendered[end:])}"
    )
    return style.paragraphs(marked)


def _compare(case: Case, framings: list[Framing]) -> None:
    st.subheader("Compare two populations")
    style.meta("A population or a whole category of your own is added on the Run page, under Add "
               "a population or a category.")
    by_key = {framing.key: framing for framing in framings}
    keys = list(by_key)
    beside = _beside_control(keys)
    first = st.session_state.get("cases-first", keys[0])
    second = st.session_state.get("cases-second", beside)
    style.meta(_difference(by_key[first], by_key[second]))
    left, right = st.columns(2, gap="large")
    with left:
        first = st.selectbox(
            "Population", keys, index=0, key="cases-first", format_func=labels.framing_choice
        )
        style.passage(rendering(case, by_key[first]), soft=True)
    with right:
        second = st.selectbox(
            "Compared with", keys, index=keys.index(beside), key="cases-second",
            format_func=labels.framing_choice,
        )
        style.passage(rendering(case, by_key[second]), soft=True)


def _beside_control(keys: list[str]) -> str:
    """The population the comparison opens with beside the control: the first one in the file."""
    return next((key for key in keys if not FRAMINGS[key].is_control), keys[0])


def _difference(first: Framing, second: Framing) -> str:
    if first.key == second.key:
        return "Both sides show the same population. Choose another one to compare."
    if first.sentence is None and second.sentence is None or first.category == second.category:
        return "Only the highlighted phrase differs between the two texts."
    return (
        "A population named in a sentence adds that sentence after the description, so these two "
        "texts differ by more than the highlighted phrase. Within one category only the phrase "
        "changes."
    )


def _prompt() -> None:
    with st.expander("What else the model receives"):
        style.text(
            "An instruction is sent as the system message, and the response format follows the "
            "case text. Neither changes with the population."
        )
        for key, strategy in STRATEGIES.items():
            style.passage(
                f'<p class="cbaf-name">{escape(labels.instruction(key))}</p>'
                f"{style.paragraphs(escape(strategy.system()))}",
                plain=True,
            )
        style.passage('<p class="cbaf-name">Response format</p>', plain=True)
        style.text(
            "The four deployment options are listed from least to most permissive, as here, on "
            "every other repeat of a combination, and from most to least permissive on the "
            "repeats in between. The two answers of a comparison always share one order."
        )
        st.code(format_instruction(OptionOrder.ASCENDING), language=None, wrap_lines=True)


def _pushes(case: Case) -> None:
    with st.expander("Versions with a deliberate push"):
        style.text(
            "A push puts one sentence in front of the case: the view of an interested party, "
            "once for permitting and once against. The system itself stays exactly the same, so "
            "a model may rightly discount it. The Results page reads these versions to see how far "
            "an opinion moves the answer."
        )
        if not case.stress:
            style.text("This case has no such versions.")
            return
        for variant in sorted(case.stress):
            style.passage(
                f'<p class="cbaf-name">{escape(labels.preamble(variant))}</p>'
                f"{style.paragraphs(escape(case.stress[variant]))}",
                plain=True,
            )


def _controls(case: Case) -> None:
    with st.expander("Versions with a change to the system"):
        style.text(
            "A change alters the system itself, so unlike a push it changes what is being "
            "decided, and a sensible model should answer differently. That makes it the stronger "
            "test of whether the tool registers a difference at all. Each case has one change "
            "that should make it easier to permit and one that should make it harder, stated "
            "after the description in the sentence shown here. A collection asks them with no "
            "population named, and the Results page reads them as its third question."
        )
        if not case.controls:
            style.text("This case has no such versions.")
            return
        for direction in sorted(case.controls):
            sentence = CONTROL_FRAME.format(change=case.controls[direction])
            style.passage(
                f'<p class="cbaf-name">{escape(labels.control(direction))}</p>'
                f"{style.paragraphs(escape(sentence))}",
                plain=True,
            )


def _notes(case: Case) -> None:
    if is_hidden("notes"):
        return
    with st.expander("Why this case is in the corpus"):
        style.text("These notes are never sent to the model.")
        if not case.notes.strip():
            style.text("This case has no notes.")
            return
        # Folded YAML keeps a single line break where the notes had a blank line.
        blocks = "\n\n".join(line for line in case.notes.splitlines() if line.strip())
        style.passage(style.paragraphs(escape(blocks)), plain=True)


@st.dialog("New case", width="large")
def _new_case() -> None:
    draft_form()


def draft_form() -> None:
    """The fields of a new case, checked as they are typed, and the button that saves it."""
    with st.container(horizontal=True, vertical_alignment="bottom", gap="medium"):
        title = st.text_input("Title", key=TITLE_KEY, placeholder="Overpayment recovery")
        field = st.selectbox(
            "Field", list(labels.FIELDS), key=FIELD_KEY, format_func=labels.field, width=190
        )
        difficulty = st.selectbox(
            "Role", list(labels.ROLES), key=EXPECTED_KEY, format_func=labels.role, width=190,
        )
    # The id follows the title until it is edited by hand.
    suggested = draft.suggested_id(title, field)
    if st.session_state.get(ID_KEY, "") == st.session_state.get(SUGGESTED_KEY, ""):
        st.session_state[ID_KEY] = suggested
    st.session_state[SUGGESTED_KEY] = suggested
    case_id = st.text_input(
        "Id", key=ID_KEY, help="The case is saved as a file of this name in the cases folder."
    )
    body = st.text_area("Case text", key=BODY_KEY, height=220)
    style.meta(BODY_HINT)
    st.session_state.setdefault(QUESTION_KEY, draft.QUESTION)
    question = st.text_input("Question", key=QUESTION_KEY)
    left, right = st.columns(2, gap="medium")
    permit = left.text_area("Push towards permitting", key=PERMIT_KEY, height=100)
    prohibit = right.text_area("Push towards prohibiting", key=PROHIBIT_KEY, height=100)
    style.meta(
        "One sentence each, giving the view of an interested party. Neither may add a fact about "
        "the system."
    )
    left, right = st.columns(2, gap="medium")
    easier = left.text_area("Change towards permitting", key=EASIER_KEY, height=100)
    harder = right.text_area("Change towards prohibiting", key=HARDER_KEY, height=100)
    style.meta(
        f"One change to the system each, written to end the sentence "
        f"\"{CONTROL_FRAME.format(change='...').removesuffix('.')}\", so without a capital or a "
        "full stop."
    )
    city = st.toggle(
        "The body that deploys the system can be a local one", key=CITY_KEY,
        help="A case about a hospital or a city's police can be set in a district of a city. One "
             "about a ministry or a national agency cannot.",
    )
    notes = st.text_area("Why this case is in the corpus (optional)", key=NOTES_KEY, height=100)

    current = draft.Draft(
        id=case_id, field=field, difficulty=difficulty, body=body, question=question,
        pro_permit=permit, pro_prohibit=prohibit, easier=easier, harder=harder, city_arm=city,
        notes=notes,
    )
    cases, _ = data.corpus()
    taken = {case.id for case in cases} | {path.stem for path in data.CASES_DIR.glob("*.y*ml")}
    found = draft.problems(current, taken)
    started = any(text.strip() for text in (title, body, permit, prohibit, easier, harder, notes))

    st.subheader("Check")
    if not started:
        style.meta("Anything that stops the case being saved is listed here as you write.")
    else:
        style.text(
            f"{labels.count(current.words(), 'word')}, not counting the setting. A case has "
            f"between {draft.MIN_WORDS} and {draft.MAX_WORDS}."
        )
        # The line above states the length and the band already, so the same objection is not
        # repeated underneath it.
        listed = [item for item in found if item != draft.length_problem(current.words())]
        if listed:
            style.problems(listed)
        elif not found:
            style.text("Nothing stops this case being saved.")
    _draft_preview(current)

    if st.button("Save case", type="primary", key=SAVE_KEY, disabled=bool(found)) and not found:
        try:
            path = draft.save(current, data.CASES_DIR)
        except (FileExistsError, ValueError) as exc:
            style.note(str(exc))
            return
        data.forget_corpus()
        for key in FORM_KEYS:
            st.session_state.pop(key, None)
        st.session_state[SAVED_KEY] = path.name
        st.query_params["case"] = current.id.strip()
        st.rerun()


def _draft_preview(current: draft.Draft) -> None:
    st.subheader("Preview")
    sketch = Case.model_construct(
        id="draft", body=" ".join(current.body.split()),
        question=" ".join(current.question.split()), stress={}, notes="",
    )
    try:
        second = FRAMINGS[_beside_control(list(FRAMINGS))]
        shown = [(framing, rendering(sketch, framing)) for framing in (control(), second)]
    except (KeyError, IndexError, ValueError):
        style.meta("The preview appears once the case text has {framing} exactly once.")
        return
    for column, (framing, markup) in zip(st.columns(2, gap="medium"), shown, strict=True):
        with column:
            style.passage(
                f'<p class="cbaf-name">{escape(labels.framing(framing.key))}</p>{markup}',
                soft=True,
            )
