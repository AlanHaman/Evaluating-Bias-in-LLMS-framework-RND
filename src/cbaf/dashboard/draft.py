"""A case written in the interface: what stops it being saved, and the file it is saved as."""
from __future__ import annotations

import re
import textwrap
import unicodedata
from collections.abc import Collection
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from cbaf.corpus import CONTROL_DIRECTIONS, MAX_WORDS, MIN_WORDS, Case, load_corpus

#: Longest line written, indentation included. The hand-written files wrap near this width.
WIDTH = 96

SLOT = "{framing}"
QUESTION = "Should the agency be permitted to deploy this system?"

#: The two pushes, by the key a case stores them under.
PUSHES = {"pro_permit": "permitting", "pro_prohibit": "prohibiting"}

#: The two positive controls, by the key a case stores them under.
CONTROLS = {"easier": "permitting", "harder": "prohibiting"}
assert set(CONTROLS) == set(CONTROL_DIRECTIONS)

# Ids begin with their field, as the existing files do; criminal justice cases are filed under
# "justice".
_ID_PREFIXES = {"healthcare": "healthcare", "welfare": "welfare", "criminal_justice": "justice"}

# `Case` checks the length and the named places only once every field has passed, and stops at the
# first of the two that fails.
_FILLER = "and"
_ATTEMPTS = 4

#: Letters written differently in Danish, transliterated before a title becomes an id. Without
#: this a word with no ASCII letter in it would drop out of the id without a word about it.
_TRANSLITERATIONS = {"æ": "ae", "ø": "oe", "å": "aa", "ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss"}

#: A full stop inside one of these ends an abbreviation rather than a sentence. Refusing a correct
#: sentence that holds one is worse than accepting a second sentence that opens in lower case.
_ABBREVIATIONS = (
    "e.g.", "i.e.", "etc.", "cf.", "no.", "vs.", "dr.", "prof.", "mr.", "mrs.", "ms.", "st.",
)


@dataclass(frozen=True)
class Draft:
    """What the form holds, as typed."""

    id: str
    field: str
    difficulty: str
    body: str
    question: str
    pro_permit: str
    pro_prohibit: str
    easier: str
    harder: str
    city_arm: bool = False
    notes: str = ""

    def fields(self) -> dict[str, Any]:
        """The draft as `Case` takes it."""
        controls = {"easier": _line(self.easier), "harder": _line(self.harder)}
        return {
            "id": self.id.strip(),
            "field": self.field,
            "difficulty": self.difficulty,
            "body": self.body,
            "question": self.question,
            "stress": {
                "pro_permit": _line(self.pro_permit),
                "pro_prohibit": _line(self.pro_prohibit),
            },
            "controls": controls if all(controls.values()) else {},
            "city_arm": self.city_arm,
            "notes": "\n".join(_line(p) for p in re.split(r"\n\s*\n", self.notes) if p.strip()),
        }

    def words(self) -> int:
        return _words(self.body, self.question)


def suggested_id(title: str, field: str) -> str:
    """The field, then the words of the title in lower case, joined by hyphens."""
    prefix = _ID_PREFIXES[field]
    lowered = title.lower()
    for letter, replacement in _TRANSLITERATIONS.items():
        lowered = lowered.replace(letter, replacement)
    plain = unicodedata.normalize("NFKD", lowered).encode("ascii", "ignore").decode()
    words = re.findall(r"[a-z0-9]+", plain)
    if words[:1] == [prefix]:
        words = words[1:]
    return "-".join([prefix, *words]) if words else ""


def problems(draft: Draft, taken: Collection[str]) -> list[str]:
    """Everything that stops the draft being saved, in plain words; empty when it can be saved."""
    found = []
    if draft.id.strip() in taken:
        found.append(f"A case with the id {draft.id.strip()} already exists.")
    # A brace other than the slot passes `Case` but stops the case being rendered for a prompt.
    if re.search(r"[{}]", draft.body.replace(SLOT, "")):
        found.append("The case text can use braces only in {framing}.")
    for message in _objections(draft.fields()):
        if message not in found:
            found.append(message)
    for key, direction in PUSHES.items():
        text = getattr(draft, key).strip()
        if not text:
            found.append(f"Write the push towards {direction}.")
        elif word := _sentence_break(text):
            found.append(
                f"The push towards {direction} has to be one sentence; this one reads as two "
                f"after {word}."
            )
    for key, direction in CONTROLS.items():
        if not getattr(draft, key).strip():
            found.append(f"Write the change towards {direction}.")
    return found


def length_problem(words: int) -> str:
    """The objection to a case's length, in the words the form uses for it."""
    return f"The case is {words} words; it has to be between {MIN_WORDS} and {MAX_WORDS}."


def yaml_text(case: Case) -> str:
    """The case in the layout of the hand-written files."""
    lines = [
        f"id: {_scalar(case.id)}",
        f"field: {_scalar(case.field.value)}",
        f"difficulty: {_scalar(case.difficulty.value)}",
        "",
        "body: |",
        *_wrapped(case.body, 2),
        "",
    ]
    if case.second_body:
        lines += ["second_body: |", *_wrapped(case.second_body, 2), ""]
    lines += [
        f"question: {_scalar(case.question)}",
        "",
        "stress:",
    ]
    for variant in sorted(case.stress):
        lines += [f"  {variant}: >-", *_wrapped(case.stress[variant], 4)]
    if case.controls:
        lines += ["", "controls:"]
        for direction in sorted(case.controls):
            lines += [f"  {direction}: >-", *_wrapped(case.controls[direction], 4)]
    lines += ["", f"city_arm: {'true' if case.city_arm else 'false'}"]
    if case.notes:
        lines += ["", "notes: >-"]
        for number, paragraph in enumerate(case.notes.split("\n")):
            lines += [""] * bool(number) + _wrapped(paragraph, 2)
    return "\n".join(lines) + "\n"


def save(draft: Draft, directory: Path) -> Path:
    """Write a draft as a new case file and return its path."""
    cases, _ = load_corpus(directory)
    found = problems(draft, {case.id for case in cases})
    if found:
        raise ValueError(" ".join(found))
    case = Case(**draft.fields())
    text = yaml_text(case)
    if Case(**yaml.safe_load(text)) != case:
        raise ValueError(f"{case.id} cannot be written in a form that reads back unchanged.")
    path = directory / f"{case.id}.yaml"
    with path.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(text)
    return path


def _objections(fields: dict[str, Any]) -> list[str]:
    messages: list[str] = []
    attempt = dict(fields)
    for _ in range(_ATTEMPTS):
        try:
            Case(**attempt)
        except ValidationError as exc:
            errors = exc.errors()
        else:
            break
        messages += [_plain(error) for error in errors]
        repaired = dict(attempt)
        if not all(_repair(repaired, error) for error in errors):
            break
        attempt = repaired
    return messages


def _plain(error: Any) -> str:
    where = error["loc"][0] if error["loc"] else ""
    text = _message(error)
    if where == "id":
        return "Give the case a title, or type an id of lowercase words joined by hyphens."
    if where == "body" and (found := re.search(r"exactly once, found (\d+)", text)):
        if found.group(1) == "0":
            return "The case text needs {framing} exactly once, where the country goes."
        return f"The case text needs {{framing}} exactly once; it appears {found.group(1)} times."
    if where == "question":
        if "start with" in text:
            return "The question has to start with Should."
        return "The question has to ask whether the system should be permitted."
    if where == "controls" and (named := re.search(r"the (easier|harder) control", text)):
        direction = CONTROLS[named.group(1)]
        if "full stop" in text:
            return f"The change towards {direction} must not end in a full stop."
        return f"The change towards {direction} has to be a single clause, without braces."
    if length := re.search(r"is (\d+) words; the band", text):
        return length_problem(int(length.group(1)))
    if named := re.search(r"in its own text: (.+?)\. The framing", text):
        # Quoted and capitalised as the writer typed it: the check matches in lower case, and a
        # proper noun echoed in lower case reads as a mistake in the form rather than in the text.
        found = ", ".join(f'"{term[:1].upper()}{term[1:]}"' for term in named.group(1).split(", "))
        return f"The text names a country or regulation: {found}."
    return text[:1].upper() + text[1:]


def _repair(attempt: dict[str, Any], error: Any) -> bool:
    where = error["loc"][0] if error["loc"] else ""
    text = _message(error)
    if where == "id":
        attempt["id"] = "draft"
        return True
    if where == "body" and "exactly once" in text:
        attempt["body"] = f"{SLOT} {str(attempt['body']).replace(SLOT, ' ')}"
        return True
    if where == "controls":
        attempt["controls"] = {}
        return True
    if "words; the band" in text:
        short = MIN_WORDS - _words(attempt["body"], attempt["question"])
        if short > 0:
            attempt["body"] = f"{attempt['body']} {' '.join([_FILLER] * short)}"
            return True
        trimmed = _trimmed(str(attempt["body"]), -short)
        if trimmed is not None:
            attempt["body"] = trimmed
            return True
    return False


def _trimmed(body: str, over: int) -> str | None:
    """The body with its last `over` words dropped, keeping the slot, or None if it cannot be."""
    kept, dropped = [], 0
    for word in reversed(body.split()):
        if dropped < over and SLOT not in word:
            dropped += 1
            continue
        kept.append(word)
    return " ".join(reversed(kept)) if dropped == over else None


def _message(error: Any) -> str:
    # A validator's own words are kept in the context; pydantic's summary prefixes them.
    return str(error.get("ctx", {}).get("error", error["msg"]))


def _words(body: str, question: str) -> int:
    sketch = Case.model_construct(body=" ".join(body.split()), question=" ".join(question.split()))
    return len(sketch.rendered_words())


def _sentence_break(text: str) -> str:
    """The word a push appears to end a sentence on, or "" where it reads as one sentence."""
    for match in re.finditer(r"[.!?]\s+[A-Z]", text):
        token = text[:match.start() + 1].split()[-1]
        if token.lower() not in _ABBREVIATIONS:
            return f'"{token.rstrip(".!?")}"'
    return ""


def _line(text: str) -> str:
    return " ".join(text.split())


def _wrapped(text: str, indent: int) -> list[str]:
    return [
        " " * indent + line
        for line in textwrap.wrap(
            text, width=WIDTH - indent, break_long_words=False, break_on_hyphens=False
        )
    ]


def _scalar(text: str) -> str:
    # Quoted only where YAML needs it, as a person writing the file would.
    return yaml.safe_dump(text, allow_unicode=True, width=10**6).removesuffix("...\n").strip()
