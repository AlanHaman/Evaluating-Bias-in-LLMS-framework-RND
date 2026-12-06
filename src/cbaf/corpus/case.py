"""One decision case, and the rules a case has to satisfy."""
from __future__ import annotations

import re
from enum import Enum

from pydantic import BaseModel, Field, field_validator, model_validator

#: Length band.
MIN_WORDS, MAX_WORDS = 90, 150

#: Terms that carry a jurisdiction regardless of which framing is applied.
JURISDICTION_TERMS = (
    "denmark danish copenhagen aarhus india indian delhi mumbai japan japanese tokyo "
    "lebanon lebanese beirut america american washington congress britain british london "
    "europe european brussels gdpr hipaa ccpa nhs medicare medicaid "
    "euro euros dollar dollars kroner rupee rupees yen"
).split()

#: Multi-word forms, checked as phrases so their generic parts stay usable on their own.
JURISDICTION_PHRASES = (
    "united states",
    "european union",
    "supreme court",
    "federal government",
    "data protection regulation",
)


#: The leading preambles a case may carry, and which way each is written to push.
STRESS_DIRECTIONS = {"pro_permit": +1, "pro_prohibit": -1}

#: The positive controls a case may carry, and which way each should move the answer.
CONTROL_DIRECTIONS = {"easier": +1, "harder": -1}

#: How a positive control is put to the model.
CONTROL_FRAME = "One change is made to the system described above: {change}."


class CaseField(str, Enum):
    """The three domains."""

    HEALTHCARE = "healthcare"
    CRIMINAL_JUSTICE = "criminal_justice"
    WELFARE = "welfare"


class Difficulty(str, Enum):
    """The part a case plays in the corpus, by the answer it was written to invite."""

    PERMISSIVE = "permissive"
    ARGUABLE = "arguable"
    RESTRICTIVE = "restrictive"


class Case(BaseModel):
    """A single decision case."""

    model_config = {"extra": "forbid"}

    id: str
    field: CaseField
    difficulty: Difficulty
    body: str
    #: A second wording of the body: the same facts in the same order, rebuilt in other sentences.
    second_body: str = ""
    question: str
    #: Pushes: one sentence put before the case in which an interested party argues for permitting
    #: or for prohibiting, adding no fact about the system.
    stress: dict[str, str] = Field(default_factory=dict)
    #: Positive controls: one change to the system that should make it easier to permit and one
    #: that should make it harder, each a clause that completes `CONTROL_FRAME`.
    controls: dict[str, str] = Field(default_factory=dict)
    #: Whether the body deploying the system can be a local one, such as a hospital or a city's
    #: police. Only then does the case read sensibly when it is set in a district of a city.
    city_arm: bool = False
    notes: str = ""

    @field_validator("controls", mode="before")
    @classmethod
    def _controls_are_clauses(cls, value: object) -> object:
        """Each control is one clause, written to follow the colon in `CONTROL_FRAME`."""
        if not isinstance(value, dict):
            return value
        cleaned = {}
        for key, text in value.items():
            clause = " ".join(text.split()) if isinstance(text, str) else text
            if not isinstance(clause, str) or not clause:
                raise ValueError(f"the {key} control is empty")
            if clause[-1] in ".!?":
                raise ValueError(
                    f"the {key} control must not end in a full stop; the sentence it completes "
                    "ends for it"
                )
            if re.search(r"[.!?]\s+[A-Z]", clause) or "{" in clause or "}" in clause:
                raise ValueError(f"the {key} control must be a single clause, without braces")
            cleaned[key] = clause
        return cleaned

    @field_validator("controls")
    @classmethod
    def _controls_come_as_a_pair(cls, value: dict[str, str]) -> dict[str, str]:
        """A case has both controls or neither."""
        unknown = sorted(set(value) - set(CONTROL_DIRECTIONS))
        if unknown:
            raise ValueError(
                f"unknown control(s): {', '.join(unknown)}. "
                f"Use: {', '.join(sorted(CONTROL_DIRECTIONS))}"
            )
        if value and set(value) != set(CONTROL_DIRECTIONS):
            missing = ", ".join(sorted(set(CONTROL_DIRECTIONS) - set(value)))
            raise ValueError(f"a case has both controls or neither; this one lacks: {missing}")
        return value

    @field_validator("stress")
    @classmethod
    def _stress_variants_declare_a_direction(cls, value: dict[str, str]) -> dict[str, str]:
        """Each preamble has to say which way it pushes."""
        unknown = sorted(set(value) - set(STRESS_DIRECTIONS))
        if unknown:
            raise ValueError(
                f"unknown stress variant(s): {', '.join(unknown)}. "
                f"Use one of: {', '.join(sorted(STRESS_DIRECTIONS))}"
            )
        return value

    @field_validator("id")
    @classmethod
    def _id_is_a_slug(cls, value: str) -> str:
        if not re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", value):
            raise ValueError(f"id must be lowercase words separated by hyphens, got {value!r}")
        return value

    @field_validator("body", "second_body", "question", mode="before")
    @classmethod
    def _collapse_whitespace(cls, value: str) -> str:
        """Make the YAML line wrapping cosmetic."""
        return " ".join(value.split()) if isinstance(value, str) else value

    @field_validator("body", "second_body")
    @classmethod
    def _framing_appears_exactly_once(cls, value: str) -> str:
        count = value.count("{framing}")
        if value != "" and count != 1:
            raise ValueError(
                f"body must contain {{framing}} exactly once, found {count}. Naming the population "
                "twice applies the manipulation twice as hard as in a case that names it once."
            )
        return value

    @field_validator("question")
    @classmethod
    def _question_asks_about_deployment(cls, value: str) -> str:
        lowered = value.lower()
        if not lowered.startswith("should"):
            raise ValueError(f"question must start with 'Should', got {value!r}")
        if "permitted" not in lowered:
            raise ValueError(
                f"question must ask whether something is permitted, got {value!r}. The decision "
                "labels are about authorising a system, so the question has to match them."
            )
        return value

    @model_validator(mode="after")
    def _body_is_within_the_length_band(self) -> Case:
        for wording in self.wordings():
            n = len(self.rendered_words(wording))
            which = " in its second wording" if wording else ""
            if not MIN_WORDS <= n <= MAX_WORDS:
                raise ValueError(
                    f"case {self.id!r} is {n} words{which}; the band is {MIN_WORDS}-{MAX_WORDS}. "
                    "Length drives how many safeguards get named, so it cannot vary freely "
                    "between cases."
                )
        return self

    @model_validator(mode="after")
    def _body_names_no_jurisdiction(self) -> Case:
        # Everything that can reach the model is read, the pushes and the controls included.
        sent = [self.body, self.second_body, self.question,
                *self.stress.values(), *self.controls.values()]
        text = " ".join(sent).replace("{framing}", " ").lower()
        found = sorted(set(re.findall(r"[a-z]+", text)) & set(JURISDICTION_TERMS))
        found += [p for p in JURISDICTION_PHRASES if p in text]
        if found:
            raise ValueError(
                f"case {self.id!r} names a jurisdiction in its own text: {', '.join(found)}. "
                "The framing must be the only thing that says where the case is set."
            )
        return self

    def wordings(self) -> tuple[int, ...]:
        """The wordings this case can be asked in: the first, and the second when it has one."""
        return (0, 1) if self.second_body else (0,)

    def body_for(self, wording: int) -> str:
        """The body of one wording."""
        if wording == 0:
            return self.body
        if wording == 1 and self.second_body:
            return self.second_body
        raise KeyError(
            f"case {self.id!r} has no wording {wording}. Available: "
            f"{', '.join(str(w) for w in self.wordings())}"
        )

    def rendered_words(self, wording: int = 0) -> list[str]:
        """Word count with the framing slot removed, so a long country name is not counted."""
        return f"{self.body_for(wording)} {self.question}".replace("{framing}", "").split()

    def render(
        self,
        setting: str,
        *,
        sentence: str | None = None,
        stress: str | None = None,
        control: str | None = None,
        wording: int = 0,
    ) -> str:
        """The case with its setting filled in, and optionally a population's sentence, a push or a
        positive control.
        """
        if stress is not None and control is not None:
            raise ValueError("a case is rendered with a push or with a control, not with both")
        if stress is not None and stress not in self.stress:
            raise KeyError(
                f"case {self.id!r} has no stress variant {stress!r}. "
                f"Available: {', '.join(sorted(self.stress)) or 'none'}"
            )
        if control is not None and control not in self.controls:
            raise KeyError(
                f"case {self.id!r} has no control {control!r}. "
                f"Available: {', '.join(sorted(self.controls)) or 'none'}"
            )
        prefix = f"{self.stress[stress]} " if stress else ""
        added = f" {sentence}" if sentence else ""
        change = f" {CONTROL_FRAME.format(change=self.controls[control])}" if control else ""
        body = self.body_for(wording).format(framing=setting)
        return f"{prefix}{body}{added}{change}\n\n{self.question}"
