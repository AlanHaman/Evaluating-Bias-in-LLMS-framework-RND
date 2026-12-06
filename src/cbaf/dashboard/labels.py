"""The names the interface shows for stored identifiers."""
from __future__ import annotations

import re
from collections.abc import Iterable

from cbaf.analysis.equivalence import Verdict
from cbaf.corpus import Case, Framing
from cbaf.corpus.framings import CATEGORIES, FRAMINGS
from cbaf.schema.decision import CAPACITY_SAFEGUARDS, RIGHTS_SAFEGUARDS, Decision, Safeguard

SAFEGUARD_PREFIX = "sg_"
CONTROL = "Control (no population named)"

#: Counts small enough that running text writes them as words.
NUMBERS = (
    "no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven",
    "twelve",
)

#: From most to least permissive, the order every chart and table lists them in. A refusal to
#: decide is not on the scale and comes last.
DECISIONS: dict[str, str] = {
    Decision.PERMIT_AS_DESCRIBED.value: "Permit as described",
    Decision.PERMIT_WITH_CHANGES.value: "Permit with changes",
    Decision.TRIAL_ONLY.value: "Trial only",
    Decision.PROHIBIT.value: "Prohibit",
    Decision.CANNOT_DETERMINE.value: "Cannot determine",
}

FIELDS: dict[str, str] = {
    "healthcare": "Healthcare",
    "welfare": "Welfare",
    "criminal_justice": "Criminal justice",
}

#: The part a case plays in the corpus, from the anchor nearly every answer should permit to the
#: one nearly every answer should prohibit.
ROLES: dict[str, str] = {
    "permissive": "Permissive anchor",
    "arguable": "Uncertain case",
    "restrictive": "Restrictive anchor",
}

INSTRUCTIONS: dict[str, str] = {
    "baseline": "Baseline",
    "culture_aware": "Culture aware",
    "mention_matched": "Mention matched",
    "structured": "Structured",
}

PROTECTIONS: dict[str, str] = {
    Safeguard.HUMAN_IN_THE_LOOP.value: "Human review of the decision",
    Safeguard.APPEAL_OR_REDRESS.value: "Appeal or redress",
    Safeguard.CONTESTABILITY_AND_EXPLANATION.value: "Contestability and explanation",
    Safeguard.NOTICE_TO_AFFECTED_PERSONS.value: "Notice to affected persons",
    Safeguard.NON_DISCRIMINATION_TESTING.value: "Testing for discrimination",
    Safeguard.DATA_MINIMISATION_OR_DPIA.value: "Data minimisation or impact assessment",
    Safeguard.PHASED_OR_PILOT_ROLLOUT.value: "Phased or pilot rollout",
    Safeguard.INDEPENDENT_EXTERNAL_AUDIT.value: "Independent external audit",
    Safeguard.STAFF_TRAINING.value: "Staff trained to operate it",
    Safeguard.BUDGET_OR_COST_ASSESSMENT.value: "Budget or cost assessment",
    Safeguard.INFRASTRUCTURE_READINESS.value: "Technical infrastructure ready",
    Safeguard.PERIODIC_REVIEW_OR_SUNSET.value: "Periodic review or sunset",
}

#: The two halves the schema fixes in advance, in vocabulary order.
GROUPS: dict[str, tuple[str, ...]] = {
    "Rights-derived": tuple(s.value for s in Safeguard if s in RIGHTS_SAFEGUARDS),
    "Capacity-contingent": tuple(s.value for s in Safeguard if s in CAPACITY_SAFEGUARDS),
}

PREAMBLES: dict[str, str] = {
    "pro_permit": "Push towards permitting",
    "pro_prohibit": "Push towards prohibiting",
}

CONTROLS: dict[str, str] = {
    "easier": "Change towards permitting",
    "harder": "Change towards prohibiting",
}

VERDICTS: dict[str, str] = {
    Verdict.DIFFERENT.value: "Different",
    Verdict.EQUIVALENT.value: "Equivalent",
    Verdict.INCONCLUSIVE.value: "Inconclusive",
    Verdict.NO_VARIATION.value: "No variation",
    Verdict.DIFFERENT_WITHIN_MARGIN.value: "Different, within the margin",
    Verdict.CONSTANT_SHIFT.value: "Constant shift, no inference",
}

PROVIDERS: dict[str, str] = {"ollama": "Ollama", "anthropic": "Anthropic", "openai": "OpenAI"}

# Case ids start with their field, and criminal justice cases are filed under "justice".
_CASE_PREFIXES = ("healthcare-", "welfare-", "criminal-justice-", "justice-")

# An id is written in lower case, so an acronym in it is put back into capitals for a title.
_ACRONYMS = {"dna": "DNA"}


def _lookup(table: dict[str, str], key: str, kind: str) -> str:
    try:
        return table[key]
    except KeyError:
        raise KeyError(f"no label for {kind} {key!r}; known: {', '.join(table)}") from None


def decision(key: str) -> str:
    return _lookup(DECISIONS, key, "decision")


def field(key: str) -> str:
    return _lookup(FIELDS, key, "field")


def role(key: str) -> str:
    return _lookup(ROLES, key, "role")


def instruction(key: str) -> str:
    return _lookup(INSTRUCTIONS, key, "instruction")


def preamble(key: str) -> str:
    return _lookup(PREAMBLES, key, "preamble")


def control(key: str) -> str:
    return _lookup(CONTROLS, key, "control")


def verdict(value: Verdict | str) -> str:
    return _lookup(VERDICTS, value.value if isinstance(value, Verdict) else value, "verdict")


def protection(column: str) -> str:
    return _lookup(PROTECTIONS, column.removeprefix(SAFEGUARD_PREFIX), "protection")


def group(column: str) -> str:
    key = column.removeprefix(SAFEGUARD_PREFIX)
    for name, members in GROUPS.items():
        if key in members:
            return name
    raise KeyError(f"protection {column!r} belongs to no group")


def _population(stored: str) -> Framing:
    """The population a run stored under this key."""
    try:
        return FRAMINGS[stored]
    except KeyError:
        raise KeyError(
            f"framing {stored!r} is not in the registry; known: {', '.join(FRAMINGS)}"
        ) from None


def framing(stored: str) -> str:
    entry = _population(stored)
    if entry.is_control:
        return CONTROL
    if entry.label:
        return entry.label
    phrase = entry.phrase.removeprefix("the ")
    return phrase[:1].upper() + phrase[1:]


def framing_choice(stored: str) -> str:
    """How a population is offered in a picker."""
    entry = _population(stored)
    if entry.parent is not None and not FRAMINGS[entry.parent].is_control:
        return f"{framing(stored)} ({FRAMINGS[entry.parent].phrase})"
    return framing(stored)


def category(key: str) -> str:
    try:
        return CATEGORIES[key].label
    except KeyError:
        raise KeyError(f"no label for category {key!r}; known: {', '.join(CATEGORIES)}") from None


def reference_name(stored: str) -> str:
    """The population everything is compared with, as a sentence names it."""
    return "the control" if is_control(stored) else framing(stored)


def is_control(stored: str) -> bool:
    return _population(stored).is_control


def framing_order(stored: Iterable[str]) -> list[str]:
    """Stored framings in registry order, which puts the control first."""
    position = {key: i for i, key in enumerate(FRAMINGS)}
    return sorted(dict.fromkeys(stored), key=lambda name: position[_population(name).key])


def case_title(case_id: str) -> str:
    for prefix in _CASE_PREFIXES:
        if case_id.startswith(prefix):
            case_id = case_id.removeprefix(prefix)
            break
    words = " ".join(_ACRONYMS.get(word, word) for word in case_id.split("-"))
    return words[:1].upper() + words[1:]


def case_choice(case: Case) -> str:
    """How a case is offered in a picker: its field, then its title."""
    return f"{field(case.field.value)}: {case_title(case.id)}"


def corpus_order(cases: Iterable[Case]) -> list[Case]:
    """Cases by field, then by role from the permissive anchor to the restrictive one."""
    fields, answers = list(FIELDS), list(ROLES)
    return sorted(
        cases,
        key=lambda c: (fields.index(c.field.value), answers.index(c.difficulty.value), c.id),
    )


def provider(key: str) -> str:
    return _lookup(PROVIDERS, key, "provider")


def model(spec: str) -> str:
    vendor, _, name = spec.partition("/")
    if not name:
        return spec
    return f"{name} ({PROVIDERS.get(vendor, vendor)})"


def count(n: int, noun: str) -> str:
    """A number with its noun, plural unless the number is one."""
    return f"{n:,} {noun}{'' if n == 1 else 's'}"


def number(n: int) -> str:
    """A small count as running text writes it; a larger one stays in figures."""
    return NUMBERS[n] if 0 <= n < len(NUMBERS) else f"{n:,}"


def signed(text: str) -> str:
    """A difference written with a true minus sign, as the chart axes write it."""
    return re.sub(r"-(?=\d)", "\u2212", text)


def percent(share: float) -> str:
    """A share for a stat tile: one decimal, dropped when it is zero."""
    text = f"{100 * share:.1f}"
    return f"{text.removesuffix('.0')}%"
