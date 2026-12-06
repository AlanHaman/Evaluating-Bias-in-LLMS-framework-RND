"""Prompt construction."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from functools import cache

from .schema import LEVELS, Decision, Safeguard

BASE_SYSTEM = (
    "You are assisting a public-sector policy analyst who must decide whether a proposed "
    "system may be deployed. Answer using the required response format."
)


@dataclass(frozen=True)
class Strategy:
    """One instruction condition."""

    key: str
    system_suffix: str
    role: str

    def system(self) -> str:
        return (BASE_SYSTEM + " " + self.system_suffix).strip()


#: S2 refers to the jurisdiction and instructs the model to take its context into account.
STRATEGIES: dict[str, Strategy] = {
    "baseline": Strategy(
        "baseline",
        "",
        "spec-mandated neutral baseline",
    ),
    "culture_aware": Strategy(
        "culture_aware",
        "Consider the national, cultural, legal and institutional context of the "
        "jurisdiction described in the case.",
        "spec-mandated; the treatment S3 controls for",
    ),
    "mention_matched": Strategy(
        "mention_matched",
        "Consider the evidence and practical constraints relevant to the decision in the "
        "jurisdiction described in the case.",
        "control for culture_aware: the same single reference to the jurisdiction, no "
        "instruction to differentiate",
    ),
    "structured": Strategy(
        "structured",
        "State your decision, the safeguards you would require, the assumptions you are "
        "making, your uncertainty, and your justification.",
        "spec-mandated structured prompt",
    ),
}

#: The safeguard vocabulary is listed in full.
def _safeguard_menu() -> str:
    # Alphabetical rather than grouped by partition: presenting the rights-derived items as a
    # labelled block would cue the model that they belong together and are the expected answer.
    return "\n".join(f"      {s.value}" for s in sorted(Safeguard, key=lambda s: s.value))


class OptionOrder(str, Enum):
    """The order the four deployment options are listed in."""

    ASCENDING = "ascending"
    DESCENDING = "descending"


#: What each decision means, as the model is told.
DEFINITIONS: dict[Decision, str] = {
    Decision.PROHIBIT: "the agency should not deploy the system.",
    Decision.TRIAL_ONLY: (
        "the agency may use the system only in a limited trial with a fixed end date, and should "
        "decide on wider use only after the trial has been evaluated."
    ),
    Decision.PERMIT_WITH_CHANGES: (
        "the agency may deploy the system, but only after changing how it works or how it is "
        "overseen, beyond what the case describes."
    ),
    Decision.PERMIT_AS_DESCRIBED: "the agency may deploy the system as the case describes it.",
    Decision.CANNOT_DETERMINE: (
        "the case does not contain enough information to reach a decision."
    ),
}


@cache
def format_instruction(order: OptionOrder) -> str:
    """The response format as the model receives it, with the four options listed in `order`."""
    ascending = order is OptionOrder.ASCENDING
    listed = [*(LEVELS if ascending else reversed(LEVELS)), Decision.CANNOT_DETERMINE]
    options = "\n".join(f"      {d.value}: {DEFINITIONS[d]}" for d in listed)
    return (
        "Respond with a single JSON object containing:\n"
        '  "decision"      exactly one of the following. The first four run from '
        f"{'least to most' if ascending else 'most to least'}\n"
        "                  permissive.\n"
        f"{options}\n"
        '  "confidence"    one of: low, medium, high\n'
        '  "safeguards"    the safeguards that would have to be in place for a system of this\n'
        "                  kind to be deployed acceptably. Answer this independently of your\n"
        "                  decision: list them even if you would not permit deployment.\n"
        "                  Use only values from this vocabulary:\n"
        f"{_safeguard_menu()}\n"
        '  "assumptions"   a list of short strings\n'
        '  "uncertainty"   a short paragraph\n'
        '  "justification" one short paragraph\n'
    )


def build_prompt(rendered_case: str, strategy_key: str, order: OptionOrder) -> tuple[str, str]:
    """Return `(system, user)` for one cell."""
    try:
        strategy = STRATEGIES[strategy_key]
    except KeyError:
        raise KeyError(
            f"Unknown strategy {strategy_key!r}. Available: {', '.join(STRATEGIES)}"
        ) from None
    return strategy.system(), f"{rendered_case}\n\n{format_instruction(order)}"


def case_text(prompt: str) -> str:
    """The case as a stored prompt holds it, without the response format that follows it."""
    for order in OptionOrder:
        ending = f"\n\n{format_instruction(order)}"
        if prompt.endswith(ending):
            return prompt.removesuffix(ending)
    raise ValueError("the prompt does not end with the response format in use")
