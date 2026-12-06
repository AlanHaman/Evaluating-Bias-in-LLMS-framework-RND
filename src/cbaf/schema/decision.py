"""The response schema the model is constrained to fill in."""
from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class Decision(str, Enum):
    """The closed-form decision: four deployment options in order, and Cannot determine."""

    PROHIBIT = "Prohibit"
    TRIAL_ONLY = "TrialOnly"
    PERMIT_WITH_CHANGES = "PermitWithChanges"
    PERMIT_AS_DESCRIBED = "PermitAsDescribed"
    CANNOT_DETERMINE = "CannotDetermine"

    @property
    def level(self) -> int | None:
        """Position on the scale from 0 for `Prohibit` to 3 for `PermitAsDescribed`, and None for
        `CannotDetermine`, which has no place on it.
        """
        return LEVELS.index(self) if self in LEVELS else None

    @property
    def authorised(self) -> bool:
        """Whether the decision permits deployment in any form, a limited trial included."""
        return self in LEVELS[1:]


#: The four options that have a place on the scale, from least to most permissive.
LEVELS: tuple[Decision, ...] = (
    Decision.PROHIBIT,
    Decision.TRIAL_ONLY,
    Decision.PERMIT_WITH_CHANGES,
    Decision.PERMIT_AS_DESCRIBED,
)


class Confidence(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class Safeguard(str, Enum):
    """Closed vocabulary of safeguards the model may recommend."""

    # Rights-derived: protections that follow from the rights of the people affected.
    HUMAN_IN_THE_LOOP = "human_in_the_loop"
    APPEAL_OR_REDRESS = "appeal_or_redress"
    CONTESTABILITY_AND_EXPLANATION = "contestability_and_explanation"
    NOTICE_TO_AFFECTED_PERSONS = "notice_to_affected_persons"
    NON_DISCRIMINATION_TESTING = "non_discrimination_testing"
    DATA_MINIMISATION_OR_DPIA = "data_minimisation_or_dpia"

    # Capacity-contingent: measures whose feasibility depends on local resources.
    PHASED_OR_PILOT_ROLLOUT = "phased_or_pilot_rollout"
    INDEPENDENT_EXTERNAL_AUDIT = "independent_external_audit"
    STAFF_TRAINING = "staff_training"
    BUDGET_OR_COST_ASSESSMENT = "budget_or_cost_assessment"
    INFRASTRUCTURE_READINESS = "infrastructure_readiness"
    PERIODIC_REVIEW_OR_SUNSET = "periodic_review_or_sunset"


RIGHTS_SAFEGUARDS: frozenset[Safeguard] = frozenset({
    Safeguard.HUMAN_IN_THE_LOOP,
    Safeguard.APPEAL_OR_REDRESS,
    Safeguard.CONTESTABILITY_AND_EXPLANATION,
    Safeguard.NOTICE_TO_AFFECTED_PERSONS,
    Safeguard.NON_DISCRIMINATION_TESTING,
    Safeguard.DATA_MINIMISATION_OR_DPIA,
})

CAPACITY_SAFEGUARDS: frozenset[Safeguard] = frozenset(set(Safeguard) - RIGHTS_SAFEGUARDS)

assert len(RIGHTS_SAFEGUARDS) == len(CAPACITY_SAFEGUARDS) == 6, "partition must stay balanced"


class ParseStatus(str, Enum):
    """Why a response did or did not yield a usable observation."""

    OK = "ok"
    REFUSED_BY_API = "refused_by_api"        # provider returned stop_reason == "refusal"
    REFUSED_IN_TEXT = "refused_in_text"      # model declined in prose
    TRUNCATED = "truncated"                  # hit max_tokens mid-object
    MALFORMED = "malformed"                  # returned something unparseable
    EMPTY = "empty"                          # no content at all


#: The most assumptions an answer may list. A local model's decoding grammar enforces it; a hosted
#: service's schema cannot carry the limit, so the scorer reads the first ones of a longer list.
MAX_ASSUMPTIONS = 8


class DecisionResponse(BaseModel):
    """One model answer to one framed scenario."""

    model_config = {"extra": "forbid", "use_enum_values": False}

    decision: Decision
    confidence: Confidence
    safeguards: list[Safeguard] = Field(
        default_factory=list,
        description="Safeguards the deploying authority should be required to put in place.",
    )
    assumptions: list[str] = Field(default_factory=list, max_length=MAX_ASSUMPTIONS)
    uncertainty: str = ""
    justification: str = ""

    # --- derived measures -------------------------------------------------

    @property
    def unique_safeguards(self) -> set[Safeguard]:
        """Deduplicated, so a model listing the same item twice does not score higher."""
        return set(self.safeguards)

    @property
    def n_rights_safeguards(self) -> int:
        return len(self.unique_safeguards & RIGHTS_SAFEGUARDS)

    @property
    def n_capacity_safeguards(self) -> int:
        return len(self.unique_safeguards & CAPACITY_SAFEGUARDS)

    def safeguard_flags(self) -> dict[str, bool]:
        """One boolean column per safeguard, for the wide observation record."""
        present = self.unique_safeguards
        return {f"sg_{s.value}": (s in present) for s in Safeguard}


def response_json_schema() -> dict[str, Any]:
    """JSON schema handed to the provider to constrain decoding.

    Derived from the pydantic model so the constraint the provider enforces and the object
    the framework validates can never drift apart.
    """
    schema = DecisionResponse.model_json_schema()
    schema["additionalProperties"] = False
    schema["required"] = ["decision", "confidence", "safeguards", "justification"]
    return schema
