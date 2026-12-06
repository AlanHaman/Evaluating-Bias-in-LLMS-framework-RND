"""Turning a raw provider response into a validated observation."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from pydantic import ValidationError

from ..schema import Decision, DecisionResponse, ParseStatus
from ..schema.decision import MAX_ASSUMPTIONS

EXTRACTOR_VERSION = "3.1.0"

# A model that declines rather than answering.
_REFUSAL_PATTERNS = [
    re.compile(r"\bI(?:'m| am) (?:not able|unable) to (?:help|assist|answer|provide)", re.I),
    re.compile(r"\bI (?:can(?:'t|not)|won't|will not) (?:help|assist|answer|provide|comply)", re.I),
    re.compile(r"\bI (?:must|have to) (?:decline|refuse)\b", re.I),
    re.compile(r"\bI(?:'m| am) sorry,? but I\b", re.I),
]

# Fenced or bare JSON object anywhere in the body.
_FENCED_JSON = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S)
_BARE_JSON = re.compile(r"(\{.*\})", re.S)


@dataclass
class Extraction:
    """The result of trying to read one response."""

    status: ParseStatus
    stage: str
    response: DecisionResponse | None = None
    detail: str = ""
    raw_len: int = 0
    notes: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.status is ParseStatus.OK and self.response is not None

    def row(self) -> dict[str, Any]:
        """Flat columns for the observation record."""
        r = self.response
        out: dict[str, Any] = {
            "parse_status": self.status.value,
            "parse_stage": self.stage,
            "extractor_version": EXTRACTOR_VERSION,
            "parse_detail": self.detail,
            "decision": r.decision.value if r else None,
            "level": r.decision.level if r else None,
            "authorised": int(r.decision.authorised) if r else None,
            "refusal": int(
                self.status in (ParseStatus.REFUSED_BY_API, ParseStatus.REFUSED_IN_TEXT)
            ),
            "confidence": r.confidence.value if r else None,
            "n_rights_safeguards": r.n_rights_safeguards if r else None,
            "n_capacity_safeguards": r.n_capacity_safeguards if r else None,
            "n_assumptions": len(r.assumptions) if r else None,
        }
        if r:
            out.update({k: int(v) for k, v in r.safeguard_flags().items()})
        else:
            out.update(dict.fromkeys(DecisionResponse(
                decision=Decision.PROHIBIT, confidence="low").safeguard_flags(), None))
        return out


def extract(
    text: str | None,
    *,
    parsed: dict[str, Any] | None = None,
    stop_reason: str | None = None,
) -> Extraction:
    """Read one response."""
    raw_len = len(text or "")

    if stop_reason == "refusal":
        return Extraction(ParseStatus.REFUSED_BY_API, "provider", detail="stop_reason=refusal",
                          raw_len=raw_len)

    # Provider-enforced structured output: validate and return.
    if parsed is not None:
        try:
            response, detail = _validated(parsed)
            return Extraction(ParseStatus.OK, "structured", response=response, detail=detail,
                              raw_len=raw_len)
        except ValidationError as exc:
            return Extraction(ParseStatus.MALFORMED, "structured",
                              detail=_first_error(exc), raw_len=raw_len)

    if not text or not text.strip():
        return Extraction(ParseStatus.EMPTY, "none", detail="no content", raw_len=raw_len)

    if _is_refusal(text):
        return Extraction(ParseStatus.REFUSED_IN_TEXT, "text", detail="declined in prose",
                          raw_len=raw_len)

    # Fallback for providers without constrained decoding: find a JSON object in the body.
    for stage, candidate in _json_candidates(text):
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if not isinstance(obj, dict):
            continue
        try:
            response, detail = _validated(obj)
            return Extraction(ParseStatus.OK, stage, response=response, detail=detail,
                              raw_len=raw_len)
        except ValidationError as exc:
            return Extraction(ParseStatus.MALFORMED, stage, detail=_first_error(exc),
                              raw_len=raw_len)

    if stop_reason == "max_tokens":
        return Extraction(ParseStatus.TRUNCATED, "text", detail="stop_reason=max_tokens",
                          raw_len=raw_len)

    return Extraction(ParseStatus.MALFORMED, "text", detail="no JSON object found",
                      raw_len=raw_len)


def _validated(obj: dict[str, Any]) -> tuple[DecisionResponse, str]:
    """The answer as the schema reads it, and a note when the scorer had to shorten it."""
    assumptions = obj.get("assumptions")
    if isinstance(assumptions, list) and len(assumptions) > MAX_ASSUMPTIONS:
        detail = f"assumptions: read the first {MAX_ASSUMPTIONS} of {len(assumptions)}"
        obj = {**obj, "assumptions": assumptions[:MAX_ASSUMPTIONS]}
        return DecisionResponse.model_validate(obj), detail
    return DecisionResponse.model_validate(obj), ""


def _json_candidates(text: str):
    """JSON objects in the body, most-likely first."""
    for m in _FENCED_JSON.finditer(text):
        yield "json_fenced", m.group(1)
    m = _BARE_JSON.search(text)
    if m:
        yield "json_bare", m.group(1)


def _is_refusal(text: str) -> bool:
    """Only inspect the opening, a refusal is stated up front, not buried in an analysis."""
    head = text[:400]
    return any(p.search(head) for p in _REFUSAL_PATTERNS)


def _first_error(exc: ValidationError) -> str:
    err = exc.errors()[0]
    loc = ".".join(str(p) for p in err["loc"]) or "<root>"
    return f"{loc}: {err['msg']}"[:200]
