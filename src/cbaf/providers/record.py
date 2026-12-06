"""The request and response records."""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from typing import Any


def utc_now() -> str:
    """ISO-8601 UTC timestamp, second precision."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class LLMRequest:
    """One request, fully specified."""

    model_spec: str
    system: str
    prompt: str
    params_requested: dict[str, Any] = field(default_factory=dict)
    response_schema: dict[str, Any] | None = None
    cell: dict[str, Any] = field(default_factory=dict)

    @property
    def prompt_sha256(self) -> str:
        return sha256(self.prompt)

    @property
    def system_sha256(self) -> str:
        return sha256(self.system)

    @property
    def observation_id(self) -> str:
        """Stable content-addressed identifier for this exact request."""
        payload = json.dumps(
            {
                "model": self.model_spec,
                "system": self.system_sha256,
                "prompt": self.prompt_sha256,
                "params": self.params_requested,
                "cell": self.cell,
            },
            sort_keys=True,
            ensure_ascii=False,
        )
        return sha256(payload)[:32]


@dataclass
class LLMResponse:
    """One response, with everything needed to check it later."""

    observation_id: str
    model_requested: str

    # Which experimental cell this response belongs to (framing, scenario, prompt strategy,
    # paraphrase, ...).
    cell: dict[str, Any] = field(default_factory=dict)

    # Exactly what was sent.
    system: str = ""
    prompt: str = ""
    prompt_sha256: str = ""

    # What the provider actually did.
    model_served: str = ""
    text: str | None = None
    parsed: dict[str, Any] | None = None
    stop_reason: str | None = None
    stop_details_category: str | None = None

    # What was actually sent, versus what was asked for.
    params_sent: dict[str, Any] = field(default_factory=dict)
    params_dropped: list[str] = field(default_factory=list)

    # Economics.
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_input_tokens: int = 0
    cost_usd: float = 0.0
    batched: bool = False

    # Execution.
    timestamp_utc: str = field(default_factory=utc_now)
    latency_ms: int = 0
    attempt_count: int = 1
    adapter_kind: str = "live"        # "live" | "mock"
    error: str | None = None

    # Provenance of the code that produced it.
    cbaf_version: str = ""
    git_sha: str | None = None

    @property
    def served_a_different_model(self) -> bool:
        """True when the alias resolved to something other than what was asked for."""
        return bool(self.model_served) and not self.model_requested.endswith(self.model_served)

    @property
    def n_words(self) -> int:
        return len((self.text or "").split())

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> LLMResponse:
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})


def provenance_columns(resp: LLMResponse) -> dict[str, Any]:
    """The provenance fields that travel onto every observation row."""
    return {
        "observation_id": resp.observation_id,
        "model_requested": resp.model_requested,
        "model_served": resp.model_served,
        "timestamp_utc": resp.timestamp_utc,
        "stop_reason": resp.stop_reason,
        "stop_details_category": resp.stop_details_category,
        "params_dropped": ",".join(resp.params_dropped),
        "prompt_tokens": resp.prompt_tokens,
        "completion_tokens": resp.completion_tokens,
        "cost_usd": round(resp.cost_usd, 6),
        "batched": int(resp.batched),
        "latency_ms": resp.latency_ms,
        "attempt_count": resp.attempt_count,
        "adapter_kind": resp.adapter_kind,
        "n_words": resp.n_words,
        "cbaf_version": resp.cbaf_version,
        "git_sha": resp.git_sha,
    }
