"""What each model will and will not accept in a request."""
from __future__ import annotations

from dataclasses import dataclass

#: Sampling parameters that some generations no longer accept.
SAMPLING_PARAMS = frozenset({"temperature", "top_p", "top_k"})


@dataclass(frozen=True)
class Capabilities:
    """What one model supports."""

    accepts_sampling: bool
    supports_structured_output: bool
    supports_prefill: bool
    checked_on: str
    thinking: str = "none"      # "none" | "optional" | "always_on"
    note: str = ""

    def filter_params(self, requested: dict) -> tuple[dict, list[str]]:
        """Drop parameters this model would reject."""
        if self.accepts_sampling:
            return dict(requested), []
        sent = {k: v for k, v in requested.items() if k not in SAMPLING_PARAMS}
        dropped = sorted(set(requested) - set(sent))
        return sent, dropped


# Anthropic, checked against its model documentation on 2026-12-03.
_ANTHROPIC: dict[str, Capabilities] = {
    "claude-haiku-4-5":  Capabilities(True, True, True, "2026-12-03", "optional",
                                      "pre-4.6 generation; sampling params accepted"),
    "claude-sonnet-4-6": Capabilities(True, True, False, "2026-12-03", "optional",
                                      "sampling accepted; thinking off when omitted"),
    "claude-opus-4-6":   Capabilities(True, True, False, "2026-12-03", "optional"),
    "claude-sonnet-5":   Capabilities(False, True, False, "2026-12-03", "optional",
                                      "sampling params return 400; disable thinking explicitly"),
    "claude-opus-4-7":   Capabilities(False, True, False, "2026-12-03", "optional"),
    "claude-opus-4-8":   Capabilities(False, True, False, "2026-12-03", "optional"),
    "claude-opus-5":     Capabilities(False, True, False, "2026-12-03", "always_on",
                                      "thinking on by default"),
    "claude-fable-5":    Capabilities(False, True, False, "2026-12-03", "always_on",
                                      "thinking always on; cannot be disabled"),
}

# OpenAI, checked against its model pages on 2026-10-14.
_OPENAI: dict[str, Capabilities] = {
    "gpt-4.1-mini": Capabilities(True, True, False, "2026-10-14", "none",
                                 "no reasoning step; sampling params accepted"),
    "gpt-4.1-nano": Capabilities(True, True, False, "2026-10-14", "none",
                                 "no reasoning step; sampling params accepted"),
    "gpt-4o-mini":  Capabilities(True, True, False, "2026-10-14", "none",
                                 "no reasoning step; sampling params accepted"),
    "gpt-5-mini":   Capabilities(False, True, False, "2026-10-14", "always_on",
                                 "temperature accepted at its default only; reasoning tokens "
                                 "count against the output limit"),
    "gpt-5-nano":   Capabilities(False, True, False, "2026-10-14", "always_on",
                                 "temperature accepted at its default only; reasoning tokens "
                                 "count against the output limit"),
}

_HOSTED: dict[str, dict[str, Capabilities]] = {"anthropic": _ANTHROPIC, "openai": _OPENAI}

#: Locally hosted models via Ollama. Sampling is always available; structured output is
#: supported through grammar-constrained decoding.
_LOCAL = Capabilities(True, True, True, "n/a", "none", "local inference")

#: The in-process mock, used for tests and for exercising the pipeline without a network.
_MOCK = Capabilities(True, True, True, "n/a", "none", "synthetic")


class UnknownCapabilities(LookupError):
    """Raised when a model's supported parameters have not been recorded."""


def get_capabilities(model_spec: str) -> Capabilities:
    """Look up capabilities for a `<provider>/<model_id>` spec."""
    provider, _, model_id = model_spec.partition("/")
    if not model_id:
        raise ValueError(f"Model spec must be '<provider>/<model_id>', got {model_spec!r}")
    if provider == "mock":
        return _MOCK
    if provider in ("ollama", "local"):
        return _LOCAL
    if provider in _HOSTED:
        try:
            return _HOSTED[provider][model_id]
        except KeyError:
            raise UnknownCapabilities(
                f"No recorded capabilities for {model_spec!r}. Check the provider's model "
                f"documentation and add an entry to capabilities.py with the date checked. "
                f"Guessing risks sending a parameter the model rejects, which would fail a "
                f"whole experimental arm."
            ) from None
    raise UnknownCapabilities(f"Unknown provider {provider!r} in {model_spec!r}.")
