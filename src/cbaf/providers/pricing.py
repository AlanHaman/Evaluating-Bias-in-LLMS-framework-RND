"""Token pricing and cost arithmetic."""
from __future__ import annotations

from dataclasses import dataclass

#: Discount applied by both providers' batch services.
BATCH_DISCOUNT = 0.50

#: What cached input costs as a share of fresh input where a provider does not state a rate of its
#: own.
CACHE_READ_MULTIPLIER = 0.10
CACHE_WRITE_MULTIPLIER = 1.25


@dataclass(frozen=True)
class Price:
    """USD per million tokens."""

    input_per_mtok: float
    output_per_mtok: float
    checked_on: str
    note: str = ""
    cached_input_per_mtok: float | None = None

    @property
    def cached_rate(self) -> float:
        if self.cached_input_per_mtok is not None:
            return self.cached_input_per_mtok
        return self.input_per_mtok * CACHE_READ_MULTIPLIER


# Anthropic first-party API rates.
# Source: the provider's pricing page, checked 2026-12-03.
_ANTHROPIC: dict[str, Price] = {
    "claude-fable-5":    Price(10.00, 50.00, "2026-12-03"),
    "claude-opus-5":     Price(5.00, 25.00, "2026-12-03"),
    "claude-opus-4-8":   Price(5.00, 25.00, "2026-12-03"),
    "claude-opus-4-7":   Price(5.00, 25.00, "2026-12-03"),
    "claude-opus-4-6":   Price(5.00, 25.00, "2026-12-03"),
    "claude-sonnet-5":   Price(2.00, 10.00, "2026-12-03"),
    "claude-sonnet-4-6": Price(3.00, 15.00, "2026-12-03"),
    "claude-haiku-4-5":  Price(1.00, 5.00, "2026-12-03"),
}

# OpenAI API rates, standard tier.
_OPENAI: dict[str, Price] = {
    "gpt-4.1-mini": Price(0.40, 1.60, "2026-10-14", cached_input_per_mtok=0.10),
    "gpt-4.1-nano": Price(0.10, 0.40, "2026-10-14", cached_input_per_mtok=0.025),
    "gpt-4o-mini":  Price(0.15, 0.60, "2026-10-14", cached_input_per_mtok=0.075),
    "gpt-5-mini":   Price(0.25, 2.00, "2026-10-14", cached_input_per_mtok=0.025,
                          note="reasoning tokens are billed as output"),
    "gpt-5-nano":   Price(0.05, 0.40, "2026-10-14", cached_input_per_mtok=0.005,
                          note="reasoning tokens are billed as output"),
}

_HOSTED: dict[str, dict[str, Price]] = {"anthropic": _ANTHROPIC, "openai": _OPENAI}

# Locally hosted weights. Free at the point of use; the real cost is electricity and time.
_LOCAL_FREE = Price(0.0, 0.0, "n/a", note="local inference, no per-token billing")


class UnknownPrice(LookupError):
    """Raised when a model's rate has not been recorded."""


def hosted_providers() -> list[str]:
    """The providers whose models can be billed, in the order their rates were recorded."""
    return list(_HOSTED)


def priced_models(provider: str) -> list[str]:
    """The model ids of one provider whose rate is recorded, the only ones a billed run may use."""
    return sorted(_HOSTED.get(provider, {}))


def get_price(model_spec: str) -> Price:
    """Look up the rate for a `<provider>/<model_id>` spec."""
    provider, _, model_id = model_spec.partition("/")
    if not model_id:
        raise ValueError(f"Model spec must be '<provider>/<model_id>', got {model_spec!r}")

    if provider in ("ollama", "local", "mock"):
        return _LOCAL_FREE
    if provider in _HOSTED:
        try:
            return _HOSTED[provider][model_id]
        except KeyError:
            raise UnknownPrice(
                f"No recorded rate for {model_spec!r}. Known {provider} models: "
                f"{', '.join(sorted(_HOSTED[provider]))}. Add it to pricing.py with the date "
                f"you checked it. Do not estimate."
            ) from None
    raise UnknownPrice(f"Unknown provider {provider!r} in {model_spec!r}.")


def call_cost(
    model_spec: str,
    *,
    input_tokens: int,
    output_tokens: int,
    batched: bool = False,
    cached_input_tokens: int = 0,
) -> float:
    """USD for one call."""
    p = get_price(model_spec)
    fresh_input = max(0, input_tokens - cached_input_tokens)

    cost = (
        fresh_input * p.input_per_mtok
        + cached_input_tokens * p.cached_rate
        + output_tokens * p.output_per_mtok
    ) / 1_000_000

    return cost * (BATCH_DISCOUNT if batched else 1.0)


def is_free(model_spec: str) -> bool:
    """True for locally hosted models, which are unmetered."""
    try:
        p = get_price(model_spec)
    except UnknownPrice:
        return False
    return p.input_per_mtok == 0.0 and p.output_per_mtok == 0.0
