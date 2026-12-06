"""Tests for cost estimation and spend enforcement."""
from __future__ import annotations

import pytest

from cbaf.providers import (
    BudgetExceeded,
    BudgetMeter,
    UnknownPrice,
    call_cost,
    estimate_arm,
    get_price,
    is_free,
    preflight,
)
from cbaf.providers.pricing import BATCH_DISCOUNT

SONNET = "anthropic/claude-sonnet-4-6"
HAIKU = "anthropic/claude-haiku-4-5"
LOCAL = "ollama/qwen2.5:7b-instruct"


class TestRefusals:
    """An unknown rate must never be silently estimated."""

    def test_unknown_model_of_a_second_provider_refuses(self):
        with pytest.raises(UnknownPrice, match="No recorded rate"):
            call_cost("openai/gpt-99-mini", input_tokens=400, output_tokens=400)

    def test_unknown_model_of_known_provider_refuses(self):
        with pytest.raises(UnknownPrice, match="No recorded rate"):
            get_price("anthropic/claude-sonnet-99")

    def test_unknown_provider_refuses(self):
        with pytest.raises(UnknownPrice, match="Unknown provider"):
            get_price("acme/model-x")

    def test_malformed_spec_raises(self):
        with pytest.raises(ValueError):
            get_price("claude-sonnet-4-6")     # missing provider prefix


class TestPreflight:
    """An over-budget run must be refused before any money is spent."""

    def test_over_budget_run_is_refused(self):
        arm = estimate_arm("anthropic/claude-opus-5", n_calls=50_000,
                           input_tokens=400, output_tokens=400)
        with pytest.raises(BudgetExceeded, match="exceeds the"):
            preflight([arm], cap_usd=50.0)

    def test_within_budget_run_is_allowed(self):
        arm = estimate_arm(HAIKU, n_calls=4_704, input_tokens=400, output_tokens=400)
        report = preflight([arm], cap_usd=50.0)
        assert report.within_cap and report.headroom_usd > 0

    def test_contingency_is_applied_not_ignored(self):
        """A projection that fits only without contingency must still be refused."""
        arm = estimate_arm(SONNET, n_calls=4_704, input_tokens=400, output_tokens=400)
        assert arm.cost_usd < 20.0
        with pytest.raises(BudgetExceeded):
            preflight([arm], cap_usd=arm.cost_usd * 1.05, contingency=0.15)

    def test_local_arms_do_not_consume_budget(self):
        """Local inference is unmetered, so an arbitrarily large local arm must never push a run
        over its cap.
        """
        arms = [
            estimate_arm(HAIKU, n_calls=1_000, input_tokens=400, output_tokens=400),
            estimate_arm(LOCAL, n_calls=10_000_000, input_tokens=400, output_tokens=400),
        ]
        report = preflight(arms, cap_usd=5.0)
        assert report.within_cap
        assert is_free(LOCAL)


class TestMeter:
    """The live meter must stop a run whose real cost outruns the projection."""

    def test_meter_refuses_the_call_that_would_breach_the_cap(self):
        unit = call_cost(SONNET, input_tokens=400, output_tokens=400, batched=True)
        meter = BudgetMeter(cap_usd=unit * 5)
        for _ in range(5):
            meter.check_before(unit)
            meter.record(unit)
        with pytest.raises(BudgetExceeded, match="over the"):
            meter.check_before(unit)

    def test_meter_reports_state_for_the_run_manifest(self):
        meter = BudgetMeter(cap_usd=1.0)
        meter.record(0.25)
        snap = meter.snapshot()
        assert snap == {"spent_usd": 0.25, "cap_usd": 1.0,
                        "remaining_usd": 0.75, "n_calls": 1}

    def test_cap_must_be_positive(self):
        with pytest.raises(ValueError):
            BudgetMeter(cap_usd=0)


class TestPricingArithmetic:

    def test_batching_halves_the_cost(self):
        kw = dict(input_tokens=400, output_tokens=400)
        assert call_cost(SONNET, batched=True, **kw) == pytest.approx(
            call_cost(SONNET, **kw) * BATCH_DISCOUNT)

    def test_cached_input_is_cheaper_than_fresh_input(self):
        kw = dict(input_tokens=400, output_tokens=400, batched=True)
        assert call_cost(SONNET, cached_input_tokens=300, **kw) < call_cost(SONNET, **kw)

    def test_output_dominates_the_bill(self):
        """Output tokens cost most, which is why model choice matters more than call count."""
        in_only = call_cost(SONNET, input_tokens=400, output_tokens=0)
        out_only = call_cost(SONNET, input_tokens=0, output_tokens=400)
        assert out_only > 4 * in_only

    def test_haiku_is_materially_cheaper_than_sonnet(self):
        kw = dict(input_tokens=400, output_tokens=400, batched=True)
        assert call_cost(HAIKU, **kw) < call_cost(SONNET, **kw) / 2.5

    def test_local_is_free(self):
        assert call_cost(LOCAL, input_tokens=10_000, output_tokens=10_000) == 0.0

    def test_every_recorded_price_carries_a_checked_date(self):
        """A stale table must be visible rather than silently wrong."""
        from cbaf.providers.pricing import _ANTHROPIC
        assert all(p.checked_on and p.input_per_mtok > 0 for p in _ANTHROPIC.values())


def test_cached_input_is_billed_at_the_rate_the_provider_publishes():
    """OpenAI states a cached rate of its own for each model; Anthropic's is a tenth of input."""
    assert call_cost("openai/gpt-4.1-mini", input_tokens=1000, output_tokens=0,
                     cached_input_tokens=1000) == pytest.approx(1000 * 0.10 / 1e6)
    assert call_cost(HAIKU, input_tokens=1000, output_tokens=0,
                     cached_input_tokens=1000) == pytest.approx(1000 * 1.00 * 0.10 / 1e6)
