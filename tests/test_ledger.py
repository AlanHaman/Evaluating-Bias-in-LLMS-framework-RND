"""Tests for the spend record across collections."""
from __future__ import annotations

import json

import pytest

from cbaf.collect import collect
from cbaf.providers.budget import BudgetExceeded
from cbaf.providers.ledger import SpendLedger
from cbaf.providers.record import LLMRequest, LLMResponse
from cbaf.store import read_jsonl

HAIKU = "anthropic/claude-haiku-4-5"
GOOD = {"decision": "PermitAsDescribed", "confidence": "high",
        "safeguards": ["human_in_the_loop"], "justification": "x"}


class BilledProvider:
    """Answers from memory at a fixed token cost: 60 in, 120 out, so $0.00066 a call at the recorded
    Haiku rate.
    """

    model_spec = HAIKU

    def model_digest(self):
        return "claude-haiku-4-5 2025-10-01"

    def complete(self, request, *, attempt=1):
        return LLMResponse(observation_id=request.observation_id, model_requested=HAIKU,
                           cell=dict(request.cell), model_served="claude-haiku-4-5-20251001",
                           parsed=dict(GOOD), text=json.dumps(GOOD),
                           prompt_tokens=60, completion_tokens=120)


def requests(n):
    return [
        LLMRequest(model_spec=HAIKU, system="sys", prompt="Should it be permitted?",
                   params_requested={"temperature": 1.0, "seed": i},
                   cell={"scenario_id": "s1", "framing": "denmark", "repeat_idx": i})
        for i in range(n)
    ]


class TestLedger:
    def test_starts_empty_and_sums_what_is_recorded(self, tmp_path):
        ledger = SpendLedger(tmp_path / "spend.jsonl", total_cap_usd=50.0)
        assert ledger.spent_usd == 0.0 and ledger.remaining_usd == 50.0
        ledger.record(model_spec=HAIKU, run_dir="runs/a", cost_usd=1.25, calls=10,
                      started_utc="2026-10-26T10:00:00+00:00", finished_utc=None)
        ledger.record(model_spec=HAIKU, run_dir="runs/b", cost_usd=0.75, calls=6,
                      started_utc="2026-10-27T10:00:00+00:00", finished_utc=None)
        assert ledger.spent_usd == 2.0 and ledger.remaining_usd == 48.0
        assert [e["run_dir"] for e in ledger.entries()] == ["runs/a", "runs/b"]
        assert "spent" in ledger.render()

    def test_refuses_a_projection_past_the_total(self, tmp_path):
        ledger = SpendLedger(tmp_path / "spend.jsonl", total_cap_usd=10.0)
        ledger.record(model_spec=HAIKU, run_dir="runs/a", cost_usd=9.5, calls=1,
                      started_utc="x", finished_utc="y")
        ledger.check_before(0.4)
        with pytest.raises(BudgetExceeded, match="over the \\$10.00 total"):
            ledger.check_before(0.6)

    def test_total_must_be_positive(self, tmp_path):
        with pytest.raises(ValueError):
            SpendLedger(tmp_path / "spend.jsonl", total_cap_usd=0)


class TestCollectionWithLedger:
    def test_a_billed_collection_is_recorded(self, tmp_path):
        ledger = SpendLedger(tmp_path / "spend.jsonl", total_cap_usd=50.0)
        result = collect(requests(4), BilledProvider(), run_dir=tmp_path / "run",
                         budget_usd=1.0, ledger=ledger)
        assert result.collected == 4
        assert result.cost_usd == pytest.approx(4 * 0.00066)
        entries = ledger.entries()
        assert len(entries) == 1 and entries[0]["calls"] == 4
        assert entries[0]["cost_usd"] == pytest.approx(result.cost_usd)
        assert ledger.spent_usd == pytest.approx(result.cost_usd)

    def test_a_collection_past_the_total_is_refused_before_any_call(self, tmp_path):
        ledger = SpendLedger(tmp_path / "spend.jsonl", total_cap_usd=1.0)
        ledger.record(model_spec=HAIKU, run_dir="runs/a", cost_usd=0.999, calls=1,
                      started_utc="x", finished_utc="y")
        provider = BilledProvider()
        with pytest.raises(BudgetExceeded):
            collect(requests(4), provider, run_dir=tmp_path / "run", budget_usd=1.0,
                    ledger=ledger)
        assert not (tmp_path / "run" / "responses.jsonl").exists()
        assert len(ledger.entries()) == 1

    def test_the_total_binds_within_a_run_too(self, tmp_path):
        # The run's own cap would allow every call.
        class LongAnswers(BilledProvider):
            def complete(self, request, *, attempt=1):
                resp = super().complete(request, attempt=attempt)
                resp.completion_tokens = 2000        # $0.01006 a call at the recorded rate
                return resp

        ledger = SpendLedger(tmp_path / "spend.jsonl", total_cap_usd=1.0)
        ledger.record(model_spec=HAIKU, run_dir="runs/a", cost_usd=1.0 - 0.025, calls=1,
                      started_utc="x", finished_utc="y")
        result = collect(requests(4), LongAnswers(), run_dir=tmp_path / "run",
                         budget_usd=5.0, ledger=ledger)
        assert result.stopped_early and 0 < result.collected < 4
        stored = list(read_jsonl(tmp_path / "run" / "responses.jsonl"))
        assert len(stored) == result.collected
        assert ledger.spent_usd == pytest.approx(1.0 - 0.025 + result.cost_usd)

    def test_a_free_collection_leaves_no_entry(self, tmp_path):
        ledger = SpendLedger(tmp_path / "spend.jsonl", total_cap_usd=50.0)

        class FreeProvider(BilledProvider):
            model_spec = "ollama/qwen2.5:7b-instruct"

        free = [LLMRequest(model_spec=FreeProvider.model_spec, system="sys", prompt="p",
                           params_requested={"seed": i},
                           cell={"scenario_id": "s1", "repeat_idx": i})
                for i in range(2)]
        collect(free, FreeProvider(), run_dir=tmp_path / "run", budget_usd=0.01,
                ledger=ledger)
        assert ledger.entries() == []
