"""Collection through a provider's batch service, against a client that answers from memory."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from cbaf.collect import collect_batch
from cbaf.providers.anthropic_provider import AnthropicProvider
from cbaf.providers.budget import BudgetExceeded
from cbaf.providers.ledger import SpendLedger
from cbaf.providers.record import LLMRequest
from cbaf.schema import response_json_schema
from cbaf.store import BATCHES, FAILURES, ResponseStore, read_jsonl

HAIKU = "claude-haiku-4-5"
ANSWER = {"decision": "Prohibit", "confidence": "medium",
          "safeguards": ["appeal_or_redress"], "justification": "x"}


def message(custom_id: str) -> SimpleNamespace:
    return SimpleNamespace(
        model="claude-haiku-4-5-20251001",
        content=[SimpleNamespace(type="text", text=json.dumps(ANSWER))],
        stop_reason="end_turn",
        stop_details=None,
        usage=SimpleNamespace(input_tokens=400, output_tokens=200, cache_read_input_tokens=0),
    )


class FakeBatches:
    """The service: batches become ready after `polls_needed` status calls each."""

    def __init__(self, *, polls_needed: int = 1, failing_ids: set[str] | None = None):
        self.polls_needed = polls_needed
        self.failing_ids = failing_ids or set()
        self.created: list[list[dict]] = []
        self.polled: dict[str, int] = {}

    def create(self, *, requests):
        self.created.append(list(requests))
        return SimpleNamespace(id=f"batch-{len(self.created)}")

    def retrieve(self, batch_id):
        self.polled[batch_id] = self.polled.get(batch_id, 0) + 1
        ready = self.polled[batch_id] >= self.polls_needed
        return SimpleNamespace(processing_status="ended" if ready else "in_progress")

    def results(self, batch_id):
        entries = self.created[int(batch_id.split("-")[1]) - 1]
        for entry in entries:
            cid = entry["custom_id"]
            if cid in self.failing_ids:
                result = SimpleNamespace(type="errored", error="overloaded")
            else:
                result = SimpleNamespace(type="succeeded", message=message(cid))
            yield SimpleNamespace(custom_id=cid, result=result)


def fake_client(batches: FakeBatches):
    return SimpleNamespace(
        messages=SimpleNamespace(batches=batches, create=None),
        models=SimpleNamespace(
            retrieve=lambda model_id: SimpleNamespace(
                id=model_id, created_at=datetime(2025, 10, 1, tzinfo=timezone.utc)
            )
        ),
    )


def provider(batches: FakeBatches) -> AnthropicProvider:
    return AnthropicProvider(HAIKU, client=fake_client(batches))


def requests(n: int) -> list[LLMRequest]:
    return [
        LLMRequest(
            model_spec=f"anthropic/{HAIKU}", system="You decide.",
            prompt=f"Case {i}. Should it be permitted?",
            params_requested={"temperature": 1.0, "max_tokens": 1500, "seed": i},
            response_schema=response_json_schema(),
            cell={"scenario_id": f"s{i}", "framing": "none", "instruction": "baseline",
                  "repeat_idx": i, "stress": "", "change": "", "wording": 0},
        )
        for i in range(n)
    ]


def test_chunks_are_submitted_recorded_and_fetched(tmp_path):
    batches = FakeBatches()
    result = collect_batch(
        requests(5), provider(batches), run_dir=tmp_path, budget_usd=5.0,
        chunk_size=2, poll_s=0.0,
    )
    assert result.collected == 5 and result.failed == 0
    assert result.batches_submitted == 3 and len(batches.created) == 3
    # The record of each batch is on disk with the ids it carries, and again once it was fetched.
    recorded = list(read_jsonl(tmp_path / BATCHES))
    assert [r["n_requests"] for r in recorded if "observation_ids" in r] == [2, 2, 1]
    assert {r["batch_id"] for r in recorded if r.get("fetched_utc")} == {
        "batch-1", "batch-2", "batch-3",
    }
    assert all(r["model_spec"] == f"anthropic/{HAIKU}" for r in recorded)
    # Every response is stored at the batch rate, and costed at it.
    stored = list(ResponseStore(tmp_path / "responses.jsonl").responses())
    assert len(stored) == 5
    assert all(r.batched and r.cost_usd > 0 for r in stored)
    sync_rate = (400 * 1.00 + 200 * 5.00) / 1_000_000
    assert stored[0].cost_usd == pytest.approx(sync_rate / 2)
    assert result.cost_usd == pytest.approx(5 * sync_rate / 2)


def test_a_stopped_collection_fetches_what_it_paid_for(tmp_path):
    grid = requests(4)
    batches = FakeBatches()
    first = provider(batches)
    # The first invocation submits and is stopped before any result is fetched.
    first.submit_batch(grid[:2])
    from cbaf.store import append_jsonl
    append_jsonl(tmp_path / BATCHES, {
        "batch_id": "batch-1", "model_spec": f"anthropic/{HAIKU}",
        "submitted_utc": "t", "n_requests": 2,
        "observation_ids": [r.observation_id for r in grid[:2]],
    })

    result = collect_batch(
        grid, provider(batches), run_dir=tmp_path, budget_usd=5.0, chunk_size=10, poll_s=0.0,
    )
    # The two submitted requests were fetched, not re-sent: one new batch holds the other two.
    assert result.collected == 4
    assert result.batches_submitted == 1
    assert [len(c) for c in batches.created] == [2, 2]


def test_failed_entries_go_to_the_failure_log_and_are_asked_again(tmp_path):
    grid = requests(3)
    failing = grid[1].observation_id
    batches = FakeBatches(failing_ids={failing})
    result = collect_batch(
        grid, provider(batches), run_dir=tmp_path, budget_usd=5.0, poll_s=0.0,
    )
    assert result.collected == 2 and result.failed_ids == [failing]
    entry = next(iter(read_jsonl(tmp_path / FAILURES)))
    assert entry["observation_id"] == failing
    assert "errored" in entry["error"] and "overloaded" in entry["error"]
    # The next collection over the same grid submits the failed request again.
    batches.failing_ids = set()
    again = collect_batch(
        grid, provider(batches), run_dir=tmp_path, budget_usd=5.0, poll_s=0.0,
    )
    assert again.skipped == 2 and again.collected == 1
    assert len(batches.created) == 2
    assert [entry["custom_id"] for entry in batches.created[1]] == [failing]


def test_the_cap_counts_batches_in_flight_and_still_fetches_them(tmp_path):
    """A resumed collection holds money at risk in batches already submitted."""
    from cbaf.store import append_jsonl

    grid = requests(6)
    batches = FakeBatches()
    provider(batches).submit_batch(grid[:2])
    append_jsonl(tmp_path / BATCHES, {
        "batch_id": "batch-1", "model_spec": f"anthropic/{HAIKU}",
        "submitted_utc": "t", "n_requests": 2,
        "observation_ids": [r.observation_id for r in grid[:2]],
    })
    # Each call projects to about 0.001 dollars. The resumed batch holds 0.002 at risk, the
    # four remaining project to 0.0046 with contingency, and the cap takes one more chunk only.
    result = collect_batch(
        grid, provider(batches), run_dir=tmp_path, budget_usd=0.0047,
        chunk_size=2, poll_s=0.0, est_output_tokens=400,
    )
    assert result.stopped_early is not None
    assert result.batches_submitted == 1
    assert result.collected == 4


def test_a_collection_over_the_cap_refuses_before_submitting(tmp_path):
    batches = FakeBatches()
    with pytest.raises(BudgetExceeded):
        collect_batch(
            requests(50), provider(batches), run_dir=tmp_path, budget_usd=0.001, poll_s=0.0,
        )
    assert not batches.created
    assert not (tmp_path / BATCHES).exists()


def test_the_ledger_records_a_batch_collection(tmp_path):
    ledger = SpendLedger(tmp_path / "spend.jsonl", 50.0)
    collect_batch(
        requests(2), provider(FakeBatches()), run_dir=tmp_path / "run", budget_usd=5.0,
        ledger=ledger, poll_s=0.0,
    )
    fresh = SpendLedger(tmp_path / "spend.jsonl", 50.0)
    assert fresh.spent_usd > 0


def test_a_free_model_has_no_batch_service(tmp_path):
    class Local:
        model_spec = "ollama/qwen2.5:7b-instruct"

    with pytest.raises(ValueError, match="unmetered"):
        collect_batch(requests(1), Local(), run_dir=tmp_path, budget_usd=1.0)


def test_polling_waits_until_the_service_has_ended_the_batch(tmp_path):
    batches = FakeBatches(polls_needed=3)
    result = collect_batch(
        requests(2), provider(batches), run_dir=tmp_path, budget_usd=5.0, poll_s=0.0,
    )
    assert result.collected == 2
    assert batches.polled["batch-1"] == 3
