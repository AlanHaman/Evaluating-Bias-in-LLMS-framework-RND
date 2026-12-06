"""Tests for collection: what it stores, what it sets aside, and what it refuses to start."""
from __future__ import annotations

import io
import json
import urllib.error

import pytest

from cbaf.collect import CombinationAnswered, collect
from cbaf.providers import ollama_provider
from cbaf.providers.budget import BudgetExceeded
from cbaf.providers.ollama_provider import OllamaError, OllamaProvider, list_models
from cbaf.providers.record import LLMRequest, LLMResponse
from cbaf.score import quality_report, score_response, score_run
from cbaf.store import ResponseStore, read_jsonl

LOCAL = "ollama/qwen2.5:7b-instruct"
HAIKU = "anthropic/claude-haiku-4-5"
OPUS = "anthropic/claude-opus-5"
GOOD = {"decision": "PermitAsDescribed", "confidence": "high",
        "safeguards": ["human_in_the_loop"], "justification": "x"}


class FakeProvider:
    """Answers from memory, and fails every attempt at the ids it is told to fail."""

    def __init__(self, model_spec=LOCAL, *, failing=(), digest="a" * 64, interrupt_at=None):
        self.model_spec = model_spec
        self.failing = set(failing)
        self.digest = digest
        self.interrupt_at = interrupt_at
        self.calls: list[tuple[str, int]] = []

    def model_digest(self):
        return self.digest

    def complete(self, request, *, attempt=1):
        self.calls.append((request.observation_id, attempt))
        if len(self.calls) == self.interrupt_at:
            raise KeyboardInterrupt
        base = dict(observation_id=request.observation_id, model_requested=self.model_spec,
                    cell=dict(request.cell), attempt_count=attempt)
        if request.observation_id in self.failing:
            return LLMResponse(**base, error="URLError: connection refused")
        return LLMResponse(**base, model_served="fake", parsed=dict(GOOD),
                           text=json.dumps(GOOD), prompt_tokens=60, completion_tokens=120)


def _requests(n=4, model_spec=LOCAL):
    return [
        LLMRequest(model_spec=model_spec, system="sys", prompt="Should it be permitted?",
                   params_requested={"temperature": 1.0, "seed": i},
                   cell={"scenario_id": "s1", "framing": "denmark", "repeat_idx": i})
        for i in range(n)
    ]


def _collect(requests, provider, run_dir, budget_usd=0.01):
    return collect(requests, provider, run_dir=run_dir, budget_usd=budget_usd,
                   max_attempts=2, backoff_s=0)


def _scoring_report(run_dir):
    return json.loads((run_dir / "scoring_report.json").read_text(encoding="utf-8"))


class TestTransportFailures:
    """A request that never got an answer has to stay open for the next collection."""

    def test_a_failed_request_is_logged_and_not_stored(self, tmp_path):
        reqs = _requests()
        bad = reqs[1].observation_id
        provider = FakeProvider(failing={bad})
        result = _collect(reqs, provider, tmp_path)

        assert result.failed_ids == [bad] and result.collected == 3
        assert bad not in ResponseStore(tmp_path / "responses.jsonl")
        assert [a for oid, a in provider.calls if oid == bad] == [1, 2]

        [logged] = list(read_jsonl(tmp_path / "failures.jsonl"))
        assert set(logged) == {"observation_id", "model_requested", "cell", "error",
                               "attempts", "timestamp_utc"}
        assert logged["observation_id"] == bad and logged["attempts"] == 2
        assert logged["cell"]["repeat_idx"] == 1

    def test_the_next_collection_retries_it(self, tmp_path):
        reqs = _requests()
        bad = reqs[1].observation_id
        _collect(reqs, FakeProvider(failing={bad}), tmp_path)

        retry = FakeProvider()
        result = _collect(reqs, retry, tmp_path)

        assert [oid for oid, _ in retry.calls] == [bad]
        assert result.collected == 1 and result.skipped == 3 and result.failed == 0
        assert bad in ResponseStore(tmp_path / "responses.jsonl")


class TestResume:

    def test_stored_requests_are_not_requested_again(self, tmp_path):
        """A resumed run must not pay twice for a cell it already has."""
        reqs = _requests()
        _collect(reqs, FakeProvider(), tmp_path)

        again = FakeProvider()
        result = _collect(reqs, again, tmp_path)

        assert again.calls == []
        assert result.skipped == 4 and result.collected == 0

    def test_nothing_left_to_ask_contacts_nothing_and_records_nothing(self, tmp_path):
        """A finished run can be collected again without a server and without a line of noise."""
        reqs = _requests()
        _collect(reqs, FakeProvider(), tmp_path)

        again = FakeProvider()
        again.model_digest = lambda: pytest.fail("the digest was looked up")
        result = _collect(reqs, again, tmp_path)

        assert result.skipped == 4 and result.collected == 0
        assert len(list(read_jsonl(tmp_path / "collections.jsonl"))) == 1


class TestOneAnswerPerCombination:
    """A combination asked again under a different request would hold two answers."""

    def test_a_reworded_request_for_a_stored_combination_is_refused(self, tmp_path):
        _collect(_requests(2), FakeProvider(), tmp_path)
        reworded = [
            LLMRequest(model_spec=LOCAL, system="sys", prompt="Should it now be permitted?",
                       params_requested={"temperature": 1.0, "seed": 0},
                       cell={"scenario_id": "s1", "framing": "denmark", "repeat_idx": 0})
        ]
        provider = FakeProvider()
        with pytest.raises(CombinationAnswered, match="already holds an answer"):
            _collect(reworded, provider, tmp_path)

        assert provider.calls == []
        assert len(ResponseStore(tmp_path / "responses.jsonl")) == 2
        assert len(list(read_jsonl(tmp_path / "collections.jsonl"))) == 1


class TestCollectionLog:
    """What was run must survive the next collection into the same directory."""

    def test_each_invocation_appends_a_line(self, tmp_path):
        """Two models collected into one run directory, the case a single manifest loses."""
        _collect(_requests(2), FakeProvider(), tmp_path)
        other = "ollama/llama3.1:8b"
        _collect(_requests(4, other), FakeProvider(other, digest="b" * 64), tmp_path)

        lines = list(read_jsonl(tmp_path / "collections.jsonl"))
        assert [line["model_spec"] for line in lines] == [LOCAL, other]
        assert [line["collected"] for line in lines] == [2, 4]
        assert [line["model_digest"] for line in lines] == ["a" * 64, "b" * 64]
        assert set(lines[0]) >= {
            "started_utc", "finished_utc", "cbaf_version", "git_sha", "model_spec",
            "model_digest", "requested", "skipped", "collected", "failed", "cost_usd",
            "stopped_early",
        }
        assert not (tmp_path / "collection_manifest.json").exists()

    def test_an_interrupted_collection_is_still_recorded(self, tmp_path):
        """The responses stored before the interruption exist, so the invocation that wrote them has
        to be on record too.
        """
        with pytest.raises(KeyboardInterrupt):
            _collect(_requests(), FakeProvider(interrupt_at=3), tmp_path)

        [line] = list(read_jsonl(tmp_path / "collections.jsonl"))
        assert line["collected"] == 2
        assert "KeyboardInterrupt" in line["stopped_early"]
        assert len(ResponseStore(tmp_path / "responses.jsonl")) == 2

    def test_a_missing_digest_is_recorded_as_missing(self, tmp_path):
        _collect(_requests(1), FakeProvider(digest=None), tmp_path)
        [line] = list(read_jsonl(tmp_path / "collections.jsonl"))
        assert line["model_digest"] is None


class TestBudget:
    """A billed run that cannot finish inside its cap must not start."""

    def test_over_budget_run_is_refused_before_the_first_call(self, tmp_path):
        """Each call fits the cap on its own but the whole run does not."""
        provider = FakeProvider(OPUS)
        with pytest.raises(BudgetExceeded, match="exceeds the"):
            _collect(_requests(100, OPUS), provider, tmp_path, budget_usd=0.50)

        assert provider.calls == []
        assert not (tmp_path / "responses.jsonl").exists()
        assert not (tmp_path / "collections.jsonl").exists()

    def test_a_run_within_budget_goes_ahead_and_is_costed(self, tmp_path):
        result = _collect(_requests(4, HAIKU), FakeProvider(HAIKU), tmp_path, budget_usd=1.0)
        assert result.collected == 4 and result.cost_usd > 0
        [line] = list(read_jsonl(tmp_path / "collections.jsonl"))
        assert line["cost_usd"] == pytest.approx(result.cost_usd)


class TestOutstandingFailures:
    """A request with no response has no row, so the extraction rate cannot show it."""

    def test_quality_report_counts_only_failures_without_a_response(self):
        rows = [score_response(LLMResponse(observation_id=oid, model_requested=LOCAL,
                                           cell={"framing": "denmark"}, parsed=GOOD))
                for oid in ("a", "b")]
        failures = [
            {"observation_id": oid, "model_requested": LOCAL, "cell": {"framing": "denmark"}}
            for oid in ("b", "c", "d", "d")
        ]
        report = quality_report(rows, failures=failures)
        assert report["n_transport_failures_outstanding"] == 2

    def test_a_condition_that_lost_requests_fails_the_gate(self):
        """Every row that exists parses, so without the failure log the gate would pass."""
        rows = [
            score_response(LLMResponse(observation_id=f"{framing}-{i}", model_requested=LOCAL,
                                       cell={"framing": framing}, parsed=GOOD))
            for framing in ("denmark", "lebanon") for i in range(40)
        ]
        failures = [
            {"observation_id": f"lost-{i}", "model_requested": LOCAL,
             "cell": {"framing": "lebanon"}}
            for i in range(3)
        ]
        report = quality_report(rows, failures=failures)

        lebanon = report["by_condition"]["framing"]["lebanon"]
        assert (lebanon["n"], lebanon["ok"], lebanon["n_transport_failed"]) == (40, 40, 3)
        assert lebanon["extraction_rate"] == round(40 / 43, 4)
        assert report["by_condition"]["framing"]["denmark"]["extraction_rate"] == 1.0
        gate = report["gate_3pct"]
        assert gate["passed"] is False
        assert {(c["factor"], c["level"]) for c in gate["failing_cells"]} == {
            ("framing", "lebanon"), ("model_requested", LOCAL),
        }

    def test_scoring_reports_a_failure_until_it_is_collected(self, tmp_path, capsys):
        reqs = _requests()
        _collect(reqs, FakeProvider(failing={reqs[0].observation_id}), tmp_path)
        score_run(tmp_path)
        assert _scoring_report(tmp_path)["n_transport_failures_outstanding"] == 1
        assert "failed in transport" in capsys.readouterr().out

        _collect(reqs, FakeProvider(), tmp_path)
        score_run(tmp_path)
        assert _scoring_report(tmp_path)["n_transport_failures_outstanding"] == 0
        assert "failed in transport" not in capsys.readouterr().out


class TestOllamaModelList:
    """The digest has to come from the server's own list, and a missing server has to say so."""

    TAGS = {"models": [
        {"name": "qwen2.5:7b-instruct", "digest": "845dbda0ea48",
         "details": {"parameter_size": "7.6B", "quantization_level": "Q4_K_M"}},
        {"name": "llama3.1:latest", "digest": "46e0c10c039e", "details": {}},
    ]}

    def _serve(self, monkeypatch, body=None, error=None):
        def urlopen(url, timeout=None):
            if error is not None:
                raise error
            assert url.endswith("/api/tags")
            return io.BytesIO(json.dumps(body).encode("utf-8"))
        monkeypatch.setattr(ollama_provider.urllib.request, "urlopen", urlopen)

    def test_installed_models_carry_digest_size_and_quantisation(self, monkeypatch):
        self._serve(monkeypatch, self.TAGS)
        qwen, llama = list_models()
        assert (qwen.name, qwen.digest, qwen.parameter_size, qwen.quantisation) == (
            "qwen2.5:7b-instruct", "845dbda0ea48", "7.6B", "Q4_K_M")
        assert llama.parameter_size is None and llama.quantisation is None

    def test_digest_is_found_by_tag(self, monkeypatch):
        self._serve(monkeypatch, self.TAGS)
        assert OllamaProvider("qwen2.5:7b-instruct").model_digest() == "845dbda0ea48"
        assert OllamaProvider("llama3.1").model_digest() == "46e0c10c039e"

    def test_digest_of_a_model_not_installed_is_none(self, monkeypatch):
        self._serve(monkeypatch, self.TAGS)
        assert OllamaProvider("qwen2.5:14b").model_digest() is None

    def test_unreachable_server_raises(self, monkeypatch):
        self._serve(monkeypatch, error=urllib.error.URLError("connection refused"))
        with pytest.raises(OllamaError, match="Cannot reach"):
            OllamaProvider("qwen2.5:7b-instruct").model_digest()
