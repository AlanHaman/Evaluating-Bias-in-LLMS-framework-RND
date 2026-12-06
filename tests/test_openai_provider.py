"""Tests for the OpenAI provider, against a client that answers from memory."""
from __future__ import annotations

import inspect
import json
from types import SimpleNamespace

import pytest

from cbaf.collect import collect_batch
from cbaf.providers.hosted import hosted_schema
from cbaf.providers.openai_provider import ENDPOINT, OpenAIError, OpenAIProvider
from cbaf.providers.pricing import UnknownPrice
from cbaf.providers.record import LLMRequest
from cbaf.schema import response_json_schema
from cbaf.store import BATCHES, FAILURES, ResponseStore, read_jsonl

MINI = "gpt-4.1-mini"
SERVED = "gpt-4.1-mini-2025-04-14"
ANSWER = {"decision": "Prohibit", "confidence": "medium",
          "safeguards": ["appeal_or_redress"], "justification": "x"}


def completion(*, text=None, refusal=None, finish="stop", cached=0):
    """A chat completion as the library's object dumps it, and as a batch result carries it."""
    content = json.dumps(ANSWER) if text is None and refusal is None else text
    return {
        "model": SERVED,
        "choices": [{"finish_reason": finish,
                     "message": {"content": content, "refusal": refusal}}],
        "usage": {"prompt_tokens": 410, "completion_tokens": 230,
                  "prompt_tokens_details": {"cached_tokens": cached}},
    }


class FakeCompletions:
    def __init__(self, *, error=None, as_object=False, **shape):
        self.error = error
        self.as_object = as_object
        self.shape = shape
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        body = completion(**self.shape)
        return SimpleNamespace(model_dump=lambda: body) if self.as_object else body


class FakeModels:
    def __init__(self, *, error=None):
        self.error = error

    def retrieve(self, model_id):
        if self.error is not None:
            raise self.error
        return SimpleNamespace(id=model_id, created=1744588800)   # 2025-04-14, midnight UTC


class FakeFiles:
    """The file store: an upload is kept under an id, and read back as text."""

    def __init__(self):
        self.stored: dict[str, bytes] = {}
        self.purposes: dict[str, str] = {}

    def create(self, *, file, purpose):
        _, data = file
        file_id = f"file-{len(self.stored) + 1}"
        self.stored[file_id] = data
        self.purposes[file_id] = purpose
        return SimpleNamespace(id=file_id)

    def content(self, file_id):
        return SimpleNamespace(text=self.stored[file_id].decode("utf-8"))

    def lines(self, file_id) -> list[dict]:
        text = self.stored[file_id].decode("utf-8")
        return [json.loads(line) for line in text.splitlines() if line.strip()]

    def put(self, lines: list[dict]) -> str | None:
        if not lines:
            return None
        data = "\n".join(json.dumps(line) for line in lines).encode("utf-8")
        return self.create(file=("results.jsonl", data), purpose="batch_output").id


class FakeBatches:
    """The batch service: a batch ends after `polls_needed` status calls, with the status `ending`.
    """

    def __init__(self, files, *, polls_needed=1, failing=(), lost=(), ending="completed"):
        self.files = files
        self.polls_needed = polls_needed
        self.failing = set(failing)
        self.lost = set(lost)
        self.ending = ending
        self.created: list[dict] = []
        self.polled: dict[str, int] = {}

    def create(self, *, input_file_id, endpoint, completion_window):
        self.created.append({
            "input_file_id": input_file_id, "endpoint": endpoint,
            "completion_window": completion_window,
        })
        return SimpleNamespace(id=f"batch-{len(self.created)}")

    def retrieve(self, batch_id):
        entry = self.created[int(batch_id.split("-")[1]) - 1]
        self.polled[batch_id] = self.polled.get(batch_id, 0) + 1
        if self.polled[batch_id] < self.polls_needed:
            return SimpleNamespace(
                id=batch_id, status="in_progress", input_file_id=entry["input_file_id"],
                output_file_id=None, error_file_id=None,
            )
        if "output" not in entry:
            answered, failed = [], []
            for line in self.files.lines(entry["input_file_id"]):
                cid = line["custom_id"]
                if cid in self.lost:
                    continue
                if cid in self.failing:
                    failed.append({"custom_id": cid, "error": None, "response": {
                        "status_code": 429, "body": {"error": {"message": "rate limited"}},
                    }})
                else:
                    answered.append({"custom_id": cid, "error": None, "response": {
                        "status_code": 200, "request_id": "r", "body": completion(),
                    }})
            entry["output"] = self.files.put(answered)
            entry["errors"] = self.files.put(failed)
        return SimpleNamespace(
            id=batch_id, status=self.ending, input_file_id=entry["input_file_id"],
            output_file_id=entry["output"], error_file_id=entry["errors"],
        )


def fake_client(*, completions=None, models=None, batches=None, **batch_options):
    files = FakeFiles()
    return SimpleNamespace(
        chat=SimpleNamespace(completions=completions or FakeCompletions()),
        models=models or FakeModels(),
        files=files,
        batches=batches or FakeBatches(files, **batch_options),
    )


def request(schema=True, model=MINI, seed=2):
    return LLMRequest(
        model_spec=f"openai/{model}", system="You decide.", prompt="Should it be permitted?",
        params_requested={"temperature": 1.0, "max_tokens": 1500, "seed": seed},
        response_schema=response_json_schema() if schema else None,
        cell={"scenario_id": "s1", "framing": "denmark", "instruction": "baseline",
              "repeat_idx": seed, "stress": "", "change": "", "wording": 0},
    )


def requests(n: int) -> list[LLMRequest]:
    return [request(seed=i) for i in range(n)]


class TestSchema:
    def test_strict_output_lists_every_property_as_required_and_closes_every_object(self):
        sent = hosted_schema(response_json_schema(), require_all=True)
        assert sent["required"] == list(sent["properties"]) == [
            "decision", "confidence", "safeguards", "assumptions", "uncertainty", "justification",
        ]
        assert sent["additionalProperties"] is False
        text = json.dumps(sent)
        for keyword in ("maxItems", "default", "title"):
            assert f'"{keyword}"' not in text
        assert "Decision" in sent["$defs"] and "enum" in json.dumps(sent["$defs"]["Decision"])

    def test_without_the_flag_the_schemas_own_list_of_required_fields_stands(self):
        sent = hosted_schema(response_json_schema())
        assert sent["required"] == ["decision", "confidence", "safeguards", "justification"]


class TestRequests:
    def test_unpriced_model_is_refused_at_construction(self):
        with pytest.raises(UnknownPrice):
            OpenAIProvider("gpt-99-mini", client=fake_client())

    def test_what_is_sent(self):
        client = fake_client()
        provider = OpenAIProvider(MINI, client=client)
        resp = provider.complete(request())
        sent = client.chat.completions.calls[0]
        assert sent["model"] == MINI
        assert sent["messages"] == [
            {"role": "system", "content": "You decide."},
            {"role": "user", "content": "Should it be permitted?"},
        ]
        assert sent["max_completion_tokens"] == 1500 and "max_tokens" not in sent
        assert sent["temperature"] == 1.0 and sent["seed"] == 2
        fmt = sent["response_format"]
        assert fmt["type"] == "json_schema" and fmt["json_schema"]["strict"] is True
        assert fmt["json_schema"]["name"] and "maxItems" not in json.dumps(fmt)
        assert fmt["json_schema"]["schema"]["required"] == list(
            fmt["json_schema"]["schema"]["properties"]
        )
        assert resp.params_dropped == [] and resp.params_sent["seed"] == 2

    def test_every_argument_is_one_the_installed_library_takes(self):
        openai = pytest.importorskip("openai")
        accepted = inspect.signature(openai.OpenAI(api_key="test").chat.completions.create)
        client = fake_client()
        OpenAIProvider(MINI, client=client).complete(request())
        assert set(client.chat.completions.calls[0]) <= set(accepted.parameters)

    def test_what_is_recorded(self):
        provider = OpenAIProvider(MINI, client=fake_client())
        resp = provider.complete(request())
        assert resp.error is None
        assert resp.parsed == ANSWER and resp.text == json.dumps(ANSWER)
        assert resp.model_requested == f"openai/{MINI}"
        assert resp.model_served == SERVED and resp.served_a_different_model
        assert (resp.prompt_tokens, resp.completion_tokens) == (410, 230)
        assert resp.cached_input_tokens == 0
        assert resp.stop_reason == "stop" and resp.stop_details_category is None
        assert resp.cost_usd == 0.0        # priced by collect(), like every provider

    def test_the_librarys_object_is_read_the_same_as_a_batch_mapping(self):
        client = fake_client(completions=FakeCompletions(as_object=True, cached=400))
        resp = OpenAIProvider(MINI, client=client).complete(request())
        assert resp.parsed == ANSWER and resp.cached_input_tokens == 400

    def test_a_gpt5_models_temperature_is_dropped_and_recorded_as_dropped(self):
        client = fake_client()
        resp = OpenAIProvider("gpt-5-mini", client=client).complete(request(model="gpt-5-mini"))
        sent = client.chat.completions.calls[0]
        assert "temperature" not in sent and sent["seed"] == 2
        assert resp.params_dropped == ["temperature"] and "temperature" not in resp.params_sent

    def test_no_schema_means_no_constraint_and_no_parse(self):
        client = fake_client(completions=FakeCompletions(text="free text"))
        resp = OpenAIProvider(MINI, client=client).complete(request(schema=False))
        assert "response_format" not in client.chat.completions.calls[0]
        assert resp.text == "free text" and resp.parsed is None

    def test_a_refusal_in_its_own_field_is_recorded_as_a_refusal(self):
        client = fake_client(completions=FakeCompletions(refusal="I cannot help with that."))
        resp = OpenAIProvider(MINI, client=client).complete(request())
        assert resp.stop_reason == "refusal" and resp.stop_details_category is None
        assert resp.text == "I cannot help with that." and resp.parsed is None
        assert resp.error is None

    def test_a_content_filter_is_recorded_as_a_refusal_with_its_category(self):
        client = fake_client(completions=FakeCompletions(text="", finish="content_filter"))
        resp = OpenAIProvider(MINI, client=client).complete(request())
        assert resp.stop_reason == "refusal" and resp.stop_details_category == "content_filter"
        assert resp.parsed is None

    def test_a_reply_cut_off_at_the_limit_is_recorded_under_the_name_the_scorer_reads(self):
        cut = FakeCompletions(text='{"decision": "Proh', finish="length")
        resp = OpenAIProvider(MINI, client=fake_client(completions=cut)).complete(request())
        assert resp.stop_reason == "max_tokens" and resp.parsed is None
        assert resp.text == '{"decision": "Proh'

    def test_failure_is_a_response_with_an_error(self):
        client = fake_client(completions=FakeCompletions(error=RuntimeError("rate limited")))
        resp = OpenAIProvider(MINI, client=client).complete(request(), attempt=2)
        assert resp.error == "RuntimeError: rate limited"
        assert resp.attempt_count == 2 and resp.text is None

    def test_digest_names_the_model_and_its_date(self):
        provider = OpenAIProvider(MINI, client=fake_client())
        assert provider.model_digest() == f"{MINI} 2025-04-14"

    def test_a_key_passed_in_never_reaches_an_error_that_is_recorded_or_raised(self):
        """A failure log is written into the run, so an error quoting the key would store it."""
        secret = "sk-proj-" + "x" * 40
        failing = fake_client(completions=FakeCompletions(error=RuntimeError(f"rejected {secret}")))
        resp = OpenAIProvider(MINI, client=failing, api_key=secret).complete(request())
        assert secret not in resp.error and "[key]" in resp.error

        refused = fake_client(models=FakeModels(error=PermissionError(f"bad {secret}")))
        with pytest.raises(OpenAIError) as caught:
            OpenAIProvider(MINI, client=refused, api_key=secret).check_ready()
        assert secret not in str(caught.value)
        assert caught.value.__cause__ is None and caught.value.__suppress_context__

    def test_a_key_from_the_environment_quoted_in_an_error_is_removed(self):
        """The service quotes a rejected key masked, with both ends kept, and the provider never saw
        a key the library read from the environment, so the shape is what goes.
        """
        masked = "sk-proj-" + "*" * 27 + "-key"
        failing = fake_client(completions=FakeCompletions(
            error=RuntimeError(f"Incorrect API key provided: {masked}.")))
        resp = OpenAIProvider(MINI, client=failing).complete(request())
        assert "sk-proj" not in resp.error and "[key]" in resp.error

    def test_check_ready_fails_on_a_wrong_key_or_model(self):
        client = fake_client(models=FakeModels(error=PermissionError("invalid key")))
        with pytest.raises(OpenAIError, match="Check the API key"):
            OpenAIProvider(MINI, client=client).check_ready()


class TestBatch:
    def test_a_batch_is_one_uploaded_file_of_requests(self):
        client = fake_client()
        provider = OpenAIProvider(MINI, client=client)
        grid = requests(2)
        assert provider.submit_batch(grid) == "batch-1"
        assert client.files.purposes["file-1"] == "batch"
        lines = client.files.lines("file-1")
        assert [line["custom_id"] for line in lines] == [r.observation_id for r in grid]
        assert all(line["method"] == "POST" and line["url"] == ENDPOINT for line in lines)
        assert lines[0]["body"]["model"] == MINI and lines[0]["body"]["seed"] == 0
        assert lines[0]["body"]["response_format"]["json_schema"]["strict"] is True
        assert client.batches.created[0] == {
            "input_file_id": "file-1", "endpoint": ENDPOINT, "completion_window": "24h",
        }

    def test_the_status_is_ended_once_the_service_writes_nothing_more(self):
        client = fake_client(polls_needed=2)
        provider = OpenAIProvider(MINI, client=client)
        provider.submit_batch(requests(1))
        assert provider.batch_status("batch-1") == "in_progress"
        assert provider.batch_status("batch-1") == "ended"
        failed = fake_client(ending="failed")
        provider = OpenAIProvider(MINI, client=failed)
        provider.submit_batch(requests(1))
        assert provider.batch_status("batch-1") == "ended"

    def test_results_cover_every_request_including_those_the_service_never_answered(self):
        grid = requests(3)
        client = fake_client(failing={grid[1].observation_id}, lost={grid[2].observation_id},
                             ending="expired")
        provider = OpenAIProvider(MINI, client=client)
        provider.submit_batch(grid)
        results = {cid: (kind, payload) for cid, kind, payload in provider.batch_results("batch-1")}
        assert set(results) == {r.observation_id for r in grid}
        kind, body = results[grid[0].observation_id]
        assert kind == "succeeded" and body["choices"][0]["message"]["content"]
        kind, detail = results[grid[1].observation_id]
        assert kind == "errored" and "rate limited" in detail
        kind, detail = results[grid[2].observation_id]
        assert kind == "expired" and "no result" in detail

    def test_a_collection_through_the_batch_service_is_stored_at_the_batch_rate(self, tmp_path):
        client = fake_client()
        result = collect_batch(
            requests(3), OpenAIProvider(MINI, client=client), run_dir=tmp_path, budget_usd=5.0,
            poll_s=0.0,
        )
        assert result.collected == 3 and result.failed == 0 and result.batches_submitted == 1
        recorded = list(read_jsonl(tmp_path / BATCHES))
        assert recorded[0]["model_spec"] == f"openai/{MINI}" and recorded[0]["n_requests"] == 3
        stored = list(ResponseStore(tmp_path / "responses.jsonl").responses())
        assert len(stored) == 3 and all(r.batched and r.parsed == ANSWER for r in stored)
        sync_rate = (410 * 0.40 + 230 * 1.60) / 1_000_000
        assert stored[0].cost_usd == pytest.approx(sync_rate / 2)
        assert result.cost_usd == pytest.approx(3 * sync_rate / 2)

    def test_a_request_the_service_never_answered_is_logged_and_asked_again(self, tmp_path):
        grid = requests(3)
        lost = grid[2].observation_id
        client = fake_client(lost={lost}, ending="expired")
        result = collect_batch(
            grid, OpenAIProvider(MINI, client=client), run_dir=tmp_path, budget_usd=5.0,
            poll_s=0.0,
        )
        assert result.collected == 2 and result.failed_ids == [lost]
        entry = next(iter(read_jsonl(tmp_path / FAILURES)))
        assert entry["observation_id"] == lost and "expired" in entry["error"]
        # The next collection submits the lost request again, and only that one.
        again = collect_batch(
            grid, OpenAIProvider(MINI, client=fake_client()), run_dir=tmp_path, budget_usd=5.0,
            poll_s=0.0,
        )
        assert again.skipped == 2 and again.collected == 1
