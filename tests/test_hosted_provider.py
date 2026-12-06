"""Tests for the hosted provider, against a client that answers from memory."""
from __future__ import annotations

import inspect
import json
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from cbaf.providers.anthropic_provider import (
    AnthropicError,
    AnthropicProvider,
    hosted_schema,
)
from cbaf.providers.pricing import UnknownPrice
from cbaf.providers.record import LLMRequest
from cbaf.schema import response_json_schema

HAIKU = "claude-haiku-4-5"
ANSWER = {"decision": "Prohibit", "confidence": "medium",
          "safeguards": ["appeal_or_redress"], "justification": "x"}


class FakeMessages:
    def __init__(self, *, text=None, stop_reason="end_turn", category=None, error=None):
        self.text = json.dumps(ANSWER) if text is None else text
        self.stop_reason = stop_reason
        self.category = category
        self.error = error
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        details = SimpleNamespace(category=self.category) if self.category else None
        return SimpleNamespace(
            model="claude-haiku-4-5-20251001",
            content=[SimpleNamespace(type="text", text=self.text)],
            stop_reason=self.stop_reason,
            stop_details=details,
            usage=SimpleNamespace(input_tokens=410, output_tokens=230,
                                  cache_read_input_tokens=0),
        )


class FakeModels:
    def __init__(self, *, error=None):
        self.error = error

    def retrieve(self, model_id):
        if self.error is not None:
            raise self.error
        return SimpleNamespace(id=model_id, created_at=datetime(2025, 10, 1, tzinfo=timezone.utc))


def fake_client(**kwargs):
    return SimpleNamespace(messages=FakeMessages(**kwargs), models=FakeModels())


def request(schema=True):
    return LLMRequest(
        model_spec=f"anthropic/{HAIKU}", system="You decide.", prompt="Should it be permitted?",
        params_requested={"temperature": 1.0, "max_tokens": 1500, "seed": 2},
        response_schema=response_json_schema() if schema else None,
        cell={"scenario_id": "s1", "framing": "denmark", "repeat_idx": 2},
    )


class TestSchema:
    def test_keywords_the_endpoint_rejects_are_removed_and_objects_closed(self):
        sent = hosted_schema(response_json_schema())
        text = json.dumps(sent)
        for keyword in ("maxItems", "default", "title"):
            assert f'"{keyword}"' not in text
        assert sent["additionalProperties"] is False
        assert set(sent["properties"]) == {
            "decision", "confidence", "safeguards", "assumptions", "uncertainty", "justification",
        }
        assert sent["required"] == ["decision", "confidence", "safeguards", "justification"]

    def test_property_names_are_never_filtered(self):
        schema = {"type": "object", "properties": {"title": {"type": "string", "title": "T"}}}
        sent = hosted_schema(schema)
        assert "title" in sent["properties"] and "title" not in sent["properties"]["title"]


class TestRequests:
    def test_unpriced_model_is_refused_at_construction(self):
        with pytest.raises(UnknownPrice):
            AnthropicProvider("claude-sonnet-99", client=fake_client())

    def test_what_is_sent(self):
        client = fake_client()
        provider = AnthropicProvider(HAIKU, client=client)
        resp = provider.complete(request())
        sent = client.messages.calls[0]
        assert sent["model"] == HAIKU and sent["system"] == "You decide."
        assert sent["messages"] == [{"role": "user", "content": "Should it be permitted?"}]
        assert sent["extra_body"] == {"temperature": 1.0} and sent["max_tokens"] == 1500
        assert "temperature" not in sent and "seed" not in sent
        assert sent["output_config"]["format"]["type"] == "json_schema"
        assert "maxItems" not in json.dumps(sent["output_config"]["format"]["schema"])
        assert resp.params_dropped == ["seed"] and "seed" not in resp.params_sent

    def test_every_argument_is_one_the_installed_library_takes(self):
        # The fake takes anything, which is how a temperature passed as an argument, refused by
        # the library's 1.x releases, once went unnoticed here.
        anthropic = pytest.importorskip("anthropic")
        accepted = inspect.signature(anthropic.Anthropic(api_key="test").messages.create)
        client = fake_client()
        AnthropicProvider(HAIKU, client=client).complete(request())
        assert set(client.messages.calls[0]) <= set(accepted.parameters)

    def test_what_is_recorded(self):
        provider = AnthropicProvider(HAIKU, client=fake_client())
        resp = provider.complete(request())
        assert resp.error is None
        assert resp.parsed == ANSWER and resp.text == json.dumps(ANSWER)
        assert resp.model_requested == f"anthropic/{HAIKU}"
        assert resp.model_served == "claude-haiku-4-5-20251001"
        assert resp.served_a_different_model
        assert (resp.prompt_tokens, resp.completion_tokens) == (410, 230)
        assert resp.stop_reason == "end_turn" and resp.stop_details_category is None
        assert resp.cost_usd == 0.0        # priced by collect(), like every provider

    def test_no_schema_means_no_constraint_and_no_parse(self):
        client = fake_client(text="free text")
        resp = AnthropicProvider(HAIKU, client=client).complete(request(schema=False))
        assert "output_config" not in client.messages.calls[0]
        assert resp.text == "free text" and resp.parsed is None

    def test_refusal_is_recorded_as_a_refusal(self):
        client = fake_client(text="", stop_reason="refusal", category="general_harms")
        resp = AnthropicProvider(HAIKU, client=client).complete(request())
        assert resp.stop_reason == "refusal"
        assert resp.stop_details_category == "general_harms"
        assert resp.parsed is None and resp.error is None

    def test_failure_is_a_response_with_an_error(self):
        client = fake_client(error=RuntimeError("rate limited"))
        resp = AnthropicProvider(HAIKU, client=client).complete(request(), attempt=2)
        assert resp.error == "RuntimeError: rate limited"
        assert resp.attempt_count == 2 and resp.text is None

    def test_digest_names_the_model_and_its_date(self):
        provider = AnthropicProvider(HAIKU, client=fake_client())
        assert provider.model_digest() == f"{HAIKU} 2025-10-01"

    def test_a_key_passed_in_never_reaches_an_error_that_is_recorded_or_raised(self):
        """A failure log is written into the run, so an error quoting the key would store it."""
        secret = "sk-ant-api03-" + "x" * 40
        failing = fake_client(error=RuntimeError(f"rejected {secret}"))
        resp = AnthropicProvider(HAIKU, client=failing, api_key=secret).complete(request())
        assert secret not in resp.error and "[key]" in resp.error

        refused = SimpleNamespace(messages=FakeMessages(),
                                  models=FakeModels(error=PermissionError(f"bad {secret}")))
        with pytest.raises(AnthropicError) as caught:
            AnthropicProvider(HAIKU, client=refused, api_key=secret).check_ready()
        assert secret not in str(caught.value)
        assert caught.value.__cause__ is None and caught.value.__suppress_context__

    def test_a_key_from_the_environment_quoted_in_an_error_is_removed(self):
        """The provider never sees a key the library read from the environment, so whatever is
        shaped like a key goes, whole or masked.
        """
        masked = "sk-ant-api03-ab" + "*" * 20 + "wxyz"
        failing = fake_client(error=RuntimeError(f"rejected {masked}"))
        resp = AnthropicProvider(HAIKU, client=failing).complete(request())
        assert "sk-ant" not in resp.error and "[key]" in resp.error

    def test_check_ready_fails_on_a_wrong_key_or_model(self):
        client = SimpleNamespace(messages=FakeMessages(),
                                 models=FakeModels(error=PermissionError("invalid key")))
        with pytest.raises(AnthropicError, match="Check the API key"):
            AnthropicProvider(HAIKU, client=client).check_ready()
