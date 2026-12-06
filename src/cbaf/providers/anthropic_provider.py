"""Hosted models from Anthropic, through the official client library."""
from __future__ import annotations

import json
import time
from typing import Any

from .capabilities import get_capabilities
from .hosted import HostedError, hosted_schema, without_keys
from .pricing import get_price
from .record import LLMRequest, LLMResponse, utc_now


class AnthropicError(HostedError):
    """Raised when the service cannot be reached, or refuses the key or the model."""


def _client(timeout: float, api_key: str | None = None) -> Any:
    try:
        import anthropic
    except ImportError as exc:
        raise AnthropicError(
            "The hosted provider needs the anthropic package. Install it with "
            "`pip install -e .[hosted]` from the framework folder."
        ) from exc
    # Without a key passed in, the library reads one from the environment, which is how the
    # command line works. A key passed in is used for this client only and stored nowhere else.
    return anthropic.Anthropic(api_key=api_key, timeout=timeout, max_retries=2)


class AnthropicProvider:
    """Calls a hosted Anthropic model."""

    kind = "live"

    def __init__(
        self, model_id: str, *, timeout: float = 120.0, client: Any | None = None,
        api_key: str | None = None,
    ):
        self.model_id = model_id
        self.model_spec = f"anthropic/{model_id}"
        self.price = get_price(self.model_spec)   # an unpriced model is refused here, not later
        self.capabilities = get_capabilities(self.model_spec)
        self._secret = api_key or ""
        self._client = client if client is not None else _client(timeout, api_key)

    def _clean(self, text: str) -> str:
        return without_keys(text, self._secret)

    # --- service ----------------------------------------------------------

    def check_ready(self) -> None:
        """Fail early and specifically, on a missing key or a wrong model id, before any spend."""
        self.model_digest()

    def model_digest(self) -> str:
        """The model as the service identifies it, with the date it was published."""
        try:
            model = self._client.models.retrieve(self.model_id)
        except Exception as exc:
            raise AnthropicError(self._clean(
                f"Cannot retrieve {self.model_id!r} from the Anthropic API "
                f"({type(exc).__name__}: {exc}). Check the API key and the model id."
            )) from None
        created = getattr(model, "created_at", None)
        stamp = created.date().isoformat() if hasattr(created, "date") else str(created or "")
        return f"{model.id} {stamp}".strip()

    # --- generation -------------------------------------------------------

    def _prepared(self, request: LLMRequest) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
        """The body the endpoint takes, with what was sent and what was dropped on the way."""
        sent, dropped = self.capabilities.filter_params(request.params_requested)
        if "seed" in sent:
            sent = {k: v for k, v in sent.items() if k != "seed"}
            dropped = sorted([*dropped, "seed"])

        kwargs: dict[str, Any] = {
            "model": self.model_id,
            "max_tokens": int(sent.get("max_tokens", 1500)),
            "system": request.system,
            "messages": [{"role": "user", "content": request.prompt}],
        }
        if "temperature" in sent:
            kwargs["temperature"] = sent["temperature"]
        if request.response_schema is not None:
            kwargs["output_config"] = {
                "format": {"type": "json_schema", "schema": hosted_schema(request.response_schema)}
            }
        return kwargs, sent, dropped

    def request_params(self, request: LLMRequest) -> dict[str, Any]:
        """The request as the endpoint takes it, for a direct call or a batch entry alike."""
        return self._prepared(request)[0]

    def build_response(
        self, request: LLMRequest, message: Any, *, latency_ms: int = 0, attempt: int = 1,
        batched: bool = False,
    ) -> LLMResponse:
        """One service message to one stored response."""
        _, sent, dropped = self._prepared(request)
        text = "".join(
            getattr(block, "text", "") for block in message.content
            if getattr(block, "type", None) == "text"
        )
        parsed = None
        if request.response_schema is not None and text.strip():
            try:
                obj = json.loads(text)
                parsed = obj if isinstance(obj, dict) else None
            except json.JSONDecodeError:
                parsed = None

        details = getattr(message, "stop_details", None)
        usage = message.usage
        return LLMResponse(
            observation_id=request.observation_id,
            model_requested=self.model_spec,
            cell=dict(request.cell),
            system=request.system,
            prompt=request.prompt,
            prompt_sha256=request.prompt_sha256,
            params_sent=sent,
            params_dropped=dropped,
            attempt_count=attempt,
            adapter_kind=self.kind,
            model_served=message.model,
            text=text,
            parsed=parsed,
            stop_reason=message.stop_reason,
            stop_details_category=getattr(details, "category", None) if details else None,
            prompt_tokens=int(getattr(usage, "input_tokens", 0) or 0),
            completion_tokens=int(getattr(usage, "output_tokens", 0) or 0),
            cached_input_tokens=int(getattr(usage, "cache_read_input_tokens", 0) or 0),
            cost_usd=0.0,
            batched=batched,
            latency_ms=latency_ms,
            timestamp_utc=utc_now(),
        )

    def complete(self, request: LLMRequest, *, attempt: int = 1) -> LLMResponse:
        """Issue one request and return a fully provenanced response."""
        kwargs, sent, dropped = self._prepared(request)
        # The library's 1.x releases take no sampling argument, although the API version they send
        # honours one, so the temperature goes in the body, where a batch entry carries it too.
        body = {"temperature": kwargs.pop("temperature")} if "temperature" in kwargs else None
        t0 = time.perf_counter()
        try:
            message = self._client.messages.create(**kwargs, extra_body=body)
        except Exception as exc:
            # The library's errors are typed, and the type name is what the failure log needs:
            # a rate limit and a bad request call for different responses from whoever reads it.
            return LLMResponse(
                observation_id=request.observation_id,
                model_requested=self.model_spec,
                cell=dict(request.cell),
                system=request.system,
                prompt=request.prompt,
                prompt_sha256=request.prompt_sha256,
                params_sent=sent,
                params_dropped=dropped,
                attempt_count=attempt,
                adapter_kind=self.kind,
                latency_ms=int((time.perf_counter() - t0) * 1000),
                error=self._clean(f"{type(exc).__name__}: {exc}"),
                timestamp_utc=utc_now(),
            )
        return self.build_response(
            request, message,
            latency_ms=int((time.perf_counter() - t0) * 1000), attempt=attempt,
        )

    # --- the batch service ------------------------------------------------

    def submit_batch(self, requests: list[LLMRequest]) -> str:
        """Send one batch of requests and return the id the service gave it."""
        entries = [
            {"custom_id": r.observation_id, "params": self.request_params(r)} for r in requests
        ]
        try:
            batch = self._client.messages.batches.create(requests=entries)
        except Exception as exc:
            raise AnthropicError(
                self._clean(f"Submitting a batch failed ({type(exc).__name__}: {exc}).")
            ) from None
        return batch.id

    def batch_status(self, batch_id: str) -> str:
        """The service's processing status for one batch; "ended" means results are ready."""
        try:
            return self._client.messages.batches.retrieve(batch_id).processing_status
        except Exception as exc:
            raise AnthropicError(
                self._clean(f"Asking after batch {batch_id} failed "
                            f"({type(exc).__name__}: {exc}).")
            ) from None

    def batch_results(self, batch_id: str) -> Any:
        """Yield `(custom_id, kind, payload)` for every entry of an ended batch."""
        try:
            entries = self._client.messages.batches.results(batch_id)
        except Exception as exc:
            raise AnthropicError(
                self._clean(f"Fetching the results of batch {batch_id} failed "
                            f"({type(exc).__name__}: {exc}).")
            ) from None
        for entry in entries:
            kind = entry.result.type
            if kind == "succeeded":
                yield entry.custom_id, kind, entry.result.message
            else:
                error = getattr(entry.result, "error", None)
                yield entry.custom_id, kind, self._clean(str(error) if error else kind)
