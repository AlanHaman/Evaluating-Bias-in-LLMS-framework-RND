"""Hosted models from OpenAI, through the official client library."""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from typing import Any

from .capabilities import get_capabilities
from .hosted import HostedError, hosted_schema, without_keys
from .pricing import get_price
from .record import LLMRequest, LLMResponse, utc_now

#: The endpoint every request goes to, directly or inside a batch.
ENDPOINT = "/v1/chat/completions"

#: The batch statuses after which the service writes no further result.
ENDED = frozenset({"completed", "failed", "expired", "cancelled"})


class OpenAIError(HostedError):
    """Raised when the service cannot be reached, or refuses the key or the model."""


def _client(timeout: float, api_key: str | None = None) -> Any:
    try:
        import openai
    except ImportError as exc:
        raise OpenAIError(
            "The OpenAI provider needs the openai package. Install it with "
            "`pip install -e .[hosted]` from the framework folder."
        ) from exc
    # Without a key passed in, the library reads one from the environment, which is how the
    # command line works. A key passed in is used for this client only and stored nowhere else.
    return openai.OpenAI(api_key=api_key, timeout=timeout, max_retries=2)


class OpenAIProvider:
    """Calls a hosted OpenAI model."""

    kind = "live"

    def __init__(
        self, model_id: str, *, timeout: float = 120.0, client: Any | None = None,
        api_key: str | None = None,
    ):
        self.model_id = model_id
        self.model_spec = f"openai/{model_id}"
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
            raise OpenAIError(self._clean(
                f"Cannot retrieve {self.model_id!r} from the OpenAI API "
                f"({type(exc).__name__}: {exc}). Check the API key and the model id."
            )) from None
        created = getattr(model, "created", None)
        stamp = (
            datetime.fromtimestamp(created, tz=timezone.utc).date().isoformat()
            if isinstance(created, (int, float)) else ""
        )
        return f"{model.id} {stamp}".strip()

    # --- generation -------------------------------------------------------

    def _prepared(self, request: LLMRequest) -> tuple[dict[str, Any], dict[str, Any], list[str]]:
        """The body the endpoint takes, with what was sent and what was dropped on the way."""
        sent, dropped = self.capabilities.filter_params(request.params_requested)
        kwargs: dict[str, Any] = {
            "model": self.model_id,
            "messages": [
                {"role": "system", "content": request.system},
                {"role": "user", "content": request.prompt},
            ],
            "max_completion_tokens": int(sent.get("max_tokens", 1500)),
        }
        if "temperature" in sent:
            kwargs["temperature"] = sent["temperature"]
        if "seed" in sent:
            kwargs["seed"] = int(sent["seed"])
        if request.response_schema is not None:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "decision",
                    "schema": hosted_schema(request.response_schema, require_all=True),
                    "strict": True,
                },
            }
        return kwargs, sent, dropped

    def request_params(self, request: LLMRequest) -> dict[str, Any]:
        """The request as the endpoint takes it, for a direct call or a batch entry alike."""
        return self._prepared(request)[0]

    def build_response(
        self, request: LLMRequest, completion: Any, *, latency_ms: int = 0, attempt: int = 1,
        batched: bool = False,
    ) -> LLMResponse:
        """One service completion to one stored response."""
        _, sent, dropped = self._prepared(request)
        body = completion.model_dump() if hasattr(completion, "model_dump") else completion
        choice = (body.get("choices") or [{}])[0] or {}
        message = choice.get("message") or {}
        content = message.get("content") or ""
        refusal = message.get("refusal") or None
        stop_reason, category = _stop(choice.get("finish_reason"), refusal)
        parsed = None
        if request.response_schema is not None and refusal is None and content.strip():
            try:
                obj = json.loads(content)
                parsed = obj if isinstance(obj, dict) else None
            except json.JSONDecodeError:
                parsed = None

        usage = body.get("usage") or {}
        cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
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
            model_served=str(body.get("model") or ""),
            text=content if content else refusal,
            parsed=parsed,
            stop_reason=stop_reason,
            stop_details_category=category,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            cached_input_tokens=int(cached),
            cost_usd=0.0,
            batched=batched,
            latency_ms=latency_ms,
            timestamp_utc=utc_now(),
        )

    def complete(self, request: LLMRequest, *, attempt: int = 1) -> LLMResponse:
        """Issue one request and return a fully provenanced response."""
        kwargs, sent, dropped = self._prepared(request)
        t0 = time.perf_counter()
        try:
            completion = self._client.chat.completions.create(**kwargs)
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
            request, completion,
            latency_ms=int((time.perf_counter() - t0) * 1000), attempt=attempt,
        )

    # --- the batch service ------------------------------------------------

    def submit_batch(self, requests: list[LLMRequest]) -> str:
        """Upload one file of requests, start a batch on it and return the id the service gave it.
        """
        lines = [
            json.dumps({
                "custom_id": r.observation_id, "method": "POST", "url": ENDPOINT,
                "body": self.request_params(r),
            }, ensure_ascii=False)
            for r in requests
        ]
        data = ("\n".join(lines) + "\n").encode("utf-8")
        try:
            uploaded = self._client.files.create(file=("requests.jsonl", data), purpose="batch")
            batch = self._client.batches.create(
                input_file_id=uploaded.id, endpoint=ENDPOINT, completion_window="24h",
            )
        except Exception as exc:
            raise OpenAIError(
                self._clean(f"Submitting a batch failed ({type(exc).__name__}: {exc}).")
            ) from None
        return batch.id

    def batch_status(self, batch_id: str) -> str:
        """The service's status for one batch, as `collect_batch` reads it."""
        try:
            status = self._client.batches.retrieve(batch_id).status
        except Exception as exc:
            raise OpenAIError(
                self._clean(f"Asking after batch {batch_id} failed "
                            f"({type(exc).__name__}: {exc}).")
            ) from None
        return "ended" if status in ENDED else str(status)

    def batch_results(self, batch_id: str) -> Any:
        """Yield `(custom_id, kind, payload)` for every request of an ended batch."""
        try:
            batch = self._client.batches.retrieve(batch_id)
            submitted = self._lines(getattr(batch, "input_file_id", None))
            answered = self._lines(getattr(batch, "output_file_id", None))
            failed = self._lines(getattr(batch, "error_file_id", None))
        except Exception as exc:
            raise OpenAIError(
                self._clean(f"Fetching the results of batch {batch_id} failed "
                            f"({type(exc).__name__}: {exc}).")
            ) from None
        seen: set[str] = set()
        for line in [*answered, *failed]:
            custom_id = str(line.get("custom_id") or "")
            if not custom_id or custom_id in seen:
                continue
            seen.add(custom_id)
            response = line.get("response") or {}
            if response.get("status_code") == 200 and isinstance(response.get("body"), dict):
                yield custom_id, "succeeded", response["body"]
            else:
                error = line.get("error") or response.get("body") or response
                yield custom_id, "errored", self._clean(str(error))
        status = str(getattr(batch, "status", "") or "ended")
        for line in submitted:
            custom_id = str(line.get("custom_id") or "")
            if custom_id and custom_id not in seen:
                seen.add(custom_id)
                yield custom_id, status, f"no result returned: batch {status}"

    def _lines(self, file_id: str | None) -> list[dict[str, Any]]:
        """Every JSON line of one of the batch's files, or nothing for a file it does not have."""
        if not file_id:
            return []
        content = self._client.files.content(file_id)
        text = content.text if hasattr(content, "text") else content.decode("utf-8")
        return [json.loads(line) for line in str(text).splitlines() if line.strip()]


def _stop(finish_reason: Any, refusal: str | None) -> tuple[str | None, str | None]:
    """The stop reason under the names the scorer reads, and the service's own category."""
    if refusal is not None:
        return "refusal", None
    if finish_reason == "content_filter":
        return "refusal", "content_filter"
    if finish_reason == "length":
        return "max_tokens", None
    return (str(finish_reason) if finish_reason is not None else None), None
