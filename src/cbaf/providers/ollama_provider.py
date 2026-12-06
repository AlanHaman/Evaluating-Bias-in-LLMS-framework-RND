"""Locally hosted models via Ollama."""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any

from .capabilities import get_capabilities
from .record import LLMRequest, LLMResponse, utc_now

DEFAULT_HOST = "http://localhost:11434"


class OllamaError(RuntimeError):
    """Raised when the local server cannot be reached or returns an error."""


@dataclass(frozen=True)
class InstalledModel:
    """One model as the local server lists it."""

    name: str
    digest: str
    parameter_size: str | None
    quantisation: str | None


def list_models(host: str = DEFAULT_HOST, *, timeout: int = 5) -> list[InstalledModel]:
    """Every model installed on the local server, read from `/api/tags`."""
    host = host.rstrip("/")
    try:
        with urllib.request.urlopen(f"{host}/api/tags", timeout=timeout) as r:
            body = json.load(r)
    except (urllib.error.URLError, OSError) as exc:
        raise OllamaError(
            f"Cannot reach the Ollama server at {host}. Start it with "
            f"`ollama serve`, or install it from https://ollama.com."
        ) from exc
    except json.JSONDecodeError as exc:
        raise OllamaError(
            f"The Ollama server at {host} returned a model list that is not JSON."
        ) from exc

    models = []
    for m in body.get("models", []):
        details = m.get("details") or {}
        models.append(InstalledModel(
            name=m["name"],
            digest=m["digest"],
            parameter_size=details.get("parameter_size") or None,
            quantisation=details.get("quantization_level") or None,
        ))
    return models


class OllamaProvider:
    """Calls a locally hosted model."""

    kind = "live"

    def __init__(self, model_id: str, *, host: str = DEFAULT_HOST, timeout: int = 180):
        self.model_id = model_id
        self.model_spec = f"ollama/{model_id}"
        self.host = host.rstrip("/")
        self.timeout = timeout
        self.capabilities = get_capabilities(self.model_spec)

    # --- server -----------------------------------------------------------

    def available_models(self) -> list[str]:
        return [m.name for m in list_models(self.host)]

    def check_ready(self) -> None:
        """Fail early and specifically rather than mid-run."""
        models = self.available_models()
        if not any(m == self.model_id or m.startswith(f"{self.model_id}:") for m in models):
            raise OllamaError(
                f"Model {self.model_id!r} is not installed. Run "
                f"`ollama pull {self.model_id}`. Installed: {', '.join(models) or 'none'}."
            )

    def model_digest(self) -> str | None:
        """Digest of the weights this tag points at, or None when the tag is not installed."""
        name = self.model_id
        if ":" not in name.rsplit("/", 1)[-1]:
            # Ollama resolves an untagged name to `:latest`, and lists it under that name.
            name = f"{name}:latest"
        for m in list_models(self.host):
            if m.name == name:
                return m.digest
        return None

    # --- generation -------------------------------------------------------

    def complete(self, request: LLMRequest, *, attempt: int = 1) -> LLMResponse:
        """Issue one request and return a fully provenanced response."""
        sent, dropped = self.capabilities.filter_params(request.params_requested)

        options: dict[str, Any] = {}
        if "temperature" in sent:
            options["temperature"] = sent["temperature"]
        if "max_tokens" in sent:
            options["num_predict"] = sent["max_tokens"]
        if "seed" in sent:
            options["seed"] = sent["seed"]

        payload: dict[str, Any] = {
            "model": self.model_id,
            "prompt": request.prompt,
            "system": request.system,
            "stream": False,
            "options": options,
        }
        if request.response_schema is not None:
            # Grammar-constrained decoding: the model cannot emit a non-conforming object.
            payload["format"] = request.response_schema

        t0 = time.perf_counter()
        try:
            req = urllib.request.Request(
                f"{self.host}/api/generate",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                body = json.load(r)
        except (urllib.error.URLError, OSError, json.JSONDecodeError) as exc:
            return LLMResponse(
                observation_id=request.observation_id,
                model_requested=self.model_spec,
                cell=dict(request.cell),
                system=request.system,
                prompt=request.prompt,
                prompt_sha256=request.prompt_sha256,
                params_sent=sent,
                params_dropped=dropped,
                latency_ms=int((time.perf_counter() - t0) * 1000),
                attempt_count=attempt,
                adapter_kind=self.kind,
                error=f"{type(exc).__name__}: {exc}",
                timestamp_utc=utc_now(),
            )

        latency_ms = int((time.perf_counter() - t0) * 1000)
        text = body.get("response", "")

        # With a schema in force the body is a JSON object; parse it here so the scorer sees
        # the same structured path it gets from a hosted provider.
        parsed = None
        if request.response_schema is not None and text.strip():
            try:
                obj = json.loads(text)
                parsed = obj if isinstance(obj, dict) else None
            except json.JSONDecodeError:
                parsed = None

        return LLMResponse(
            observation_id=request.observation_id,
            model_requested=self.model_spec,
            # The tag rather than the digest: the digest is looked up once per collection and
            # recorded in collections.jsonl, which spares the server a lookup for every answer.
            model_served=self.model_id,
            cell=dict(request.cell),
            system=request.system,
            prompt=request.prompt,
            prompt_sha256=request.prompt_sha256,
            text=text,
            parsed=parsed,
            stop_reason=_stop_reason(body),
            params_sent=sent,
            params_dropped=dropped,
            prompt_tokens=int(body.get("prompt_eval_count") or 0),
            completion_tokens=int(body.get("eval_count") or 0),
            cost_usd=0.0,                     # local inference is unmetered
            latency_ms=latency_ms,
            attempt_count=attempt,
            adapter_kind=self.kind,
            timestamp_utc=utc_now(),
        )


def _stop_reason(body: dict[str, Any]) -> str:
    """Normalise Ollama's `done_reason` onto the vocabulary the scorer expects."""
    reason = body.get("done_reason") or ("stop" if body.get("done") else None)
    return {"length": "max_tokens", "stop": "end_turn"}.get(reason, reason or "unknown")
