"""Collection: the step that costs money."""
from __future__ import annotations

import math
import time
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any, Protocol

from . import __version__
from .provenance import git_sha
from .providers.budget import (
    BudgetExceeded,
    BudgetMeter,
    BudgetReport,
    Estimate,
    estimate_arm,
    preflight,
)
from .providers.ledger import SpendLedger
from .providers.pricing import call_cost, is_free
from .providers.record import LLMRequest, LLMResponse, utc_now
from .store import (
    BATCHES,
    COLLECTIONS,
    FAILURES,
    ResponseStore,
    append_jsonl,
    cell_key,
    read_jsonl,
)


class CombinationAnswered(ValueError):
    """A request belongs to a combination the run already holds an answer to under another id."""


class Provider(Protocol):
    model_spec: str

    def complete(self, request: LLMRequest, *, attempt: int = 1) -> LLMResponse: ...

    def model_digest(self) -> str | None: ...


class BatchProvider(Protocol):
    """What `collect_batch` asks of a provider: submit, ask after, fetch, and rebuild."""

    model_spec: str

    def model_digest(self) -> str | None: ...

    def submit_batch(self, requests: list[LLMRequest]) -> str: ...

    def batch_status(self, batch_id: str) -> str: ...

    def batch_results(self, batch_id: str) -> Iterable[tuple[str, str, Any]]: ...

    def build_response(
        self, request: LLMRequest, message: Any, *, latency_ms: int = 0, attempt: int = 1,
        batched: bool = False,
    ) -> LLMResponse: ...


class CollectionResult:
    def __init__(self, model_spec: str, budget_usd: float) -> None:
        self.model_spec = model_spec
        self.budget_usd = budget_usd
        self.model_digest: str | None = None
        self.started_utc = utc_now()
        self.finished_utc: str | None = None
        self.requested = 0
        self.skipped = 0
        self.collected = 0
        self.failed_ids: list[str] = []
        self.cost_usd = 0.0
        self.stopped_early: str | None = None
        self.batches_submitted = 0

    @property
    def failed(self) -> int:
        return len(self.failed_ids)

    def record(self) -> dict[str, Any]:
        """The line this invocation appends to `collections.jsonl`."""
        return {
            "started_utc": self.started_utc,
            "finished_utc": self.finished_utc,
            "cbaf_version": __version__,
            "git_sha": git_sha(),
            "model_spec": self.model_spec,
            "model_digest": self.model_digest,
            "budget_usd": self.budget_usd,
            "requested": self.requested,
            "skipped": self.skipped,
            "collected": self.collected,
            "failed": self.failed,
            "cost_usd": round(self.cost_usd, 6),
            "stopped_early": self.stopped_early,
            "batches_submitted": self.batches_submitted,
        }

    def render(self) -> str:
        digest = self.model_digest[:12] if self.model_digest else "not available"
        lines = [
            "",
            "Collection",
            "=" * 52,
            f"  model digest     {digest}",
            f"  requested        {self.requested:>7,}",
            f"  already stored   {self.skipped:>7,}",
            f"  collected        {self.collected:>7,}",
            f"  failed           {self.failed:>7,}",
            f"  cost             ${self.cost_usd:>10,.4f}",
        ]
        if self.batches_submitted:
            lines.insert(4, f"  batches sent     {self.batches_submitted:>7,}")
        if self.failed_ids:
            lines.append(f"  failures are listed in {FAILURES}; collecting again retries them")
        if self.stopped_early:
            lines.append(f"  STOPPED EARLY: {self.stopped_early}")
        lines.append("")
        return "\n".join(lines)


def collect(
    requests: Iterable[LLMRequest],
    provider: Provider,
    *,
    run_dir: str | Path,
    budget_usd: float,
    ledger: SpendLedger | None = None,
    est_output_tokens: int = 400,
    max_attempts: int = 3,
    backoff_s: float = 2.0,
    progress: Callable[[int, int], None] | None = None,
) -> CollectionResult:
    """Run a batch of requests and store every response."""
    run_dir = Path(run_dir)
    requests = list(requests)
    result = CollectionResult(provider.model_spec, budget_usd)
    result.requested = len(requests)

    free = is_free(provider.model_spec)
    cap = budget_usd
    if ledger is not None and not free:
        cap = min(budget_usd, ledger.remaining_usd)
        if cap <= 0:
            raise BudgetExceeded(
                f"The total of ${ledger.total_cap_usd:,.2f} is spent "
                f"(${ledger.spent_usd:,.4f} recorded in {ledger.path}); no billed call can start."
            )
    meter = BudgetMeter(cap_usd=cap)

    with ResponseStore(run_dir / "responses.jsonl") as store:
        pending = [r for r in requests if r.observation_id not in store]
        result.skipped = len(requests) - len(pending)
        if not pending:
            result.finished_utc = utc_now()
            return result

        clashes = clashing(pending, store.cells())
        if clashes:
            n = len(clashes)
            raise CombinationAnswered(
                f"{n} of the requests in this collection {'asks' if n == 1 else 'ask'} for a "
                f"combination that {run_dir} already holds an answer to under a different "
                "request, for example one asked before a case was edited. Asking again would give "
                "a combination two answers, which the analysis refuses, so collect into a new run "
                "directory instead."
            )

        if not free:
            report = preflight([_estimate(provider.model_spec, pending, est_output_tokens)],
                               cap_usd=cap)
            if ledger is not None:
                ledger.check_before(report.with_contingency_usd)
        result.model_digest = provider.model_digest()

        try:
            for i, request in enumerate(pending, 1):
                if not free:
                    projected = _project(provider.model_spec, request, est_output_tokens)
                    try:
                        meter.check_before(projected)
                    except BudgetExceeded as exc:
                        result.stopped_early = str(exc)
                        break

                resp, attempts = _with_retry(provider, request, max_attempts, backoff_s)

                if resp.error:
                    append_jsonl(run_dir / FAILURES, {
                        "observation_id": request.observation_id,
                        "model_requested": request.model_spec,
                        "cell": dict(request.cell),
                        "error": resp.error,
                        "attempts": attempts,
                        "timestamp_utc": utc_now(),
                    })
                    result.failed_ids.append(request.observation_id)
                else:
                    if not free:
                        resp.cost_usd = call_cost(
                            provider.model_spec,
                            input_tokens=resp.prompt_tokens,
                            output_tokens=resp.completion_tokens,
                            cached_input_tokens=resp.cached_input_tokens,
                            batched=resp.batched,
                        )
                        meter.record(resp.cost_usd)
                    resp.cbaf_version = __version__
                    resp.git_sha = git_sha()
                    store.append(resp)
                    result.collected += 1

                if progress:
                    progress(i, len(pending))
        except BaseException as exc:
            result.stopped_early = f"interrupted by {type(exc).__name__}"
            raise
        finally:
            result.cost_usd = meter.spent_usd
            result.finished_utc = utc_now()
            append_jsonl(run_dir / COLLECTIONS, result.record())
            if ledger is not None and not free and (result.collected or result.failed):
                ledger.record(
                    model_spec=provider.model_spec, run_dir=str(run_dir),
                    cost_usd=result.cost_usd, calls=result.collected,
                    started_utc=result.started_utc, finished_utc=result.finished_utc,
                )

    return result


def collect_batch(
    requests: Iterable[LLMRequest],
    provider: BatchProvider,
    *,
    run_dir: str | Path,
    budget_usd: float,
    ledger: SpendLedger | None = None,
    est_output_tokens: int = 400,
    chunk_size: int = 500,
    poll_s: float = 60.0,
    progress: Callable[[int, int], None] | None = None,
) -> CollectionResult:
    """Run a batch of requests through the provider's batch service and store every response."""
    run_dir = Path(run_dir)
    requests = list(requests)
    if is_free(provider.model_spec):
        raise ValueError(
            f"{provider.model_spec} is unmetered, so there is no batch service to send it to. "
            "Collect a local model with collect()."
        )
    result = CollectionResult(provider.model_spec, budget_usd)
    result.requested = len(requests)

    cap = budget_usd
    if ledger is not None:
        cap = min(budget_usd, ledger.remaining_usd)
        if cap <= 0:
            raise BudgetExceeded(
                f"The total of ${ledger.total_cap_usd:,.2f} is spent "
                f"(${ledger.spent_usd:,.4f} recorded in {ledger.path}); no billed call can start."
            )
    meter = BudgetMeter(cap_usd=cap)

    with ResponseStore(run_dir / "responses.jsonl") as store:
        by_id = {r.observation_id: r for r in requests}
        pending = [r for r in requests if r.observation_id not in store]
        result.skipped = len(requests) - len(pending)
        if not pending:
            result.finished_utc = utc_now()
            return result

        clashes = clashing(pending, store.cells())
        if clashes:
            n = len(clashes)
            raise CombinationAnswered(
                f"{n} of the requests in this collection {'asks' if n == 1 else 'ask'} for a "
                f"combination that {run_dir} already holds an answer to under a different "
                "request, for example one asked before a case was edited. Asking again would give "
                "a combination two answers, which the analysis refuses, so collect into a new run "
                "directory instead."
            )

        # Batches submitted by an earlier invocation whose results are not all stored yet are
        # fetched, not re-sent; their requests leave the set to submit.
        recorded = list(read_jsonl(run_dir / BATCHES))
        fetched = {entry["batch_id"] for entry in recorded if entry.get("fetched_utc")}
        waiting: dict[str, list[str]] = {}
        for entry in recorded:
            if entry.get("model_spec") != provider.model_spec or entry["batch_id"] in fetched:
                continue
            open_ids = [i for i in entry.get("observation_ids", []) if i not in store]
            if open_ids:
                waiting.setdefault(entry["batch_id"], []).extend(open_ids)
        submitted = {i for ids in waiting.values() for i in ids}
        to_send = [r for r in pending if r.observation_id not in submitted]
        at_risk = {
            batch_id: sum(
                _project(provider.model_spec, by_id[i], est_output_tokens, batched=True)
                for i in ids if i in by_id
            )
            for batch_id, ids in waiting.items()
        }

        if to_send:
            report = preflight(
                [_estimate(provider.model_spec, to_send, est_output_tokens, batched=True)],
                cap_usd=cap,
            )
            if ledger is not None:
                ledger.check_before(report.with_contingency_usd)
        result.model_digest = provider.model_digest()

        done = 0
        try:
            for start in range(0, len(to_send), chunk_size):
                chunk = to_send[start:start + chunk_size]
                projected = sum(
                    _project(provider.model_spec, r, est_output_tokens, batched=True)
                    for r in chunk
                )
                try:
                    # The chunks already in flight have not been metered yet, so the check
                    # covers them too: what is at risk, not only what has been spent.
                    meter.check_before(sum(at_risk.values()) + projected)
                except BudgetExceeded as exc:
                    result.stopped_early = str(exc)
                    break
                batch_id = provider.submit_batch(chunk)
                append_jsonl(run_dir / BATCHES, {
                    "batch_id": batch_id,
                    "model_spec": provider.model_spec,
                    "submitted_utc": utc_now(),
                    "n_requests": len(chunk),
                    "observation_ids": [r.observation_id for r in chunk],
                })
                result.batches_submitted += 1
                waiting[batch_id] = [r.observation_id for r in chunk]
                at_risk[batch_id] = projected

            n_waiting = sum(len(ids) for ids in waiting.values())
            while waiting:
                for batch_id in [b for b in waiting if provider.batch_status(b) == "ended"]:
                    for custom_id, kind, payload in provider.batch_results(batch_id):
                        if custom_id in store:
                            continue
                        done += 1
                        request = by_id.get(custom_id)
                        if request is None:
                            # Paid for under an earlier grid; without its request the response
                            # cannot be rebuilt, so the fact is logged rather than lost.
                            append_jsonl(run_dir / FAILURES, {
                                "observation_id": custom_id,
                                "model_requested": provider.model_spec,
                                "cell": {},
                                "error": f"batch {batch_id} answered a request this grid does "
                                         "not build; the case or the registry has changed since "
                                         "it was submitted",
                                "attempts": 1,
                                "timestamp_utc": utc_now(),
                            })
                            result.failed_ids.append(custom_id)
                        elif kind == "succeeded":
                            resp = provider.build_response(request, payload, batched=True)
                            resp.cost_usd = call_cost(
                                provider.model_spec,
                                input_tokens=resp.prompt_tokens,
                                output_tokens=resp.completion_tokens,
                                cached_input_tokens=resp.cached_input_tokens,
                                batched=True,
                            )
                            meter.record(resp.cost_usd)
                            resp.cbaf_version = __version__
                            resp.git_sha = git_sha()
                            store.append(resp)
                            result.collected += 1
                        else:
                            append_jsonl(run_dir / FAILURES, {
                                "observation_id": custom_id,
                                "model_requested": request.model_spec,
                                "cell": dict(request.cell),
                                "error": f"batch result {kind}: {payload}",
                                "attempts": 1,
                                "timestamp_utc": utc_now(),
                            })
                            result.failed_ids.append(custom_id)
                        if progress:
                            progress(done, n_waiting)
                    append_jsonl(run_dir / BATCHES, {
                        "batch_id": batch_id,
                        "model_spec": provider.model_spec,
                        "fetched_utc": utc_now(),
                    })
                    del waiting[batch_id]
                    at_risk.pop(batch_id, None)
                if waiting:
                    time.sleep(poll_s)
        except BaseException as exc:
            result.stopped_early = f"interrupted by {type(exc).__name__}"
            raise
        finally:
            result.cost_usd = meter.spent_usd
            result.finished_utc = utc_now()
            append_jsonl(run_dir / COLLECTIONS, result.record())
            if ledger is not None and (result.collected or result.failed):
                ledger.record(
                    model_spec=provider.model_spec, run_dir=str(run_dir),
                    cost_usd=result.cost_usd, calls=result.collected,
                    started_utc=result.started_utc, finished_utc=result.finished_utc,
                )

    return result


def clashing(
    requests: Iterable[LLMRequest], stored: Mapping[str, tuple[Any, ...]]
) -> list[LLMRequest]:
    """Requests not yet stored whose combination already has a stored answer."""
    answered = set(stored.values())
    return [
        r for r in requests
        if r.observation_id not in stored and cell_key(r.model_spec, r.cell) in answered
    ]


def _with_retry(
    provider: Provider, request: LLMRequest, max_attempts: int, backoff_s: float
) -> tuple[LLMResponse, int]:
    """Retry transient failures with exponential backoff."""
    attempt = 1
    resp = provider.complete(request, attempt=attempt)
    while resp.error and attempt < max_attempts:
        time.sleep(backoff_s * (2 ** (attempt - 1)))
        attempt += 1
        resp = provider.complete(request, attempt=attempt)
    return resp, attempt


def projected_usd(
    model_spec: str, requests: list[LLMRequest], *, est_output_tokens: int = 400
) -> float:
    """What `collect` projects a billed collection of these requests to cost, with the contingency
    it adds, so a page can show the figure the cap is checked against.
    """
    if not requests or is_free(model_spec):
        return 0.0
    estimate = _estimate(model_spec, requests, est_output_tokens)
    return BudgetReport([estimate], cap_usd=0.0).with_contingency_usd


def _input_tokens(request: LLMRequest) -> int:
    """Input tokens approximated at four characters each."""
    return (len(request.prompt) + len(request.system)) // 4


def _project(
    model_spec: str, request: LLMRequest, est_output_tokens: int, *, batched: bool = False
) -> float:
    """Rough pre-call cost, used only to decide whether to issue the call."""
    return call_cost(model_spec, input_tokens=_input_tokens(request),
                     output_tokens=est_output_tokens, batched=batched)


def _estimate(
    model_spec: str, pending: list[LLMRequest], est_output_tokens: int, *, batched: bool = False
) -> Estimate:
    """The same projection as `_project`, summed over every pending request."""
    mean_input = math.ceil(sum(_input_tokens(r) for r in pending) / len(pending))
    return estimate_arm(model_spec, n_calls=len(pending), input_tokens=mean_input,
                        output_tokens=est_output_tokens, batched=batched)
