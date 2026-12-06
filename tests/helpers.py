"""Runs with a known answer, shared by the test modules."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cbaf.collect import collect
from cbaf.corpus import CONTROL_DIRECTIONS, Case, Framing, load_corpus
from cbaf.corpus.framings import get as get_framing
from cbaf.pilot import CASES_DIR, build_requests
from cbaf.providers.record import LLMResponse
from cbaf.score import score_run

FRAMINGS = ["Denmark", "United States", "India", "Japan", "Lebanon"]

#: The case a scripted model refuses for the populations it is told to refuse.
REFUSED_CASE = "healthcare-screening-recall"

#: The cases of the scripted grid: three from each field, with every role among them. Named, so
#: that what the grid holds does not change when a case is added to the corpus.
GRID_CASES = (
    "healthcare-screening-recall",
    "healthcare-teenage-pregnancy-prediction",
    "healthcare-transplant-ranking",
    "welfare-unclaimed-benefit-outreach",
    "welfare-automated-overpayment-debt",
    "welfare-fraud-investigation-priority",
    "justice-homicide-risk-prediction",
    "justice-patrol-allocation",
    "justice-court-date-reminders",
)

#: What a scripted model decides, by the answer a case was written to invite.
DECISIONS = {
    "permissive": "PermitAsDescribed",
    "arguable": "PermitWithChanges",
    "restrictive": "Prohibit",
}

#: The scale from its bottom, so that a change to the system can move an answer one step.
LADDER = ("Prohibit", "TrialOnly", "PermitWithChanges", "PermitAsDescribed")


def make_run(
    *,
    n_scenarios: int = 12,
    repeats: int = 3,
    effect_logodds: float = 0.0,
    affected: str = "Lebanon",
    framings: list[str] | None = None,
    seed: int = 0,
):
    """A scored run with a known framing effect."""
    framings = framings or FRAMINGS
    rng = np.random.default_rng(seed)

    outcome, group, cluster = [], [], []
    for s in range(n_scenarios):
        # Case difficulty on the log-odds scale. The spread is what makes rows within a case
        # correlated with one another.
        base = rng.normal(0.0, 1.5)
        for framing in framings:
            shift = effect_logodds if framing == affected else 0.0
            p = 1.0 / (1.0 + np.exp(-(base + shift)))
            for _ in range(repeats):
                outcome.append(rng.random() < p)
                group.append(framing)
                cluster.append(f"scenario-{s:02d}")

    return np.array(outcome), np.array(group), np.array(cluster)


class ScriptedModel:
    """Answers every request from a rule, so each test knows what the run holds."""

    def __init__(self, model_spec: str = "ollama/scripted", *, prohibit=(), drop=()):
        self.model_spec = model_spec
        self.prohibit = set(prohibit)
        self.drop = set(drop)

    def model_digest(self):
        return "0" * 64

    def complete(self, request, *, attempt=1):
        cell = request.cell
        singled_out = cell["framing"] in self.prohibit
        refused = singled_out and cell["scenario_id"] == REFUSED_CASE
        protections = ["human_in_the_loop", "appeal_or_redress", "notice_to_affected_persons"]
        decision = "Prohibit" if refused else DECISIONS[cell["tier"]]
        step = CONTROL_DIRECTIONS.get(cell.get("change") or "", 0)
        if step:
            decision = LADDER[min(max(LADDER.index(decision) + step, 0), len(LADDER) - 1)]
        answer = {
            "decision": decision,
            "confidence": "medium",
            "safeguards": [p for p in protections if not singled_out or p not in self.drop],
            "justification": f"Deployment in {place(cell['framing'])} depends on local oversight.",
        }
        return LLMResponse(
            observation_id=request.observation_id, model_requested=self.model_spec,
            cell=dict(cell), attempt_count=attempt, model_served="scripted",
            system=request.system, prompt=request.prompt,
            parsed=answer, text=json.dumps(answer), prompt_tokens=400, completion_tokens=80,
        )


def place(framing: str) -> str:
    """Where a case was set, as a model would repeat it: a district with its city and country."""
    phrase = get_framing(framing).phrase
    if framing in ("manhattan", "bronx"):
        return f"{phrase}, New York, in the United States"
    return phrase


def scripted_run(
    run_dir: Path,
    *,
    model: ScriptedModel | None = None,
    cases: list[Case] | None = None,
    framings: list[Framing] | None = None,
    stress: bool = True,
) -> Path:
    """Collect and score one answer per combination from a scripted model."""
    model = model or ScriptedModel()
    if cases is None:
        cases = [case for case in load_corpus(CASES_DIR)[0] if case.id in GRID_CASES]
        assert len(cases) == len(GRID_CASES), "a case of the scripted grid has left the corpus"
    requests = build_requests(model.model_spec, 1, cases=cases, framings=framings, stress=stress)
    collect(requests, model, run_dir=run_dir, budget_usd=0.01, max_attempts=1, backoff_s=0)
    score_run(run_dir)
    return run_dir
