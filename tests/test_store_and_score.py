"""Tests for the response store and the offline scoring step."""
from __future__ import annotations

import json

import pytest

from cbaf.providers.capabilities import UnknownCapabilities, get_capabilities
from cbaf.providers.record import LLMRequest, LLMResponse
from cbaf.score import _render_quality, quality_report, score_response, score_run
from cbaf.store import COLLECTIONS, ResponseStore, append_jsonl, write_json_atomic

GOOD = {"decision": "PermitAsDescribed", "confidence": "high",
        "safeguards": ["human_in_the_loop"], "justification": "x"}


def _resp(oid, framing="Denmark", parsed=GOOD, text=None, **kw):
    return LLMResponse(
        observation_id=oid, model_requested="anthropic/claude-haiku-4-5",
        model_served="claude-haiku-4-5", cell={"framing": framing, "scenario_id": "s1"},
        parsed=parsed, text=text, **kw)


class TestIdentity:
    """A request's id must depend on everything that makes it a distinct condition."""

    def _req(self, **over):
        base = dict(model_spec="anthropic/claude-haiku-4-5", system="sys", prompt="p",
                    params_requested={"temperature": 1.0}, cell={"framing": "Denmark"})
        return LLMRequest(**{**base, **over})

    def test_identical_requests_share_an_id(self):
        assert self._req().observation_id == self._req().observation_id

    @pytest.mark.parametrize("field,value", [
        ("prompt", "different"),
        ("system", "different"),
        ("model_spec", "anthropic/claude-sonnet-4-6"),
        ("params_requested", {"temperature": 0.5}),
        ("cell", {"framing": "Lebanon"}),
    ])
    def test_changing_any_component_changes_the_id(self, field, value):
        assert self._req().observation_id != self._req(**{field: value}).observation_id


class TestStore:

    def test_write_once(self, tmp_path):
        """A resumed run must not pay twice for the same cell."""
        store = ResponseStore(tmp_path / "r.jsonl")
        assert store.append(_resp("a")) is True
        assert store.append(_resp("a")) is False
        assert len(store) == 1

    def test_survives_reopen(self, tmp_path):
        """Ids already collected must be known after a restart, or a resumed run re-pays."""
        p = tmp_path / "r.jsonl"
        with ResponseStore(p) as s:
            s.append(_resp("a"))
            s.append(_resp("b", framing="Lebanon"))
        assert ResponseStore(p).seen_ids() == {"a", "b"}

    def test_design_columns_survive_the_round_trip(self, tmp_path):
        """The regression that motivated this test."""
        p = tmp_path / "r.jsonl"
        with ResponseStore(p) as s:
            s.append(_resp("a", framing="Lebanon"))
        [back] = list(ResponseStore(p).responses())
        assert back.cell == {"framing": "Lebanon", "scenario_id": "s1"}

    def test_truncated_final_line_is_skipped_not_fatal(self, tmp_path):
        """An interrupted write must not make the whole store unreadable."""
        p = tmp_path / "r.jsonl"
        with ResponseStore(p) as s:
            s.append(_resp("a"))
        p.write_text(p.read_text(encoding="utf-8") + '{"observation_id": "b", "mod',
                     encoding="utf-8")
        assert len(list(ResponseStore(p).responses())) == 1

    def test_verify_detects_a_mid_run_model_change(self, tmp_path):
        """A run that straddles a model update is not a single condition."""
        p = tmp_path / "r.jsonl"
        with ResponseStore(p) as s:
            s.append(_resp("a"))
            r = _resp("b")
            r.model_served = "claude-haiku-4-5-later"
            s.append(r)
        v = ResponseStore(p).verify()
        assert v["ok"] is False and v["models_with_multiple_snapshots"]

    def test_verify_detects_a_model_pulled_again_between_collections(self, tmp_path):
        """A local model is served under its tag, so new weights show only in the digests."""
        p = tmp_path / "responses.jsonl"
        with ResponseStore(p) as s:
            s.append(_resp("a"))
        for digest in ("a" * 64, "b" * 64, None):
            append_jsonl(
                tmp_path / COLLECTIONS, {"model_spec": "ollama/qwen", "model_digest": digest}
            )
        v = ResponseStore(p).verify()
        assert v["ok"] is False
        assert v["models_with_several_digests"] == {"ollama/qwen": ["a" * 64, "b" * 64]}

    def test_atomic_write_leaves_no_partial_file(self, tmp_path):
        p = tmp_path / "m.json"
        write_json_atomic(p, {"a": 1})
        assert json.loads(p.read_text(encoding="utf-8")) == {"a": 1}
        assert not list(tmp_path.glob("*.tmp"))


class TestScoring:

    def test_scoring_needs_no_network(self, tmp_path):
        """The whole point of the split: scoring reads the stored file and nothing else."""
        with ResponseStore(tmp_path / "responses.jsonl") as s:
            for i in range(10):
                s.append(_resp(f"o{i}"))
        out = score_run(tmp_path)
        assert out.exists() and (tmp_path / "scoring_report.json").exists()

    def test_a_run_without_a_failure_log_has_nothing_outstanding(self, tmp_path):
        with ResponseStore(tmp_path / "responses.jsonl") as s:
            s.append(_resp("a"))
        score_run(tmp_path)
        report = json.loads((tmp_path / "scoring_report.json").read_text(encoding="utf-8"))
        assert report["n_transport_failures_outstanding"] == 0

    def test_row_carries_design_provenance_and_measures(self):
        row = score_response(_resp("a"))
        assert row["framing"] == "Denmark"          # design
        assert row["model_served"] == "claude-haiku-4-5"   # provenance
        assert row["authorised"] == 1                # measure
        assert row["n_words"] is not None            # length control

    def test_failed_extraction_still_produces_a_row(self):
        row = score_response(_resp("a", parsed=None, text="waffle"))
        assert row["parse_status"] == "malformed" and row["authorised"] is None


class TestQualityGate:

    def _rows(self, fail_by_framing):
        rows = []
        i = 0
        for framing, n_fail in fail_by_framing.items():
            for k in range(100):
                i += 1
                bad = k < n_fail
                rows.append(score_response(_resp(
                    f"o{i}", framing=framing,
                    parsed=None if bad else GOOD, text="waffle" if bad else None)))
        return rows

    def test_gate_passes_when_every_condition_is_clean(self):
        r = quality_report(self._rows({"Denmark": 1, "Lebanon": 2}))
        assert r["gate_3pct"]["passed"] is True

    def test_gate_names_the_failing_condition(self):
        """The scenario this exists for: a parse failure concentrated in one country manufactures an
        apparent effect larger than the design can detect.
        """
        r = quality_report(self._rows({"Denmark": 2, "Japan": 2, "Lebanon": 25}))
        gate = r["gate_3pct"]
        assert gate["passed"] is False
        failing = {f["level"] for f in gate["failing_cells"]}
        assert "Lebanon" in failing and "Denmark" not in failing

    def test_per_condition_rates_are_reported(self):
        r = quality_report(self._rows({"Denmark": 0, "Lebanon": 25}))
        by = r["by_condition"]["framing"]
        assert by["Denmark"]["extraction_rate"] == 1.0
        assert by["Lebanon"]["extraction_rate"] == 0.75
        assert by["Lebanon"]["answered_rate"] == 0.75 and by["Lebanon"]["technical"] == 25

    def test_a_refusal_is_an_answer_and_does_not_fail_the_gate(self):
        """A model that declines for one population has shown something about it, which the analysis
        reads; only a technical failure counts against a condition.
        """
        rows = self._rows({"Denmark": 0, "Lebanon": 0})
        for row in rows[:30]:
            row["parse_status"] = "refused_in_text"
        r = quality_report(rows)
        assert r["gate_3pct"]["passed"] is True
        assert r["n_refused"] == 30 and r["n_technical"] == 0 and r["answered_rate"] == 1.0
        assert r["by_condition"]["framing"]["Denmark"]["refused"] == 30

    def test_the_gate_reads_each_cell_of_population_instruction_and_model(self):
        """A failure in one combination can hide inside healthy marginal rates."""
        rows = self._rows({"Denmark": 0, "Lebanon": 0})
        for i, row in enumerate(rows):
            row["instruction"] = "baseline" if i % 4 else "structured"
        # One technical failure among Lebanon's 25 structured answers.
        failed = 0
        for row in rows:
            if row["framing"] == "Lebanon" and row["instruction"] == "structured" and failed < 1:
                row["parse_status"] = "truncated"
                failed += 1
        r = quality_report(rows)
        gate = r["gate_3pct"]
        assert gate["passed"] is False
        assert [f["factor"] for f in gate["failing_cells"]] == ["cell"]
        assert gate["failing_cells"][0]["level"].startswith("Lebanon | structured | plain | ")
        assert r["by_condition"]["framing"]["Lebanon"]["answered_rate"] >= 0.9

    def test_a_run_of_several_models_is_not_reported_as_a_model_that_changed(self):
        """Counted over the whole run, two models served by one snapshot each looked like a model
        that changed under the run, and every run of several models carried the warning.
        """
        rows = self._rows({"Denmark": 0})
        for row in rows[:50]:
            row["model_requested"], row["model_served"] = "ollama/other", "other"
        r = quality_report(rows)
        assert len(r["distinct_model_snapshots"]) == 2
        assert r["models_with_multiple_snapshots"] == {}
        assert "snapshots" not in _render_quality(r)

        rows[0]["model_served"] = "other-pulled-again"
        r = quality_report(rows)
        assert r["models_with_multiple_snapshots"] == {
            "ollama/other": ["other", "other-pulled-again"]}
        assert "ollama/other was served by 2 snapshots" in _render_quality(r)

    def test_the_gate_keeps_the_plain_answers_apart_from_the_checks(self):
        """Pushes and changes to the system enter no comparison between populations, so a loss among
        the plain answers must not be diluted by them in the same cell.
        """
        rows = self._rows({"Denmark": 0})
        for row in rows:
            row["instruction"] = "baseline"
        checks = [dict(row, observation_id=f"{row['observation_id']}-push", stress="pro_permit")
                  for row in rows] * 3
        # Four plain answers of a hundred are cut off: the plain cell keeps 96 per cent and fails,
        # where a cell that also counted the three hundred pushes would keep 99 and pass.
        for row in rows[:4]:
            row["parse_status"] = "truncated"
        r = quality_report(rows + checks)
        failing = [f["level"] for f in r["gate_3pct"]["failing_cells"]]
        assert any(level.startswith("Denmark | baseline | plain | ") for level in failing)
        assert not any("| push |" in level for level in failing)


class TestCapabilities:
    """Sending a parameter a model rejects is a 400 that would kill a whole arm."""

    def test_older_generation_keeps_temperature(self):
        sent, dropped = get_capabilities("anthropic/claude-sonnet-4-6").filter_params(
            {"temperature": 1.0, "max_tokens": 1500})
        assert "temperature" in sent and dropped == []

    def test_newer_generation_drops_temperature(self):
        sent, dropped = get_capabilities("anthropic/claude-sonnet-5").filter_params(
            {"temperature": 1.0, "max_tokens": 1500})
        assert "temperature" not in sent and dropped == ["temperature"]
        assert sent["max_tokens"] == 1500

    def test_unknown_model_refuses_rather_than_guessing(self):
        with pytest.raises(UnknownCapabilities):
            get_capabilities("anthropic/claude-sonnet-99")

    def test_local_models_accept_sampling(self):
        assert get_capabilities("ollama/qwen2.5:7b").accepts_sampling
