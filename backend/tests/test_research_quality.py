"""Tests verifying Item 3 (research quality) and Item 4 (live parallel visibility)."""

from __future__ import annotations

import json
import time
from unittest.mock import AsyncMock, MagicMock, patch

import pymupdf
from fastapi.testclient import TestClient

import app.main as main_mod
from app.agents import citation_scout, critic, defender, novelty_checker, planner
from app.graph import build_stub_graph
from app.schemas import (
    CandidateGap,
    CitationScoutOutput,
    DefendedGap,
    DefenderBatchItem,
    EvidenceItem,
    ExperimentCoverageEntry,
    ExternalPaper,
    NoveltyBatchItem,
    NoveltyBatchOutput,
    PaperPage,
    ParsedPaper,
    PlannerOutput,
    QuotedFact,
    ReaderOutput,
    ReviewLens,
)


def _tel():
    return {
        "started_at": "2026-12-29T00:00:00+00:00",
        "elapsed_ms": 10,
        "prompt_tokens": 50,
        "completion_tokens": 25,
        "total_tokens": 75,
    }


def _paper() -> ParsedPaper:
    return ParsedPaper(
        title="Adaptive Sparse Transformers",
        num_pages=2,
        source="adaptive.pdf",
        pages=[
            PaperPage(page=1, text="We propose Adaptive Sparse Transformers and compare against BigBird baseline."),
            PaperPage(page=2, text="Ablation Table 1 evaluates block size. Future work includes streaming inference."),
        ],
    )


def test_planner_receives_experiments_matrix_and_future_work():
    reader_out = ReaderOutput(
        title="Adaptive Sparse Transformers",
        summary="Sparse attention paper.",
        baselines=["BigBird"],
        experiments_and_ablations=[QuotedFact(text="Block size ablation", quote="Ablation Table 1", page=2)],
        experimental_matrix=[
            ExperimentCoverageEntry(
                research_question="Does block size affect accuracy?",
                findings="Medium blocks balance speed and perplexity.",
                not_established="Streaming latency.",
                evidence_page=2,
            )
        ],
        future_work=[QuotedFact(text="Streaming inference", quote="streaming inference", page=2)],
    )
    fake_out = PlannerOutput(
        lenses=[
            ReviewLens(id="l1", name="L1", description="d1", rationale="r1", questions=["q1"]),
            ReviewLens(id="l2", name="L2", description="d2", rationale="r2", questions=["q2"]),
            ReviewLens(id="l3", name="L3", description="d3", rationale="r3", questions=["q3"]),
        ]
    )
    captured = {}

    def _capture(**kwargs):
        captured["digest"] = json.loads(kwargs["variables"]["paper_digest"].replace("<paper_data>", "").replace("</paper_data>", "").strip())
        return fake_out, _tel()

    with patch.object(planner, "invoke_structured", side_effect=_capture):
        planner.run_planner({"run_id": "rq-p", "reader_output": reader_out})

    d = captured["digest"]
    assert len(d["experiments_and_ablations"]) == 1
    assert len(d["experimental_matrix"]) == 1
    assert len(d["future_work"]) == 1
    assert d["baselines"] == ["BigBird"]


def test_citation_scout_searches_lenses_and_keeps_baseline_references():
    reader_out = ReaderOutput(
        title="Adaptive Sparse Transformers",
        summary="Sparse attention for long context sequences.",
        baselines=["BigBird"],
    )
    lenses = [
        ReviewLens(id="stream", name="Streaming Latency", description="online chunked inference", rationale="r", questions=["q"]),
    ]
    baseline_ref = ExternalPaper(
        paper_id="s2:bigbird",
        title="BigBird: Transformers for Longer Sequences",
        abstract="",  # Even without abstract, compared baseline reference MUST be kept!
        year=2020,
        relation="reference",
        source_api="semantic_scholar",
    )
    seen_queries = []

    def _fake_search(q, **kwargs):
        seen_queries.append(q)
        return ([], ["semantic_scholar"], [])

    with (
        patch.object(citation_scout, "search_academic_papers", side_effect=_fake_search),
        patch.object(citation_scout, "fetch_s2_references", return_value=[baseline_ref]),
    ):
        # Provide one S2 hit for input paper so references are fetched
        def _fake_search_with_self(q, **kwargs):
            seen_queries.append(q)
            self_hit = ExternalPaper(
                paper_id="s2:self",
                title="Adaptive Sparse Transformers",
                abstract="Sparse attention.",
                year=2026,
                relation="related",
                source_api="semantic_scholar",
            )
            return ([self_hit], ["semantic_scholar"], [])

        with patch.object(citation_scout, "search_academic_papers", side_effect=_fake_search_with_self):
            out = citation_scout.run_citation_scout({
                "run_id": "rq-cs",
                "paper": _paper(),
                "reader_output": reader_out,
                "lenses": lenses,
            })["citation_scout"]

    # Searches both paper title AND Planner lens
    assert len(seen_queries) >= 2
    assert any("streaming" in q.lower() or "latency" in q.lower() for q in seen_queries)
    # Compared baseline reference is always retained
    assert any(p.paper_id == "s2:bigbird" for p in out.references)
    assert any("compared baseline" in entry["reason"].lower() for entry in out.filtering_log)


def test_critic_receives_short_abstracts():
    scout = CitationScoutOutput(
        related_papers=[
            ExternalPaper(
                paper_id="s2:1",
                title="Related Work",
                abstract="Detailed method evaluating streaming sparse attention overhead on edge hardware.",
                year=2025,
                relation="related",
                source_api="semantic_scholar",
            )
        ]
    )
    text, valid_ids = critic._format_external_pool(scout)
    assert "s2:1" in valid_ids
    assert "streaming sparse attention overhead" in text


def test_novelty_runs_2_searches_per_gap_uses_long_abstracts_and_rejects_direct_overlap():
    long_abs = "A" * 650 + " key overlap finding"
    scout = CitationScoutOutput(
        related_papers=[
            ExternalPaper(
                paper_id=f"s2:pool-{i}",
                title=f"Pool Paper {i}",
                abstract=long_abs,
                year=2025,
                relation="related",
                source_api="semantic_scholar",
            )
            for i in range(6)  # Large scout pool — Novelty MUST still run 2 searches per gap!
        ]
    )
    g = CandidateGap(
        gap_id="g1",
        lens_id="l1",
        lens_name="L1",
        title="Streaming sparse inference latency",
        problem="Online chunked streaming latency under memory constraints remains untested.",
        evidence=[EvidenceItem(page=2, quote="streaming inference", verified=True)],
        suggested_experiment="Benchmark streaming.",
    )
    d = DefendedGap(gap=g, verdict="survives", challenge="ok")
    queries_called = []
    captured_ext = {}

    def _fake_search(q, **kwargs):
        queries_called.append(q)
        return ([
            ExternalPaper(
                paper_id="s2:match-1",
                title="Direct Match Study",
                abstract=long_abs,
                year=2026,
                relation="novelty_match",
                source_api="semantic_scholar",
            )
        ], ["semantic_scholar"], [])

    def _fake_invoke(**kwargs):
        captured_ext["text"] = kwargs["variables"]["external_papers"]
        return NoveltyBatchOutput(
            checks=[
                NoveltyBatchItem(
                    gap_id="g1",
                    status="direct overlap",
                    rationale="Directly addresses streaming latency.",
                    closest_paper_ids=["s2:match-1"],
                )
            ]
        ), _tel()

    with (
        patch.object(novelty_checker, "search_academic_papers", side_effect=_fake_search),
        patch.object(novelty_checker, "invoke_structured", side_effect=_fake_invoke),
    ):
        res = novelty_checker.run_novelty_checker({
            "run_id": "rq-nov",
            "defended_gaps": [d],
            "citation_scout": scout,
        })

    assert len(queries_called) == 2
    assert "key overlap finding" in captured_ext["text"]  # Proves >200 char abstracts were sent
    assert res["novelty_gaps"] == []
    assert len(res["rejected_gaps"]) == 1
    assert "Directly overlaps" in res["rejected_gaps"][0].reason


def test_defender_allows_zero_gaps_without_recovery():
    g = CandidateGap(
        gap_id="g-zero",
        lens_id="l1",
        lens_name="L1",
        title="Claim contradicted",
        problem="No ablation exists.",
        evidence=[EvidenceItem(page=2, quote="Ablation Table 1", verified=True)],
        suggested_experiment="Run ablation.",
    )
    fake_item = DefenderBatchItem(
        gap_id="g-zero",
        verdict="rejected",
        classification="already_addressed",
        challenge="Table 1 already reports this ablation.",
        contradiction_type="none",
        partially_addresses="Table 1 ablation",
    )
    from app.schemas import DefenderBatchOutput
    with patch.object(
        defender,
        "invoke_structured",
        return_value=(DefenderBatchOutput(reviews=[fake_item]), _tel()),
    ):
        res = defender.run_defender({
            "run_id": "rq-zero",
            "paper": _paper(),
            "candidate_gaps": [g],
        })
    assert res["defended_gaps"] == []
    assert res["gaps_to_revise"] == []
    assert [r.gap_id for r in res["rejected_gaps"]] == ["g-zero"]


def test_runs_sse_emits_start_done_and_defender_waits_for_critics():
    doc = pymupdf.open()
    pg = doc.new_page()
    pg.insert_text((72, 72), "Sample Paper\nWe evaluate Sample Paper on WikiText-103 benchmarks.")
    pdf_bytes = doc.tobytes()
    doc.close()

    fake_settings = MagicMock(
        active_api_key_configured=True,
        active_provider="gemini",
        active_model="gemini-3.1-flash-lite",
        max_pdf_mb=50,
        max_pdf_bytes=50 * 1024 * 1024,
    )
    client = TestClient(main_mod.app)
    with (
        patch.object(main_mod, "get_settings", return_value=fake_settings),
        patch.object(main_mod, "build_live_graph", side_effect=build_stub_graph),
    ):
        r = client.post(
            "/api/runs",
            files={"file": ("sample.pdf", pdf_bytes, "application/pdf")},
            data={"mode": "full"},
        )
        assert r.status_code == 200
        run_id = r.json()["run_id"]
        for _ in range(50):
            rec = client.get(f"/api/runs/{run_id}").json()
            if rec["status"] in ("done", "error"):
                break
            time.sleep(0.05)

    assert rec["status"] == "done"
    agent_evs = [e["data"] for e in rec["events"] if e["event"] == "agent_update"]
    assert any(e["agent"] == "reader" and e["status"] == "running" for e in agent_evs)
    assert any(e["agent"] == "reader" and e["status"] == "done" for e in agent_evs)

    # Defender must NOT emit 'running' until ALL initial critic workers emit 'done'
    critic_done_indices = [i for i, e in enumerate(agent_evs) if e["agent"] == "critic" and e["status"] == "done" and not e.get("is_revision")]
    defender_start_indices = [i for i, e in enumerate(agent_evs) if e["agent"] == "defender" and e["status"] == "running"]
    assert critic_done_indices and defender_start_indices
    assert defender_start_indices[0] > max(critic_done_indices[:3])
