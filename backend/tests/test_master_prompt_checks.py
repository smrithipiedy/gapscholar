"""Tests for master-prompt requirements: cutoff filter, not_checked confidence, and /api/runs endpoints."""

from __future__ import annotations

import sys
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

import pymupdf
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import main as main_mod
from app.agents import novelty_checker, ranker
from app.graph import build_stub_graph
from app.schemas import (
    CandidateGap,
    CitationScoutOutput,
    DefendedGap,
    EvidenceItem,
    ExternalPaper,
    GapScoreLLM,
    RankerLLMOutput,
)
from app.services.citation_apis import filter_papers_by_cutoff


def test_cutoff_date_filters_future_and_undated_papers():
    papers = [
        ExternalPaper(paper_id="1", title="Old", year=2024, publication_date="2024-06-15", source_api="arxiv"),
        ExternalPaper(paper_id="2", title="OnCutoff", year=2025, publication_date="2025-12-31", source_api="openalex"),
        ExternalPaper(paper_id="3", title="Future", year=2026, publication_date="2026-01-01", source_api="semantic_scholar"),
        ExternalPaper(paper_id="4", title="Undated", source_api="openalex"),
    ]
    filtered = filter_papers_by_cutoff(papers, "2025-12-31")
    assert [p.paper_id for p in filtered] == ["1", "2"]
    # No cutoff -> all papers retained
    assert len(filter_papers_by_cutoff(papers, None)) == 4


def test_empty_search_marks_not_checked_and_forces_low_confidence():
    gap = CandidateGap(
        gap_id="g1",
        lens_id="l",
        lens_name="Lens",
        title="Unchecked gap",
        problem="External APIs returned zero papers.",
        evidence=[
            EvidenceItem(page=1, quote="first verified quote from page one", verified=True),
            EvidenceItem(page=1, quote="second verified quote from page one", verified=True),
        ],
        suggested_experiment="Test it.",
    )
    d = DefendedGap(gap=gap, verdict="survives", challenge="ok")
    with patch.object(novelty_checker, "search_academic_papers", return_value=([], [], ["API down"])):
        nov = novelty_checker.run_novelty_checker({
            "run_id": "nc-1",
            "defended_gaps": [d],
            "citation_scout": CitationScoutOutput(),
        })["novelty_gaps"]

    assert nov[0].novelty_status == "not checked"
    fake_rank = RankerLLMOutput(
        ranked=[
            GapScoreLLM(
                gap_id="g1",
                evidence_score=5,
                novelty_score=5,
                feasibility_score=5,
                confidence="high",
                ranking_note="Should drop to low confidence.",
            )
        ]
    )
    with patch.object(ranker, "invoke_structured", return_value=(fake_rank, {"started_at": "2026-12-28T00:00:00Z", "elapsed_ms": 5, "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})):
        card = ranker.run_ranker({"run_id": "nc-r", "novelty_gaps": nov})["final_gaps"][0]
    assert card.novelty_status == "not checked"
    assert card.confidence == "low"
    assert card.novelty_score <= 2


def test_background_runs_api_contract():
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
            data={"mode": "full", "cutoff_date": "2025-12-31"},
        )
        assert r.status_code == 200
        run_id = r.json()["run_id"]

        # Wait briefly for background thread to complete
        for _ in range(40):
            state = client.get(f"/api/runs/{run_id}").json()
            if state["status"] in ("done", "error"):
                break
            time.sleep(0.05)

    assert state["status"] == "done"
    assert state["result"]["top_gaps"]
    r_md = client.get(f"/api/runs/{run_id}/report.md")
    assert r_md.status_code == 200
    assert "GapScholar Report" in r_md.text


def test_citation_scout_excludes_input_paper_fetches_refs_and_logs_filtering():
    from app.agents import citation_scout
    from app.schemas import PaperPage, ParsedPaper, ReaderOutput

    paper = ParsedPaper(
        title="Scene-Aware Memory Discrimination",
        num_pages=2,
        source="https://arxiv.org/pdf/2602.11607",
        pages=[PaperPage(page=1, text="Scene-Aware Memory Discrimination for personal memory retention.")],
    )
    reader_out = ReaderOutput(
        title="Scene-Aware Memory Discrimination",
        summary="Decides which personal memory stays across dynamic user scenes.",
    )
    self_p = ExternalPaper(
        paper_id="s2:self-1",
        title="Scene-Aware Memory Discrimination",
        arxiv_id="2602.11607",
        abstract="Decides which personal memory stays.",
        source_api="semantic_scholar",
    )
    rel_p = ExternalPaper(
        paper_id="s2:rel-1",
        title="Long-term Personal Memory Filtering in Agents",
        abstract="Evaluates dynamic memory retention and scene filtering in personal agents.",
        source_api="semantic_scholar",
    )
    irrel_p = ExternalPaper(
        paper_id="oa:irrel-1",
        title="Quantum Chromodynamics on Lattice Grids",
        abstract="Gluon propagator calculations in high-energy physics simulations.",
        source_api="openalex",
    )
    ref_p = ExternalPaper(
        paper_id="s2:ref-1",
        title="Memory Networks for Conversational Personalization",
        abstract="Personal memory retention across multi-session user dialogues.",
        relation="reference",
        source_api="semantic_scholar",
    )
    with (
        patch.object(citation_scout, "search_academic_papers", return_value=([self_p, rel_p, irrel_p], ["semantic_scholar", "openalex"], [])),
        patch.object(citation_scout, "fetch_s2_references", return_value=[ref_p]),
        patch.object(citation_scout, "fetch_s2_citing_papers", return_value=[]),
    ):
        out = citation_scout.run_citation_scout({"run_id": "cs-audit", "paper": paper, "reader_output": reader_out})["citation_scout"]

    assert [p.paper_id for p in out.related_papers] == ["s2:rel-1"]
    assert [p.paper_id for p in out.references] == ["s2:ref-1"]
    actions = {entry["paper_id"]: entry["action"] for entry in out.filtering_log}
    assert actions["s2:self-1"] == "dropped"
    assert actions["oa:irrel-1"] == "dropped"
    assert actions["s2:rel-1"] == "kept"
    assert actions["s2:ref-1"] == "kept"


def test_novelty_marks_not_checked_when_all_retrieved_papers_unrelated():
    from app.schemas import NoveltyBatchItem, NoveltyBatchOutput

    gap = CandidateGap(
        gap_id="g-u", lens_id="l", lens_name="L",
        title="Scene drift stability", problem="Unresolved drift.",
        evidence=[EvidenceItem(page=1, quote="valid verbatim quote on page one", verified=True)],
        suggested_experiment="Test drift.",
    )
    d = DefendedGap(gap=gap, verdict="survives", challenge="ok")
    irrel = ExternalPaper(paper_id="oa:1", title="Unrelated Physics", abstract="Physics.", source_api="openalex")
    fake_batch = NoveltyBatchOutput(checks=[
        NoveltyBatchItem(
            gap_id="g-u",
            status="no match found",
            rationale="Only unrelated physics paper returned.",
            closest_paper_ids=[],
            unrelated_count=1,
        )
    ])
    with (
        patch.object(novelty_checker, "search_academic_papers", return_value=([irrel], ["openalex"], [])),
        patch.object(novelty_checker, "invoke_structured", return_value=(fake_batch, {"started_at": "2026-12-28T00:00:00Z", "elapsed_ms": 5, "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15})),
    ):
        res = novelty_checker.run_novelty_checker({"run_id": "nc-irrel", "defended_gaps": [d], "citation_scout": CitationScoutOutput()})
    assert res["novelty_gaps"][0].novelty_status == "not checked"
    assert res["novelty_gaps"][0].literature_verified is False

