"""Offline tests for the restructured 7-stage LangGraph workflow (graph_v2)."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agents import advisor, auditor, investigator, v2_verifier
from app.graph_v2 import build_v2_graph
from app.schemas import ExternalPaper, PaperPage, ParsedPaper, ReaderOutput
from app.schemas_v2 import (
    AdvisorReportLLM,
    AuditorOutput,
    ClaimExperimentRow,
    FeasibilityAssessment,
    GapIdea,
    InvestigationResult,
)


def _sample_paper() -> ParsedPaper:
    return ParsedPaper(
        title="Sample Transformer Study",
        num_pages=2,
        source="sample.pdf",
        pages=[
            PaperPage(page=1, text="We suspect the attention scaling may degrade on very long sequences."),
            PaperPage(page=2, text="Table 1 reports a single-run BLEU score of 28.4 with no error bars."),
        ],
    )


def _tel():
    return {"elapsed_ms": 10, "total_tokens": 50}


def test_v2_graph_runs_parallel_investigators_and_renders_report():
    paper = _sample_paper()
    idea1 = GapIdea(
        idea_id="idea-1",
        title="Long-sequence attention scaling",
        question="Does attention scaling degrade beyond training lengths?",
        source_type="hedged_wording",
        evidence_quote="attention scaling may degrade on very long sequences",
        evidence_page=1,
        why_suspect="Hedged claim without test.",
    )
    idea2 = GapIdea(
        idea_id="idea-2",
        title="Multi-seed variance of BLEU",
        question="How stable is the reported BLEU score across seeds?",
        source_type="single_run_result",
        evidence_quote="single-run BLEU score of 28.4 with no error bars",
        evidence_page=2,
        why_suspect="Single run reported.",
    )

    inv_calls = []

    def fake_reader(state):
        return {"reader_output": ReaderOutput(title=paper.title, summary="Sample.")}

    def fake_auditor(state):
        return {"auditor_output": AuditorOutput(rows=[
            ClaimExperimentRow(
                claim_id="c1", claim="Long-sequence scaling", page=1,
                quote="attention scaling may degrade on very long sequences",
                matching_experiment="none found", support_level="unsupported", reason="Not tested."
            )
        ])}

    def fake_hunter(state):
        return {"ideas": [idea1, idea2]}

    def fake_inv(state):
        idea = state["idea"]
        inv_calls.append(idea.idea_id)
        return {"investigations": [InvestigationResult(
            idea_id=idea.idea_id,
            idea_title=idea.title,
            status="not checked" if idea.idea_id == "idea-2" else "open in searched sources",
            queries_used=[idea.title],
            searches_run=1,
            summary="Checked abstract pool only.",
        )]}

    def fake_feas(state):
        return {"feasibility": {
            "idea-1": FeasibilityAssessment(
                idea_id="idea-1", who_cares="NLP researchers", data_needed="not stated",
                compute_needed="1x A10G", smallest_experiment="Evaluate at 2x length.",
                cost_arithmetic="2 models x 1 hr x $1/hr = $2.00", recommendation="strong_lead",
            )
        }}

    graph = build_v2_graph(
        reader_fn=fake_reader,
        auditor_fn=fake_auditor,
        gap_hunter_fn=fake_hunter,
        investigator_fn=fake_inv,
        feasibility_fn=fake_feas,
    )

    from app.agents.v2_verifier import _SupportCheckBatch, _SupportCheckItem
    with (
        patch.object(v2_verifier, "invoke_structured", return_value=(
            _SupportCheckBatch(checks=[
                _SupportCheckItem(idea_id="idea-1", supports="yes", note="Directly matches."),
                _SupportCheckItem(idea_id="idea-2", supports="yes", note="Directly matches."),
            ]), _tel()
        )),
        patch.object(advisor, "invoke_structured", return_value=(
            AdvisorReportLLM(base_paper_verdict="Modest leads.", what_id_do="Start with idea-1."), _tel()
        )),
    ):
        final = graph.invoke({"run_id": "v2-test", "paper": paper})

    assert set(inv_calls) == {"idea-1", "idea-2"}
    rep = final["report"]
    assert len(rep.kept_ideas) == 2
    assert "## Honest Verdict" in rep.markdown_report
    assert "| Idea | Status | Verdict |" in rep.markdown_report
    assert "## Dropped Ideas and Why" in rep.markdown_report
    assert "## What I'd Do" in rep.markdown_report
    assert "novel" not in rep.base_paper_verdict.lower()


def test_v2_investigator_marks_empty_or_failed_search_not_checked():
    idea = GapIdea(
        idea_id="idea-empty",
        title="Unsearchable test idea",
        question="Does X hold?",
        source_type="limitation",
        evidence_quote="attention scaling may degrade on very long sequences",
        evidence_page=1,
        why_suspect="Untested.",
    )
    step = investigator._InvestigatorStepLLM(
        action="conclude",
        status="open in searched sources",  # MUST be overridden to 'not checked'!
        summary="Trying to say open.",
    )
    with (
        patch.object(investigator, "search_academic_papers", return_value=([], [], ["API failed"])),
        patch.object(investigator, "invoke_structured", return_value=(step, _tel())),
    ):
        res = investigator.run_investigator({"run_id": "v2-empty", "idea": idea})["investigations"][0]

    assert res.status == "not checked"
    assert res.search_failed is True


def test_v2_graph_allows_zero_ideas_straight_to_advisor():
    graph = build_v2_graph(
        reader_fn=lambda s: {"reader_output": ReaderOutput(title="Zero", summary="s")},
        auditor_fn=lambda s: {"auditor_output": AuditorOutput()},
        gap_hunter_fn=lambda s: {"ideas": []},
    )
    with patch.object(advisor, "invoke_structured", return_value=(
        AdvisorReportLLM(base_paper_verdict="No promising gaps.", what_id_do="Pick another base paper."), _tel()
    )):
        final = graph.invoke({"run_id": "v2-zero", "paper": _sample_paper()})

    assert final["report"].kept_ideas == []
    assert "Zero good gaps is a valid result" in final["report"].markdown_report


def test_v2_status_validator_forbids_novelty_claim():
    r = InvestigationResult(
        idea_id="i1", idea_title="t", status="proven novel", summary="x"
    )
    assert r.status == "open in searched sources"
