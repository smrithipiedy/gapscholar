"""Tests for the GapScholar accuracy & verification pipeline (Steps 1-6 + eval/)."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agents import claim_verifier
from app.schemas import CandidateGap, EvidenceItem, PaperPage, ParsedPaper, QuotedFact, ReaderOutput, TypedClaim
from app.services.evidence_index import (
    build_evidence_index,
    compute_majority_baselines,
    decide_gap_status,
    split_gap_into_typed_claims,
)
from app.services.verifier import sanitize_novelty_label


def _sample_paper() -> ParsedPaper:
    return ParsedPaper(
        title="Memory Discrimination Study",
        num_pages=2,
        source="mem.pdf",
        pages=[
            PaperPage(
                page=1,
                text=(
                    "Abstract: We propose a binary memory filter evaluated on 10,000 items "
                    "with 1,500 memorable positive samples and 8,500 non-memorable negative samples, "
                    "achieving accuracy of 82.4%.\n"
                    "Figure 1: System architecture overview."
                ),
            ),
            PaperPage(
                page=2,
                text=(
                    "Experiments: Table 1 reports clustering runtime of 4.2 seconds. "
                    "Code is available at https://github.com/example/repo."
                ),
            ),
        ],
        figure_captions=[{"page": 1, "label": "Figure 1", "text": "Figure 1: System architecture overview."}],
        appendix_pages=[],
    )


def test_evidence_index_defaults_unknown_facts_and_computes_majority_baseline() -> None:
    paper = _sample_paper()
    reader = ReaderOutput(
        title="Memory Discrimination Study",
        summary="Binary memory filter.",
        claims=[QuotedFact(text="Achieves 82.4% accuracy on clustering", quote="accuracy of 82.4%", page=1)],
        experiments_and_ablations=[QuotedFact(text="Reports clustering runtime of 4.2s", quote="clustering runtime of 4.2 seconds", page=2)],
    )
    idx = build_evidence_index(paper, reader)
    assert idx.dataset_language == "not stated"
    assert idx.data_public == "not stated"
    assert idx.code_public == "yes"
    assert len(idx.experiments) == 1
    assert len(idx.claims) == 1

    # Numeric majority-class baseline recomputation: 8500 / 10000 = 85.0% > 82.4%
    assert len(idx.numeric_checks) == 1
    nc = idx.numeric_checks[0]
    assert nc.majority_class_value == 85.0
    assert nc.reported_value == 82.4
    assert nc.beats_reported is True
    assert "Assumes binary class distribution" in nc.assumption


def test_decide_gap_status_pure_code_rules() -> None:
    ok_fact = TypedClaim(claim_id="f1", claim_type="paper_fact", text="t", existence_ok=True, support_verdict="yes")
    ok_abs = TypedClaim(claim_id="a1", claim_type="absence", text="a", support_verdict="yes")
    inf = TypedClaim(claim_id="i1", claim_type="inference", text="i", support_verdict="yes")

    assert decide_gap_status([ok_fact, ok_abs, inf]) == "verified_in_paper"
    assert decide_gap_status([ok_fact, ok_abs, inf], run_mode="quick") == "needs_human_check"
    assert decide_gap_status([ok_fact, ok_abs, inf], defender_rejected=True) == "rejected"

    bad_fact = TypedClaim(claim_id="f2", claim_type="paper_fact", text="t", existence_ok=True, support_verdict="no")
    assert decide_gap_status([bad_fact, ok_abs]) == "rejected"

    part_abs = TypedClaim(claim_id="a2", claim_type="absence", text="a", support_verdict="partly")
    assert decide_gap_status([ok_fact, part_abs]) == "needs_human_check"

    unck_fact = TypedClaim(claim_id="f3", claim_type="paper_fact", text="t", existence_ok=True, support_verdict="not_checked")
    assert decide_gap_status([unck_fact, ok_abs]) == "needs_human_check"


def test_claim_verifier_marks_not_checked_on_llm_failure() -> None:
    paper = _sample_paper()
    gap = CandidateGap(
        gap_id="g1",
        lens_id="l1",
        lens_name="Eval",
        title="Clustering runtime",
        problem="Whether clustering runtime scales to 1M items.",
        evidence=[EvidenceItem(page=2, quote="clustering runtime of 4.2 seconds", verified=True)],
        suggested_experiment="Benchmark at 1M items.",
    )
    assert len(split_gap_into_typed_claims(gap)) >= 2

    with patch.object(claim_verifier, "invoke_structured", side_effect=RuntimeError("API down")):
        verified = claim_verifier.verify_gap_claims(paper, gap, run_mode="verified")

    assert verified.verification_status == "needs_human_check"
    assert any(c.support_verdict == "not_checked" for c in verified.claims)


def test_claim_verifier_quick_mode_never_marks_verified() -> None:
    paper = _sample_paper()
    gap = CandidateGap(
        gap_id="g2",
        lens_id="l1",
        lens_name="Eval",
        title="Quick gap",
        problem="Unverified quick candidate.",
        evidence=[EvidenceItem(page=2, quote="clustering runtime of 4.2 seconds", verified=True)],
        suggested_experiment="Run test.",
    )
    res = claim_verifier.verify_gap_claims(paper, gap, run_mode="quick")
    assert res.verification_status == "needs_human_check"
    assert "Quick mode" in res.manual_check_notes


def test_sanitize_novelty_label_supports_new_step5_labels() -> None:
    assert sanitize_novelty_label("already solved") == "already solved"
    assert sanitize_novelty_label("partly covered") == "partly covered"
    assert sanitize_novelty_label("none found in searched sources") == "none found in searched sources"
    assert sanitize_novelty_label("proven novel") == "no match found"
