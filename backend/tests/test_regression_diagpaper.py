"""Regression tests modeled on DIAGPaper (arXiv:2601.07611).

These tests verify generalizable pipeline behaviors across any paper without
hardcoding paper-specific answers in production code:
1. Cross-domain generalization gap is identified (and tagged as author-acknowledged / untested).
2. Existing severity-ranking correlation analysis is not overlooked (Defender rejects contradictory claim).
3. Existing human evaluation is acknowledged (Defender rejects claim saying none exists).
4. Cross-domain evaluation gaps phrased differently are merged, not ranked separately.
5. Runtime overhead and external literature retrieval limitations are extracted and
   properly cap novelty score & confidence when retrieval is empty.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agents import critic, defender, novelty_checker, ranker, reader
from app.schemas import (
    CandidateGap,
    CitationScoutOutput,
    CriticDraftGap,
    CriticOutput,
    DefendedGap,
    DefenderBatchItem,
    DefenderBatchOutput,
    EvidenceItem,
    GapScoreLLM,
    NoveltyCheckedGap,
    PaperPage,
    ParsedPaper,
    QuotedFact,
    RankerLLMOutput,
    ReaderOutput,
    ReviewLens,
)
from app.services.verifier import deduplicate_candidate_gaps


def _diagpaper_fixture() -> ParsedPaper:
    """Representative excerpt structure reflecting DIAGPaper (arXiv:2601.07611)."""
    return ParsedPaper(
        title="DIAGPaper: Diagnosing Valid and Specific Weaknesses in Scientific Papers via Multi-Agent Reasoning",
        authors=["Research Team"],
        num_pages=11,
        source="https://arxiv.org/pdf/2601.07611",
        pages=[
            PaperPage(
                page=1,
                text=(
                    "We introduce DIAGPaper, a multi-agent framework that diagnoses valid and specific "
                    "weaknesses in scientific papers using reviewer, rebuttal, and prioritizer modules."
                ),
            ),
            PaperPage(
                page=2,
                text=(
                    "Experiments on AAAR and ReviewCritique include a severity-ranking correlation analysis "
                    "showing Spearman rho = 0.68 with expert ratings. We also conduct a human evaluation "
                    "with three PhD reviewers measuring validity and specificity."
                ),
            ),
            PaperPage(
                page=3,
                text=(
                    "Limitations and Future Work: Our evaluation focuses on computer science benchmarks "
                    "and has not yet tested cross-domain generalization to clinical or engineering papers. "
                    "Multi-agent reasoning incurs higher runtime overhead than single-pass baselines, "
                    "and external literature retrieval coverage depends on third-party API availability."
                ),
            ),
        ],
    )


def _tel():
    return {
        "started_at": "2026-12-28T00:00:00+00:00",
        "elapsed_ms": 10,
        "prompt_tokens": 120,
        "completion_tokens": 60,
        "total_tokens": 180,
    }


def test_diagpaper_reader_extracts_limitations_and_future_work():
    paper = _diagpaper_fixture()
    fake_reader = ReaderOutput(
        title=paper.title,
        summary="Multi-agent paper weakness diagnosis evaluated on CS benchmarks.",
        metrics=[
            QuotedFact(
                text="Severity-ranking correlation analysis achieves Spearman rho = 0.68",
                quote="severity-ranking correlation analysis showing Spearman rho = 0.68 with expert ratings",
                page=2,
            ),
            QuotedFact(
                text="Human evaluation with three PhD reviewers",
                quote="human evaluation with three PhD reviewers measuring validity and specificity",
                page=2,
            ),
        ],
        limitations=[
            QuotedFact(
                text="Higher runtime overhead than single-pass baselines",
                quote="Multi-agent reasoning incurs higher runtime overhead than single-pass baselines",
                page=3,
            ),
            QuotedFact(
                text="External literature retrieval depends on third-party APIs",
                quote="external literature retrieval coverage depends on third-party API availability",
                page=3,
            ),
        ],
        future_work=[
            QuotedFact(
                text="Cross-domain generalization to clinical or engineering papers is untested",
                quote="has not yet tested cross-domain generalization to clinical or engineering papers",
                page=3,
            )
        ],
    )
    with patch.object(reader, "invoke_structured", return_value=(fake_reader, _tel())):
        out = reader.run_reader({"run_id": "diag-reader", "paper": paper})["reader_output"]

    assert len(out.limitations) == 2
    assert len(out.future_work) == 1
    assert any("runtime overhead" in f.text.lower() for f in out.limitations)
    assert any("literature retrieval" in f.text.lower() for f in out.limitations)
    assert any("cross-domain" in f.text.lower() for f in out.future_work)


def test_diagpaper_defender_rejects_claims_contradicted_by_correlation_and_human_eval():
    paper = _diagpaper_fixture()
    gap_cross = CandidateGap(
        gap_id="g-cross",
        lens_id="gen",
        lens_name="Generalization",
        title="Untested cross-domain generalization",
        problem="Evaluation covers CS benchmarks without clinical or engineering papers.",
        evidence=[
            EvidenceItem(
                page=9,
                quote="has not yet tested cross-domain generalization to clinical or engineering papers",
                verified=True,
            )
        ],
        suggested_experiment="Evaluate on PubMed clinical trials and engineering papers.",
        origin="author_acknowledged",
        capability_type="untested",
    )
    gap_no_corr = CandidateGap(
        gap_id="g-corr",
        lens_id="eval",
        lens_name="Severity Calibration",
        title="No severity-ranking correlation analysis",
        problem="The paper never compares severity rankings with expert ratings.",
        evidence=[
            EvidenceItem(
                page=5,
                quote="severity-ranking correlation analysis showing Spearman rho = 0.68",
                verified=True,
            )
        ],
        suggested_experiment="Compute Spearman correlation.",
    )
    gap_no_human = CandidateGap(
        gap_id="g-human",
        lens_id="eval",
        lens_name="Evaluation Validity",
        title="Missing human evaluation",
        problem="No human experts reviewed the generated weaknesses.",
        evidence=[
            EvidenceItem(
                page=5,
                quote="human evaluation with three PhD reviewers measuring validity and specificity",
                verified=True,
            )
        ],
        suggested_experiment="Run a user study.",
    )

    fake_def = DefenderBatchOutput(
        reviews=[
            DefenderBatchItem(
                gap_id="g-cross",
                verdict="survives",
                challenge="Capability exists but cross-domain evaluation is untested as acknowledged on p.9.",
                contradiction_type="untested_not_missing",
            ),
            DefenderBatchItem(
                gap_id="g-corr",
                verdict="rejected",
                challenge="Contradicted by p.5: severity-ranking correlation analysis reports Spearman rho = 0.68.",
                defense_quote="severity-ranking correlation analysis showing Spearman rho = 0.68 with expert ratings",
                defense_page=2,
                contradiction_type="contradicted_by_experiment",
            ),
            DefenderBatchItem(
                gap_id="g-human",
                verdict="rejected",
                challenge="Already addressed on p.2: human evaluation was conducted with three PhD reviewers.",
                defense_quote="human evaluation with three PhD reviewers measuring validity and specificity",
                defense_page=2,
                contradiction_type="already_addressed",
            ),
        ]
    )
    def _fake_def_dispatch(*, variables, **kwargs):
        gid = __import__("json").loads(variables["gap_json"])["gap_id"]
        by_id = {r.gap_id: r for r in fake_def.reviews}
        return by_id[gid], _tel()

    with patch.object(defender, "ainvoke_structured", new=AsyncMock(side_effect=_fake_def_dispatch)):
        res = defender.run_defender({
            "run_id": "diag-def",
            "paper": paper,
            "candidate_gaps": [gap_cross, gap_no_corr, gap_no_human],
        })

    assert [d.gap.gap_id for d in res["defended_gaps"]] == ["g-cross"]
    assert res["defended_gaps"][0].contradiction_type == "untested_not_missing"
    rej_ids = {r.gap_id for r in res["rejected_gaps"]}
    assert rej_ids == {"g-corr", "g-human"}


def test_diagpaper_cross_domain_duplicates_are_merged_not_ranked_separately():
    g1 = CandidateGap(
        gap_id="lens1-g1",
        lens_id="lens1",
        lens_name="Generalization",
        title="Limited cross-domain generalization",
        problem="Only evaluated on computer science papers; untested on clinical and engineering domains.",
        evidence=[
            EvidenceItem(
                page=9,
                quote="has not yet tested cross-domain generalization to clinical or engineering papers",
                verified=True,
            ),
            EvidenceItem(
                page=9,
                quote="Our evaluation focuses on computer science benchmarks",
                verified=True,
            ),
        ],
        suggested_experiment="Benchmark on biomedical and engineering venues.",
        origin="author_acknowledged",
        capability_type="untested",
    )
    g2 = CandidateGap(
        gap_id="lens2-g1",
        lens_id="lens2",
        lens_name="Benchmark Scope",
        title="Cross-domain evaluation gap",
        problem="Performance outside CS benchmarks such as clinical papers remains untested.",
        evidence=[
            EvidenceItem(
                page=9,
                quote="Our evaluation focuses on computer science benchmarks",
                verified=True,
            )
        ],
        suggested_experiment="Test out-of-domain generalization.",
        origin="discovered",
        capability_type="untested",
    )
    g3 = CandidateGap(
        gap_id="lens3-g1",
        lens_id="lens3",
        lens_name="Efficiency",
        title="Higher runtime overhead of multi-agent reasoning",
        problem="Multi-agent pipeline incurs higher latency and compute cost than single-pass baselines.",
        evidence=[
            EvidenceItem(
                page=9,
                quote="Multi-agent reasoning incurs higher runtime overhead than single-pass baselines",
                verified=True,
            )
        ],
        suggested_experiment="Measure wall-clock time and token cost per paper.",
        origin="author_acknowledged",
        capability_type="evaluation",
    )

    unique, dups = deduplicate_candidate_gaps([g1, g2, g3])
    assert len(unique) == 2
    assert len(dups) == 1
    assert dups[0].stage == "duplicate"
    merged_cross = next(g for g in unique if g.gap_id == "lens1-g1")
    assert merged_cross.merged_from == ["lens2-g1"]
    assert len(merged_cross.evidence) == 2  # strongest verified evidence retained


def test_diagpaper_empty_retrieval_caps_novelty_and_confidence():
    gap = CandidateGap(
        gap_id="g-cross",
        lens_id="gen",
        lens_name="Generalization",
        title="Untested cross-domain generalization",
        problem="Only evaluated on computer science papers.",
        evidence=[
            EvidenceItem(
                page=9,
                quote="has not yet tested cross-domain generalization to clinical or engineering papers",
                verified=True,
            ),
            EvidenceItem(
                page=9,
                quote="Our evaluation focuses on computer science benchmarks",
                verified=True,
            ),
        ],
        suggested_experiment="Test on biomedical papers.",
    )
    d = DefendedGap(gap=gap, verdict="survives", challenge="Valid untested capability.")
    with patch.object(novelty_checker, "search_academic_papers", return_value=([], [], ["API 429"])):
        nov_res = novelty_checker.run_novelty_checker({
            "run_id": "diag-nov",
            "defended_gaps": [d],
            "citation_scout": CitationScoutOutput(),
        })

    checked_item: NoveltyCheckedGap = nov_res["novelty_gaps"][0]
    assert checked_item.novelty_status == "not checked"
    assert checked_item.retrieval_coverage == "none"
    assert checked_item.literature_verified is False
    assert "does not establish novelty" in checked_item.novelty_rationale.lower()

    # Even if LLM tries to award novelty=5 and confidence='high', Ranker MUST cap both!
    fake_rank = RankerLLMOutput(
        ranked=[
            GapScoreLLM(
                gap_id="g-cross",
                evidence_score=5,
                novelty_score=5,
                feasibility_score=4,
                confidence="high",
                ranking_note="Optimistic raw score before calibration.",
            )
        ]
    )
    with patch.object(ranker, "invoke_structured", return_value=(fake_rank, _tel())):
        rank_res = ranker.run_ranker({"run_id": "diag-rank", "novelty_gaps": [checked_item]})

    card = rank_res["final_gaps"][0]
    assert card.novelty_score <= 2
    assert card.confidence != "high"
    assert card.literature_verified is False


def test_diagpaper_prioritizer_correlation_vs_ranking_stability_and_rebuttal_classification():
    paper = _diagpaper_fixture()
    g_rank_stab = CandidateGap(
        gap_id="g-rank-stab",
        lens_id="prioritizer",
        lens_name="Prioritizer Analysis",
        title="Ranking stability under upstream LLM variance",
        problem="Deterministic scoring formula is stable, but ranking stability under upstream LLM output variance is untested.",
        evidence=[
            EvidenceItem(
                page=2,
                quote="severity-ranking correlation analysis showing Spearman rho = 0.68 with expert ratings",
                verified=True,
            )
        ],
        suggested_experiment="Hold scoring formula fixed and re-sample upstream LLM critiques across 5 seeds.",
    )
    g_rebuttal_broad = CandidateGap(
        gap_id="g-rebuttal-broad",
        lens_id="rebuttal",
        lens_name="Rebuttal Analysis",
        title="Rebuttal module was never evaluated",
        problem="Broad claim that no rebuttal ablation or error analysis exists.",
        evidence=[
            EvidenceItem(
                page=1,
                quote="reviewer, rebuttal, and prioritizer modules",
                verified=True,
            )
        ],
        suggested_experiment="Run a basic ablation.",
    )
    g_rebuttal_cat = CandidateGap(
        gap_id="g-rebuttal-cat",
        lens_id="rebuttal",
        lens_name="Rebuttal Analysis",
        title="Category-wise rebuttal error-correction effectiveness",
        problem="Overall rebuttal ablation is reported, but per-category error-correction effectiveness remains untested.",
        evidence=[
            EvidenceItem(
                page=1,
                quote="reviewer, rebuttal, and prioritizer modules",
                verified=True,
            )
        ],
        suggested_experiment="Break down rebuttal precision/recall by weakness category.",
    )

    fake_def = DefenderBatchOutput(
        reviews=[
            DefenderBatchItem(
                gap_id="g-rank-stab",
                verdict="survives",
                classification="partially_evaluated",
                partially_addresses="Spearman rho = 0.68 severity correlation is reported on p.2, but not seed-to-seed ranking stability.",
                challenge="Correlation is acknowledged; upstream LLM variance stability remains untested.",
                contradiction_type="untested_not_missing",
            ),
            DefenderBatchItem(
                gap_id="g-rebuttal-broad",
                verdict="rejected",
                classification="already_addressed",
                challenge="Broad claim rejected: rebuttal ablations and error analyses already exist.",
                contradiction_type="already_addressed",
            ),
            DefenderBatchItem(
                gap_id="g-rebuttal-cat",
                verdict="survives",
                classification="partially_evaluated",
                partially_addresses="Overall rebuttal ablation exists, but category-wise error-correction is not reported.",
                challenge="Valid narrower sub-question distinguishing overall vs. category-wise effectiveness.",
            ),
        ]
    )
    def _fake_def_cls(*, variables, **kwargs):
        gid = __import__("json").loads(variables["gap_json"])["gap_id"]
        by_id = {r.gap_id: r for r in fake_def.reviews}
        return by_id[gid], _tel()

    # With revision_count=0, PARTIALLY_EVALUATED triggers ONE rewrite to narrow the gap.
    with patch.object(defender, "ainvoke_structured", new=AsyncMock(side_effect=_fake_def_cls)):
        res = defender.run_defender({
            "run_id": "diag-cls",
            "paper": paper,
            "candidate_gaps": [g_rank_stab, g_rebuttal_broad, g_rebuttal_cat],
        })

    revise_ids = {g.gap_id for g in res["gaps_to_revise"]}
    assert revise_ids == {"g-rank-stab", "g-rebuttal-cat"}
    assert [r.gap_id for r in res["rejected_gaps"]] == ["g-rebuttal-broad"]
    assert "already_addressed" in res["rejected_gaps"][0].reason

    # After 1 revision (revision_count=1), narrowed PARTIALLY_EVALUATED gaps survive cleanly.
    g_rank_stab_r1 = g_rank_stab.model_copy(update={"revision_count": 1})
    g_rebuttal_cat_r1 = g_rebuttal_cat.model_copy(update={"revision_count": 1})
    with patch.object(defender, "ainvoke_structured", new=AsyncMock(side_effect=_fake_def_cls)):
        res_r1 = defender.run_defender({
            "run_id": "diag-cls-r1",
            "paper": paper,
            "candidate_gaps": [g_rank_stab_r1, g_rebuttal_cat_r1],
        })
    survived_by_id = {d.gap.gap_id: d for d in res_r1["defended_gaps"]}
    assert "g-rank-stab" in survived_by_id
    assert survived_by_id["g-rank-stab"].classification == "partially_evaluated"
    assert "correlation" in survived_by_id["g-rank-stab"].partially_addresses.lower()
    assert "g-rebuttal-cat" in survived_by_id
    assert survived_by_id["g-rebuttal-cat"].classification == "partially_evaluated"


def test_diagpaper_distinct_dimensions_are_not_incorrectly_merged():
    g_cross_llm = CandidateGap(
        gap_id="g-llm",
        lens_id="gen",
        lens_name="Generalization",
        title="Cross-LLM generalization gap",
        problem="Generalization across multiple LLM backbones and model families is untested.",
        evidence=[EvidenceItem(page=3, quote="Our evaluation focuses on computer science benchmarks", verified=True)],
        suggested_experiment="Test across 3 distinct LLM backbones.",
    )
    g_cross_bench = CandidateGap(
        gap_id="g-bench",
        lens_id="gen",
        lens_name="Generalization",
        title="Cross-benchmark generalization gap",
        problem="Generalization to additional benchmarks beyond AAAR and ReviewCritique is untested.",
        evidence=[EvidenceItem(page=3, quote="Our evaluation focuses on computer science benchmarks", verified=True)],
        suggested_experiment="Evaluate on a third peer-review benchmark.",
    )
    g_repro = CandidateGap(
        gap_id="g-repro",
        lens_id="repro",
        lens_name="Reproducibility",
        title="Reproducibility of prompt pipeline",
        problem="Full open-source replication package and code release details are limited.",
        evidence=[EvidenceItem(page=3, quote="Our evaluation focuses on computer science benchmarks", verified=True)],
        suggested_experiment="Release deterministic prompts and seeds.",
    )
    g_err = CandidateGap(
        gap_id="g-err",
        lens_id="rebuttal",
        lens_name="Error Correction",
        title="Category-wise rebuttal error-correction evaluation",
        problem="Per-category error-correction rates for the rebuttal module are not reported.",
        evidence=[EvidenceItem(page=3, quote="Our evaluation focuses on computer science benchmarks", verified=True)],
        suggested_experiment="Stratify rebuttal metrics by weakness type.",
    )

    unique, dups = deduplicate_candidate_gaps([g_cross_llm, g_cross_bench, g_repro, g_err])
    assert len(unique) == 4
    assert dups == []


def test_full_paper_snippet_locator_finds_table_5_ablation_and_model_comparisons():
    from app.services.verifier import find_relevant_paper_snippets

    paper = ParsedPaper(
        title="Synthetic Multi-Agent Paper",
        num_pages=6,
        pages=[
            PaperPage(page=1, text="Introduction: We motivate automated peer review."),
            PaperPage(page=2, text="Method: Reviewer, Rebuttal, and Prioritizer modules."),
            PaperPage(page=3, text="Filler background text."),
            PaperPage(page=4, text="Table 3: Open-source vs closed-source comparison reports semantic precision, recall, F1, and Specificity."),
            PaperPage(page=5, text="Table 5: Ablation study removing the author-rebuttal component drops Specificity significantly."),
            PaperPage(page=6, text="Limitations: Evaluated across multiple AI domains; non-AI domains remain unexplored."),
        ],
    )
    hits_rebuttal = find_relevant_paper_snippets(paper, "Missing rebuttal ablation", "No ablation removing the rebuttal module exists.")
    assert any(h["page"] == 5 and "table 5" in h["snippet"].lower() for h in hits_rebuttal)

    hits_models = find_relevant_paper_snippets(paper, "Missing open-source vs closed-source comparison", "No model-level comparison reported.")
    assert any(h["page"] == 4 and "precision" in h["snippet"].lower() for h in hits_models)


def test_ranker_hard_blocks_already_addressed_unsupported_and_caps_hypothesis_confidence():
    ev = [EvidenceItem(page=1, quote="valid verbatim quote on page one", verified=True)]
    ev2 = [
        EvidenceItem(page=1, quote="valid verbatim quote on page one", verified=True),
        EvidenceItem(page=2, quote="second verified quote from results", verified=True),
    ]
    items = [
        NoveltyCheckedGap(
            gap=CandidateGap(
                gap_id="g-addressed", lens_id="l", lens_name="L",
                title="Rebuttal ablation missing", problem="Already in Table 5.",
                evidence=ev, suggested_experiment="Run ablation",
            ),
            classification="already_addressed", novelty_status="no match found",
        ),
        NoveltyCheckedGap(
            gap=CandidateGap(
                gap_id="g-unsupported", lens_id="l", lens_name="L",
                title="Intro motivation claim", problem="Unsupported by experiments.",
                evidence=ev, suggested_experiment="Test something",
            ),
            classification="unsupported", novelty_status="no match found",
        ),
        NoveltyCheckedGap(
            gap=CandidateGap(
                gap_id="g-bias-hyp", lens_id="l", lens_name="L",
                title="Potential author-agent bias", problem="Hypothesis that author agents may introduce sycophantic bias.",
                evidence=ev2, suggested_experiment="Audit bias on controlled pairs.",
                is_hypothesis=True, capability_type="methodological",
            ),
            classification="not_evaluated", novelty_status="no match found",
            retrieval_coverage="adequate", literature_verified=True,
        ),
    ]
    fake_rank = RankerLLMOutput(
        ranked=[
            GapScoreLLM(gap_id="g-addressed", evidence_score=5, novelty_score=5, feasibility_score=5, confidence="high", ranking_note="Should be blocked"),
            GapScoreLLM(gap_id="g-unsupported", evidence_score=5, novelty_score=5, feasibility_score=5, confidence="high", ranking_note="Should be blocked"),
            GapScoreLLM(gap_id="g-bias-hyp", evidence_score=4, novelty_score=4, feasibility_score=4, confidence="high", ranking_note="Speculative hypothesis"),
        ]
    )
    with patch.object(ranker, "invoke_structured", return_value=(fake_rank, _tel())):
        res = ranker.run_ranker({"run_id": "diag-block", "novelty_gaps": items})

    assert [c.gap_id for c in res["final_gaps"]] == ["g-bias-hyp"]
    assert res["final_gaps"][0].confidence == "medium"  # speculative hypothesis capped below 'high'
    assert res["final_gaps"][0].is_hypothesis is True
    assert {r.gap_id for r in res["rejected_gaps"]} == {"g-addressed", "g-unsupported"}


def test_distinct_paper_length_domain_model_scale_and_rebuttal_not_merged():
    ev = [EvidenceItem(page=1, quote="valid verbatim quote on page one", verified=True)]
    gaps = [
        CandidateGap(gap_id="g-nonai", lens_id="l", lens_name="L", title="Non-AI domain generalization", problem="Tested on multiple AI domains; non-AI domains remain unexplored.", evidence=ev, suggested_experiment="e1"),
        CandidateGap(gap_id="g-len", lens_id="l", lens_name="L", title="Paper-length robustness", problem="Performance across different document length and page count buckets is untested.", evidence=ev, suggested_experiment="e2"),
        CandidateGap(gap_id="g-reb", lens_id="l", lens_name="L", title="Rebuttal error-correction precision", problem="Metric-specific effect of rebuttal on validated weakness precision.", evidence=ev, suggested_experiment="e3"),
        CandidateGap(gap_id="g-scale", lens_id="l", lens_name="L", title="Model-scale-dependent performance", problem="Effect of model size and parameter count on weakness recall.", evidence=ev, suggested_experiment="e4"),
    ]
    unique, dups = deduplicate_candidate_gaps(gaps)
    assert len(unique) == 4
    assert dups == []


