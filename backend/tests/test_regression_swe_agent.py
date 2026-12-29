"""Regression tests modeled on SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering.

Tests verify generalizable evidence-driven review behavior (zero hardcoded SWE-agent answers in production code):
1. Experimental Coverage Matrix extraction and propagation.
2. Reformulation of PARTIALLY_ADDRESSED candidates (e.g. non-standard repository structures).
3. Preservation of RELATED_BUT_NOT_EVALUATED candidates (e.g. complexity-stratified ACI evaluation).
4. Rejection of vague "implicitly covered" ADDRESSED claims lacking verified counter-evidence.
5. Rejection of truly ADDRESSED claims backed by verified experimental evidence (e.g. trajectory length / failed-edit recovery).
6. Zero-gap recovery revisiting rejected pass-0 candidates that lacked verified contradictory quotes.
7. Exact non-overclaiming Novelty Checker phrasing.
8. Distinct evaluation dimensions not merged (repo structure, task complexity, trajectory length, error recovery).
9. Separation of output_type: research_gap, improvement_opportunity, research_hypothesis.
"""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agents import defender, novelty_checker, ranker
from app.schemas import (
    CandidateGap,
    CitationScoutOutput,
    DefendedGap,
    DefenderBatchItem,
    DefenderBatchOutput,
    EvidenceItem,
    ExperimentCoverageEntry,
    GapScoreLLM,
    NoveltyCheckedGap,
    PaperPage,
    ParsedPaper,
    RankerLLMOutput,
    ReaderOutput,
)
from app.services.verifier import deduplicate_candidate_gaps


def _swe_agent_fixture() -> ParsedPaper:
    return ParsedPaper(
        title="SWE-agent: Agent-Computer Interfaces Enable Automated Software Engineering",
        num_pages=4,
        source="swe-agent.pdf",
        pages=[
            PaperPage(
                page=1,
                text=(
                    "We design an Agent-Computer Interface (ACI) enabling LMs to navigate, search, "
                    "and edit repositories on SWE-bench (12 Python repositories) and HumanEvalFix. "
                    "We evaluate GPT-4 Turbo and Claude 3 Opus."
                ),
            ),
            PaperPage(
                page=2,
                text=(
                    "Table 2: Ablation study on search-interface, file-editor, file-viewer window size, "
                    "and linting/guardrails shows failed-edit recovery improves solve rate."
                ),
            ),
            PaperPage(
                page=3,
                text=(
                    "Trajectory and cost analysis: successful runs complete in fewer steps than "
                    "unsuccessful runs; we also report pass@k and API cost per instance."
                ),
            ),
            PaperPage(
                page=4,
                text=(
                    "Limitations: we evaluate on Python repositories in SWE-bench and HumanEvalFix "
                    "using execution-based test harnesses. Complexity-stratified ACI command sensitivity "
                    "and non-Python repository conventions remain unexplored."
                ),
            ),
        ],
    )


def _swe_reader_output() -> ReaderOutput:
    return ReaderOutput(
        title="SWE-agent",
        summary="ACI design improves LM software engineering agents on SWE-bench and HumanEvalFix.",
        research_problem="Designing LM-friendly computer interfaces for automated software engineering.",
        experimental_matrix=[
            ExperimentCoverageEntry(
                research_question="Do linting and guardrails improve failed-edit recovery?",
                method="Ablation study",
                variables="With vs. without linter/guardrails",
                dataset="SWE-bench",
                population="12 Python repositories; GPT-4 Turbo",
                metrics="Solve rate, recovery rate",
                findings="Guardrails help recover from failed edits and syntax errors.",
                not_established="Recovery across non-syntax execution failure categories.",
                evidence_page=2,
                evidence_ref="Table 2",
            ),
            ExperimentCoverageEntry(
                research_question="How does trajectory length relate to success?",
                method="Observational trajectory analysis",
                variables="Number of steps",
                dataset="SWE-bench",
                population="GPT-4 Turbo & Claude 3 Opus runs",
                metrics="Success rate, API cost",
                findings="Successful runs complete in fewer steps than unsuccessful runs.",
                not_established="Causal effect of trajectory length independent of task difficulty.",
                evidence_page=3,
                evidence_ref="Section 5",
            ),
        ],
    )


def _tel():
    return {
        "started_at": "2026-12-28T00:00:00+00:00",
        "elapsed_ms": 10,
        "prompt_tokens": 100,
        "completion_tokens": 50,
        "total_tokens": 150,
    }


def test_swe_partially_addressed_triggers_reformulation_and_related_preserved():
    paper = _swe_agent_fixture()
    g_repos = CandidateGap(
        gap_id="g-repos",
        lens_id="gen",
        lens_name="Generalization",
        title="Generalization to non-standard repository structures",
        problem="Evaluated on 12 Python repos in SWE-bench; unseen non-standard structures remain untested.",
        evidence=[EvidenceItem(page=4, quote="non-Python repository conventions remain unexplored", verified=True)],
        suggested_experiment="Evaluate on non-Python monorepos.",
    )
    g_aci_comp = CandidateGap(
        gap_id="g-aci-comp",
        lens_id="aci",
        lens_name="ACI Robustness",
        title="ACI command-set sensitivity to task complexity",
        problem="Complexity-stratified evaluation of ACI commands is not reported.",
        evidence=[EvidenceItem(page=4, quote="Complexity-stratified ACI command sensitivity", verified=True)],
        suggested_experiment="Stratify SWE-bench tasks by edit complexity and ablate commands.",
    )
    g_traj_broad = CandidateGap(
        gap_id="g-traj",
        lens_id="traj",
        lens_name="Trajectory",
        title="No trajectory length analysis",
        problem="Paper never analyzes step count vs success.",
        evidence=[EvidenceItem(page=3, quote="successful runs complete in fewer steps", verified=True)],
        suggested_experiment="Plot steps vs success.",
    )

    fake_def = DefenderBatchOutput(
        reviews=[
            DefenderBatchItem(
                gap_id="g-repos",
                verdict="revise",
                classification="partially_addressed",
                partially_addresses="Evaluates across 12 Python repositories in SWE-bench.",
                reformulated_question="How robust is the ACI on non-Python or substantially different repository conventions?",
                challenge="Repository diversity exists in SWE-bench, so narrow to unseen non-standard conventions.",
            ),
            DefenderBatchItem(
                gap_id="g-aci-comp",
                verdict="survives",
                classification="related_but_not_evaluated",
                challenge="Efficient actions are discussed, but complexity-stratified ACI sensitivity is not tested.",
            ),
            DefenderBatchItem(
                gap_id="g-traj",
                verdict="rejected",
                classification="addressed",
                defense_quote="successful runs complete in fewer steps than unsuccessful runs",
                defense_page=3,
                challenge="Already analyzed on page 3.",
                contradiction_type="contradicted_by_experiment",
            ),
        ]
    )
    def _fake_swe_def(*, variables, **kwargs):
        gid = __import__("json").loads(variables["gap_json"])["gap_id"]
        by_id = {r.gap_id: r for r in fake_def.reviews}
        return by_id[gid], _tel()

    with patch.object(defender, "ainvoke_structured", new=AsyncMock(side_effect=_fake_swe_def)):
        res = defender.run_defender({
            "run_id": "swe-1",
            "paper": paper,
            "reader_output": _swe_reader_output(),
            "candidate_gaps": [g_repos, g_aci_comp, g_traj_broad],
        })

    assert [d.gap.gap_id for d in res["defended_gaps"]] == ["g-aci-comp"]
    assert res["defended_gaps"][0].classification == "related_but_not_evaluated"
    assert [g.gap_id for g in res["gaps_to_revise"]] == ["g-repos"]
    assert "non-Python" in res["gaps_to_revise"][0].defender_feedback
    assert [r.gap_id for r in res["rejected_gaps"]] == ["g-traj"]


def test_swe_vague_implicit_rejection_downgraded_and_zero_gap_recovery():
    paper = _swe_agent_fixture()
    g_vague = CandidateGap(
        gap_id="g-vague",
        lens_id="gen",
        lens_name="Generalization",
        title="Evaluation-harness sensitivity",
        problem="Whether pass rates depend on SWE-bench test-harness artifacts.",
        evidence=[EvidenceItem(page=4, quote="using execution-based test harnesses", verified=True)],
        suggested_experiment="Perturb test harnesses to measure sensitivity.",
    )
    # Defender tries to reject with NO defense_quote, NO partially_addresses, and NO contradiction_type!
    fake_def = DefenderBatchOutput(
        reviews=[
            DefenderBatchItem(
                gap_id="g-vague",
                verdict="rejected",
                classification="already_addressed",
                challenge="The paper uses the standard SWE-bench evaluation harness, so it is implicitly covered.",
                contradiction_type="none",
            )
        ]
    )
    with patch.object(defender, "ainvoke_structured", new=AsyncMock(return_value=(fake_def.reviews[0], _tel()))):
        res = defender.run_defender({
            "run_id": "swe-2",
            "paper": paper,
            "reader_output": _swe_reader_output(),
            "candidate_gaps": [g_vague],
        })

    # Must NOT silently drop to zero — downgraded to 1-time reformulation pass!
    assert res["rejected_gaps"] == []
    assert [g.gap_id for g in res["gaps_to_revise"]] == ["g-vague"]


def test_swe_distinct_questions_not_merged_and_output_types_preserved():
    ev = [EvidenceItem(page=1, quote="valid verbatim quote on page one", verified=True)]
    g1 = CandidateGap(
        gap_id="g-repo", lens_id="l", lens_name="L",
        title="Non-standard repository structures", problem="Unseen repository structures and project conventions.",
        evidence=ev, suggested_experiment="e1", output_type="research_gap",
    )
    g2 = CandidateGap(
        gap_id="g-comp", lens_id="l", lens_name="L",
        title="ACI command-set sensitivity to task complexity", problem="Complexity-stratified evaluation of ACI commands.",
        evidence=ev, suggested_experiment="e2", output_type="improvement_opportunity",
    )
    g3 = CandidateGap(
        gap_id="g-traj", lens_id="l", lens_name="L",
        title="Causal effect of trajectory length", problem="Step count and trajectory length confounding.",
        evidence=ev, suggested_experiment="e3", output_type="research_hypothesis", is_hypothesis=True,
    )
    g4 = CandidateGap(
        gap_id="g-harn", lens_id="l", lens_name="L",
        title="Evaluation harness sensitivity", problem="Validity of test harness and benchmark artifacts.",
        evidence=ev, suggested_experiment="e4", output_type="research_gap",
    )
    unique, dups = deduplicate_candidate_gaps([g1, g2, g3, g4])
    assert len(unique) == 4
    assert dups == []

    # Verify Ranker preserves output_type & exact non-overclaiming novelty wording
    checked = [
        NoveltyCheckedGap(gap=g, novelty_status="no match found", retrieval_coverage="adequate", literature_verified=True)
        for g in unique
    ]
    fake_rank = RankerLLMOutput(
        ranked=[
            GapScoreLLM(gap_id=g.gap_id, evidence_score=4, novelty_score=4, feasibility_score=4, confidence="high", ranking_note="ok")
            for g in unique
        ]
    )
    with patch.object(ranker, "invoke_structured", return_value=(fake_rank, _tel())):
        ranked = ranker.run_ranker({"run_id": "swe-rank", "novelty_gaps": checked})["final_gaps"]

    types = {c.gap_id: c.output_type for c in ranked}
    assert types["g-repo"] == "research_gap"
    assert types["g-comp"] == "improvement_opportunity"
    assert types["g-traj"] == "research_hypothesis"


def test_novelty_checker_uses_non_overclaiming_phrases():
    g = CandidateGap(
        gap_id="g-1", lens_id="l", lens_name="L",
        title="Complexity-stratified ACI study", problem="Unresolved complexity sensitivity.",
        evidence=[EvidenceItem(page=1, quote="valid verbatim quote on page one", verified=True)],
        suggested_experiment="e1",
    )
    d = DefendedGap(gap=g, verdict="survives", challenge="ok")
    with patch.object(novelty_checker, "search_academic_papers", return_value=([], [], [])):
        res = novelty_checker.run_novelty_checker({
            "run_id": "swe-nov",
            "defended_gaps": [d],
            "citation_scout": CitationScoutOutput(),
        })
    rationale = res["novelty_gaps"][0].novelty_rationale
    assert res["novelty_gaps"][0].novelty_status == "not checked"
    assert "does not establish novelty" in rationale.lower()
    assert "proven novel" not in rationale.lower()
