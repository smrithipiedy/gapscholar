"""Tests for quote auto-correction, supervisor quote-retry routing, and unused-input rejection."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agents import critic, defender, novelty_checker
from app.graph import build_gapscholar_graph
from app.schemas import (
    CandidateGap,
    CitationScoutOutput,
    ComponentIO,
    CriticDraftGap,
    CriticOutput,
    DefenderBatchItem,
    DefenderBatchOutput,
    EvidenceItem,
    ExternalPaper,
    PaperPage,
    ParsedPaper,
    ReaderOutput,
    ReviewLens,
)
from app.services.verifier import verify_evidence_list


def _paper() -> ParsedPaper:
    return ParsedPaper(
        title="Test Method Paper",
        num_pages=3,
        pages=[
            PaperPage(page=1, text="Introduction: Our pipeline only consumes raw text tokens."),
            PaperPage(page=2, text="Module A takes text tokens and outputs binary labels."),
            PaperPage(page=3, text="Table 1: Overall accuracy is 82.5% on Dataset X."),
        ],
    )


def _tel():
    return {
        "started_at": "2026-12-30T00:00:00+00:00",
        "elapsed_ms": 5,
        "prompt_tokens": 50,
        "completion_tokens": 25,
        "total_tokens": 75,
        "provider": "gemini",
        "model": "gemini-helium",
    }


def test_quote_auto_corrects_page_when_found_elsewhere():
    paper = _paper()
    # Quote is actually on page 3, but cited as page 1
    ev, all_ok, reason = verify_evidence_list(
        paper,
        [EvidenceItem(page=1, quote="Table 1: Overall accuracy is 82.5% on Dataset X.")],
        auto_correct_page=True,
    )
    assert all_ok is True
    assert reason == ""
    assert ev[0].verified is True
    assert ev[0].page == 3
    assert "auto-corrected page 1 -> 3" in ev[0].match_note.lower()


def test_supervisor_routes_unfound_quote_back_to_critic_once_and_logs_it():
    paper = _paper()
    lens = ReviewLens(
        id="eval_lens",
        name="Eval Lens",
        description="Checks metrics",
        rationale="Checks missing metrics",
        questions=["What is missing?"],
    )
    reader_out = ReaderOutput(
        title=paper.title,
        summary="Test summary",
        component_io=[ComponentIO(component="Module A", inputs="text tokens", outputs="binary labels", page=2)],
    )

    calls = {"critic": 0}

    def fake_reader(state):
        return {"reader_output": reader_out}

    def fake_critic(state):
        calls["critic"] += 1
        if state.get("revision_gap") is None:
            fake_out = CriticOutput(
                gaps=[
                    CriticDraftGap(
                        title="Missing F1 metric",
                        problem="Only accuracy is reported.",
                        evidence=[EvidenceItem(page=3, quote="this fabricated quote does not exist anywhere")],
                        suggested_experiment="Report macro-F1.",
                        preliminary_feasibility=4,
                    )
                ]
            )
        else:
            fake_out = CriticOutput(
                gaps=[
                    CriticDraftGap(
                        title="Missing F1 metric",
                        problem="Only accuracy is reported.",
                        evidence=[EvidenceItem(page=3, quote="Table 1: Overall accuracy is 82.5% on Dataset X.")],
                        suggested_experiment="Report macro-F1.",
                        preliminary_feasibility=4,
                    )
                ]
            )
        with patch.object(critic, "invoke_structured", return_value=(fake_out, _tel())):
            return critic.run_critic(state)

    def fake_defender(state):
        return {"defended_gaps": [], "gaps_to_revise": [], "rejected_gaps": []}

    def fake_novelty(state):
        return {"novelty_gaps": []}

    def fake_ranker(state):
        return {"final_gaps": []}

    g = build_gapscholar_graph(
        reader_fn=fake_reader,
        critic_fn=fake_critic,
        defender_fn=fake_defender,
        novelty_checker_fn=fake_novelty,
        synthesize=fake_ranker,
    )
    final = g.invoke({"run_id": "t-qretry", "paper": paper})

    assert calls["critic"] == 2
    assert len(final["candidate_gaps"]) == 1
    assert final["candidate_gaps"][0].revision_count == 1
    assert final["candidate_gaps"][0].evidence[0].verified is True
    assert any(
        r.supervisor == "orchestrator" and r.next_agent == "critic" and "Repair" in r.reason
        for r in final["routing_trace"]
    )


def test_defender_rejects_experiment_changing_unused_input():
    paper = _paper()
    reader_out = ReaderOutput(
        title=paper.title,
        summary="Only uses text tokens.",
        component_io=[ComponentIO(component="Module A", inputs="text tokens", outputs="binary labels", page=2)],
    )
    gap = CandidateGap(
        gap_id="g-unused",
        lens_id="l1",
        lens_name="Method Lens",
        title="Missing image-resolution ablation",
        problem="Method was not tested under different image resolutions.",
        evidence=[EvidenceItem(page=2, quote="Module A takes text tokens and outputs binary labels.", verified=True)],
        suggested_experiment="Vary image resolution from 224x224 to 512x512.",
    )
    fake_def = DefenderBatchOutput(
        reviews=[
            DefenderBatchItem(
                gap_id="g-unused",
                verdict="rejected",
                challenge="Module A consumes only text tokens, not images.",
                changes_unused_input=True,
                unused_input_note="Module A never uses images or image resolution.",
                citation_ref="Section 2, p.2",
            )
        ]
    )
    with patch.object(defender, "invoke_structured", return_value=(fake_def, _tel())):
        res = defender.run_defender({
            "run_id": "t-unused",
            "paper": paper,
            "reader_output": reader_out,
            "candidate_gaps": [gap],
        })
    assert res["defended_gaps"] == []
    assert len(res["rejected_gaps"]) == 1
    assert "unused input" in res["rejected_gaps"][0].reason.lower()


def test_critic_receives_full_paper_and_component_io():
    paper = _paper()
    reader_out = ReaderOutput(
        title=paper.title,
        summary="Summary",
        component_io=[ComponentIO(component="Module A", inputs="text tokens", outputs="binary labels", page=2)],
    )
    lens = ReviewLens(id="l1", name="L1", description="d", rationale="r", questions=["q"])
    captured = {}

    def fake_invoke(**kwargs):
        captured["variables"] = kwargs["variables"]
        captured["prefer_provider"] = kwargs.get("prefer_provider")
        return CriticOutput(gaps=[]), _tel()

    with patch.object(critic, "invoke_structured", side_effect=fake_invoke):
        critic.run_critic({
            "run_id": "t-cio",
            "paper": paper,
            "reader_output": reader_out,
            "citation_scout": CitationScoutOutput(),
            "lens": lens,
        })

    assert "Table 1: Overall accuracy is 82.5% on Dataset X." in captured["variables"]["paper_data"]
    assert "Module A" in captured["variables"]["component_io"]
    assert "text tokens" in captured["variables"]["component_io"]
    assert captured["prefer_provider"] is None


def test_novelty_builds_two_short_keyword_queries_and_filters_abstracts():
    qs = novelty_checker._build_gap_keyword_queries(
        "Missing per-scene evaluation of GUM filtering precision/recall",
        "Aggregate accuracy is reported without per-scene breakdown on rare long-tail scenes.",
    )
    assert len(qs) == 2
    assert all(len(q.split()) <= 5 for q in qs)
    assert "missing" not in qs[0].lower()

    papers = [
        ExternalPaper(
            paper_id="p-rel",
            title="Long-tail Scene Filtering",
            abstract="We evaluate per-scene filtering precision and recall on rare scenes.",
            relation="novelty_match",
            source_api="openalex",
        ),
        ExternalPaper(
            paper_id="p-irrel",
            title="Yoga Pose Classification",
            abstract="A study of human posture estimation in fitness videos.",
            relation="novelty_match",
            source_api="openalex",
        ),
    ]
    filtered = novelty_checker._filter_by_abstract_relevance(papers, {"scene", "filtering", "precision"})
    assert [p.paper_id for p in filtered] == ["p-rel"]


def test_ranker_separates_paper_level_limitation_from_unresolved_novelty():
    from app.services.ranker import run_ranker
    from app.schemas import NoveltyCheckedGap

    ev = [EvidenceItem(page=6, quote="overhead and congestion bottlenecks", verified=True)]
    items = [
        # Valid paper-level limitation, external novelty not checked -> MUST survive as paper_level_limitation
        NoveltyCheckedGap(
            gap=CandidateGap(
                gap_id="g-paper-lim", lens_id="l", lens_name="Review",
                title="Unbenchmarked communication overhead", problem="No latency benchmark reported.",
                evidence=ev, suggested_experiment="Benchmark latency.",
            ),
            defender_action="keep",
            defender_challenge="Confirmed absent in paper.",
            classification="not_evaluated",
            novelty_status="not checked",
            retrieval_coverage="none",
            literature_verified=False,
        ),
        # Partially studied externally -> MUST be partially_addressed_opportunity
        NoveltyCheckedGap(
            gap=CandidateGap(
                gap_id="g-partial", lens_id="l", lens_name="Review",
                title="Protocol handshake latency", problem="Handshake overhead untested across scales.",
                evidence=ev, suggested_experiment="Measure handshakes.",
            ),
            defender_action="keep",
            classification="not_evaluated",
            novelty_status="partly studied",
            retrieval_coverage="adequate",
            literature_verified=True,
        ),
        # Defender could not check -> MUST be novelty_unresolved (paper_grounded=False)
        NoveltyCheckedGap(
            gap=CandidateGap(
                gap_id="g-unv", lens_id="l", lens_name="Review",
                title="Ambiguous claim", problem="Could not verify against paper.",
                evidence=ev, suggested_experiment="Check paper.",
            ),
            defender_action="not checked",
            defender_challenge="not checked: timeout",
            classification="not_evaluated",
            novelty_status="not checked",
            retrieval_coverage="none",
            literature_verified=False,
        ),
    ]
    res = run_ranker({"run_id": "t-sep", "novelty_gaps": items})
    by_id = {c.gap_id: c for c in res["final_gaps"]}

    assert by_id["g-paper-lim"].finding_kind == "paper_level_limitation"
    assert by_id["g-paper-lim"].paper_grounded is True
    assert by_id["g-paper-lim"].novelty_score <= 2
    assert by_id["g-paper-lim"].confidence == "low"
    assert "not established by this search" in by_id["g-paper-lim"].novelty_caveat.lower()

    assert by_id["g-partial"].finding_kind == "partially_addressed_opportunity"
    assert by_id["g-partial"].paper_grounded is True
    assert "part" in by_id["g-partial"].novelty_caveat.lower()

    assert by_id["g-unv"].finding_kind == "novelty_unresolved"
    assert by_id["g-unv"].paper_grounded is False


def test_scoped_partial_overlap_2601_13671_vs_2512_08296_and_2610_30151():
    """MOCKED GUARDRAIL TEST (proves deterministic downgrade/allowlist/classification logic,
    NOT live retrieval or LLM judgment). Uses faithful arXiv metadata & verbatim abstract excerpts
    for 2512.08296 and 2610.30151; arxiv:FAKE-99999 is an explicit negative test ID."""
    from app.services.ranker import run_ranker
    from app.schemas import NoveltyLLMResult, SourceEvidenceEntry, DefendedGap

    p_scale = ExternalPaper(
        paper_id="arxiv:2512.08296",
        title="Towards a Science of Scaling Agent Systems",
        abstract=(
            "We introduce quantitative scaling principles for agent systems as a predictive model, "
            "capturing how performance varies with coordination, model capability, and measurable "
            "system and task factors."
        ),
        year=2025,
        published_date="2025-12-09",
        url="https://arxiv.org/abs/2512.08296",
        relation="novelty_match",
        source_api="arxiv",
    )
    p_proto = ExternalPaper(
        paper_id="arxiv:2610.30151",
        title="The Cost of Saying Hello: An Empirical Study of Handshake Overhead in AI Agent Communication Protocols",
        abstract=(
            "This paper presents the first empirical, phase-decomposed benchmark of the handshake "
            "in three major agent protocols: MCP (in both its 2025 initialize and 2026 discover eras)"
        ),
        year=2026,
        published_date="2026-08-12",
        url="https://arxiv.org/abs/2610.30151",
        relation="novelty_match",
        source_api="arxiv",
    )
    gap = CandidateGap(
        gap_id="review-g1",
        lens_id="review",
        lens_name="Critical review",
        title="Evaluation of Communication Overhead and Scalability Bottlenecks",
        problem="Section IX discusses overhead, congestion, and bottlenecks without empirical benchmarks.",
        what_not_tested="Controlled 5-100 specialized worker/service agent testbed comparing A2A and MCP throughput.",
        evidence=[EvidenceItem(page=6, quote="overhead, congestion, and bottlenecks require benchmarks", verified=True)],
        suggested_experiment="Vary specialized agents from 5 to 100 across MCP and A2A.",
    )
    d = DefendedGap(gap=gap, verdict="survives", defender_action="keep", challenge="Paper lacks benchmarks.", citation_ref="Section IX, p.6")

    # Even if LLM optimistically says "not found in searched sources", Python MUST downgrade to "partly studied".
    fake_llm = NoveltyLLMResult(
        status="not found in searched sources",
        broad_question_status="partly studied",
        remaining_test_scope="Controlled 5-100-agent A2A/MCP throughput and congestion testbed.",
        rationale="Neither paper implements the exact 5-100-agent testbed.",
        closest_paper_ids=[p_scale.paper_id, p_proto.paper_id],
        source_evidence=[
            SourceEvidenceEntry(
                paper_id=p_scale.paper_id,
                supports="Scaling behavior and coordination overhead across agent configurations.",
                does_not_cover="MCP/A2A protocol handshake latency at 5-100 specialized agents.",
            ),
            SourceEvidenceEntry(
                paper_id=p_proto.paper_id,
                supports="Phase-decomposed handshake overhead across MCP and major agent protocols.",
                does_not_cover="Sustained 5-100-agent congestion scaling.",
            ),
            SourceEvidenceEntry(
                paper_id="arxiv:FAKE-99999",
                supports="Invented claim",
                does_not_cover="Invented gap",
            ),
        ],
    )
    with (
        patch.object(novelty_checker, "search_academic_papers", return_value=([p_scale, p_proto], ["arxiv"], [])),
        patch.object(novelty_checker, "invoke_structured", return_value=(fake_llm, _tel())),
    ):
        chk, rej, _, _ = novelty_checker._check_single_gap_with_tools(
            d, [], "2026-12-30", source_titles=("The Orchestration of Multi-Agent Systems",), llm=object()
        )

    assert rej is None
    assert chk.novelty_status == "partly studied"
    assert chk.broad_question_status == "partly studied"
    assert "5-100" in chk.remaining_test_scope
    assert [se.paper_id for se in chk.source_evidence] == ["arxiv:2512.08296", "arxiv:2610.30151"]

    ranked = run_ranker({"run_id": "t-2601", "novelty_gaps": [chk]})["final_gaps"][0]
    assert ranked.finding_kind == "partially_addressed_opportunity"
    assert "not worldwide novelty" in ranked.novelty_caveat.lower()
    assert len(ranked.source_evidence) == 2


def test_scoped_partial_overlap_1706_03762_vs_longformer_2004_05150_sec_3_1():
    """MOCKED GUARDRAIL TEST (faithful arXiv:2004.05150 metadata & verbatim abstract excerpt):
    proves deterministic partial-overlap scoping and citation preservation, NOT live retrieval."""
    from app.services.ranker import run_ranker
    from app.schemas import NoveltyLLMResult, SourceEvidenceEntry, DefendedGap

    longformer = ExternalPaper(
        paper_id="arxiv:2004.05150",
        title="Longformer: The Long-Document Transformer",
        abstract=(
            "To address this limitation, we introduce the Longformer with an attention mechanism "
            "that scales linearly with sequence length, making it easy to process documents of "
            "thousands of tokens or longer. Longformer's attention mechanism is a drop-in replacement "
            "for the standard self-attention and combines a local windowed attention with a task motivated"
        ),
        year=2020,
        published_date="2020-04-10",
        url="https://arxiv.org/abs/2004.05150",
        relation="novelty_match",
        source_api="arxiv",
    )
    gap = CandidateGap(
        gap_id="scale-g1",
        lens_id="review",
        lens_name="Critical review",
        title="Long-sequence quadratic self-attention scaling",
        problem="Transformer self-attention has O(n^2) complexity and is evaluated only on short MT sentences.",
        what_not_tested="Machine translation latency/memory trade-offs on >4k-token documents.",
        evidence=[EvidenceItem(page=6, quote="self-attention layer connects all positions with O(1) operations", verified=True)],
        suggested_experiment="Benchmark Transformer vs. sparse/linear attention on >4k-token sequences.",
    )
    d = DefendedGap(gap=gap, verdict="survives", defender_action="keep", challenge="Short sequences only.", citation_ref="Table 1, p.6")

    fake_llm = NoveltyLLMResult(
        status="partly studied",
        broad_question_status="partly studied",
        remaining_test_scope="Controlled MT latency/memory trade-offs at >4k tokens.",
        rationale="Longformer Section 3.1 addresses linear-scaling attention for long documents.",
        closest_paper_ids=[longformer.paper_id],
        source_evidence=[
            SourceEvidenceEntry(
                paper_id=longformer.paper_id,
                supports="Section 3.1 linear-scaling sliding-window + global attention for long documents.",
                does_not_cover="Machine translation latency/memory trade-offs versus vanilla Transformer.",
            )
        ],
    )
    with (
        patch.object(novelty_checker, "search_academic_papers", return_value=([longformer], ["arxiv"], [])),
        patch.object(novelty_checker, "invoke_structured", return_value=(fake_llm, _tel())),
    ):
        chk, rej, _, _ = novelty_checker._check_single_gap_with_tools(
            d, [], "2026-12-30", source_titles=("Attention Is All You Need",), llm=object()
        )

    assert rej is None
    assert chk.novelty_status == "partly studied"
    assert chk.broad_question_status == "partly studied"
    ranked = run_ranker({"run_id": "t-1706", "novelty_gaps": [chk]})["final_gaps"][0]
    assert ranked.finding_kind == "partially_addressed_opportunity"
    assert ranked.paper_grounded is True
    assert ranked.source_evidence[0].paper_id == "arxiv:2004.05150"


def test_missing_or_contradictory_broad_status_never_promotes_novel_opportunity():
    """Conservative regression: if LLM returns missing/contradictory broad_question_status
    alongside related papers or empty source_evidence, Ranker and Novelty Checker MUST NOT
    leave contradictory 'not checked' broad status or promote research_opportunity."""
    from app.services.ranker import run_ranker
    from app.schemas import NoveltyCheckedGap, NoveltyLLMResult, DefendedGap

    p = ExternalPaper(
        paper_id="arxiv:2512.08296",
        title="Towards a Science of Scaling Agent Systems",
        abstract="We introduce quantitative scaling principles for agent systems as a predictive model.",
        year=2025,
        published_date="2025-12-09",
        url="https://arxiv.org/abs/2512.08296",
        relation="novelty_match",
        source_api="arxiv",
    )
    gap = CandidateGap(
        gap_id="g-contra",
        lens_id="review",
        lens_name="Review",
        title="Scaling agent coordination overhead",
        problem="Scaling overhead lacks empirical benchmarks.",
        evidence=[EvidenceItem(page=6, quote="overhead requires benchmarks", verified=True)],
        suggested_experiment="Benchmark scaling overhead.",
    )
    d = DefendedGap(gap=gap, verdict="survives", defender_action="keep", challenge="No benchmarks.", citation_ref="p.6")
    # Contradictory LLM output: status='partly studied', broad_question_status='not checked'
    fake_llm = NoveltyLLMResult(
        status="partly studied",
        broad_question_status="not checked",
        rationale="Touches scaling overhead.",
        closest_paper_ids=[p.paper_id],
        source_evidence=[],
    )
    with (
        patch.object(novelty_checker, "search_academic_papers", return_value=([p], ["arxiv"], [])),
        patch.object(novelty_checker, "invoke_structured", return_value=(fake_llm, _tel())),
    ):
        chk, rej, _, _ = novelty_checker._check_single_gap_with_tools(d, [], "2026-12-30", llm=object())

    assert rej is None
    assert chk.broad_question_status == "partly studied"

    # Even if a caller directly passes empty broad_question_status + 'not found' + closest_work,
    # Ranker MUST still classify as partially_addressed_opportunity (never research_opportunity).
    direct = NoveltyCheckedGap(
        gap=gap,
        defender_action="keep",
        defender_challenge="No benchmarks.",
        novelty_status="not found in searched sources",
        broad_question_status="",
        retrieval_coverage="adequate",
        literature_verified=True,
        closest_work=[p],
    )
    card = run_ranker({"run_id": "t-contra", "novelty_gaps": [direct]})["final_gaps"][0]
    assert card.finding_kind == "partially_addressed_opportunity"
    assert card.broad_question_status == "partly studied"
    assert card.finding_kind != "research_opportunity"


def test_limited_retrieval_never_claims_worldwide_novelty():
    """Insufficient/limited retrieval must NOT produce research_opportunity."""
    from app.services.ranker import run_ranker
    from app.schemas import NoveltyCheckedGap

    item = NoveltyCheckedGap(
        gap=CandidateGap(
            gap_id="g-lim",
            lens_id="l",
            lens_name="Review",
            title="Untested edge-case latency",
            problem="No latency breakdown under bursty inputs.",
            evidence=[EvidenceItem(page=4, quote="bursty traffic not benchmarked", verified=True)],
            suggested_experiment="Measure p99 latency under bursty load.",
        ),
        defender_action="keep",
        defender_challenge="Confirmed absent on p.4.",
        classification="not_evaluated",
        novelty_status="not found in searched sources",
        retrieval_coverage="limited",
        literature_verified=True,
        closest_work=[],
    )
    card = run_ranker({"run_id": "t-lim", "novelty_gaps": [item]})["final_gaps"][0]
    assert card.finding_kind == "paper_level_limitation"
    assert card.finding_kind != "research_opportunity"
    assert "insufficient" in card.novelty_caveat.lower()
    assert card.novelty_score <= 2


def test_unsupported_attribution_plan_vs_claim_is_flagged_for_revision():
    """MOCKED GUARDRAIL TEST: exact quote presence ('We plan to extend...') does NOT
    entail a problem statement asserting 'The paper claims the Transformer generalizes well'."""
    paper = ParsedPaper(
        title="Attention Is All You Need",
        num_pages=10,
        pages=[
            PaperPage(
                page=10,
                text=(
                    "We are excited about the future of attention-based models and plan to apply them "
                    "to other tasks. We plan to extend the Transformer to problems involving input and "
                    "output modalities other than text."
                ),
            )
        ],
    )
    gap = CandidateGap(
        gap_id="review-g3",
        lens_id="review",
        lens_name="Critical review",
        title="Evaluation of Non-Text Modalities",
        problem="The paper claims the Transformer generalizes well to other tasks and modalities, but only tests text.",
        evidence=[
            EvidenceItem(
                page=10,
                quote="We plan to extend the Transformer to problems involving input and output modalities other than text.",
                verified=True,
            )
        ],
        suggested_experiment="Evaluate on speech recognition and image classification.",
    )
    fake_def = DefenderBatchOutput(
        reviews=[
            DefenderBatchItem(
                gap_id="review-g3",
                verdict="survives",
                defender_action="keep",
                challenge="Only text tasks are evaluated.",
                citation_ref="p.10",
                attribution_supported=True,  # Even if LLM misses it, deterministic guard MUST catch it!
            )
        ]
    )
    with patch.object(defender, "invoke_structured", return_value=(fake_def, _tel())):
        res = defender.run_defender({"run_id": "t-attr", "paper": paper, "candidate_gaps": [gap]})

    assert res["defended_gaps"] == []
    assert [g.gap_id for g in res["gaps_to_revise"]] == ["review-g3"]
    assert "unsupported attribution" in res["gaps_to_revise"][0].defender_feedback.lower()


def test_unverified_overlap_cannot_emit_partly_studied_or_narrower_unresolved_test():
    """MOCKED GUARDRAIL TEST (with faithful Whisper 2212.04356 and ViT 2010.11929 metadata):
    when overlap passage verification fails, status is 'not checked', broad_question_status
    is 'not checked', remaining_test_scope is cleared, and caveat says 'not established by this search'."""
    from app.services.ranker import run_ranker
    from app.schemas import NoveltyLLMResult, DefendedGap

    whisper = ExternalPaper(
        paper_id="arxiv:2212.04356",
        title="Robust Speech Recognition via Large-Scale Weak Supervision",
        abstract=(
            "We study the capabilities of speech processing systems trained simply to predict large amounts "
            "of transcripts of audio on the internet. When scaled to 680,000 hours of multilingual and multitask "
            "supervision, the resulting models generalize well to standard benchmarks"
        ),
        year=2022,
        published_date="2022-12-06",
        url="https://arxiv.org/abs/2212.04356",
        relation="novelty_match",
        source_api="arxiv",
    )
    vit = ExternalPaper(
        paper_id="arxiv:2010.11929",
        title="An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale",
        abstract=(
            "While the Transformer architecture has become the de-facto standard for natural language processing "
            "tasks, its applications to computer vision remain limited."
        ),
        year=2020,
        published_date="2020-10-22",
        url="https://arxiv.org/abs/2010.11929",
        relation="novelty_match",
        source_api="arxiv",
    )
    gap = CandidateGap(
        gap_id="review-g3",
        lens_id="review",
        lens_name="Critical review",
        title="Evaluation of Non-Text Modalities (Images, Audio, and Video)",
        problem="Evaluations are restricted to text tasks; non-text modalities are planned for future work.",
        what_not_tested="Empirical evaluation on images, audio, or video.",
        evidence=[EvidenceItem(page=10, quote="We plan to extend the Transformer to problems involving input and output modalities other than text.", verified=True)],
        suggested_experiment="Adapt Transformer to audio or image patches.",
    )
    d = DefendedGap(gap=gap, verdict="survives", defender_action="keep", challenge="Text only.", citation_ref="p.10")
    fake_llm = NoveltyLLMResult(
        status="already studied",
        broad_question_status="partly studied",
        overlap_quote="non-existent abstract passage that fails verification",
        remaining_test_scope="Empirical evaluation on images, audio, or video.",
        rationale="Overlap suspected.",
        closest_paper_ids=[whisper.paper_id, vit.paper_id],
    )
    with (
        patch.object(novelty_checker, "search_academic_papers", return_value=([whisper, vit], ["arxiv"], [])),
        patch.object(novelty_checker, "invoke_structured", return_value=(fake_llm, _tel())),
    ):
        chk, rej, _, _ = novelty_checker._check_single_gap_with_tools(
            d, [], "2026-12-30", source_titles=("Attention Is All You Need",), llm=object()
        )

    assert rej is None
    assert chk.novelty_status == "not checked"
    assert chk.broad_question_status == "not checked"
    assert chk.remaining_test_scope == ""
    assert "not established by this search" in chk.novelty_rationale.lower()

    card = run_ranker({"run_id": "t-unv-ov", "novelty_gaps": [chk]})["final_gaps"][0]
    assert card.finding_kind == "paper_level_limitation"
    assert card.broad_question_status == "not checked"
    assert card.remaining_test_scope == ""
    assert "not established by this search" in card.novelty_caveat.lower()


def test_math_footnote_formatting_keeps_strict_verbatim_rejection_with_hint():
    """Strict verbatim check MUST still reject non-verbatim math/footnote text,
    while attaching an honest diagnostic hint."""
    from app.services.verifier import verify_quote_on_page

    paper = ParsedPaper(
        title="Attention Is All You Need",
        num_pages=4,
        pages=[
            PaperPage(page=1, text="p1"),
            PaperPage(page=2, text="p2"),
            PaperPage(page=3, text="p3"),
            PaperPage(page=4, text="We suspect that for large values of dk, the dot products grow large in magnitude, pushing the softmax function into regions where it has extremely small gradients4."),
        ],
    )
    ok, note = verify_quote_on_page(
        paper,
        4,
        "We suspect that for large values of d_k, the dot products grow large in magnitude, pushing the softmax function into regions where it has extremely small gradients^4.",
    )
    assert ok is False
    assert "math/footnote" in note.lower()


def test_audited_1706_citations_clear_unverified_source_evidence_and_preserve_scoped_overlap():
    """MOCKED GUARDRAIL TEST using faithful arXiv metadata & verbatim abstract excerpts for
    2501.01039 (MSWA), 2605.00768 (Expressivity of Local Attention), and 2010.13154 (SepFormer).
    (1) When overlap_quote fails verification, source_evidence and remaining_test_scope MUST be
        cleared so titles alone never manufacture verified evidence.
    (2) When a real study supports scoped partial overlap (e.g. SepFormer on WSJ0 speech separation),
        it produces partially_addressed_opportunity, never unqualified research_opportunity."""
    from app.services.ranker import run_ranker
    from app.schemas import NoveltyLLMResult, SourceEvidenceEntry, DefendedGap

    p_mswa = ExternalPaper(
        paper_id="arxiv:2501.01039",
        title="MSWA: Refining Local Attention with Multi-ScaleWindow Attention",
        abstract=(
            "Sliding window attention (SWA) solves this problem by restricting the attention range to a "
            "fixed-size local context window. Nevertheless, SWA employs a uniform window size for each head "
            "in each layer, making it inefficient in capturing context of varying scales. To mitigate this "
            "limitation, we propose Multi-Scale Window Attention (MSWA) which applies diverse window sizes "
            "across heads and layers in the Transformer."
        ),
        year=2025,
        published_date="2025-01-02",
        url="https://arxiv.org/abs/2501.01039",
        relation="novelty_match",
        source_api="arxiv",
    )
    p_expr = ExternalPaper(
        paper_id="arxiv:2605.00768",
        title="Characterizing the Expressivity of Local Attention in Transformers",
        abstract=(
            "One common variant of attention is called local attention, which restricts each token to "
            "aggregating information from a bounded window of predecessors, reducing the quadratic cost "
            "of global attention to linear. Although this restriction is usually motivated by efficiency, "
            "it has also been found to improve model quality, a phenomenon that has so far lacked a "
            "satisfactory explanation."
        ),
        year=2026,
        published_date="2026-05-01",
        url="https://arxiv.org/abs/2605.00768",
        relation="novelty_match",
        source_api="arxiv",
    )
    p_sep = ExternalPaper(
        paper_id="arxiv:2010.13154",
        title="Attention is All You Need in Speech Separation",
        abstract=(
            "In this paper, we propose the SepFormer, a novel RNN-free Transformer-based neural network "
            "for speech separation. The SepFormer learns short and long-term dependencies with a multi-scale "
            "approach that employs transformers. The proposed model achieves state-of-the-art (SOTA) "
            "performance on the standard WSJ0-2/3mix datasets."
        ),
        year=2020,
        published_date="2020-10-25",
        url="https://arxiv.org/abs/2010.13154",
        relation="novelty_match",
        source_api="arxiv",
    )

    # Case 1: unverified overlap_quote MUST clear source_evidence & remaining_test_scope
    gap_local = CandidateGap(
        gap_id="review-g1",
        lens_id="review",
        lens_name="Critical review",
        title="Empirical Evaluation of Restricted Self-Attention",
        problem="Local attention window tradeoff is discussed without controlled WMT encoder-decoder ablations.",
        what_not_tested="Controlled WMT encoder-decoder ablation comparing local vs global attention.",
        evidence=[EvidenceItem(page=7, quote="restricting self-attention to a neighborhood", verified=True)],
        suggested_experiment="Benchmark local window sizes on WMT14 EN-DE.",
    )
    d_local = DefendedGap(gap=gap_local, verdict="survives", defender_action="keep", challenge="No local ablation.", citation_ref="p.7")
    fake_unverified = NoveltyLLMResult(
        status="already studied",
        broad_question_status="partly studied",
        overlap_quote="this fabricated quote does not appear in either abstract",
        remaining_test_scope="Controlled WMT encoder-decoder ablation.",
        rationale="Suspected overlap from titles.",
        closest_paper_ids=[p_mswa.paper_id, p_expr.paper_id],
        source_evidence=[
            SourceEvidenceEntry(
                paper_id=p_mswa.paper_id,
                title=p_mswa.title,
                supports="Multi-scale windows in language modeling.",
                does_not_cover="WMT14 encoder-decoder ablation.",
            )
        ],
    )
    with (
        patch.object(novelty_checker, "search_academic_papers", return_value=([p_mswa, p_expr], ["arxiv"], [])),
        patch.object(novelty_checker, "invoke_structured", return_value=(fake_unverified, _tel())),
    ):
        chk1, rej1, _, _ = novelty_checker._check_single_gap_with_tools(
            d_local, [], "2026-12-30", source_titles=("Attention Is All You Need",), llm=object()
        )
    assert rej1 is None
    assert chk1.novelty_status == "not checked"
    assert chk1.broad_question_status == "not checked"
    assert chk1.remaining_test_scope == ""
    assert chk1.source_evidence == []
    assert "not established by this search" in chk1.novelty_rationale.lower()

    # Case 2: verified scoped partial overlap preserves scope distinction & avoids research_opportunity
    gap_mod = CandidateGap(
        gap_id="review-g2",
        lens_id="review",
        lens_name="Critical review",
        title="Transformer Generalization to Speech Tasks",
        problem="The paper only evaluates text tasks and plans non-text modalities as future work.",
        what_not_tested="Matched encoder-decoder evaluation across every non-text modality.",
        evidence=[EvidenceItem(page=10, quote="We plan to extend the Transformer to problems involving input and output modalities other than text.", verified=True)],
        suggested_experiment="Evaluate Transformer variants on speech and vision benchmarks.",
    )
    d_mod = DefendedGap(gap=gap_mod, verdict="survives", defender_action="keep", challenge="Text only.", citation_ref="p.10")
    fake_partial = NoveltyLLMResult(
        status="partly studied",
        broad_question_status="partly studied",
        remaining_test_scope="Matched encoder-decoder evaluation across every non-text modality.",
        rationale="SepFormer applies a Transformer-based architecture to speech separation on WSJ0-2/3mix.",
        closest_paper_ids=[p_sep.paper_id],
        source_evidence=[
            SourceEvidenceEntry(
                paper_id=p_sep.paper_id,
                title=p_sep.title,
                supports="RNN-free Transformer-based speech separation on WSJ0-2/3mix datasets.",
                does_not_cover="Every non-text modality or the exact WMT-style encoder-decoder setup.",
            )
        ],
    )
    with (
        patch.object(novelty_checker, "search_academic_papers", return_value=([p_sep], ["arxiv"], [])),
        patch.object(novelty_checker, "invoke_structured", return_value=(fake_partial, _tel())),
    ):
        chk2, rej2, _, _ = novelty_checker._check_single_gap_with_tools(
            d_mod, [], "2026-12-30", source_titles=("Attention Is All You Need",), llm=object()
        )
    assert rej2 is None
    assert chk2.novelty_status == "partly studied"
    assert len(chk2.source_evidence) == 1
    assert "WSJ0" in chk2.source_evidence[0].supports
    assert "does_not_cover" in chk2.source_evidence[0].model_dump()

    card2 = run_ranker({"run_id": "t-sep-scope", "novelty_gaps": [chk2]})["final_gaps"][0]
    assert card2.finding_kind == "partially_addressed_opportunity"
    assert card2.finding_kind != "research_opportunity"
    assert card2.broad_question_status == "partly studied"


def test_comparative_claim_missing_matched_control_is_flagged_for_revision():
    """MOCKED GUARDRAIL TEST: An A-vs-B comparative claim whose suggested_experiment
    trains only one arm (no matched control/baseline) MUST be routed for revision on pass 0
    and carry an explicit caveat on pass 1."""
    paper = ParsedPaper(
        title="Example Attention Study",
        num_pages=4,
        pages=[PaperPage(page=4, text="We suspect that for large values of dk, dot products grow large.")],
    )
    single_arm_gap = CandidateGap(
        gap_id="ctrl-g1",
        lens_id="review",
        lens_name="Critical review",
        title="Scaled vs. unscaled dot-product attention",
        problem="Scaled vs unscaled attention across dk is not compared directly.",
        evidence=[EvidenceItem(page=4, quote="We suspect that for large values of dk, dot products grow large.", verified=True)],
        suggested_experiment="Train only unscaled models across dk values and measure gradient norms and BLEU.",
    )
    fake_def = DefenderBatchOutput(
        reviews=[
            DefenderBatchItem(
                gap_id="ctrl-g1",
                verdict="survives",
                defender_action="keep",
                challenge="No direct comparison found.",
                citation_ref="p.4",
            )
        ]
    )
    with patch.object(defender, "invoke_structured", return_value=(fake_def, _tel())):
        res0 = defender.run_defender({"run_id": "t-ctrl-0", "paper": paper, "candidate_gaps": [single_arm_gap]})
    assert res0["defended_gaps"] == []
    assert [g.gap_id for g in res0["gaps_to_revise"]] == ["ctrl-g1"]
    assert "matched control" in res0["gaps_to_revise"][0].defender_feedback.lower()

    # Pass 1: if still single-arm after revision, it survives with an explicit caveat (never silent)
    revised = single_arm_gap.model_copy(update={"revision_count": 1})
    with patch.object(defender, "invoke_structured", return_value=(fake_def, _tel())):
        res1 = defender.run_defender({"run_id": "t-ctrl-1", "paper": paper, "candidate_gaps": [revised]})
    assert len(res1["defended_gaps"]) == 1
    assert "experiment design caveat" in res1["defended_gaps"][0].challenge.lower()


def test_hypothesis_quote_alone_does_not_prove_paper_wide_absence():
    """MOCKED GUARDRAIL TEST: A 'We suspect...' quote supports a stated hypothesis,
    NOT by itself proof that no comparison exists anywhere in the paper."""
    paper = ParsedPaper(
        title="Example Attention Study",
        num_pages=4,
        pages=[PaperPage(page=4, text="We suspect that for large values of dk, dot products grow large.")],
    )
    gap = CandidateGap(
        gap_id="hyp-g1",
        lens_id="review",
        lens_name="Critical review",
        title="Attention scaling hypothesis",
        problem="No comparison exists anywhere in the paper evaluating attention scaling.",
        evidence=[EvidenceItem(page=4, quote="We suspect that for large values of dk, dot products grow large.", verified=True)],
        suggested_experiment="Compare scaled and unscaled attention with a matched baseline.",
    )
    fake_def = DefenderBatchOutput(
        reviews=[
            DefenderBatchItem(
                gap_id="hyp-g1",
                verdict="survives",
                defender_action="keep",
                challenge="No scaling ablation located.",
                citation_ref="",
            )
        ]
    )
    with patch.object(defender, "invoke_structured", return_value=(fake_def, _tel())):
        res = defender.run_defender({"run_id": "t-hyp", "paper": paper, "candidate_gaps": [gap]})
    assert len(res["defended_gaps"]) == 1
    d = res["defended_gaps"][0]
    assert d.defender_action == "not checked"
    assert "hypothesis only" in d.support_check_note.lower()
    assert "evidence ledger" in d.support_check_note.lower()


def test_novelty_queries_filter_discourse_and_hedging_verbs():
    """Search queries should exclude hedging/reporting/evaluative words that hurt recall."""
    queries = novelty_checker._build_gap_keyword_queries(
        "Empirical Verification of Scaled Dot-Product Attention Without Scaling",
        "The paper hypothesizes that unscaled attention performs worse than scaled attention for large dk.",
        source_title="Attention Is All You Need",
    )
    joined = " ".join(queries).lower()
    assert queries
    for bad in ("hypothesizes", "performs", "worse", "verification", "empirical"):
        assert bad not in joined, f"Unexpected noisy term {bad!r} in queries: {queries}"
    assert any("dot-product" in q or "scaled" in q for q in queries)


def test_markdown_export_includes_search_queries_for_unverified_candidates():
    """Exported Markdown must faithfully preserve search_queries and closest_work for Unresolved items."""
    from app.schemas import FinalGapCard, GapScholarResult
    from app.services.markdown_export import build_markdown_report

    uc = FinalGapCard(
        gap_id="uc-1",
        rank=1,
        lens_name="Critical review",
        title="Unresolved scaling check",
        problem="No scaling comparison located.",
        finding_kind="paper_level_limitation",
        novelty_status="not checked",
        confidence="low",
        search_queries=["scaled dot-product attention", "dot-product attention gradients"],
        suggested_experiment="Compare scaled vs unscaled attention with matched baselines.",
        closest_work=[
            ExternalPaper(
                paper_id="arxiv:2501.01039",
                title="MSWA: Refining Local Attention with Multi-ScaleWindow Attention",
                published_date="2025-01-02",
                url="https://arxiv.org/abs/2501.01039",
                relation="novelty_match",
                source_api="arxiv",
            )
        ],
        evidence=[EvidenceItem(page=4, quote="We suspect dot products grow large.", verified=True)],
        evidence_score=3,
        novelty_score=1,
        feasibility_score=3,
        overall_score=2.5,
    )
    res = GapScholarResult(
        run_id="exp-1",
        paper_title="Test Paper",
        paper_source="https://arxiv.org/pdf/1706.03762",
        num_pages=10,
        model="gemini:test",
        total_tokens=100,
        elapsed_ms=1000,
        unverified_candidates=[uc],
    )
    md = build_markdown_report(res)
    assert "## Unverified Candidates (1)" in md
    assert "scaled dot-product attention" in md
    assert "dot-product attention gradients" in md
    assert "MSWA: Refining Local Attention with Multi-ScaleWindow Attention" in md


def test_efficient_attention_counterexamples_prevent_naive_novelty():
    """MOCKED GUARDRAIL TEST using faithful arXiv metadata & verbatim abstract excerpts for
    Longformer (2004.05150), FlashAttention (2205.14135), and ALiBi (2108.12409).
    Broad local attention, IO-aware exact attention, or length extrapolation MUST NOT be
    promoted to 'research_opportunity', and fabricated citation IDs MUST be dropped."""
    from app.services.ranker import run_ranker
    from app.schemas import NoveltyLLMResult, SourceEvidenceEntry, DefendedGap

    longformer = ExternalPaper(
        paper_id="arxiv:2004.05150",
        title="Longformer: The Long-Document Transformer",
        abstract=(
            "To address this limitation, we introduce the Longformer with an attention mechanism that "
            "scales linearly with sequence length, making it easy to process documents of thousands of "
            "tokens or longer. Longformer's attention mechanism is a drop-in replacement for the standard "
            "self-attention and combines a local windowed attention with a task motivated global attention."
        ),
        year=2020,
        published_date="2020-04-10",
        url="https://arxiv.org/abs/2004.05150",
        relation="novelty_match",
        source_api="arxiv",
        from_cache=False,
        retrieved_at="2026-12-30T11:30:00+00:00",
    )
    flash = ExternalPaper(
        paper_id="arxiv:2205.14135",
        title="FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness",
        abstract=(
            "We propose FlashAttention, an IO-aware exact attention algorithm that uses tiling to reduce "
            "the number of memory reads/writes between GPU high bandwidth memory (HBM) and GPU on-chip SRAM."
        ),
        year=2022,
        published_date="2022-05-27",
        url="https://arxiv.org/abs/2205.14135",
        relation="novelty_match",
        source_api="arxiv",
        from_cache=False,
        retrieved_at="2026-12-30T11:30:00+00:00",
    )
    alibi = ExternalPaper(
        paper_id="arxiv:2108.12409",
        title="Train Short, Test Long: Attention with Linear Biases Enables Input Length Extrapolation",
        abstract=(
            "ALiBi does not add positional embeddings to word embeddings; instead, it biases query-key "
            "attention scores with a penalty that is proportional to their distance."
        ),
        year=2021,
        published_date="2021-08-27",
        url="https://arxiv.org/abs/2108.12409",
        relation="novelty_match",
        source_api="arxiv",
        from_cache=False,
        retrieved_at="2026-12-30T11:30:00+00:00",
    )
    gap = CandidateGap(
        gap_id="eff-g1",
        lens_id="review",
        lens_name="Critical review",
        title="Efficient long-sequence attention and length extrapolation",
        problem="Standard self-attention scales quadratically and does not extrapolate to longer sequences.",
        what_not_tested="Matched memory/latency/quality benchmark comparing IO-aware tiling vs windowed + length extrapolation on specific streaming workloads.",
        evidence=[EvidenceItem(page=7, quote="restricting self-attention to a neighborhood", verified=True)],
        suggested_experiment="Compare matched baselines across FlashAttention, Longformer, and ALiBi on streaming sequences.",
    )
    d = DefendedGap(gap=gap, verdict="survives", defender_action="keep", challenge="Paper mentions restricted attention.", citation_ref="p.7")
    fake_llm = NoveltyLLMResult(
        status="not found in searched sources",  # Optimistic LLM must be downgraded!
        broad_question_status="partly studied",
        remaining_test_scope="Matched comparison on specific streaming workloads.",
        rationale="Several efficient-attention mechanisms exist.",
        closest_paper_ids=[longformer.paper_id, flash.paper_id, alibi.paper_id, "arxiv:FAKE-00000"],
        source_evidence=[
            SourceEvidenceEntry(
                paper_id=longformer.paper_id,
                title=longformer.title,
                supports="Linear-time local windowed + global attention.",
                does_not_cover="Streaming workload comparison against IO-aware tiling.",
            ),
            SourceEvidenceEntry(
                paper_id="arxiv:FAKE-00000",
                title="Fabricated Paper",
                supports="Should be dropped.",
                does_not_cover="N/A",
            ),
        ],
    )
    with (
        patch.object(novelty_checker, "search_academic_papers", return_value=([longformer, flash, alibi], ["arxiv"], [])),
        patch.object(novelty_checker, "invoke_structured", return_value=(fake_llm, _tel())),
    ):
        chk, rej, _, _ = novelty_checker._check_single_gap_with_tools(
            d,
            [],
            "2026-12-30",
            source_titles=("Attention Is All You Need",),
            research_question="Which limitations remain unresolved in existing efficient-attention approaches?",
            llm=object(),
        )
    assert rej is None
    assert chk.novelty_status == "partly studied"
    assert chk.freshness_status == "live"
    assert chk.searched_at != ""
    assert "arxiv" in chk.sources_queried
    # Fabricated ID dropped from both closest_work and source_evidence
    assert "arxiv:FAKE-00000" not in {p.paper_id for p in chk.closest_work}
    assert "arxiv:FAKE-00000" not in {se.paper_id for se in chk.source_evidence}
    assert {p.paper_id for p in chk.closest_work} == {"arxiv:2004.05150", "arxiv:2205.14135", "arxiv:2108.12409"}

    card = run_ranker({"run_id": "t-eff", "novelty_gaps": [chk]})["final_gaps"][0]
    assert card.finding_kind == "partially_addressed_opportunity"
    assert card.finding_kind != "research_opportunity"


def test_stale_cache_only_never_promotes_not_found_to_novel_opportunity():
    """Stale/cached-only results MUST fail closed to 'not checked' and never claim novelty."""
    from app.services.ranker import run_ranker
    from app.schemas import NoveltyLLMResult, DefendedGap

    cached_paper = ExternalPaper(
        paper_id="arxiv:2004.05150",
        title="Longformer: The Long-Document Transformer",
        abstract="Longformer introduces linear-scaling local windowed attention with task motivated global attention.",
        year=2020,
        published_date="2020-04-10",
        url="https://arxiv.org/abs/2004.05150",
        relation="novelty_match",
        source_api="arxiv",
        from_cache=True,
        retrieved_at="2026-12-01T00:00:00+00:00",
    )
    gap = CandidateGap(
        gap_id="cache-g1",
        lens_id="review",
        lens_name="Critical review",
        title="Windowed attention overhead",
        problem="Local attention window tradeoff not benchmarked.",
        evidence=[EvidenceItem(page=7, quote="restricting self-attention to a neighborhood", verified=True)],
        suggested_experiment="Compare windowed vs full attention baselines.",
    )
    d = DefendedGap(gap=gap, verdict="survives", defender_action="keep", challenge="No benchmark.", citation_ref="p.7")
    fake_llm = NoveltyLLMResult(
        status="not found in searched sources",
        broad_question_status="not found in searched sources",
        rationale="No match found in cached pool.",
        closest_paper_ids=[],
    )
    with (
        patch.object(novelty_checker, "search_academic_papers", return_value=([cached_paper], ["arxiv"], [])),
        patch.object(novelty_checker, "invoke_structured", return_value=(fake_llm, _tel())),
    ):
        chk, rej, _, _ = novelty_checker._check_single_gap_with_tools(
            d, [], "2026-12-30", source_titles=("Attention Is All You Need",), llm=object()
        )
    assert rej is None
    assert chk.freshness_status == "stale_cache_only"
    assert chk.novelty_status == "not checked"
    assert "not established by this search" in chk.novelty_rationale.lower()

    card = run_ranker({"run_id": "t-cache", "novelty_gaps": [chk]})["final_gaps"][0]
    assert card.finding_kind == "paper_level_limitation"
    assert card.finding_kind != "research_opportunity"


def test_research_question_guides_competing_queries_and_export_provenance():
    """Optional research_question generates up to 3 queries and appears in Markdown provenance."""
    from app.schemas import FinalGapCard, GapScholarResult
    from app.services.markdown_export import build_markdown_report

    rq = "Which limitations remain unresolved in existing efficient-attention approaches?"
    queries = novelty_checker._build_gap_keyword_queries(
        "Long-sequence memory overhead",
        "Self-attention memory grows quadratically with sequence length.",
        source_title="Attention Is All You Need",
        research_question=rq,
    )
    assert 2 <= len(queries) <= 3
    assert any("efficient-attention" in q for q in queries)

    uc = FinalGapCard(
        gap_id="uc-prov",
        rank=1,
        lens_name="Critical review",
        title="Streaming efficient-attention test",
        problem="No streaming test.",
        finding_kind="paper_level_limitation",
        novelty_status="not checked",
        confidence="low",
        searched_at="2026-12-30T11:30:00+00:00",
        freshness_status="mixed_live_and_cache",
        sources_queried=["openalex", "arxiv"],
        partial_failures=["Semantic Scholar rate limited (429); falling back to OpenAlex."],
        search_queries=queries,
        suggested_experiment="Compare matched streaming baselines.",
        evidence=[EvidenceItem(page=7, quote="restricting self-attention to a neighborhood", verified=True)],
        evidence_score=3,
        novelty_score=1,
        feasibility_score=3,
        overall_score=2.5,
    )
    md = build_markdown_report(
        GapScholarResult(
            run_id="prov-1",
            paper_title="Attention Is All You Need",
            paper_source="https://arxiv.org/pdf/1706.03762",
            num_pages=15,
            research_question=rq,
            model="gemini:test",
            total_tokens=100,
            elapsed_ms=1000,
            unverified_candidates=[uc],
        )
    )
    assert rq in md
    assert "mixed_live_and_cache" in md
    assert "2026-12-30T11:30:00+00:00" in md
    assert "openalex, arxiv" in md
    assert "Semantic Scholar rate limited (429)" in md


def test_query_dedup_eliminates_redundant_hyphen_tokens():
    """Hyphenated terms like 'efficient-attention' must not repeat standalone 'attention'."""
    queries = novelty_checker._build_gap_keyword_queries(
        "Evaluation of Restricted Self-Attention Scaling",
        "Restricted attention is proposed as future work for long sequences.",
        source_title="Attention Is All You Need",
        research_question="Which limitations remain unresolved in existing efficient-attention approaches?",
    )
    assert queries
    for q in queries:
        toks = q.split()
        assert len(toks) == len(set(toks)), f"Duplicate tokens in {q!r}"
        if "efficient-attention" in toks or "self-attention" in toks:
            assert "attention" not in toks, f"Redundant 'attention' alongside compound term in {q!r}"
        for noisy in ("future", "work", "restricting"):
            assert noisy not in toks, f"Noisy term {noisy!r} in {q!r}"


def test_literature_first_discovery_verifies_excerpts_and_competing_work():
    """MOCKED GUARDRAIL TEST using faithful arXiv metadata & verbatim abstract excerpts for:
    - Tactic (arXiv:2502.12216v1, 2025-02-17)
    - Efficient Attention Survey (arXiv:2507.19595v3, 2025-07-25)
    - MiniMax Sparse Attention 2 (arXiv:2612.07395v1, 2026-12-04)
    Verifies:
    (1) Follow-up opportunities do NOT require a fake base-paper quote (origin='literature_followup').
    (2) Fabricated excerpts or unreturned source IDs are dropped immediately.
    (3) Independent competing-work check classifies scoped partial overlap as
        partially_addressed_opportunity, never unqualified research_opportunity."""
    from app.services.literature_discovery import (
        CompetingCheckOutput,
        FollowUpDiscoveryOutput,
        FollowUpOpportunityDraft,
        discover_followup_opportunities,
    )
    from app.services.ranker import run_ranker
    from app.schemas import SourceEvidenceEntry

    tactic = ExternalPaper(
        paper_id="arxiv:2502.12216",
        title="Tactic: Adaptive Sparse Attention with Clustering and Distribution Fitting for Long-Context LLMs",
        abstract=(
            "Prior methods enforce fixed token budgets for sparse attention, assuming a set number of tokens "
            "can approximate full attention. However, these methods overlook variations in the importance of "
            "attention across heads, layers, and contexts. To address these limitations, we propose Tactic, "
            "a sparsity-adaptive and calibration-free sparse attention mechanism that dynamically selects tokens "
            "based on their cumulative attention scores rather than a fixed token budget."
        ),
        year=2025,
        published_date="2025-02-17",
        url="https://arxiv.org/abs/2502.12216",
        relation="novelty_match",
        source_api="arxiv",
        from_cache=False,
        retrieved_at="2026-12-30T11:35:00+00:00",
    )
    survey = ExternalPaper(
        paper_id="arxiv:2507.19595",
        title="Efficient Attention Mechanisms for Large Language Models: A Survey",
        abstract=(
            "Sparse attention techniques, in contrast, limit attention computation to selected subsets of tokens "
            "based on fixed patterns, block-wise routing, or clustering strategies, enhancing efficiency"
        ),
        year=2025,
        published_date="2025-07-25",
        url="https://arxiv.org/abs/2507.19595",
        relation="novelty_match",
        source_api="arxiv",
        from_cache=False,
        retrieved_at="2026-12-30T11:35:00+00:00",
    )
    msa2 = ExternalPaper(
        paper_id="arxiv:2612.07395",
        title="MiniMax Sparse Attention 2: Hardware-Efficient Long-Context Modeling at Frontier Scale",
        abstract=(
            "Sparse attention bounds the number of tokens each query attends to, yet reducing theoretical FLOPs "
            "does not automatically translate into end-to-end speedups. On modern GPUs, realized efficiency is "
            "governed by matrix-units arithmetic intensity, special-function hardware throughput, and the "
            "orchestration of computation, communication, and memory access."
        ),
        year=2026,
        published_date="2026-12-04",
        url="https://arxiv.org/abs/2612.07395",
        relation="novelty_match",
        source_api="arxiv",
        from_cache=False,
        retrieved_at="2026-12-30T11:35:00+00:00",
    )

    drafts = FollowUpDiscoveryOutput(
        opportunities=[
            # Valid verbatim excerpt from MSA2
            FollowUpOpportunityDraft(
                title="Theoretical FLOPs vs. realized GPU speedups in sparse attention",
                problem="Theoretical FLOP reductions do not automatically translate into end-to-end GPU speedups.",
                what_not_tested="Matched end-to-end latency comparison against adaptive sparse selection across hardware tiers.",
                source_paper_id=msa2.paper_id,
                verbatim_excerpt="reducing theoretical FLOPs does not automatically translate into end-to-end speedups",
                suggested_experiment="Benchmark MSA2 and Tactic with matched full-attention baselines across GPU memory tiers.",
                is_author_limitation=True,
            ),
            # Fabricated excerpt -> MUST be dropped
            FollowUpOpportunityDraft(
                title="Fabricated quote opportunity",
                problem="Fake problem.",
                source_paper_id=survey.paper_id,
                verbatim_excerpt="this exact sentence does not appear anywhere in the survey abstract",
                suggested_experiment="Run a fake test.",
            ),
            # Fabricated paper ID -> MUST be dropped
            FollowUpOpportunityDraft(
                title="Fabricated paper opportunity",
                problem="Fake problem.",
                source_paper_id="arxiv:FAKE-99999",
                verbatim_excerpt="reducing theoretical FLOPs does not automatically translate into end-to-end speedups",
                suggested_experiment="Run a fake test.",
            ),
        ]
    )
    competing = CompetingCheckOutput(
        status="partly studied",
        broad_question_status="partly studied",
        remaining_test_scope="Matched latency comparison across adaptive sparse selection and hardware-co-designed kernels.",
        rationale="Tactic addresses adaptive token selection; hardware-level end-to-end comparison remains scoped.",
        competing_paper_ids=[tactic.paper_id, "arxiv:FAKE-12345"],
        source_evidence=[
            SourceEvidenceEntry(
                paper_id=tactic.paper_id,
                title=tactic.title,
                supports="Sparsity-adaptive dynamic token selection across heads, layers, and contexts.",
                does_not_cover="Cross-GPU arithmetic-intensity comparison with MSA2.",
            )
        ],
    )

    with (
        patch("app.services.literature_discovery.search_academic_papers", return_value=([tactic, survey, msa2], ["arxiv"], [])),
        patch("app.services.literature_discovery.invoke_structured", side_effect=[(drafts, _tel()), (competing, _tel())]),
    ):
        gaps, warns, calls = discover_followup_opportunities(
            "Which limitations remain unresolved in existing efficient-attention approaches?",
            source_titles=("Attention Is All You Need",),
            llm=object(),
        )

    assert len(gaps) == 1
    assert gaps[0].gap.origin == "literature_followup"
    assert gaps[0].novelty_status == "partly studied"
    assert gaps[0].freshness_status == "live"
    assert any("not found verbatim" in w for w in warns)
    assert any("unverified citation id" in w.lower() for w in warns)
    assert "arxiv:FAKE-12345" not in {p.paper_id for p in gaps[0].closest_work}
    assert len(calls) >= 2

    card = run_ranker({"run_id": "t-lit-fu", "novelty_gaps": gaps})["final_gaps"][0]
    assert card.origin == "literature_followup"
    assert card.finding_kind == "partially_addressed_opportunity"
    assert card.finding_kind != "research_opportunity"


def test_literature_first_discovery_fails_closed_on_incomplete_search():
    """When APIs fail or return stale cache only, literature-first discovery never claims novelty."""
    from app.services.literature_discovery import (
        CompetingCheckOutput,
        FollowUpDiscoveryOutput,
        FollowUpOpportunityDraft,
        discover_followup_opportunities,
    )

    cached_msa2 = ExternalPaper(
        paper_id="arxiv:2612.07395",
        title="MiniMax Sparse Attention 2",
        abstract="reducing theoretical FLOPs does not automatically translate into end-to-end speedups on modern GPUs.",
        year=2026,
        published_date="2026-12-04",
        url="https://arxiv.org/abs/2612.07395",
        relation="novelty_match",
        source_api="arxiv",
        from_cache=True,
        retrieved_at="2026-12-01T00:00:00+00:00",
    )
    other = ExternalPaper(
        paper_id="arxiv:2507.19595",
        title="Efficient Attention Survey",
        abstract="Sparse attention limits attention computation to selected subsets of tokens.",
        year=2025,
        published_date="2025-07-25",
        url="https://arxiv.org/abs/2507.19595",
        relation="novelty_match",
        source_api="arxiv",
        from_cache=True,
        retrieved_at="2026-12-01T00:00:00+00:00",
    )
    drafts = FollowUpDiscoveryOutput(
        opportunities=[
            FollowUpOpportunityDraft(
                title="GPU speedup gap",
                problem="FLOPs do not equal speedup.",
                source_paper_id=cached_msa2.paper_id,
                verbatim_excerpt="reducing theoretical FLOPs does not automatically translate into end-to-end speedups",
                suggested_experiment="Benchmark with matched baselines.",
            )
        ]
    )
    competing = CompetingCheckOutput(status="not found in searched sources", rationale="No match in cache.")
    with (
        patch("app.services.literature_discovery.search_academic_papers", return_value=([cached_msa2, other], ["arxiv"], ["Semantic Scholar rate limited (429); falling back to OpenAlex."])),
        patch("app.services.literature_discovery.invoke_structured", side_effect=[(drafts, _tel()), (competing, _tel())]),
    ):
        gaps, warns, _ = discover_followup_opportunities(
            "Which limitations remain unresolved in existing efficient-attention approaches?",
            llm=object(),
        )
    assert len(gaps) == 1
    assert gaps[0].freshness_status == "stale_cache_only"
    assert gaps[0].novelty_status == "not checked"
    assert gaps[0].literature_verified is False
    assert any("429" in w for w in warns)
