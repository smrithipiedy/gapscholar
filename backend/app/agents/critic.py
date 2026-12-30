"""One critic owns discovery and the bounded revision pass."""

from __future__ import annotations

import json

from langchain_core.prompts import ChatPromptTemplate

from app.schemas import (
    CandidateGap,
    CitationScoutOutput,
    CriticOutput,
    ExternalPaper,
    ParsedPaper,
    ReaderOutput,
    RejectedGap,
    ReviewLens,
)
from app.services.llm import (
    DATA_SECURITY_RULE,
    get_effective_max_chars,
    invoke_structured,
    wrap_external_papers,
    wrap_paper_data,
)
from app.services.logger import get_logger
from app.services.pdf_loader import format_paper_with_pages
from app.services.verifier import (
    format_component_io,
    format_evidence_ledger,
    verify_evidence_list,
)

CRITIC_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        (
            "You are a specialist Critic agent in GapScholar reviewing the scope and evidence of a paper.\n"
            f"{DATA_SECURITY_RULE}\n\n"
            "Read the available paper excerpts, the Evidence Ledger, and each component's "
            "REAL inputs and outputs. THEN propose up to 5 distinct concrete, high-impact research gaps visible through "
            "your assigned lens. Returning 0 gaps is allowed if the lens finds no well-supported gap.\n"
            "Support ALL paper types: experimental, theoretical, conceptual, architectural, and survey papers. "
            "Experiments are NOT required to propose a valid candidate gap — for non-experimental papers, focus on "
            "unstated assumptions, unvalidated claims/proposals, missing evaluations, limitations, and future work.\n"
            "Consider only applicable checks. Label engineering improvements explicitly in the title.\n"
            "- Claims without a matching experiment ('none' or 'partial' support in the ledger).\n"
            "- Missing metrics (e.g., precision/recall/F1, calibration, error breakdown, or failure-mode metrics).\n"
            "- Trivial baselines computed from dataset statistics (majority class, random, class-prior, mean/median, frequency, or un-ablated).\n"
            "- Realistic input noise (typos, ambiguity, noisy labels, missing context, or distribution/corrupted input shifts).\n"
            "Strict evidence & analysis rules:\n"
            "1. For EVERY gap, explicitly fill `what_tested`, `what_not_tested`, and `evidence` (1 to 2 EXACT verbatim quotes copied character-for-character).\n"
            "2. Check each component's REAL inputs and outputs. NEVER propose an experiment that changes or ablates an input, feature, or step the method never uses.\n"
            "3. The quote MUST directly support the gap's claim — NEVER use abstract/intro motivation statements as proof of missing experiments.\n"
            "4. Never state facts, numbers, datasets, or conditions that the paper does not give.\n"
            "5. Set `page` to the exact 1-indexed `[Page N]` where the quote appears.\n"
            "6. Treat author-acknowledged limitations/future work as CANDIDATE directions, NOT automatic gaps. Set `origin='author_acknowledged'` if directly stated by authors, else `'discovered'`.\n"
            "7. Set `capability_type`: `'untested'`, `'missing'`, `'methodological'`, or `'evaluation'`.\n"
            "8. Distinguish evaluation dimensions precisely: cross-LLM/backbone ≠ cross-benchmark ≠ cross-domain generalization.\n"
            "9. In `related_paper_ids`, ONLY use `paper_id` strings copied verbatim from <external_papers>.\n"
            "10. Propose a concrete, testable `suggested_experiment` that does not duplicate existing experiments."
        ),
    ),
    (
        "human",
        (
            "Assigned Lens: {lens_name} ({lens_id})\n"
            "Focus: {lens_description}\n"
            "Questions to investigate: {lens_questions}\n"
            "Research Question / User Focus: {research_question}\n\n"
            "Paper summary: {summary}\n\n"
            "COMPONENT REAL INPUTS & OUTPUTS:\n"
            "{component_io}\n\n"
            "EVIDENCE LEDGER & CLAIM SUPPORT (READ THIS FIRST):\n"
            "{evidence_ledger}\n\n"
            "Existing experiments, ablations & evaluations (DO NOT claim these are missing):\n"
            "{existing_experiments}\n\n"
            "Author-acknowledged limitations & future work (candidate directions ONLY — do not accept blindly):\n"
            "{author_limitations}\n\n"
            "External papers (ONLY cite IDs from this list):\n{external_papers}\n\n"
            "Full paper text with ALL tables and page markers:\n{paper_data}"
        ),
    ),
])

CRITIC_REVISE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        (
            "You are a specialist Critic agent revising ONE gap after feedback (either Defender narrowing "
            "or a failed quote verification).\n"
            f"{DATA_SECURITY_RULE}\n\n"
            "Return EXACTLY 1 revised gap addressing the feedback, explicitly setting `what_tested` and "
            "`what_not_tested`. Check component inputs/outputs so the experiment never changes something the "
            "method never uses. Never state facts the paper does not give. Copy EXACT verbatim quotes with "
            "exact 1-indexed `[Page N]` numbers — Python code searches all pages and verifies them.\n"
            "In `related_paper_ids`, ONLY use IDs copied from <external_papers>."
        ),
    ),
    (
        "human",
        (
            "Assigned Lens: {lens_name}\n"
            "Previous Gap Draft:\n{previous_gap}\n\n"
            "Feedback to address:\n{defender_feedback}\n\n"
            "COMPONENT REAL INPUTS & OUTPUTS:\n{component_io}\n\n"
            "EVIDENCE LEDGER & CLAIM SUPPORT:\n{evidence_ledger}\n\n"
            "External papers:\n{external_papers}\n\n"
            "Full paper text with ALL tables and page markers:\n{paper_data}"
        ),
    ),
])


def _format_external_pool(scout: CitationScoutOutput) -> tuple[str, set[str]]:
    pool: list[ExternalPaper] = scout.related_papers + scout.citing_papers
    if not pool:
        return "(No external papers returned by APIs.)", set()
    lines = []
    valid_ids: set[str] = set()
    for p in pool[:14]:
        valid_ids.add(p.paper_id)
        yr = f" ({p.year})" if p.year else ""
        lines.append(f"- paper_id: {p.paper_id} | {p.title}{yr} [{p.source_api}]")
    return "\n".join(lines), valid_ids


def _format_existing_experiments(reader: ReaderOutput) -> str:
    items = [f"- [p.{f.page}] {f.text}" for f in reader.experiments_and_ablations]
    for f in reader.metrics[:5]:
        items.append(f"- [Metric, p.{f.page}] {f.text}")
    return "\n".join(items) if items else "(Check full paper text for tables/ablations.)"


def _format_author_limitations(reader: ReaderOutput) -> str:
    items = []
    for f in reader.limitations:
        items.append(f"- [Limitation, p.{f.page}] {f.text}")
    for f in reader.future_work:
        items.append(f"- [Future work, p.{f.page}] {f.text}")
    return "\n".join(items) if items else "(None explicitly extracted.)"


def run_critic(state: dict, *, llm=None) -> dict:
    paper: ParsedPaper = state["paper"]
    reader: ReaderOutput = state["reader_output"]
    scout: CitationScoutOutput = state["citation_scout"]
    lens: ReviewLens = state["lens"]
    revision_gap: CandidateGap | None = state.get("revision_gap")

    paper_text = format_paper_with_pages(paper, max_chars=get_effective_max_chars("agent"))
    ledger_text = format_evidence_ledger(reader)
    comp_io_text = format_component_io(reader)
    ext_text, valid_ids = _format_external_pool(scout)

    if revision_gap is not None:
        parsed, telemetry = invoke_structured(
            prompt=CRITIC_REVISE_PROMPT,
            schema=CriticOutput,
            variables={
                "lens_name": lens.name,
                "previous_gap": json.dumps(
                    {
                        "title": revision_gap.title,
                        "problem": revision_gap.problem,
                        "what_tested": revision_gap.what_tested,
                        "what_not_tested": revision_gap.what_not_tested,
                        "evidence": [e.model_dump() for e in revision_gap.evidence],
                        "suggested_experiment": revision_gap.suggested_experiment,
                    },
                    indent=2,
                ),
                "defender_feedback": revision_gap.defender_feedback,
                "component_io": wrap_paper_data(comp_io_text),
                "evidence_ledger": wrap_paper_data(ledger_text),
                "external_papers": wrap_external_papers(ext_text),
                "paper_data": wrap_paper_data(paper_text),
            },
            temperature=0.25,
            llm=llm,
            agent_name="critic",
        )
    else:
        parsed, telemetry = invoke_structured(
            prompt=CRITIC_PROMPT,
            schema=CriticOutput,
            variables={
                "lens_name": lens.name,
                "lens_id": lens.id,
                "lens_description": lens.description,
                "lens_questions": wrap_paper_data("; ".join(lens.questions)),
                "research_question": (state.get("research_question") or "").strip() or "(General paper review)",
                "summary": reader.summary,
                "component_io": wrap_paper_data(comp_io_text),
                "evidence_ledger": wrap_paper_data(ledger_text),
                "existing_experiments": _format_existing_experiments(reader),
                "author_limitations": _format_author_limitations(reader),
                "external_papers": wrap_external_papers(ext_text),
                "paper_data": wrap_paper_data(paper_text),
            },
            temperature=0.3,
            llm=llm,
            agent_name="critic",
        )

    accepted: list[CandidateGap] = []
    quote_retry_queue: list[CandidateGap] = []
    rejected: list[RejectedGap] = []

    drafts = parsed.gaps[:1] if revision_gap is not None else parsed.gaps[:5]
    for idx, draft in enumerate(drafts, start=1):
        # Enforce citation allowlist: keep ONLY IDs returned by our APIs
        safe_related_ids = [pid for pid in draft.related_paper_ids if pid in valid_ids]

        # Search all pages: if found elsewhere, auto-correct the page number.
        verified_ev, all_ok, fail_reason = verify_evidence_list(
            paper, draft.evidence, auto_correct_page=True
        )

        gap_id = revision_gap.gap_id if revision_gap is not None else f"{lens.id}-g{idx}"
        rev_count = (revision_gap.revision_count + 1) if revision_gap is not None else 0
        rev_hist = (
            [*revision_gap.revision_history, revision_gap.defender_feedback]
            if revision_gap is not None
            else []
        )

        candidate = CandidateGap(
            gap_id=gap_id,
            lens_id=lens.id,
            lens_name=lens.name,
            title=draft.title,
            problem=draft.problem,
            what_tested=draft.what_tested,
            what_not_tested=draft.what_not_tested,
            evidence=verified_ev,
            suggested_experiment=draft.suggested_experiment,
            preliminary_feasibility=draft.preliminary_feasibility,
            related_paper_ids=safe_related_ids,
            origin=draft.origin,
            capability_type=draft.capability_type,
            is_hypothesis=draft.is_hypothesis,
            revision_count=rev_count,
            revision_history=rev_hist,
        )

        if not all_ok:
            # If quote not found anywhere on pass 0, queue for 1-time supervisor retry back to Critic.
            if revision_gap is None and state.get("enable_quote_retry", False):
                quote_retry_queue.append(
                    candidate.model_copy(
                        update={
                            "defender_feedback": (
                                f"Quote verification failed ({fail_reason}). Replace with an exact verbatim "
                                "quote copied character-for-character from the paper and the correct 1-indexed page."
                            )
                        }
                    )
                )
            else:
                rejected.append(
                    RejectedGap(
                        gap_id=gap_id,
                        lens_name=lens.name,
                        title=draft.title,
                        stage="quote_verification",
                        reason=f"Quote verification failed: {fail_reason}",
                        evidence=verified_ev,
                    )
                )
            continue

        accepted.append(candidate)

    logger = get_logger(state.get("run_id", ""))
    if logger:
        logger.log_agent(
            "critic",
            step=f"{lens.id}{':revise' if revision_gap else ''}",
            **telemetry,
            input_data={
                "lens_id": lens.id,
                "lens_name": lens.name,
                "is_revision": revision_gap is not None,
            },
            output_data={
                "accepted": [g.gap_id for g in accepted],
                "quote_retry": [g.gap_id for g in quote_retry_queue],
                "rejected": [{"gap_id": r.gap_id, "reason": r.reason} for r in rejected],
            },
        )

    out = {"candidate_gaps": accepted, "rejected_gaps": rejected}
    if quote_retry_queue:
        out["quote_retry_gaps"] = quote_retry_queue
    return out
