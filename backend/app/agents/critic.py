"""Agent 4: Critic — runs in parallel (one per lens via LangGraph Send).

Also handles the optional ONE-TIME revision pass when Defender sends a weak-but-promising
gap back with targeted feedback.
Every quote is verified deterministically in Python code right after generation;
gaps with ANY failed quote are immediately moved to `rejected_gaps`.
"""

from __future__ import annotations

import json

from langchain_core.prompts import ChatPromptTemplate

from app.config import get_settings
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
from app.services.verifier import find_relevant_paper_snippets, quote_supports_claim, verify_evidence_list

CRITIC_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        (
            "You are a specialist Critic agent in GapScholar reviewing a paper through ONE specific lens.\n"
            f"{DATA_SECURITY_RULE}\n\n"
            "Identify 1 to 2 concrete, high-impact research gaps visible through your assigned lens.\n"
            "Strict evidence & analysis rules:\n"
            "1. Every gap MUST include 1 to 2 EXACT verbatim quotes copied character-for-character from the paper.\n"
            "2. The quote MUST directly SUPPORT the actual limitation/gap claim itself — not merely exist "
            "on the page or state introductory motivation.\n"
            "3. NEVER state dataset language, size, domain, or other facts the paper omits. Only assert "
            "properties explicitly written in the paper text.\n"
            "4. Set `page` to the exact 1-indexed `[Page N]` where the quote appears.\n"
            "5. A Python verifier matches and checks every quote; fabricated or wrong-page quotes REJECT the gap.\n"
            "5. Treat author-acknowledged limitations/future work as CANDIDATE directions, NOT automatic gaps.\n"
            "   Set `origin='author_acknowledged'` if directly stated by authors, else `'discovered'`.\n"
            "6. Set `capability_type`: `'untested'` if simply not evaluated yet, `'missing'` if demonstrably absent,\n"
            "   `'methodological'`, or `'evaluation'`.\n"
            "7. Distinguish evaluation dimensions precisely: cross-LLM/backbone generalization ≠ cross-benchmark\n"
            "   generalization ≠ cross-domain generalization. Do not claim an evaluation is absent when a narrower\n"
            "   related experiment (ablation, correlation, human eval, case study, error analysis) exists.\n"
            "8. When a paper evaluates a multi-stage or scored pipeline, distinguish deterministic scoring "
            "logic from variability introduced by stochastic or upstream components, and avoid repeating "
            "existing correlation or ablation analyses.\n"
            "9. When a paper evaluates an iterative refinement or correction mechanism, distinguish overall "
            "performance from fine-grained error-category effectiveness and check existing ablations and "
            "error analyses before claiming evaluation is absent.\n"
            "10. Classify `output_type`: 'research_gap' (unanswered scientific question), "
            "'improvement_opportunity' (practical engineering/method improvement), or "
            "'research_hypothesis' (plausible hypothesis needing more evidence).\n"
            "11. Check reported tables/results against trivial baselines (e.g. random, majority, empty/no-module, "
            "or un-ablated baselines) — flag gaps where a trivial baseline is missing or surprisingly close.\n"
            "12. Check that EVERY major claim in the paper has a matching experiment; flag any unsupported or overclaimed assertion.\n"
            "13. In `related_paper_ids`, you may ONLY use `paper_id` strings copied verbatim from <external_papers>.\n"
            "14. Propose a concrete, testable `suggested_experiment` that does not duplicate existing experiments."
        ),
    ),
    (
        "human",
        (
            "Assigned Lens: {lens_name} ({lens_id})\n"
            "Focus: {lens_description}\n"
            "Questions to investigate: {lens_questions}\n\n"
            "Paper summary: {summary}\n\n"
            "Existing experiments, ablations & evaluations (DO NOT claim these are missing):\n"
            "{existing_experiments}\n\n"
            "Author-acknowledged limitations & future work (candidate directions ONLY — do not accept blindly):\n"
            "{author_limitations}\n\n"
            "External papers (ONLY cite IDs from this list):\n{external_papers}\n\n"
            "Paper text with page markers:\n{paper_data}"
        ),
    ),
])

CRITIC_REVISE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        (
            "You are a specialist Critic agent revising ONE gap after Defender feedback.\n"
            f"{DATA_SECURITY_RULE}\n\n"
            "Return EXACTLY 1 revised gap addressing the Defender's critique.\n"
            "Use exact verbatim quotes with exact 1-indexed `[Page N]` numbers — Python code will verify them.\n"
            "In `related_paper_ids`, ONLY use IDs copied from <external_papers>."
        ),
    ),
    (
        "human",
        (
            "Assigned Lens: {lens_name}\n"
            "Previous Gap Draft:\n{previous_gap}\n\n"
            "Defender Feedback to address:\n{defender_feedback}\n\n"
            "External papers:\n{external_papers}\n\n"
            "Paper text with page markers:\n{paper_data}"
        ),
    ),
])


CRITIC_QUOTE_FIX_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        (
            "You are repairing a failed quote verification for ONE research gap.\n"
            f"{DATA_SECURITY_RULE}\n\n"
            "Copy the EXACT verbatim substring character-for-character from the matching `[Page N]` "
            "in <paper_data>. Do NOT paraphrase, truncate mid-word, or change punctuation.\n"
            "Return EXACTLY 1 gap in `gaps` with the corrected `quote` and exact 1-indexed `page`."
        ),
    ),
    (
        "human",
        (
            "Gap title: {title}\n"
            "Gap problem: {problem}\n"
            "Failed quote error: {fail_reason}\n"
            "Original evidence: {orig_evidence}\n\n"
            "Paper text with page markers:\n{paper_data}"
        ),
    ),
])


def _format_external_pool(scout: CitationScoutOutput) -> tuple[str, set[str]]:
    pool: list[ExternalPaper] = scout.related_papers + getattr(scout, "references", []) + scout.citing_papers
    if not pool:
        return "(No external papers returned by APIs.)", set()
    lines = []
    valid_ids: set[str] = set()
    for p in pool[:14]:
        valid_ids.add(p.paper_id)
        yr = f" ({p.year})" if p.year else ""
        abs_snip = f" | Abstract: {p.abstract[:260].strip()}" if p.abstract else ""
        lines.append(f"- paper_id: {p.paper_id} | {p.title}{yr} [{p.source_api}]{abs_snip}")
    return "\n".join(lines), valid_ids


def _format_existing_experiments(reader: ReaderOutput) -> str:
    items = [f"- [p.{f.page}] {f.text}" for f in reader.experiments_and_ablations]
    for row in reader.experimental_matrix[:8]:
        items.append(
            f"- [Matrix p.{row.evidence_page} {row.evidence_ref}] Q: {row.research_question} | "
            f"Pop: {row.population} | Establishes: {row.findings} | NOT established: {row.not_established}"
        )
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


def _format_lens_relevant_paper(paper: ParsedPaper, lens: ReviewLens, max_chars: int) -> str:
    """Select ONLY the sections/passages relevant to this lens (plus key intro/limitation snippets)."""
    query_text = f"{lens.name} {lens.description} {' '.join(lens.questions)}"
    snippets = find_relevant_paper_snippets(paper, lens.name, query_text, max_snippets=6, snippet_chars=750)
    if not snippets:
        return format_paper_with_pages(paper, max_chars=max_chars)
    parts: list[str] = []
    used = 0
    # Always include a compact slice of page 1 for context if not already included
    if paper.pages and not any(h["page"] == 1 for h in snippets):
        p1 = f"[Page 1]\n{paper.pages[0].text[:1100]}"
        parts.append(p1)
        used += len(p1)
    for h in sorted(snippets, key=lambda x: x["page"]):
        block = f"[Page {h['page']}]\n{h['snippet']}"
        if used + len(block) > max_chars:
            break
        parts.append(block)
        used += len(block) + 2
    return "\n\n".join(parts) if parts else format_paper_with_pages(paper, max_chars=max_chars)


def run_critic(state: dict, *, llm=None) -> dict:
    paper: ParsedPaper = state["paper"]
    reader: ReaderOutput = state["reader_output"]
    scout: CitationScoutOutput = state["citation_scout"]
    lens: ReviewLens = state["lens"]
    revision_gap: CandidateGap | None = state.get("revision_gap")
    preferred_provider: str | None = state.get("preferred_provider")

    max_c = get_effective_max_chars("agent")
    paper_text = (
        _format_lens_relevant_paper(paper, lens, max_chars=max_c)
        if llm is None
        else format_paper_with_pages(paper, max_chars=max_c)
    )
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
                        "evidence": [e.model_dump() for e in revision_gap.evidence],
                        "suggested_experiment": revision_gap.suggested_experiment,
                    },
                    indent=2,
                ),
                "defender_feedback": revision_gap.defender_feedback,
                "external_papers": wrap_external_papers(ext_text),
                "paper_data": wrap_paper_data(paper_text),
            },
            temperature=0.25,
            llm=llm,
            preferred_provider=preferred_provider,
        )
    else:
        parsed, telemetry = invoke_structured(
            prompt=CRITIC_PROMPT,
            schema=CriticOutput,
            variables={
                "lens_name": lens.name,
                "lens_id": lens.id,
                "lens_description": lens.description,
                "lens_questions": "; ".join(lens.questions),
                "summary": reader.summary,
                "existing_experiments": _format_existing_experiments(reader),
                "author_limitations": _format_author_limitations(reader),
                "external_papers": wrap_external_papers(ext_text),
                "paper_data": wrap_paper_data(paper_text),
            },
            temperature=0.3,
            llm=llm,
            preferred_provider=preferred_provider,
        )

    accepted: list[CandidateGap] = []
    rejected: list[RejectedGap] = []

    drafts = parsed.gaps[:1] if revision_gap is not None else parsed.gaps[:2]
    for idx, draft in enumerate(drafts, start=1):
        # Enforce citation allowlist: keep ONLY IDs returned by our APIs
        safe_related_ids = [pid for pid in draft.related_paper_ids if pid in valid_ids]

        # Deterministic code verification of EVERY quote on its cited page
        verified_ev, all_ok, fail_reason = verify_evidence_list(paper, draft.evidence)

        gap_id = revision_gap.gap_id if revision_gap is not None else f"{lens.id}-g{idx}"
        rev_count = (revision_gap.revision_count + 1) if revision_gap is not None else 0
        rev_hist = (
            [*revision_gap.revision_history, revision_gap.defender_feedback]
            if revision_gap is not None
            else []
        )

        if not all_ok:
            # NO extra LLM call for quote repair — deterministic code matching already ran in verify_evidence_list.
            rejected.append(
                RejectedGap(
                    gap_id=gap_id,
                    lens_name=lens.name,
                    title=draft.title,
                    stage="quote_verification",
                    reason=f"Quote verification failed (code-only match): {fail_reason}",
                    evidence=verified_ev,
                )
            )
            continue

        # Quality check #7: quote must share substantive terms with the gap/claim it purports to support.
        claim_blob = f"{draft.title} {draft.problem}"
        if not any(quote_supports_claim(e.quote, claim_blob) for e in verified_ev if e.verified):
            rejected.append(
                RejectedGap(
                    gap_id=gap_id,
                    lens_name=lens.name,
                    title=draft.title,
                    stage="quote_verification",
                    reason="Quote exists in the paper but does not directly support the proposed claim/gap.",
                    evidence=verified_ev,
                )
            )
            continue

        accepted.append(
            CandidateGap(
                gap_id=gap_id,
                lens_id=lens.id,
                lens_name=lens.name,
                title=draft.title,
                problem=draft.problem,
                why_it_matters=draft.why_it_matters,
                evidence=verified_ev,
                suggested_experiment=draft.suggested_experiment,
                compute_needed=draft.compute_needed,
                difficulty=draft.difficulty,
                preliminary_feasibility=draft.preliminary_feasibility,
                related_paper_ids=safe_related_ids,
                origin=draft.origin,
                capability_type=draft.capability_type,
                output_type=draft.output_type,
                is_hypothesis=draft.is_hypothesis,
                revision_count=rev_count,
                revision_history=rev_hist,
            )
        )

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
                "rejected": [{"gap_id": r.gap_id, "reason": r.reason} for r in rejected],
            },
        )

    return {"candidate_gaps": accepted, "rejected_gaps": rejected}
