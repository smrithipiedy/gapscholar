"""Agent 5: Defender — challenges candidate gaps against the ENTIRE paper.

Batches all candidate gaps for the current pass into ONE structured LLM call
so the paper text is sent once instead of N times (low latency & TPM savings).

Checks performed on every gap:
- Cross-checks experiments, ablations, results, human evaluations, correlation
  analyses, and limitations across the ENTIRE paper (not just the cited quote).
- Distinguishes between an *untested capability* and a *missing capability*.
- Rejects claims contradicted by or already addressed in the paper.
- Requires evidence supporting the actual research gap, not just context.
"""

from __future__ import annotations

import json

from langchain_core.prompts import ChatPromptTemplate

from app.config import get_settings
from app.schemas import (
    CandidateGap,
    DefendedGap,
    DefenderBatchOutput,
    ParsedPaper,
    ReaderOutput,
    RejectedGap,
)
from app.services.llm import (
    DATA_SECURITY_RULE,
    get_effective_max_chars,
    invoke_structured,
    wrap_paper_data,
)
from app.services.logger import get_logger
from app.services.pdf_loader import format_paper_with_pages
from app.services.verifier import find_relevant_paper_snippets, verify_quote_on_page

DEFENDER_BATCH_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        (
            "You are the Defender agent in GapScholar, acting as the paper's rigorous advocate.\n"
            f"{DATA_SECURITY_RULE}\n\n"
            "Cross-check EACH proposed gap against the paper's complete methodology, experiments, ablations, "
            "results, correlation analyses, human evaluations, case studies, retention statistics, error analyses, "
            "limitations, and future work — NOT just the gap's cited quote.\n\n"
            "First classify EACH gap (`classification`) as exactly one of:\n"
            "- 'not_evaluated': genuine capability or dimension with no relevant experiment.\n"
            "- 'partially_evaluated': related/narrower experiment exists (note it in `partially_addresses`), "
            "leaving a specific sub-question untested (e.g., correlation exists but ranking stability under "
            "upstream LLM variance is untested; overall rebuttal ablation exists but category-wise error-correction "
            "is untested; cross-benchmark tested but cross-LLM or cross-domain untested).\n"
            "- 'methodological_limitation': structural design or modeling assumption limiting the approach.\n"
            "- 'already_addressed': sufficiently covered or contradicted by existing experiments/analyses.\n"
            "- 'unsupported': quote is merely intro/motivation/context and does not support the actual gap.\n\n"
            "Strict evaluation rules:\n"
            "1. Return one entry in `reviews` per input gap using its exact `gap_id`.\n"
            "2. Reject (`verdict='rejected'`, `classification='already_addressed'`) any broad claim that a "
            "module, correlation, ablation, or human evaluation was 'never evaluated' when experiments exist.\n"
            "3. Distinguish missing evaluation from missing functionality (`contradiction_type='untested_not_missing'`).\n"
            "4. Distinguish cross-LLM, cross-benchmark, and cross-domain generalization — do not conflate them.\n"
            "5. Reject introductory motivation statements used as proof of missing experiments "
            "(`classification='unsupported'`, `contradiction_type='weak_evidence_context_only'`).\n"
            "6. If `revision_count >= 1`, do NOT return `'revise'` — choose `'survives'` or `'rejected'`.\n"
            "7. If you cite a counter-quote, copy it verbatim and set the exact 1-indexed `defense_page`."
        ),
    ),
    (
        "human",
        (
            "Verified paper facts digest (claims, method, datasets, metrics, limitations, future work):\n"
            "{facts_digest}\n\n"
            "Candidate Gaps to stress-test (with full-paper Python-located evidence hits):\n{gaps_json}\n\n"
            "Full / prioritized paper text with page markers:\n{paper_data}"
        ),
    ),
])


def _build_facts_digest(reader: ReaderOutput | None) -> str:
    if reader is None:
        return "(No Reader digest provided.)"
    lines: list[str] = []
    for label, field in (
        ("Claim", reader.claims),
        ("Method", reader.method),
        ("Dataset", reader.datasets),
        ("Metric/Result", reader.metrics),
        ("Experiment/Ablation", reader.experiments_and_ablations),
        ("Author Limitation", reader.limitations),
        ("Future Work", reader.future_work),
    ):
        for f in field[:6]:
            lines.append(f"- [{label}, p.{f.page}] {f.text}")
    return "\n".join(lines) if lines else "(Empty digest.)"


def run_defender(state: dict, *, llm=None) -> dict:
    paper: ParsedPaper = state["paper"]
    reader: ReaderOutput | None = state.get("reader_output")
    candidates: list[CandidateGap] = state.get("candidate_gaps", [])
    already_defended_ids = {d.gap.gap_id for d in state.get("defended_gaps", [])}
    logger = get_logger(state.get("run_id", ""))

    # Keep only the latest revision of each gap_id that has not yet finalized
    latest_by_id: dict[str, CandidateGap] = {}
    for gap in candidates:
        if gap.gap_id in already_defended_ids:
            continue
        prev = latest_by_id.get(gap.gap_id)
        if prev is None or gap.revision_count >= prev.revision_count:
            latest_by_id[gap.gap_id] = gap

    gaps_to_review = list(latest_by_id.values())
    if not gaps_to_review:
        return {"defended_gaps": [], "gaps_to_revise": [], "rejected_gaps": []}

    # Give Defender the largest context budget available for the active provider,
    # PLUS deterministic full-paper snippet hits for every gap so tables/ablations on
    # ANY page are never missed even if the excerpt is truncated.
    paper_text = format_paper_with_pages(paper, max_chars=get_effective_max_chars("defender"))
    gaps_payload = [
        {
            "gap_id": g.gap_id,
            "revision_count": g.revision_count,
            "lens": g.lens_name,
            "origin": g.origin,
            "capability_type": g.capability_type,
            "is_hypothesis": g.is_hypothesis,
            "title": g.title,
            "problem": g.problem,
            "evidence": [{"page": e.page, "quote": e.quote} for e in g.evidence],
            "full_paper_hits": find_relevant_paper_snippets(paper, g.title, g.problem),
            "suggested_experiment": g.suggested_experiment,
        }
        for g in gaps_to_review
    ]

    parsed, telemetry = invoke_structured(
        prompt=DEFENDER_BATCH_PROMPT,
        schema=DefenderBatchOutput,
        variables={
            "facts_digest": wrap_paper_data(_build_facts_digest(reader)),
            "gaps_json": json.dumps(gaps_payload, indent=2),
            "paper_data": wrap_paper_data(paper_text),
        },
        temperature=0.1,
        llm=llm,
    )

    review_map = {r.gap_id: r for r in parsed.reviews}

    survived: list[DefendedGap] = []
    to_revise: list[CandidateGap] = []
    rejected: list[RejectedGap] = []

    for gap in gaps_to_review:
        review = review_map.get(gap.gap_id)
        if review is None:
            survived.append(
                DefendedGap(
                    gap=gap,
                    verdict="survives",
                    challenge="No explicit counter-argument raised by Defender.",
                )
            )
            continue

        # Verify optional defense quote in Python code
        def_quote = review.defense_quote
        def_page = review.defense_page
        def_quote_verified = None
        if def_quote and def_page:
            ok, _ = verify_quote_on_page(paper, def_page, def_quote)
            def_quote_verified = ok
            if not ok:
                def_quote, def_page = "", None

        verdict = review.verdict
        ctype = review.contradiction_type
        classification = review.classification

        # Deterministic classification-driven action matrix:
        # - ALREADY_ADDRESSED -> Reject
        # - UNSUPPORTED -> Reject (do not promote unsupported claims)
        # - PARTIALLY_EVALUATED -> Rewrite once to describe ONLY the remaining unanswered question
        # - NOT_EVALUATED / METHODOLOGICAL_LIMITATION -> Eligible to survive
        contradictory_ev = []
        if def_quote and def_page and def_quote_verified:
            from app.schemas import EvidenceItem

            contradictory_ev.append(
                EvidenceItem(
                    page=def_page,
                    quote=def_quote,
                    verified=True,
                    match_note=f"Defender cross-check verified on page {def_page}.",
                )
            )

        if classification == "already_addressed" or ctype in ("contradicted_by_experiment", "already_addressed"):
            verdict = "rejected"
            classification = "already_addressed"
        elif classification == "unsupported":
            verdict = "rejected"
        elif classification == "partially_evaluated" and gap.revision_count == 0 and verdict != "rejected":
            verdict = "revise"
        elif verdict == "revise" and gap.revision_count >= 1:
            verdict = (
                "rejected"
                if ctype == "weak_evidence_context_only"
                else "survives"
            )

        if verdict == "revise":
            feedback = review.feedback_for_critic or (
                f"Narrow this gap to ONLY the remaining unanswered question. "
                f"Acknowledge existing evidence: {review.partially_addresses or review.challenge}"
            )
            to_revise.append(gap.model_copy(update={"defender_feedback": feedback}))
        elif verdict == "rejected":
            reason_prefix = f"[{classification}]" if classification else ""
            if ctype != "none" and ctype not in reason_prefix:
                reason_prefix = f"{reason_prefix}[{ctype}]"
            rejected.append(
                RejectedGap(
                    gap_id=gap.gap_id,
                    lens_name=gap.lens_name,
                    title=gap.title,
                    stage="defender",
                    reason=f"{reason_prefix} {review.challenge}".strip(),
                    evidence=gap.evidence,
                )
            )
        else:
            survived.append(
                DefendedGap(
                    gap=gap,
                    verdict="survives",
                    challenge=review.challenge,
                    defense_quote=def_quote,
                    defense_page=def_page,
                    defense_quote_verified=def_quote_verified,
                    feedback_for_critic=review.feedback_for_critic,
                    contradiction_type=ctype,
                    classification=classification,
                    partially_addresses=review.partially_addresses,
                    contradictory_evidence=contradictory_ev,
                )
            )

    if logger:
        logger.log_agent(
            "defender",
            step="batch",
            **telemetry,
            input_data={"gap_ids": [g.gap_id for g in gaps_to_review]},
            output_data={
                "survived": [d.gap.gap_id for d in survived],
                "to_revise": [g.gap_id for g in to_revise],
                "rejected": [{"gap_id": r.gap_id, "reason": r.reason} for r in rejected],
            },
        )

    return {
        "defended_gaps": survived,
        "gaps_to_revise": to_revise,  # Overwrites queue so routing exits cleanly on pass 2
        "rejected_gaps": rejected,
    }
