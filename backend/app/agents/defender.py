"""Agent 5: Defender — evidence-driven validation & candidate reformulation.

Batches all candidate gaps for the current pass into ONE structured LLM call.
Core anti-false-negative principles:
- Related evidence is NOT equivalent to answering the proposed research question.
- Never reject a candidate merely because a topic is mentioned, a related feature
  exists, a benchmark is diverse ("implicit coverage"), or a standard harness is used.
- To mark `addressed` / `already_addressed`, Defender MUST supply concrete paper
  evidence (`defense_quote` + `defense_page`) showing the same question was investigated.
- `partially_addressed` / `partially_evaluated` candidates are reformulated into a
  narrower unanswered question and sent for ONE revision pass rather than dropped.
- Includes a zero-gap recovery check: if all candidates would be eliminated on pass 0
  without verified contradictory evidence, revisit the strongest grounded candidate(s)
  for one narrow reformulation rather than returning zero falsely.
"""

from __future__ import annotations

import asyncio
import json
from typing import Optional

from langchain_core.prompts import ChatPromptTemplate

from app.config import get_settings
from app.schemas import (
    CandidateGap,
    DefendedGap,
    DefenderBatchItem,
    DefenderBatchOutput,
    DefenderLLMResult,
    EvidenceItem,
    ParsedPaper,
    ReaderOutput,
    RejectedGap,
)
from app.services.llm import (
    DATA_SECURITY_RULE,
    ainvoke_structured,
    get_effective_max_chars,
    wrap_paper_data,
)
from app.services.model_factory import invoke_for_agent
from app.services.logger import emit_run_event, get_logger
from app.services.pdf_loader import format_paper_with_pages
from app.services.verifier import find_relevant_paper_snippets, verify_quote_on_page

DEFENDER_BATCH_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        (
            "You are the Defender agent in GapScholar — a rigorous, fair scientific peer reviewer.\n"
            f"{DATA_SECURITY_RULE}\n\n"
            "Cross-check EACH candidate against the paper's Experimental Coverage Matrix, verified "
            "facts digest, methodology, ablations, tables, results, human evaluations, error analyses, "
            "limitations, and future work.\n\n"
            "Classify EACH gap (`classification`) strictly as one of:\n"
            "- 'addressed' (or 'already_addressed'): the SAME underlying research question was "
            "empirically investigated under comparable conditions (MUST supply exact `defense_quote` + `defense_page`).\n"
            "- 'partially_addressed' (or 'partially_evaluated'): the paper investigates part of the question "
            "(cite it in `partially_addresses`), but important conditions, variables, or dimensions remain "
            "unresolved. Provide a narrower `reformulated_question` focusing ONLY on what remains unanswered.\n"
            "- 'related_but_not_evaluated': the paper discusses/uses the concept, feature, or benchmark, "
            "but does NOT empirically test the proposed question. Preserve when scientifically meaningful.\n"
            "- 'not_evaluated': the relevant question is outside existing experiments and analysis.\n"
            "- 'methodological_limitation': directly evidenced design/modeling weakness with clear consequence.\n"
            "- 'unsupported': relies on an incorrect interpretation or intro/motivation quote only.\n"
            "- 'scope_mismatch': does not meaningfully extend the paper's research objective.\n\n"
            "ANTI-FALSE-NEGATIVE RULES:\n"
            "1. NEVER reject a candidate using vague excuses like 'the paper already discusses this', "
            "'implicitly covered by the benchmark', 'related feature exists', or 'uses the standard harness'.\n"
            "2. Reject (`already_addressed`/`addressed`) ONLY if the paper's experiment explicitly tests THAT exact gap "
            "under comparable conditions; otherwise classify as `partially_addressed` and narrow it.\n"
            "3. NEVER state dataset language, size, or other facts the paper omits.\n"
            "4. Distinguish missing evaluation from missing functionality (`contradiction_type='untested_not_missing'`).\n"
            "5. Distinguish cross-LLM, cross-benchmark, and cross-domain generalization.\n"
            "6. If `revision_count >= 1`, do NOT return `'revise'` — choose `'survives'` or `'rejected'`.\n"
            "7. If you cite `defense_quote`, copy it verbatim and set the exact 1-indexed `defense_page`."
        ),
    ),
    (
        "human",
        (
            "Structured research profile & Experimental Coverage Matrix:\n{facts_digest}\n\n"
            "Candidate Gaps to validate (with full-paper Python-located evidence hits):\n{gaps_json}\n\n"
            "Full / prioritized paper text with page markers:\n{paper_data}"
        ),
    ),
])


def _build_facts_digest(reader: ReaderOutput | None) -> str:
    if reader is None:
        return "(No Reader digest provided.)"
    lines: list[str] = []
    if reader.research_problem:
        lines.append(f"Research problem: {reader.research_problem}")
    if reader.assumptions:
        lines.append("Assumptions: " + "; ".join(reader.assumptions[:5]))
    if reader.baselines:
        lines.append("Baselines: " + "; ".join(reader.baselines[:6]))
    for row in reader.experimental_matrix[:10]:
        lines.append(
            f"- [Matrix p.{row.evidence_page} {row.evidence_ref}] Q: {row.research_question} | "
            f"Vars: {row.variables} | Pop: {row.population} | Metrics: {row.metrics} | "
            f"Establishes: {row.findings} | NOT established: {row.not_established}"
        )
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


def _is_addressed_class(cls: str) -> bool:
    return cls in ("addressed", "already_addressed")


def _is_partial_class(cls: str) -> bool:
    return cls in ("partially_addressed", "partially_evaluated")


DEFENDER_SINGLE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        (
            "You are the Defender agent in GapScholar — a rigorous, fair scientific peer reviewer.\n"
            f"{DATA_SECURITY_RULE}\n\n"
            "Cross-check this ONE candidate gap against the paper's Experimental Coverage Matrix, verified "
            "facts digest, methodology, ablations, tables, results, human evaluations, error analyses, "
            "and limitations.\n"
            "Classify strictly as: 'addressed'/'already_addressed' (MUST supply exact `defense_quote` + `defense_page`), "
            "'partially_addressed'/'partially_evaluated' (provide narrower `reformulated_question`), "
            "'related_but_not_evaluated', 'not_evaluated', 'methodological_limitation', 'unsupported', or 'scope_mismatch'.\n"
            "NEVER reject using vague excuses like 'implicitly covered by the benchmark' or 'discusses this'.\n"
            "Keep `challenge` and `partially_addresses` concise (1-2 sentences each)."
        ),
    ),
    (
        "human",
        (
            "Structured research profile & Experimental Coverage Matrix:\n{facts_digest}\n\n"
            "Candidate Gap (with full-paper Python-located hits):\n{gap_json}\n\n"
            "Full / prioritized paper text:\n{paper_data}"
        ),
    ),
])


async def _defend_gaps_concurrently(
    gaps_payload: list[dict],
    facts_digest_wrapped: str,
    paper_data_wrapped: str,
    concurrency_limit: int,
    run_id: str = "",
) -> tuple[list[DefenderBatchItem], dict]:
    sem = asyncio.Semaphore(max(1, concurrency_limit))
    total = len(gaps_payload)
    completed = 0
    done_lock = asyncio.Lock()

    async def _run_one(gp: dict) -> tuple[DefenderBatchItem, dict, Optional[str]]:
        nonlocal completed
        async with sem:
            if run_id:
                emit_run_event(run_id, "agent_progress", {
                    "agent": "defender",
                    "gap_id": gp["gap_id"],
                    "title": gp.get("title", ""),
                    "status": "running",
                    "completed": completed,
                    "total": total,
                })
            # Scope Defender to ONLY the passages relevant to THIS gap (searched across ALL pages
            # including tables/ablations/limitations) instead of sending the whole 26k-char paper.
            hits = gp.get("full_paper_hits") or []
            passages_text = "\n\n".join(
                f"[Page {h['page']}]\n{h['snippet']}" for h in hits
            ) or "(No direct keyword passage hits found; rely on structured facts digest and cited quotes.)"
            try:
                res, tel = await ainvoke_structured(
                    prompt=DEFENDER_SINGLE_PROMPT,
                    schema=DefenderLLMResult,
                    variables={
                        "facts_digest": facts_digest_wrapped,
                        "gap_json": json.dumps(
                            {k: v for k, v in gp.items() if k != "full_paper_hits"},
                            indent=2,
                        ),
                        "paper_data": wrap_paper_data(passages_text),
                    },
                    temperature=0.1,
                )
                async with done_lock:
                    completed += 1
                    cur_done = completed
                if run_id:
                    emit_run_event(run_id, "agent_progress", {
                        "agent": "defender",
                        "gap_id": gp["gap_id"],
                        "title": gp.get("title", ""),
                        "status": "done",
                        "completed": cur_done,
                        "total": total,
                    })
                return DefenderBatchItem(gap_id=gp["gap_id"], **res.model_dump(exclude={"gap_id"})), tel, None
            except Exception as exc:
                async with done_lock:
                    completed += 1
                    cur_done = completed
                if run_id:
                    emit_run_event(run_id, "agent_progress", {
                        "agent": "defender",
                        "gap_id": gp["gap_id"],
                        "title": gp.get("title", ""),
                        "status": "failed",
                        "completed": cur_done,
                        "total": total,
                        "error": str(exc)[:140],
                    })
                # If ONE gap's call fails, continue the run and mark it not_evaluated (never verified).
                fallback_item = DefenderBatchItem(
                    gap_id=gp["gap_id"],
                    verdict="survives",
                    classification="not_evaluated",
                    challenge=f"Defender check failed ({str(exc)[:140]}); marked unverified / low confidence.",
                )
                return fallback_item, {"started_at": "", "elapsed_ms": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}, str(exc)[:180]

    results = await asyncio.gather(*[_run_one(gp) for gp in gaps_payload])
    reviews = [r for r, _, _ in results]
    tels = [t for _, t, _ in results]
    errors = [e for _, _, e in results if e]
    merged_tel = {
        "started_at": next((t["started_at"] for t in tels if t.get("started_at")), ""),
        "elapsed_ms": max((t.get("elapsed_ms", 0) for t in tels), default=0),
        "prompt_tokens": sum(t.get("prompt_tokens", 0) for t in tels),
        "completion_tokens": sum(t.get("completion_tokens", 0) for t in tels),
        "total_tokens": sum(t.get("total_tokens", 0) for t in tels),
        "provider": next((t.get("provider", "") for t in reversed(tels) if t.get("provider")), ""),
        "model": next((t.get("model", "") for t in reversed(tels) if t.get("model")), ""),
        "gap_errors": errors,
    }
    return reviews, merged_tel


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

    paper_text = format_paper_with_pages(paper, max_chars=get_effective_max_chars("defender"))
    gaps_payload = [
        {
            "gap_id": g.gap_id,
            "revision_count": g.revision_count,
            "lens": g.lens_name,
            "origin": g.origin,
            "output_type": g.output_type,
            "capability_type": g.capability_type,
            "is_hypothesis": g.is_hypothesis,
            "title": g.title,
            "problem": g.problem,
            "evidence": [{"page": e.page, "quote": e.quote} for e in g.evidence],
            "full_paper_hits": find_relevant_paper_snippets(
                paper, g.title, g.problem, max_snippets=6, snippet_chars=650
            ),
            "suggested_experiment": g.suggested_experiment,
        }
        for g in gaps_to_review
    ]

    # Build compact passage-only context from each gap's retrieved hits across ALL pages (tables, ablations, limitations).
    passage_blocks: list[str] = []
    seen_passages: set[tuple[int, str]] = set()
    for gp in gaps_payload:
        for h in (gp.get("full_paper_hits") or [])[:4]:
            key = (h["page"], h["snippet"][:80])
            if key not in seen_passages:
                seen_passages.add(key)
                passage_blocks.append(f"[Page {h['page']}]\n{h['snippet']}")
    retrieved_text = "\n\n".join(passage_blocks)[:get_effective_max_chars("defender")] or "(Use verified facts digest and cited quotes.)"

    facts_wrapped = wrap_paper_data(_build_facts_digest(reader))
    paper_wrapped = wrap_paper_data(retrieved_text)
    run_id = state.get("run_id", "")

    # Always ONE batched call with retrieved passages per gap (no per-gap fan-out!).
    if run_id:
        emit_run_event(run_id, "agent_progress", {
            "agent": "defender",
            "gap_id": "batch",
            "status": "running",
            "completed": 0,
            "total": len(gaps_to_review),
        })
    try:
        parsed, telemetry = invoke_for_agent(
            role="auditor",
            prompt=DEFENDER_BATCH_PROMPT,
            schema=DefenderBatchOutput,
            variables={
                "facts_digest": facts_wrapped,
                "gaps_json": json.dumps(gaps_payload, indent=2),
                "paper_data": paper_wrapped,
            },
            temperature=0.1,
            llm=llm,
        )
        review_map = {r.gap_id: r for r in parsed.reviews}
        defender_failed_ids = set()
        if run_id:
            emit_run_event(run_id, "agent_progress", {
                "agent": "defender",
                "gap_id": "batch",
                "status": "done",
                "completed": len(gaps_to_review),
                "total": len(gaps_to_review),
            })
    except Exception as exc:
        review_map = {
            g.gap_id: DefenderBatchItem(
                gap_id=g.gap_id,
                verdict="survives",
                classification="not_evaluated",
                challenge=f"Defender batched check skipped ({str(exc)[:140]}); marked not_checked / low confidence.",
            )
            for g in gaps_to_review
        }
        telemetry = {"started_at": "", "elapsed_ms": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "gap_errors": [str(exc)[:180]]}
        defender_failed_ids = {g.gap_id for g in gaps_to_review}
        if run_id:
            emit_run_event(run_id, "agent_progress", {
                "agent": "defender",
                "gap_id": "batch",
                "status": "failed",
                "completed": len(gaps_to_review),
                "total": len(gaps_to_review),
                "error": str(exc)[:140],
            })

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

        contradictory_ev = []
        if def_quote and def_page and def_quote_verified:
            contradictory_ev.append(
                EvidenceItem(
                    page=def_page,
                    quote=def_quote,
                    verified=True,
                    match_note=f"Defender cross-check verified on page {def_page}.",
                )
            )

        verdict = review.verdict
        ctype = review.contradiction_type
        classification = review.classification

        # Evidence-driven classification action matrix:
        if _is_addressed_class(classification) or ctype in ("contradicted_by_experiment", "already_addressed"):
            # Require actual evidence before discarding on pass 0 — prevents vague "implicitly covered" rejections.
            if (
                not contradictory_ev
                and ctype == "none"
                and not review.partially_addresses
                and gap.revision_count == 0
                and "contradict" not in review.challenge.lower()
            ):
                verdict = "revise"
                classification = "partially_addressed"
            else:
                verdict = "rejected"
                if classification not in ("addressed", "already_addressed"):
                    classification = "already_addressed"
        elif classification in ("unsupported", "scope_mismatch"):
            verdict = "rejected"
        elif classification == "related_but_not_evaluated":
            verdict = "survives"
        elif _is_partial_class(classification) and gap.revision_count == 0 and verdict != "rejected":
            verdict = "revise"
        elif verdict == "revise" and gap.revision_count >= 1:
            verdict = "rejected" if ctype == "weak_evidence_context_only" else "survives"

        if verdict == "revise":
            narrowed = review.reformulated_question.strip()
            feedback = review.feedback_for_critic or (
                f"Narrow this gap to ONLY the remaining unanswered question"
                + (f": '{narrowed}'" if narrowed else ".")
                + f" Acknowledge existing evidence: {review.partially_addresses or review.challenge}"
            )
            to_revise.append(gap.model_copy(update={"defender_feedback": feedback}))
        elif verdict == "rejected":
            reason_prefix = f"[{classification}]" if classification else ""
            if ctype != "none" and ctype not in reason_prefix:
                reason_prefix = f"{reason_prefix}[{ctype}]"
            reason_text = f"{reason_prefix} {review.challenge}".strip()
            rejected.append(
                RejectedGap(
                    gap_id=gap.gap_id,
                    lens_name=gap.lens_name,
                    title=gap.title,
                    stage="defender",
                    reason=reason_text,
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
                    reformulated_question=review.reformulated_question,
                    contradictory_evidence=contradictory_ev,
                )
            )

    gap_errors = telemetry.pop("gap_errors", [])
    if logger:
        logger.log_agent(
            "defender",
            step="batched",
            **telemetry,
            input_data={"gap_ids": [g.gap_id for g in gaps_to_review]},
            output_data={
                "survived": [d.gap.gap_id for d in survived],
                "to_revise": [g.gap_id for g in to_revise],
                "rejected": [{"gap_id": r.gap_id, "reason": r.reason} for r in rejected],
                "gap_errors": gap_errors,
            },
        )

    return {
        "defended_gaps": survived,
        "gaps_to_revise": to_revise,  # Overwrites queue so routing exits cleanly on pass 2
        "rejected_gaps": rejected,
    }
