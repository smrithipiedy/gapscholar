"""Agent 6: Novelty Checker — searches academic APIs for work already solving each gap.

Evaluates whether retrieved papers address the *actual* proposed gap, distinguishing:
- `direct overlap` / `likely solved` (rejected as already addressed)
- `partial overlap` (kept with calibrated novelty cap)
- `no match found` (NEVER equated with "proven novel")
- Tracks `retrieval_coverage` ("none" | "limited" | "adequate") and `literature_verified`
  so downstream Ranker never awards high novelty without sufficient verification.
"""

from __future__ import annotations

import asyncio
import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed

from langchain_core.prompts import ChatPromptTemplate

from app.config import get_settings
from app.schemas import (
    CitationScoutOutput,
    DefendedGap,
    ExternalPaper,
    NoveltyBatchItem,
    NoveltyBatchOutput,
    NoveltyCheckedGap,
    NoveltyLLMResult,
    RejectedGap,
    RetrievalCoverage,
)
from app.services.citation_apis import deduplicate_papers, search_academic_papers
from app.services.llm import DATA_SECURITY_RULE, ainvoke_structured, wrap_external_papers
from app.services.model_factory import invoke_for_agent
from app.services.logger import emit_run_event, get_logger
from app.services.verifier import filter_verified_papers, sanitize_novelty_label

NOVELTY_BATCH_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        (
            "You are the Novelty Checker agent in GapScholar.\n"
            f"{DATA_SECURITY_RULE}\n\n"
            "Compare EACH research gap against the retrieved external papers.\n"
            "Keep literature-level novelty strictly separate from whether the uploaded paper addressed it.\n"
            "Evaluate whether retrieved papers address the ACTUAL proposed question — NOT just shared keywords.\n"
            "Return one entry in `checks` per input gap using its exact `gap_id`.\n"
            "For each gap choose exactly ONE status:\n"
            "- 'no match found': say 'No directly matching work was found in the sources searched.' (NEVER say 'proven novel').\n"
            "- 'partial overlap': say 'Related work addresses part of this question.'\n"
            "- 'direct overlap': a retrieved paper directly studies the same gap/problem.\n"
            "- 'likely solved': a retrieved paper already directly solves this gap.\n"
            "In `closest_paper_ids`, include ONLY relevant `paper_id` strings copied verbatim from <external_papers> "
            "(exclude unrelated papers and count them in `unrelated_count`)."
        ),
    ),
    (
        "human",
        (
            "Surviving Gaps to check:\n{gaps_json}\n\n"
            "Retrieved Candidate Papers:\n{external_papers}"
        ),
    ),
])


NOVELTY_SINGLE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        (
            "You are the Novelty Checker agent in GapScholar.\n"
            f"{DATA_SECURITY_RULE}\n\n"
            "Compare this ONE research gap against <external_papers>.\n"
            "Choose strictly: 'no match found', 'partial overlap', 'direct overlap', or 'likely solved'.\n"
            "Include ONLY relevant `paper_id` strings copied verbatim from <external_papers>."
        ),
    ),
    (
        "human",
        "Gap:\n{gap_json}\n\nRetrieved Candidate Papers:\n{external_papers}",
    ),
])


async def _check_novelty_concurrently(
    gaps_payload: list[dict],
    ext_wrapped_by_gap: dict[str, str],
    concurrency_limit: int,
    run_id: str = "",
) -> tuple[list[NoveltyBatchItem], dict]:
    sem = asyncio.Semaphore(max(1, concurrency_limit))
    total = len(gaps_payload)
    completed = 0
    done_lock = asyncio.Lock()

    async def _run_one(gp: dict) -> tuple[NoveltyBatchItem, dict]:
        nonlocal completed
        gid = gp["gap_id"]
        async with sem:
            if run_id:
                emit_run_event(run_id, "agent_progress", {
                    "agent": "novelty_checker",
                    "gap_id": gid,
                    "title": gp.get("title", ""),
                    "status": "running",
                    "completed": completed,
                    "total": total,
                })
            try:
                res, tel = await ainvoke_structured(
                    prompt=NOVELTY_SINGLE_PROMPT,
                    schema=NoveltyLLMResult,
                    variables={
                        "gap_json": json.dumps(gp, indent=2),
                        "external_papers": ext_wrapped_by_gap.get(gid, "(No papers retrieved.)"),
                    },
                    temperature=0.1,
                )
                async with done_lock:
                    completed += 1
                    cur_done = completed
                if run_id:
                    emit_run_event(run_id, "agent_progress", {
                        "agent": "novelty_checker",
                        "gap_id": gid,
                        "title": gp.get("title", ""),
                        "status": "done",
                        "completed": cur_done,
                        "total": total,
                    })
                return NoveltyBatchItem(gap_id=gid, **res.model_dump(exclude={"gap_id"})), tel
            except Exception as exc:
                async with done_lock:
                    completed += 1
                    cur_done = completed
                if run_id:
                    emit_run_event(run_id, "agent_progress", {
                        "agent": "novelty_checker",
                        "gap_id": gid,
                        "title": gp.get("title", ""),
                        "status": "failed",
                        "completed": cur_done,
                        "total": total,
                        "error": str(exc)[:140],
                    })
                # Per-gap resilience: mark failed gap as 'not checked' (never crash run or claim verified).
                return NoveltyBatchItem(
                    gap_id=gid,
                    status="no match found",  # overridden below via closest_paper_ids=[] -> 'not checked'
                    rationale=f"Novelty check call failed ({str(exc)[:140]}); marked not checked.",
                    closest_paper_ids=[],
                    unrelated_count=0,
                ), {"started_at": "", "elapsed_ms": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    results = await asyncio.gather(*[_run_one(gp) for gp in gaps_payload])
    checks = [c for c, _ in results]
    tels = [t for _, t in results]
    merged_tel = {
        "started_at": tels[0]["started_at"] if tels else "",
        "elapsed_ms": max((t.get("elapsed_ms", 0) for t in tels), default=0),
        "prompt_tokens": sum(t.get("prompt_tokens", 0) for t in tels),
        "completion_tokens": sum(t.get("completion_tokens", 0) for t in tels),
        "total_tokens": sum(t.get("total_tokens", 0) for t in tels),
        "provider": tels[-1].get("provider", "") if tels else "",
        "model": tels[-1].get("model", "") if tels else "",
    }
    return checks, merged_tel


def _assess_retrieval_coverage(num_papers: int, warnings: list[str]) -> tuple[RetrievalCoverage, bool]:
    if num_papers == 0:
        return "none", False
    had_api_failure = any("failed" in w.lower() or "429" in w for w in warnings)
    if num_papers < 3 or had_api_failure:
        return "limited", True
    return "adequate", True


def _build_gap_queries(gap_title: str, gap_problem: str) -> list[str]:
    """Generate 2 distinct targeted search queries for a single research gap."""
    q1 = re.sub(r"\s+", " ", (gap_title or "").strip())[:95]
    stop = {"that", "this", "with", "from", "have", "been", "does", "not", "only", "when", "more", "than", "their", "paper", "model"}
    prob_words = [w for w in re.findall(r"[a-zA-Z0-9\-]{4,}", gap_problem or "") if w.lower() not in stop]
    q2 = " ".join(prob_words[:8])[:95]
    out: list[str] = []
    seen: set[str] = set()
    for q in (q1, q2):
        key = q.lower().strip()
        if key and key not in seen:
            seen.add(key)
            out.append(q)
    # Ensure 2 queries even if title and problem keywords overlapped
    if len(out) == 1 and out[0]:
        alt = f"{out[0]} benchmark evaluation"[:95]
        if alt.lower() not in seen:
            out.append(alt)
    return out[:2]


def run_novelty_checker(state: dict, *, llm=None) -> dict:
    defended: list[DefendedGap] = state.get("defended_gaps", [])
    scout: CitationScoutOutput = state.get("citation_scout") or CitationScoutOutput()
    base_pool: list[ExternalPaper] = (
        scout.related_papers + getattr(scout, "references", []) + scout.citing_papers
    )
    run_id = state.get("run_id", "")
    logger = get_logger(run_id)

    if not defended:
        return {"novelty_gaps": [], "rejected_gaps": [], "warnings": []}

    # Always run 2 targeted searches for EVERY gap IN PARALLEL (cached & deduplicated per run).
    query_cache: dict[str, tuple[list[ExternalPaper], list[str]]] = {}
    all_queries: list[str] = []
    all_warnings: list[str] = []
    gap_candidates: dict[str, list[ExternalPaper]] = {}
    gap_queries_map: dict[str, list[str]] = {}
    all_searched: list[ExternalPaper] = []

    unique_queries: list[str] = []
    seen_q: set[str] = set()
    for d in defended:
        g_queries = _build_gap_queries(d.gap.title, d.gap.problem)
        gap_queries_map[d.gap.gap_id] = g_queries
        for q in g_queries:
            q_key = q.lower().strip()
            if q_key not in seen_q:
                seen_q.add(q_key)
                unique_queries.append(q)
                all_queries.append(q)

    def _run_search(q: str) -> tuple[str, list[ExternalPaper], list[str]]:
        found, _, warns = search_academic_papers(
            q,
            limit_per_source=4,
            relation="novelty_match",
            include_arxiv=False,
            cutoff_date=state.get("cutoff_date"),
        )
        return q.lower().strip(), found, warns

    if unique_queries:
        with ThreadPoolExecutor(max_workers=min(6, len(unique_queries))) as pool:
            futs = [pool.submit(_run_search, q) for q in unique_queries]
            for fut in as_completed(futs):
                try:
                    q_key, found, warns = fut.result()
                except Exception as exc:
                    all_warnings.append(f"Novelty search failed ({exc}).")
                    continue
                query_cache[q_key] = (found, warns)
                all_warnings.extend(warns)

    for d in defended:
        g_found: list[ExternalPaper] = []
        for q in gap_queries_map.get(d.gap.gap_id, []):
            cached_found, _ = query_cache.get(q.lower().strip(), ([], []))
            g_found.extend(cached_found)
        all_searched.extend(g_found)
        gap_candidates[d.gap.gap_id] = deduplicate_papers(g_found + base_pool)[:10]

    combined = deduplicate_papers(all_searched + base_pool)
    api_map = {p.paper_id: p for p in combined}
    coverage, lit_verified = _assess_retrieval_coverage(len(combined), all_warnings + list(scout.warnings))

    checked: list[NoveltyCheckedGap] = []
    rejected: list[RejectedGap] = []

    if not combined:
        # Per master prompt: if searches fail / return nothing, use 'not checked' (NEVER 'no match found').
        note = (
            "External literature search returned no usable papers; novelty status is 'not checked' "
            "and confidence is capped to low. (Lack of search results does NOT establish novelty.)"
        )
        all_warnings.append("External literature retrieval returned 0 papers; novelty marked 'not checked'.")
        for d in defended:
            checked.append(
                NoveltyCheckedGap(
                    gap=d.gap,
                    defender_challenge=d.challenge,
                    classification=d.classification,
                    partially_addresses=d.partially_addresses,
                    contradictory_evidence=d.contradictory_evidence,
                    novelty_status="not checked",
                    novelty_rationale=note,
                    retrieval_coverage="none",
                    literature_verified=False,
                    unrelated_count=0,
                    search_queries=gap_queries_map.get(d.gap.gap_id, []),
                    closest_work=[],
                )
            )
        if logger:
            logger.log_agent(
                "novelty_checker",
                step="batch",
                input_data={"gaps": len(defended), "queries": all_queries},
                output_data={
                    "statuses": ["not checked"] * len(defended),
                    "retrieval_coverage": "none",
                    "literature_verified": False,
                },
            )
        return {"novelty_gaps": checked, "rejected_gaps": rejected, "warnings": all_warnings}

    def _format_papers(papers: list[ExternalPaper]) -> str:
        lines = []
        for p in papers:
            yr = f" ({p.year})" if p.year else ""
            # Send useful abstract lengths (~800 chars, not 200) for accurate overlap judgment
            abs_snip = f" — {p.abstract[:800].strip()}" if p.abstract else ""
            lines.append(f"- paper_id: {p.paper_id} | {p.title}{yr} [{p.source_api}]{abs_snip}")
        return "\n".join(lines)

    ext_wrapped_by_gap = {
        gid: wrap_external_papers(_format_papers(papers))
        for gid, papers in gap_candidates.items()
    }
    ext_wrapped_all = wrap_external_papers(_format_papers(combined[:12]))

    gaps_payload = [
        {"gap_id": d.gap.gap_id, "title": d.gap.title, "problem": d.gap.problem}
        for d in defended
    ]

    # Always ONE batched LLM call for Novelty Checker across all surviving gaps.
    if run_id:
        emit_run_event(run_id, "agent_progress", {
            "agent": "novelty_checker",
            "gap_id": "batch",
            "status": "running",
            "completed": 0,
            "total": len(gaps_payload),
        })
    try:
        parsed, telemetry = invoke_for_agent(
            role="investigator",
            prompt=NOVELTY_BATCH_PROMPT,
            schema=NoveltyBatchOutput,
            variables={
                "gaps_json": json.dumps(gaps_payload, indent=2),
                "external_papers": ext_wrapped_all,
            },
            temperature=0.1,
            llm=llm,
        )
        check_map = {c.gap_id: c for c in parsed.checks}
        if run_id:
            emit_run_event(run_id, "agent_progress", {
                "agent": "novelty_checker",
                "gap_id": "batch",
                "status": "done",
                "completed": len(gaps_payload),
                "total": len(gaps_payload),
            })
    except Exception as exc:
        all_warnings.append(f"Novelty batched LLM call skipped ({str(exc)[:140]}); marked not_checked.")
        telemetry = {"started_at": "", "elapsed_ms": 0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        check_map = {}
        if run_id:
            emit_run_event(run_id, "agent_progress", {
                "agent": "novelty_checker",
                "gap_id": "batch",
                "status": "failed",
                "completed": len(gaps_payload),
                "total": len(gaps_payload),
                "error": str(exc)[:140],
            })
        for d in defended:
            checked.append(
                NoveltyCheckedGap(
                    gap=d.gap,
                    defender_challenge=d.challenge,
                    classification=d.classification,
                    partially_addresses=d.partially_addresses,
                    contradictory_evidence=d.contradictory_evidence,
                    novelty_status="not checked",
                    novelty_rationale=f"Novelty check timed out or hit rate/budget limit ({str(exc)[:120]}); marked not checked.",
                    retrieval_coverage="limited" if combined else "none",
                    literature_verified=False,
                    unrelated_count=0,
                    search_queries=gap_queries_map.get(d.gap.gap_id, all_queries),
                    closest_work=[],
                )
            )
        if logger:
            logger.log_agent(
                "novelty_checker",
                step="batch",
                **telemetry,
                input_data={"gap_ids": [d.gap.gap_id for d in defended], "queries": all_queries},
                output_data={"statuses": ["not checked"] * len(defended), "error": str(exc)[:140]},
            )
        return {"novelty_gaps": checked, "rejected_gaps": rejected, "warnings": all_warnings}

    for d in defended:
        gap = d.gap
        queries = gap_queries_map.get(gap.gap_id, all_queries)
        res = check_map.get(gap.gap_id)
        if res is None:
            checked.append(
                NoveltyCheckedGap(
                    gap=gap,
                    defender_challenge=d.challenge,
                    classification=d.classification,
                    partially_addresses=d.partially_addresses,
                    contradictory_evidence=d.contradictory_evidence,
                    novelty_status="no match found",
                    novelty_rationale=(
                        "No matching work identified in the retrieved API pool; "
                        "not proven novel."
                    ),
                    retrieval_coverage=coverage,
                    literature_verified=lit_verified,
                    unrelated_count=0,
                    search_queries=queries,
                    closest_work=[],
                )
            )
            continue

        # Enforce strict novelty wording and citation allowlist in Python code
        safe_status = sanitize_novelty_label(res.status)
        closest = filter_verified_papers(res.closest_paper_ids, api_map)

        # If LLM found NO relevant matching papers (all retrieved papers were unrelated),
        # mark as 'not checked' (never 'no match found') so Ranker forces low confidence.
        if safe_status == "no match found" and not closest:
            checked.append(
                NoveltyCheckedGap(
                    gap=gap,
                    defender_challenge=d.challenge,
                    classification=d.classification,
                    partially_addresses=d.partially_addresses,
                    contradictory_evidence=d.contradictory_evidence,
                    novelty_status="not checked",
                    novelty_rationale=(
                        "None of the retrieved papers were relevant to this specific gap; "
                        "marked 'not checked' (never 'no match found' without relevant literature)."
                    ),
                    retrieval_coverage="none",
                    literature_verified=False,
                    unrelated_count=max(res.unrelated_count, len(combined)),
                    search_queries=queries,
                    closest_work=[],
                )
            )
            continue

        # Step 5: An overlap label requires a sentence from the closest paper's abstract
        overlap_sent = (res.overlap_evidence_sentence or "").strip()
        if safe_status in ("already solved", "partly covered", "direct overlap", "likely solved") and overlap_sent and closest:
            from app.services.verifier import normalize_for_match
            ns = normalize_for_match(overlap_sent)
            found_in_abs = any(ns and ns[:60] in normalize_for_match(p.abstract) for p in closest if p.abstract)
            if not found_in_abs:
                overlap_sent = ""

        # Enforce strict phrasing when relevant papers were checked
        rationale = res.rationale
        if safe_status in ("no match found", "none found in searched sources") and "sources searched" not in rationale.lower():
            rationale = (
                f"No directly matching work was found in the sources searched (abstract-only check). "
                f"{rationale.rstrip('.')} (The distinction from existing work requires further verification; not proven novel.)"
            )
        elif safe_status in ("partial overlap", "partly covered") and "part of this question" not in rationale.lower():
            rationale = f"Related work addresses part of this question (abstract-only check). {rationale}"

        if safe_status in ("likely solved", "direct overlap", "already solved"):
            stage_reason = (
                f"Already solved by prior work (abstract-only check): {rationale}"
                if safe_status == "already solved"
                else (
                    f"Directly overlaps prior work: {rationale}"
                    if safe_status == "direct overlap"
                    else f"Already likely solved by prior work: {rationale}"
                )
            )
            rejected.append(
                RejectedGap(
                    gap_id=gap.gap_id,
                    lens_name=gap.lens_name,
                    title=gap.title,
                    stage="novelty_checker",
                    reason=stage_reason,
                    evidence=gap.evidence,
                    closest_work=closest,
                )
            )
            continue

        checked.append(
            NoveltyCheckedGap(
                gap=gap,
                defender_challenge=d.challenge,
                classification=d.classification,
                partially_addresses=d.partially_addresses,
                contradictory_evidence=d.contradictory_evidence,
                novelty_status=safe_status,  # type: ignore[arg-type]
                novelty_rationale=rationale,
                retrieval_coverage=coverage,
                literature_verified=lit_verified,
                check_scope="abstract_only",
                overlap_evidence_sentence=overlap_sent,
                unrelated_count=res.unrelated_count,
                search_queries=queries,
                closest_work=closest,
            )
        )

    if logger:
        logger.log_agent(
            "novelty_checker",
            step="batch",
            **telemetry,
            input_data={
                "gap_ids": [d.gap.gap_id for d in defended],
                "queries": all_queries,
                "candidates": len(combined),
            },
            output_data={
                "checked": [
                    {
                        "gap_id": c.gap.gap_id,
                        "status": c.novelty_status,
                        "retrieval_coverage": c.retrieval_coverage,
                        "unrelated_count": c.unrelated_count,
                    }
                    for c in checked
                ],
                "rejected": [r.gap_id for r in rejected],
            },
        )

    return {
        "novelty_gaps": checked,
        "rejected_gaps": rejected,
        "warnings": all_warnings,
    }
