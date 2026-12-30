"""Agent 6: Novelty Checker — searches academic APIs for work already solving each gap.

Evaluates whether retrieved papers address the *actual* proposed gap, distinguishing:
- `direct overlap` / `likely solved` (rejected as already addressed)
- `partial overlap` (kept with calibrated novelty cap)
- `no match found` (NEVER equated with "proven novel")
- Tracks `retrieval_coverage` ("none" | "limited" | "adequate") and `literature_verified`
  so downstream Ranker never awards high novelty without sufficient verification.
"""

from __future__ import annotations

import json

from langchain_core.prompts import ChatPromptTemplate

from app.schemas import (
    CitationScoutOutput,
    DefendedGap,
    ExternalPaper,
    NoveltyBatchOutput,
    NoveltyCheckedGap,
    RejectedGap,
    RetrievalCoverage,
)
from app.services.citation_apis import deduplicate_papers, search_academic_papers
from app.services.llm import DATA_SECURITY_RULE, invoke_structured, wrap_external_papers
from app.services.logger import get_logger
from app.services.verifier import filter_verified_papers, sanitize_novelty_label

NOVELTY_BATCH_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        (
            "You are the Novelty Checker agent in GapScholar.\n"
            f"{DATA_SECURITY_RULE}\n\n"
            "Compare EACH research gap against the retrieved external papers.\n"
            "Evaluate whether retrieved papers address the ACTUAL proposed gap — NOT just shared keywords.\n"
            "Return one entry in `checks` per input gap using its exact `gap_id`.\n"
            "For each gap choose exactly ONE status:\n"
            "- 'no match found': retrieved papers do not address this gap (unrelated work). NEVER say 'proven novel'.\n"
            "- 'partial overlap': papers touch adjacent aspects or a subset of the gap, leaving the core gap open.\n"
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


def _assess_retrieval_coverage(num_papers: int, warnings: list[str]) -> tuple[RetrievalCoverage, bool]:
    if num_papers == 0:
        return "none", False
    had_api_failure = any("failed" in w.lower() or "429" in w for w in warnings)
    if num_papers < 3 or had_api_failure:
        return "limited", True
    return "adequate", True


def run_novelty_checker(state: dict, *, llm=None) -> dict:
    defended: list[DefendedGap] = state.get("defended_gaps", [])
    scout: CitationScoutOutput = state.get("citation_scout") or CitationScoutOutput()
    base_pool: list[ExternalPaper] = scout.related_papers + scout.citing_papers
    logger = get_logger(state.get("run_id", ""))

    if not defended:
        return {"novelty_gaps": [], "rejected_gaps": [], "warnings": []}

    # Run a targeted external search per surviving gap (cached + rate-limited)
    queries: list[str] = []
    searched_papers: list[ExternalPaper] = []
    all_warnings: list[str] = []

    seen_q: set[str] = set()
    for d in defended:
        q = d.gap.title.strip()[:90]
        q_key = q.lower()
        if not q or q_key in seen_q:
            continue
        seen_q.add(q_key)
        queries.append(q)
        found, _, warns = search_academic_papers(
            q, limit_per_source=3, relation="novelty_match", include_arxiv=False
        )
        searched_papers.extend(found)
        all_warnings.extend(warns)

    combined = deduplicate_papers(searched_papers + base_pool)[:12]
    api_map = {p.paper_id: p for p in combined}
    coverage, lit_verified = _assess_retrieval_coverage(len(combined), all_warnings + list(scout.warnings))

    checked: list[NoveltyCheckedGap] = []
    rejected: list[RejectedGap] = []

    if not combined:
        note = (
            "No relevant related work was returned by the academic APIs; "
            "novelty is marked 'not checked' (never 'no match found')."
        )
        all_warnings.append("External literature retrieval returned 0 papers; novelty marked 'not checked'.")
        for d in defended:
            checked.append(
                NoveltyCheckedGap(
                    gap=d.gap,
                    defender_challenge=d.challenge,
                    defender_action=d.defender_action,
                    closest_experiment=d.closest_experiment,
                    citation_ref=d.citation_ref,
                    quote_supports_claim=d.quote_supports_claim,
                    support_check_note=d.support_check_note,
                    classification=d.classification,
                    partially_addresses=d.partially_addresses,
                    contradictory_evidence=d.contradictory_evidence,
                    novelty_status="not checked",
                    novelty_rationale=note,
                    retrieval_coverage="none",
                    literature_verified=False,
                    unrelated_count=0,
                    search_queries=queries,
                    closest_work=[],
                )
            )
        if logger:
            logger.log_agent(
                "novelty_checker",
                step="batch",
                input_data={"gaps": len(defended), "queries": queries},
                output_data={
                    "statuses": ["not checked"] * len(defended),
                    "retrieval_coverage": "none",
                    "literature_verified": False,
                },
            )
        return {"novelty_gaps": checked, "rejected_gaps": rejected, "warnings": all_warnings}

    ext_lines = []
    for p in combined:
        yr = f" ({p.year})" if p.year else ""
        abs_snip = f" — {p.abstract[:200]}" if p.abstract else ""
        ext_lines.append(f"- paper_id: {p.paper_id} | {p.title}{yr} [{p.source_api}]{abs_snip}")

    gaps_payload = [
        {"gap_id": d.gap.gap_id, "title": d.gap.title, "problem": d.gap.problem}
        for d in defended
    ]

    parsed, telemetry = invoke_structured(
        prompt=NOVELTY_BATCH_PROMPT,
        schema=NoveltyBatchOutput,
        variables={
            "gaps_json": json.dumps(gaps_payload, indent=2),
            "external_papers": wrap_external_papers("\n".join(ext_lines)),
        },
        temperature=0.1,
        llm=llm,
    )

    check_map = {c.gap_id: c for c in parsed.checks}

    for d in defended:
        gap = d.gap
        res = check_map.get(gap.gap_id)
        if res is None:
            checked.append(
                NoveltyCheckedGap(
                    gap=gap,
                    defender_challenge=d.challenge,
                    defender_action=d.defender_action,
                    closest_experiment=d.closest_experiment,
                    citation_ref=d.citation_ref,
                    quote_supports_claim=d.quote_supports_claim,
                    support_check_note=d.support_check_note,
                    classification=d.classification,
                    partially_addresses=d.partially_addresses,
                    contradictory_evidence=d.contradictory_evidence,
                    novelty_status="not checked",
                    novelty_rationale=(
                        "Novelty check returned no entry for this gap; marked 'not checked'."
                    ),
                    retrieval_coverage="none",
                    literature_verified=False,
                    unrelated_count=0,
                    search_queries=queries,
                    closest_work=[],
                )
            )
            continue

        # Enforce strict novelty wording and citation allowlist in Python code
        safe_status = sanitize_novelty_label(res.status)
        closest = filter_verified_papers(res.closest_paper_ids, api_map)

        # Requirement 5: No relevant related work returned means "not checked", never "no match found".
        item_coverage = coverage
        item_lit_verified = lit_verified
        rationale = res.rationale
        if safe_status == "no match found" and not closest:
            safe_status = "not checked"
            item_coverage = "none"
            item_lit_verified = False
            rationale = (
                f"{rationale.rstrip('.')} (No relevant related work returned; marked 'not checked'.)"
            )
        elif safe_status == "no match found" and "not proven" not in rationale.lower():
            rationale = f"{rationale.rstrip('.')} (Note: no match found is not proven novelty.)"

        if safe_status == "likely solved":
            rejected.append(
                RejectedGap(
                    gap_id=gap.gap_id,
                    lens_name=gap.lens_name,
                    title=gap.title,
                    stage="novelty_checker",
                    reason=f"Already likely solved by prior work: {rationale}",
                    evidence=gap.evidence,
                    closest_work=closest,
                )
            )
            continue

        checked.append(
            NoveltyCheckedGap(
                gap=gap,
                defender_challenge=d.challenge,
                defender_action=d.defender_action,
                closest_experiment=d.closest_experiment,
                citation_ref=d.citation_ref,
                quote_supports_claim=d.quote_supports_claim,
                support_check_note=d.support_check_note,
                classification=d.classification,
                partially_addresses=d.partially_addresses,
                contradictory_evidence=d.contradictory_evidence,
                novelty_status=safe_status,  # type: ignore[arg-type]
                novelty_rationale=rationale,
                retrieval_coverage=item_coverage,
                literature_verified=item_lit_verified,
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
                "queries": queries,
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
