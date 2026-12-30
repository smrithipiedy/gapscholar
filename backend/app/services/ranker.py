"""Orchestrator synthesis and deterministic evidence checks."""

from __future__ import annotations

import json

from langchain_core.prompts import ChatPromptTemplate

from app.schemas import ConfidenceLevel, FinalGapCard, FindingKind, NoveltyCheckedGap, RankerLLMOutput, RejectedGap
from app.services.llm import DATA_SECURITY_RULE, invoke_structured, wrap_paper_data
from app.services.logger import get_logger
from app.services.verifier import deduplicate_candidate_gaps

RANKER_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        (
            "You are the GapScholar orchestrator. Prioritise findings after reviewing specialist evidence.\n"
            f"{DATA_SECURITY_RULE}\n\n"
            "Score each verified research gap from 1 (weak) to 5 (strong) on:\n"
            "- `evidence_score`: strength and directness of the verified quotes (penalize weak/speculative gaps).\n"
            "- `novelty_score`: openness based on novelty_status AND retrieval_coverage.\n"
            "  * NEVER give high novelty (4-5) when `literature_verified` is false or `retrieval_coverage` is 'none' "
            "or `novelty_status` is 'not checked'.\n"
            "  * Score 'partial overlap' lower than verified 'no match found', and 'direct overlap' lowest (<=2).\n"
            "- `feasibility_score`: how practical and testable the suggested experiment is.\n"
            "Assign `confidence` ('low', 'medium', or 'high') strictly matching evidence quality:\n"
            "- ANY 'not checked' item (novelty or defender) MUST get `confidence='low'`.\n"
            "Never pad the list; returning zero ranked gaps is allowed when none are well-supported."
        ),
    ),
    (
        "human",
        "Verified gaps to rank:\n{gaps_json}",
    ),
])

_CONF_ORDER = {"low": 0, "medium": 1, "high": 2}


def _weighted_score(ev: int, nov: int, feas: int) -> float:
    return round((ev * 0.40) + (nov * 0.35) + (feas * 0.25), 2)


def _calibrate_novelty_score(raw_score: int, item: NoveltyCheckedGap) -> int:
    """Deterministically cap novelty score when literature verification is weak or overlap exists."""
    score = raw_score
    if item.novelty_status == "not checked" or not item.literature_verified or item.retrieval_coverage == "none":
        score = min(score, 2)
    elif item.retrieval_coverage == "limited":
        score = min(score, 3)

    if item.novelty_status in ("direct overlap", "already studied"):
        score = min(score, 2)
    if item.novelty_status in ("partial overlap", "partly studied"):
        score = min(score, 3)
    return max(1, min(5, score))


def _classify_finding(item: NoveltyCheckedGap) -> tuple[FindingKind, bool, str]:
    """Deterministically separate paper-level grounding from external literature novelty.

    Never emit 'partially_addressed_opportunity' or 'research_opportunity' when novelty
    verification failed or is 'not checked'. Never imply limited retrieval establishes novelty.
    """
    paper_grounded = (
        bool(item.gap.evidence)
        and all(e.verified for e in item.gap.evidence)
        and item.defender_action in ("keep", "narrow")
        and item.quote_supports_claim
        and item.classification not in ("already_addressed", "unsupported")
    )
    if item.novelty_status == "not checked" or not item.literature_verified:
        if paper_grounded:
            return (
                "paper_level_limitation",
                True,
                "Supported within this paper only; external novelty is not established by this search.",
            )
        return (
            "novelty_unresolved",
            False,
            "Verification incomplete; external novelty is not established by this search.",
        )

    broad = (getattr(item, "broad_question_status", "") or "").lower()
    if (
        item.novelty_status in ("partly studied", "partial overlap")
        or broad in ("partly studied", "already studied")
        or (bool(item.closest_work) and item.novelty_status not in ("already studied", "direct overlap", "likely solved"))
    ):
        return (
            "partially_addressed_opportunity",
            paper_grounded,
            "Paper-grounded limitation; broad question is partly studied in retrieved literature. "
            "Only the narrower proposed test remains unresolved (not worldwide novelty).",
        )
    if (
        item.novelty_status in ("not found in searched sources", "no match found")
        and item.literature_verified
        and item.retrieval_coverage == "adequate"
        and getattr(item, "freshness_status", "unknown") != "stale_cache_only"
        and not item.closest_work
    ):
        return (
            "research_opportunity",
            paper_grounded,
            "Adequate search found no matching work in queried sources (still not proven globally novel).",
        )
    if paper_grounded:
        return (
            "paper_level_limitation",
            True,
            "Supported within this paper only; retrieval coverage is insufficient to claim worldwide novelty.",
        )
    return (
        "novelty_unresolved",
        paper_grounded,
        "Verification incomplete; external novelty is not established by this search.",
    )


def _calibrate_evidence_score(raw_score: int, item: NoveltyCheckedGap) -> int:
    """Independently calibrate evidence_score from quote grounding and classification."""
    score = raw_score
    verified_quotes = sum(1 for e in item.gap.evidence if e.verified)
    if verified_quotes == 0 or item.classification == "unsupported":
        score = min(score, 2)
    elif item.classification == "partially_evaluated":
        score = min(score, 4)
    return max(1, min(5, score))


def _calibrate_confidence(
    raw_conf: ConfidenceLevel,
    ev_score: int,
    item: NoveltyCheckedGap,
) -> ConfidenceLevel:
    """Independently ensure confidence never outruns evidence quality or classification."""
    level = _CONF_ORDER.get(raw_conf, 1)
    verified_quotes = sum(1 for e in item.gap.evidence if e.verified)
    if (
        ev_score <= 2
        or verified_quotes == 0
        or item.classification == "unsupported"
        or item.novelty_status == "not checked"
        or item.defender_action == "not checked"
        or "not checked" in (item.defender_challenge or "").lower()
    ):
        level = min(level, 0)  # low
    elif (
        item.gap.is_hypothesis
        or verified_quotes < 2
        or not item.literature_verified
        or item.retrieval_coverage == "none"
    ):
        level = min(level, 1)  # medium max (speculative hypotheses never get 'high')
    elif item.retrieval_coverage == "limited":
        level = min(level, 1)
    return ("low", "medium", "high")[level]


def _dedupe_checked_items(checked: list[NoveltyCheckedGap]) -> tuple[list[NoveltyCheckedGap], list[RejectedGap]]:
    """Run underlying-problem dedup on CandidateGaps while preserving NoveltyCheckedGap metadata."""
    by_id = {item.gap.gap_id: item for item in checked}
    unique_gaps, dup_rejections = deduplicate_candidate_gaps([item.gap for item in checked])

    merged_items: list[NoveltyCheckedGap] = []
    for ug in unique_gaps:
        base_item = by_id[ug.gap_id]
        merged_items.append(base_item.model_copy(update={"gap": ug}))
    return merged_items, dup_rejections


def run_ranker(state: dict, *, llm=None) -> dict:
    incoming: list[NoveltyCheckedGap] = state.get("novelty_gaps", [])
    logger = get_logger(state.get("run_id", ""))

    if not incoming:
        if logger:
            logger.log_agent(
                "orchestrator",
                step="rank",
                input_data={"incoming": 0},
                output_data={"top_gaps": 0},
            )
        return {"final_gaps": []}

    # 0. Hard-block any ALREADY_ADDRESSED or UNSUPPORTED gaps — Ranker may NEVER promote them.
    eligible: list[NoveltyCheckedGap] = []
    blocked_rejected: list[RejectedGap] = []
    for item in incoming:
        if (
            item.classification in ("already_addressed", "unsupported")
            or item.defender_action == "reject"
            or not item.gap.evidence or not all(e.verified for e in item.gap.evidence)
            or not item.quote_supports_claim
        ):
            blocked_rejected.append(
                RejectedGap(
                    gap_id=item.gap.gap_id,
                    lens_name=item.gap.lens_name,
                    title=item.gap.title,
                    stage="defender",
                    reason=f"Blocked by Ranker guard: classification='{item.classification}'.",
                    evidence=item.gap.evidence,
                    closest_work=item.closest_work,
                )
            )
        else:
            eligible.append(item)

    if not eligible:
        return {"final_gaps": [], "rejected_gaps": blocked_rejected}

    # Deterministic deduplication preserves distinct experiments.
    checked, dup_rejected = _dedupe_checked_items(eligible)
    dup_rejected = [*blocked_rejected, *dup_rejected]

    payload = [
        {
            "gap_id": item.gap.gap_id,
            "lens": item.gap.lens_name,
            "origin": item.gap.origin,
            "capability_type": item.gap.capability_type,
            "classification": item.classification,
            "defender_action": item.defender_action,
            "closest_experiment": item.closest_experiment,
            "citation_ref": item.citation_ref,
            "partially_addresses": item.partially_addresses,
            "title": item.gap.title,
            "problem": item.gap.problem,
            "evidence": [e.quote for e in item.gap.evidence],
            "evidence_count": len([e for e in item.gap.evidence if e.verified]),
            "defender_challenge": item.defender_challenge,
            "novelty_status": item.novelty_status,
            "retrieval_coverage": item.retrieval_coverage,
            "literature_verified": item.literature_verified,
            "novelty_rationale": item.novelty_rationale,
            "suggested_experiment": item.gap.suggested_experiment,
            "preliminary_feasibility": item.gap.preliminary_feasibility,
        }
        for item in checked
        if item.novelty_status != "not checked" and item.literature_verified and item.defender_action != "not checked"
    ]

    warnings = []
    score_map, telemetry = {}, {}
    if payload:
        try:
            parsed, telemetry = invoke_structured(
                prompt=RANKER_PROMPT,
                schema=RankerLLMOutput,
                variables={"gaps_json": wrap_paper_data(json.dumps(payload))},
                temperature=0.1,
                llm=llm,
                agent_name="orchestrator",
            )
            score_map = {score.gap_id: score for score in parsed.ranked}
        except Exception as exc:
            score_map, telemetry = {}, {}
            warnings.append(f"Prioritisation failed. Preserving findings for review. {str(exc)[:100]}")
    cards: list[FinalGapCard] = []

    for item in checked:
        sc = score_map.get(item.gap.gap_id)
        if sc is not None:
            ev_s = sc.evidence_score
            raw_nov_s = sc.novelty_score
            feas_s = sc.feasibility_score
            raw_conf = sc.confidence
            note = sc.ranking_note
            exp = item.gap.suggested_experiment
        else:
            finding_kind_tmp, is_grounded_tmp, _ = _classify_finding(item)
            ev_s = 3 if is_grounded_tmp else 2
            raw_nov_s = 1
            feas_s = item.gap.preliminary_feasibility
            raw_conf = "low"
            note = (
                "Supported as a paper-level limitation; external novelty is unresolved."
                if finding_kind_tmp == "paper_level_limitation"
                else "Ranking skipped pending evidence checks."
                if item.defender_action == "not checked" or item.novelty_status == "not checked" or not item.literature_verified
                else "Ranking requested but no score returned."
            )
            exp = item.gap.suggested_experiment

        # Apply independent deterministic calibration guardrails
        finding_kind, paper_grounded, novelty_caveat = _classify_finding(item)
        ev_s = _calibrate_evidence_score(ev_s, item)
        nov_s = _calibrate_novelty_score(raw_nov_s, item)
        if finding_kind == "paper_level_limitation":
            nov_s = min(nov_s, 2)
        conf = _calibrate_confidence(raw_conf, ev_s, item)

        eff_broad = getattr(item, "broad_question_status", "") or ""
        eff_remaining = getattr(item, "remaining_test_scope", "") or ""
        if finding_kind == "partially_addressed_opportunity" and eff_broad in ("", "not checked"):
            eff_broad = "partly studied"
        elif finding_kind in ("paper_level_limitation", "novelty_unresolved"):
            eff_broad = "not checked"
            eff_remaining = ""

        cards.append(
            FinalGapCard(
                rank=0,
                ranking_complete=sc is not None,
                gap_id=item.gap.gap_id,
                lens_name=item.gap.lens_name,
                title=item.gap.title,
                problem=item.gap.problem,
                evidence=item.gap.evidence,
                defender_challenge=item.defender_challenge,
                defender_action=item.defender_action,
                closest_experiment=item.closest_experiment,
                citation_ref=item.citation_ref,
                what_tested=item.gap.what_tested,
                what_not_tested=item.gap.what_not_tested,
                quote_supports_claim=item.quote_supports_claim,
                support_check_note=item.support_check_note,
                novelty_status=item.novelty_status,
                novelty_rationale=item.novelty_rationale,
                search_date=item.search_date,
                searched_at=getattr(item, "searched_at", ""),
                freshness_status=getattr(item, "freshness_status", "unknown"),
                sources_queried=getattr(item, "sources_queried", []),
                partial_failures=getattr(item, "partial_failures", []),
                search_queries=item.search_queries,
                closest_work=item.closest_work,
                suggested_experiment=exp,
                confidence=conf,
                evidence_score=ev_s,
                novelty_score=nov_s,
                feasibility_score=feas_s,
                overall_score=_weighted_score(ev_s, nov_s, feas_s),
                ranking_note=note,
                revision_count=item.gap.revision_count,
                origin=item.gap.origin,
                capability_type=item.gap.capability_type,
                is_hypothesis=item.gap.is_hypothesis,
                retrieval_coverage=item.retrieval_coverage,
                literature_verified=item.literature_verified,
                merged_from=item.gap.merged_from,
                classification=item.classification,
                partially_addresses=item.partially_addresses,
                contradictory_evidence=item.contradictory_evidence,
                finding_kind=finding_kind,
                paper_grounded=paper_grounded,
                novelty_caveat=novelty_caveat,
                broad_question_status=eff_broad,
                remaining_test_scope=eff_remaining,
                source_evidence=getattr(item, "source_evidence", []),
            )
        )

    cards.sort(key=lambda c: (c.overall_score, c.evidence_score, c.novelty_score), reverse=True)
    ranked = [c.model_copy(update={"rank": i}) for i, c in enumerate(cards, start=1)]
    if logger:
        logger.log_agent(
            "orchestrator",
            step="rank",
            **telemetry,
            input_data={"incoming": len(incoming), "after_dedup": len(checked)},
            output_data={
                "top_ids": [c.gap_id for c in ranked],
                "duplicates_merged": len(dup_rejected),
            },
        )

    return {"final_gaps": ranked, "rejected_gaps": dup_rejected, "warnings": warnings}
