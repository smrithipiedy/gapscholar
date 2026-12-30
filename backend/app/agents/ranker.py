"""Agent 7: Ranker — deduplicates, calibrates scores & confidence, and returns top 5 gaps."""

from __future__ import annotations

import json

from langchain_core.prompts import ChatPromptTemplate

from app.schemas import ConfidenceLevel, FinalGapCard, NoveltyCheckedGap, RankerLLMOutput, RejectedGap
from app.services.llm import DATA_SECURITY_RULE, invoke_structured
from app.services.logger import get_logger
from app.services.verifier import deduplicate_candidate_gaps

RANKER_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        (
            "You are the Ranker agent in GapScholar.\n"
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
            "Merge rule: set `duplicate_of_gap_id` on the weaker gap ONLY if ONE single experiment would answer BOTH gaps.\n"
            "Do NOT merge gaps that require different experiments, even if they share vocabulary.\n"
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
    if not item.literature_verified or item.retrieval_coverage == "none":
        score = min(score, 2)
    elif item.retrieval_coverage == "limited":
        score = min(score, 3)

    if item.novelty_status == "direct overlap":
        score = min(score, 2)
    elif item.novelty_status == "partial overlap":
        score = min(score, 3)
    return max(1, min(5, score))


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
    elif item.retrieval_coverage == "limited" and ev_score < 4:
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
                "ranker",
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

    # 1. Conservative dedup only when problems are essentially the same;
    #    LLM handles semantic "one experiment would answer both" merging via duplicate_of_gap_id.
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
    ]

    parsed, telemetry = invoke_structured(
        prompt=RANKER_PROMPT,
        schema=RankerLLMOutput,
        variables={"gaps_json": json.dumps(payload, indent=2)},
        temperature=0.1,
        llm=llm,
        prefer_strong=True,
    )

    score_map = {s.gap_id: s for s in parsed.ranked}
    valid_ids = {item.gap.gap_id for item in checked}
    cards: list[FinalGapCard] = []

    for item in checked:
        sc = score_map.get(item.gap.gap_id)
        if sc is not None:
            # Skip semantic duplicate explicitly flagged by Ranker (if target exists)
            dup_target = (sc.duplicate_of_gap_id or "").strip()
            if dup_target and dup_target != item.gap.gap_id and dup_target in valid_ids:
                dup_rejected.append(
                    RejectedGap(
                        gap_id=item.gap.gap_id,
                        lens_name=item.gap.lens_name,
                        title=item.gap.title,
                        stage="duplicate",
                        reason=f"Semantic duplicate of '{dup_target}' flagged during ranking.",
                        evidence=item.gap.evidence,
                        closest_work=item.closest_work,
                    )
                )
                continue
            ev_s = sc.evidence_score
            raw_nov_s = sc.novelty_score
            feas_s = sc.feasibility_score
            raw_conf = sc.confidence
            note = sc.ranking_note
            exp = sc.suggested_experiment.strip() or item.gap.suggested_experiment
        else:
            ev_s = 3
            raw_nov_s = 4 if item.novelty_status == "no match found" else 2
            feas_s = item.gap.preliminary_feasibility
            raw_conf = "medium"
            note = "Ranked using default fallback rubric."
            exp = item.gap.suggested_experiment

        # Apply independent deterministic calibration guardrails
        ev_s = _calibrate_evidence_score(ev_s, item)
        nov_s = _calibrate_novelty_score(raw_nov_s, item)
        conf = _calibrate_confidence(raw_conf, ev_s, item)

        cards.append(
            FinalGapCard(
                rank=0,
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
            )
        )

    cards.sort(key=lambda c: (c.overall_score, c.evidence_score, c.novelty_score), reverse=True)
    top_5 = [c.model_copy(update={"rank": i}) for i, c in enumerate(cards[:5], start=1)]
    overflow = [
        RejectedGap(
            gap_id=c.gap_id,
            lens_name=c.lens_name,
            title=c.title,
            stage="ranker_overflow",
            reason=f"Verified, but ranked below top 5 (overall score {c.overall_score:.2f}/5).",
            evidence=c.evidence,
            closest_work=c.closest_work,
        )
        for c in cards[5:]
    ]

    all_rejected = [*dup_rejected, *overflow]
    if logger:
        logger.log_agent(
            "ranker",
            step="rank",
            **telemetry,
            input_data={"incoming": len(incoming), "after_dedup": len(checked)},
            output_data={
                "top_ids": [c.gap_id for c in top_5],
                "duplicates_merged": len(dup_rejected),
                "overflow_count": len(overflow),
            },
        )

    return {"final_gaps": top_5, "rejected_gaps": all_rejected}
