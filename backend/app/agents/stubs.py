"""Offline fixtures for the four specialists and orchestrator synthesis."""

from __future__ import annotations

import time
from datetime import datetime, timezone

from app.schemas import (
    CandidateGap,
    CitationScoutOutput,
    DefendedGap,
    EvidenceItem,
    FinalGapCard,
    NoveltyCheckedGap,
    ParsedPaper,
    QuotedFact,
    ReaderOutput,
    RejectedGap,
    ReviewLens,
)
from app.services.logger import get_logger
from app.services.verifier import verify_evidence_list


def _pick_real_snippet(paper: ParsedPaper, page_idx: int = 0) -> tuple[int, str]:
    """Grab a short verbatim snippet from the actual parsed paper so stub quotes pass code verification."""
    idx = min(page_idx, len(paper.pages) - 1)
    page = paper.pages[idx]
    text = " ".join(page.text.split())
    snippet = text[:90].strip() if len(text) > 90 else text.strip()
    return page.page, snippet or "stub quote placeholder"


def stub_reader(state: dict) -> dict:
    paper: ParsedPaper = state["paper"]
    p1, q1 = _pick_real_snippet(paper, 0)
    t0 = time.perf_counter()
    output = ReaderOutput(
        title=paper.title,
        summary=f"[STUB] Summary extracted from {paper.num_pages}-page paper '{paper.title}'.",
        claims=[QuotedFact(text="Stub primary claim", quote=q1, page=p1)],
        method=[QuotedFact(text="Stub method description", quote=q1, page=p1)],
        datasets=[QuotedFact(text="Stub benchmark dataset", quote=q1, page=p1)],
        metrics=[QuotedFact(text="Stub evaluation metric", quote=q1, page=p1)],
        limitations=[QuotedFact(text="Stub stated limitation", quote=q1, page=p1)],
        verified_quotes=1,
        unverified_quotes_dropped=0,
    )
    logger = get_logger(state["run_id"])
    if logger:
        logger.log_agent(
            "reader",
            step="stub",
            elapsed_ms=int((time.perf_counter() - t0) * 1000),
            input_data={"num_pages": paper.num_pages},
            output_data={"title": output.title, "claims": len(output.claims)},
        )
    return {"reader_output": output}


def stub_critic(state: dict) -> dict:
    """Runs once per lens (and once more if Defender sends a gap back to 'revise')."""
    t0 = time.perf_counter()
    paper: ParsedPaper = state["paper"]
    lens: ReviewLens = state["lens"]
    revision_gap: CandidateGap | None = state.get("revision_gap")

    p1, q1 = _pick_real_snippet(paper, 0)
    rejected: list[RejectedGap] = []
    candidates: list[CandidateGap] = []

    if revision_gap is not None:
        # Stub revision: strengthen title and increment revision_count
        revised = revision_gap.model_copy(
            update={
                "title": f"{revision_gap.title} (revised)",
                "problem": f"{revision_gap.problem} [Revised per defender feedback: {revision_gap.defender_feedback}]",
                "revision_count": revision_gap.revision_count + 1,
                "revision_history": [*revision_gap.revision_history, revision_gap.defender_feedback],
            }
        )
        ev, ok, reason = verify_evidence_list(paper, revised.evidence)
        revised = revised.model_copy(update={"evidence": ev})
        if ok:
            candidates.append(revised)
        else:
            rejected.append(
                RejectedGap(
                    gap_id=revised.gap_id,
                    lens_name=lens.name,
                    title=revised.title,
                    stage="quote_verification",
                    reason=reason,
                    evidence=ev,
                )
            )
    else:
        gap = CandidateGap(
            gap_id=f"{lens.id}-g1",
            lens_id=lens.id,
            lens_name=lens.name,
            title=f"[STUB] {lens.name} Gap",
            problem=f"Stub problem identified through the '{lens.name}' review lens.",
            evidence=[EvidenceItem(page=p1, quote=q1)],
            suggested_experiment=f"Run a targeted ablation testing {lens.name.lower()}.",
            preliminary_feasibility=4,
            related_paper_ids=["s2:stub-rel-1"],
        )
        ev, ok, reason = verify_evidence_list(paper, gap.evidence)
        gap = gap.model_copy(update={"evidence": ev})
        if ok:
            candidates.append(gap)
        else:
            rejected.append(
                RejectedGap(
                    gap_id=gap.gap_id,
                    lens_name=lens.name,
                    title=gap.title,
                    stage="quote_verification",
                    reason=reason,
                    evidence=ev,
                )
            )

    logger = get_logger(state["run_id"])
    if logger:
        logger.log_agent(
            "critic",
            step=f"stub:{lens.id}{':revise' if revision_gap else ''}",
            started_at=datetime.now(timezone.utc).isoformat(),
            elapsed_ms=int((time.perf_counter() - t0) * 1000),
            input_data={"lens": lens.id, "is_revision": revision_gap is not None},
            output_data={"accepted": len(candidates), "rejected": len(rejected)},
        )

    return {"candidate_gaps": candidates, "rejected_gaps": rejected}


def stub_defender(state: dict) -> dict:
    """Stub Defender: forces the FIRST lens's gap to loop back once ('revise') to prove the retry edge works."""
    t0 = time.perf_counter()
    candidates: list[CandidateGap] = state.get("candidate_gaps", [])
    already_defended_ids = {d.gap.gap_id for d in state.get("defended_gaps", [])}
    survived: list[DefendedGap] = []
    to_revise: list[CandidateGap] = []
    rejected: list[RejectedGap] = []

    # Deduplicate by gap_id keeping the highest revision_count version
    latest_by_id: dict[str, CandidateGap] = {}
    for g in candidates:
        if g.gap_id in already_defended_ids:
            continue
        prev = latest_by_id.get(g.gap_id)
        if prev is None or g.revision_count >= prev.revision_count:
            latest_by_id[g.gap_id] = g

    for gap in latest_by_id.values():
        if gap.lens_id == "review" and gap.revision_count == 0:
            gap_for_retry = gap.model_copy(
                update={"defender_feedback": "Clarify which baseline comparison is missing."}
            )
            to_revise.append(gap_for_retry)
        else:
            survived.append(
                DefendedGap(
                    gap=gap,
                    verdict="survives",
                    challenge="Stub counter-argument: the paper partially touches on this, but does not resolve it.",
                )
            )

    logger = get_logger(state["run_id"])
    if logger:
        logger.log_agent(
            "defender",
            step="stub",
            elapsed_ms=int((time.perf_counter() - t0) * 1000),
            input_data={"candidates": len(latest_by_id)},
            output_data={"survived": len(survived), "to_revise": len(to_revise), "rejected": len(rejected)},
        )

    # NOTE: Using a replacement list for `gaps_to_revise` avoids infinite loops.
    return {
        "defended_gaps": survived,
        "gaps_to_revise": to_revise,
        "rejected_gaps": rejected,
    }


def stub_novelty_checker(state: dict) -> dict:
    t0 = time.perf_counter()
    defended: list[DefendedGap] = state.get("defended_gaps", [])
    scout: CitationScoutOutput = state["citation_scout"]
    pool = scout.related_papers + scout.citing_papers

    checked: list[NoveltyCheckedGap] = []
    for d in defended:
        checked.append(
            NoveltyCheckedGap(
                gap=d.gap,
                defender_challenge=d.challenge,
                novelty_status="no match found",
                novelty_rationale="[STUB] No matching work found in stub API results.",
                search_queries=[d.gap.title],
                closest_work=pool[:1],
            )
        )

    logger = get_logger(state["run_id"])
    if logger:
        logger.log_agent(
            "novelty_checker",
            step="stub",
            elapsed_ms=int((time.perf_counter() - t0) * 1000),
            input_data={"gaps_checked": len(checked)},
            output_data={"statuses": [c.novelty_status for c in checked]},
        )
    return {"novelty_gaps": checked}


def stub_ranker(state: dict) -> dict:
    t0 = time.perf_counter()
    checked: list[NoveltyCheckedGap] = state.get("novelty_gaps", [])
    ranked: list[FinalGapCard] = []

    for i, item in enumerate(checked[:5], start=1):
        ev_score, nov_score, feas_score = 4, 4, item.gap.preliminary_feasibility
        overall = round((ev_score * 0.4) + (nov_score * 0.35) + (feas_score * 0.25), 2)
        ranked.append(
            FinalGapCard(
                rank=i,
                gap_id=item.gap.gap_id,
                lens_name=item.gap.lens_name,
                title=item.gap.title,
                problem=item.gap.problem,
                evidence=item.gap.evidence,
                defender_challenge=item.defender_challenge,
                novelty_status=item.novelty_status,
                novelty_rationale=item.novelty_rationale,
                closest_work=item.closest_work,
                suggested_experiment=item.gap.suggested_experiment,
                confidence="medium",
                evidence_score=ev_score,
                novelty_score=nov_score,
                feasibility_score=feas_score,
                overall_score=overall,
                ranking_note="Stub ranking based on preliminary feasibility.",
                revision_count=item.gap.revision_count,
                finding_kind="research_opportunity",
                paper_grounded=True,
            )
        )

    logger = get_logger(state["run_id"])
    if logger:
        logger.log_agent(
            "orchestrator",
            step="stub",
            elapsed_ms=int((time.perf_counter() - t0) * 1000),
            input_data={"incoming": len(checked)},
            output_data={"top_gaps": len(ranked)},
        )
    return {"final_gaps": ranked}
