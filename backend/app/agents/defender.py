"""Defender — challenges candidate gaps against the ENTIRE paper.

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
import re

from langchain_core.prompts import ChatPromptTemplate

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
from app.services.verifier import (
    find_relevant_paper_snippets,
    format_component_io,
    format_evidence_ledger,
    verify_quote_on_page,
)

DEFENDER_BATCH_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        (
            "You are the Defender agent in GapScholar, acting as the paper's rigorous advocate.\n"
            f"{DATA_SECURITY_RULE}\n\n"
            "Try to DISPROVE every gap. Search the FULL paper text, tables, multi-phrasing snippet hits, "
            "and the Evidence Ledger (including every table row and 'with/without' condition).\n\n"
            "Check later experiments against statements in the introduction and conclusion. A small search model does not imply small evaluation models. Distinguish limited tuning from no tuning.\n"
            "For EACH gap return `defender_action` as exactly one of:\n"
            "- 'reject': an experiment tests this exact condition (MUST supply verbatim `defense_quote` + "
            "`defense_page` proving it, OR `quote_supports_claim=false` for unsupported claims).\n"
            "- 'narrow': a related experiment covers part of it; describe what IS tested in `partially_addresses`, "
            "and set `verdict='revise'` (when `revision_count == 0`) to rewrite the gap to what remains.\n"
            "- 'keep': no experiment covers it; MUST name the `closest_experiment` and explain why it falls short.\n"
            "- 'not checked': cannot tell from the paper.\n"
            "Every verdict MUST cite a page or table in `citation_ref` (e.g. 'Table 3, p.6').\n\n"
            "SUPPORT CHECK & ATTRIBUTION ENTAILMENT (mandatory for every gap):\n"
            "- Set `quote_supports_claim=true` when the quote states the claim being questioned (e.g., a strong "
            "claim without reported baselines/data), states the acknowledged limitation, or shows the scope of "
            "what was tested. NEVER set `quote_supports_claim=false` just because the quote lacks empirical "
            "data — lacking empirical data is what makes a missing-evaluation gap valid!\n"
            "- Set `quote_supports_claim=false` ONLY when the quote is genuinely off-topic or unrelated to the gap.\n"
            "- Set `attribution_supported=false` if the gap's `problem` asserts that the authors CLAIM a result or "
            "generalization when the cited quote ONLY expresses a plan ('we plan to'), hope, hypothesis, or future work.\n"
            "- HYPOTHESIS VS. PROVEN ABSENCE: a quote like 'We suspect...' or 'We hypothesize...' supports that the "
            "authors state a hypothesis, NOT by itself proof that no comparison exists anywhere in the paper. Check "
            "the FULL paper text and Evidence Ledger before treating a negative absence claim as supported.\n"
            "- COMPARATIVE EXPERIMENT CONTROL CHECK: when a gap proposes an A-vs-B comparison or speed/quality tradeoff "
            "(e.g., scaled vs. unscaled, restricted vs. full attention), verify that `suggested_experiment` includes a "
            "matched control/baseline arm. If it tests only one arm (e.g., only unscaled or only restricted), set "
            "`verdict='revise'` (when `revision_count == 0`) with feedback requesting the matched control.\n"
            "- List in `unsupported_facts` any fact, number, dataset, or condition asserted by the gap "
            "that the paper does NOT give.\n"
            "- Check COMPONENT REAL INPUTS & OUTPUTS: set `changes_unused_input=true` (and explain in "
            "`unused_input_note`) if the gap's suggested experiment changes or ablates an input/feature/step "
            "that the method never actually uses.\n\n"
            "Also classify EACH gap (`classification`) as exactly one of:\n"
            "- 'not_evaluated': genuine capability or dimension with no relevant experiment.\n"
            "- 'partially_evaluated': related/narrower experiment exists (note it in `partially_addresses`).\n"
            "- 'methodological_limitation': structural design or modeling assumption limiting the approach.\n"
            "- 'already_addressed': sufficiently covered or contradicted by existing experiments/analyses.\n"
            "- 'unsupported': quote does not support the actual gap.\n\n"
            "Strict rules:\n"
            "1. Return one entry in `reviews` per input gap using its exact `gap_id`.\n"
            "2. NEVER reject using vague excuses or a method description alone — ONLY when an EXPERIMENT/RESULT "
            "tests that exact condition, backed by verbatim `defense_quote` + `defense_page`.\n"
            "3. Distinguish missing evaluation from missing functionality (`contradiction_type='untested_not_missing'`).\n"
            "4. Distinguish cross-LLM, cross-benchmark, and cross-domain generalization.\n"
            "5. If `revision_count >= 1`, do NOT return `'revise'` — choose `'survives'` or `'rejected'`."
        ),
    ),
    (
        "human",
        (
            "COMPONENT REAL INPUTS & OUTPUTS:\n{component_io}\n\n"
            "EVIDENCE LEDGER & CLAIM SUPPORT:\n{evidence_ledger}\n\n"
            "Verified paper facts digest:\n{facts_digest}\n\n"
            "Candidate Gaps to stress-test (with multi-phrasing full-paper Python hits):\n{gaps_json}\n\n"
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


def _missing_comparative_control_note(gap: CandidateGap) -> str:
    """Detect A-vs-B / tradeoff proposals whose suggested_experiment omits a matched control."""
    claim_text = " ".join([gap.title or "", gap.problem or "", gap.what_not_tested or ""]).lower()
    exp_text = (gap.suggested_experiment or "").lower()
    if not exp_text.strip():
        return ""

    comp_match = re.search(
        r"\b(?:vs\.?|versus|with\s+and\s+without|trade-?off|compared\s+to|comparison\s+between)\b",
        claim_text,
    )
    if not comp_match:
        return ""

    # Explicitly single-arm phrasing in the experiment (e.g., "train only unscaled models")
    only_single_arm = bool(re.search(r"\b(?:only\s+(?:unscaled|scaled|restricted|local|windowed|baseline|variant))\b", exp_text))
    has_control = bool(
        re.search(
            r"\b(?:baseline|control|matched|both|alongside|full[- ]attention|global[- ]attention|"
            r"standard[- ]attention|with\s+and\s+without|vs\.?|versus|compare\s+with|compare\s+against|"
            r"compared\s+(?:with|to|against)|against\s+(?:the\s+)?(?:standard|full|global|scaled|unscaled|baseline))\b",
            exp_text,
        )
    )
    if only_single_arm and not has_control:
        return (
            "Suggested experiment appears single-arm ('only ...') for a comparative/tradeoff claim "
            "and does not specify a matched control/baseline arm."
        )
    if not has_control:
        return (
            "Comparative/tradeoff claim calls for A-vs-B evaluation, but suggested_experiment "
            "does not specify a matched control or baseline arm."
        )
    return ""


def _quote_is_hypothesis_only(gap: CandidateGap) -> bool:
    """Return True when every supporting quote is speculation/hypothesis without result evidence."""
    if not gap.evidence:
        return False
    hyp_markers = ("we suspect", "we hypothesize", "we believe", "we conjecture", "it is possible that", "likely that")
    res_markers = ("table ", "figure ", "fig.", "%", "bleu", "accuracy", "we compare", "we evaluate", "outperforms")
    return all(
        any(hm in (e.quote or "").lower() for hm in hyp_markers)
        and not any(rm in (e.quote or "").lower() for rm in res_markers)
        for e in gap.evidence
    )


def _asserts_paper_wide_absence(gap: CandidateGap) -> bool:
    text = f"{gap.problem or ''} {gap.what_not_tested or ''}".lower()
    return any(
        m in text
        for m in ("no comparison", "no experiment", "nowhere", "never test", "not tested", "absent", "without any", "no ablation", "no baseline", "lacks empirical")
    )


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
            "what_tested": g.what_tested,
            "what_not_tested": g.what_not_tested,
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
            "component_io": wrap_paper_data(format_component_io(reader)),
            "evidence_ledger": wrap_paper_data(format_evidence_ledger(reader)),
            "facts_digest": wrap_paper_data(_build_facts_digest(reader)),
            "gaps_json": wrap_paper_data(json.dumps(gaps_payload)),
            "paper_data": wrap_paper_data(paper_text),
        },
        temperature=0.1,
        llm=llm,
        agent_name="defender",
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
                    defender_action="not checked",
                    challenge="not checked: Defender returned no review entry for this gap.",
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
        action = review.defender_action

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

        has_verified_counter_evidence = bool(contradictory_ev)
        challenge_text = review.challenge
        support_note = review.support_check_note
        effective_quote_supports = review.quote_supports_claim

        # Deterministic attribution guard: plans/future-work quotes do NOT entail claimed results.
        prob_low = (gap.problem or "").lower()
        asserts_author_claim = any(
            m in prob_low for m in ("paper claims", "authors claim", "claims that", "claim that", "generalizes well")
        )
        all_quotes_are_plans = bool(gap.evidence) and all(
            any(pm in (e.quote or "").lower() for pm in ("plan to", "future work", "we intend to", "leave for future"))
            and not any(cm in (e.quote or "").lower() for cm in ("demonstrate", "we show", "outperform", "achieve", "generalize well"))
            for e in gap.evidence
        )
        attr_failed = (not review.attribution_supported) or (asserts_author_claim and all_quotes_are_plans)
        attr_note = (
            review.attribution_note
            or "Problem statement attributes a claim/result to the authors, but the cited quote only states a plan or future-work direction."
        )
        control_issue = _missing_comparative_control_note(gap)
        hyp_only_absence = _quote_is_hypothesis_only(gap) and _asserts_paper_wide_absence(gap)

        if review.changes_unused_input:
            verdict = "rejected"
            classification = "unsupported"
            action = "reject"
            ctype = "weak_evidence_context_only"
            unused_note = review.unused_input_note or "Suggested experiment changes an input/step the method never uses."
            challenge_text = f"Invalid experiment (unused input/step): {unused_note}"
        elif attr_failed:
            if gap.revision_count == 0:
                verdict = "revise"
                action = "narrow"
                challenge_text = f"Unsupported attribution: {attr_note} Rewrite the problem statement to describe only what the quote actually states (plan vs. result)."
            else:
                verdict = "rejected"
                classification = "unsupported"
                action = "reject"
                ctype = "weak_evidence_context_only"
                challenge_text = f"Unsupported attribution: {attr_note}"
        elif control_issue and verdict != "rejected":
            if gap.revision_count == 0:
                verdict = "revise"
                action = "narrow"
                challenge_text = f"Experiment design issue: {control_issue} Revise suggested_experiment to include a matched control/baseline arm."
            else:
                note_suffix = f" [Experiment design caveat: {control_issue}]"
                if note_suffix.strip() not in (challenge_text or ""):
                    challenge_text = f"{(challenge_text or '').strip()}{note_suffix}".strip()
                if not support_note:
                    support_note = control_issue
        elif not review.quote_supports_claim:
            verdict = "rejected"
            classification = "unsupported"
            action = "reject"
            ctype = "weak_evidence_context_only"
            support_note = support_note or "The quoted evidence does not support this proposal."
            challenge_text = f"Support check failed: {support_note} {challenge_text}".strip()
        elif review.unsupported_facts:
            facts_str = "; ".join(review.unsupported_facts[:3])
            if gap.revision_count == 0:
                verdict = "revise"
                action = "narrow"
                challenge_text = f"Unstated facts detected ({facts_str}). Remove them and keep only paper-backed claims."
            else:
                verdict = "rejected"
                classification = "unsupported"
                action = "reject"
                challenge_text = f"Gap still states facts not in the paper: {facts_str}."
        elif classification == "unsupported":
            verdict = "rejected"
            action = "reject"
        elif (classification == "already_addressed"
              or ctype in ("contradicted_by_experiment", "already_addressed")
              or action == "reject" or verdict == "rejected"):
            if has_verified_counter_evidence:
                verdict = "rejected"
                classification = "already_addressed"
                action = "reject"
            elif review.partially_addresses and gap.revision_count == 0:
                verdict, classification, action = "revise", "partially_evaluated", "narrow"
            else:
                verdict, classification, action = "survives", "not_evaluated", "not checked"
                challenge_text = f"Counterevidence could not be verified. {review.challenge}"
        elif classification == "partially_evaluated" or action == "narrow":
            if gap.revision_count == 0 and verdict != "rejected":
                verdict = "revise"
                action = "narrow"
            elif verdict == "revise":
                verdict = "rejected" if ctype == "weak_evidence_context_only" else "survives"
                action = "reject" if verdict == "rejected" else "keep"
        elif verdict == "revise" and gap.revision_count >= 1:
            verdict = (
                "rejected"
                if ctype == "weak_evidence_context_only"
                else "survives"
            )
            action = "reject" if verdict == "rejected" else "keep"

        if hyp_only_absence and verdict == "survives":
            hyp_note = (
                "Cited quote states a hypothesis only; by itself it does not prove that no comparison "
                "exists anywhere in the paper (requires full-paper/Evidence Ledger check)."
            )
            if hyp_note not in (support_note or ""):
                support_note = f"{support_note} {hyp_note}".strip()
            if hyp_note not in (challenge_text or ""):
                challenge_text = f"{challenge_text} {hyp_note}".strip()
            if not (review.citation_ref or review.closest_experiment or def_page):
                action = "not checked"

        if verdict == "survives" and action == "keep" and not (review.citation_ref or review.closest_experiment or def_page):
            # Requirement 3: every verdict cites a page or table; cannot tell -> not checked
            action = "not checked"

        if verdict == "revise":
            feedback = review.feedback_for_critic or (
                f"Narrow this gap to ONLY the remaining unanswered question. "
                f"Acknowledge existing evidence: {review.partially_addresses or review.closest_experiment or challenge_text}"
            )
            to_revise.append(gap.model_copy(update={"defender_feedback": feedback}))
        elif verdict == "rejected":
            reason_prefix = f"[{classification}]" if classification else ""
            if ctype != "none" and ctype not in reason_prefix:
                reason_prefix = f"{reason_prefix}[{ctype}]"
            cite = f" ({review.citation_ref})" if review.citation_ref else ""
            rejected.append(
                RejectedGap(
                    gap_id=gap.gap_id,
                    lens_name=gap.lens_name,
                    title=gap.title,
                    stage="defender",
                    reason=f"{reason_prefix}{cite} {challenge_text}".strip(),
                    evidence=[*gap.evidence, *contradictory_ev],
                )
            )
        else:
            survived.append(
                DefendedGap(
                    gap=gap,
                    verdict="survives",
                    defender_action=action,
                    closest_experiment=review.closest_experiment,
                    citation_ref=review.citation_ref,
                    quote_supports_claim=effective_quote_supports,
                    support_check_note=support_note,
                    challenge=challenge_text,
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
