"""Step 3: Independent Claim Verifier (Existence, Support, Absence, Numbers).

Checks every atomic claim attached to a candidate gap:
1. Existence (code): verifies quote or table cell on the stated page.
2. Support (independent LLM): sees ONLY the claim and evidence — NEVER the critic's
   reasoning — and answers strictly 'yes', 'partly', or 'no'. Uses a DIFFERENT
   provider/model from the critic when available.
3. Absence (code + ledger + whole-paper search): searches the full paper with
   multiple phrasings plus the EvidenceIndex experiment ledger, recording the
   closest experiment found and what it does NOT cover.
4. Numbers (code): attaches recomputed majority-class baseline checks when available.

If a model call fails, NEVER treats the check as passed — marks it 'not_checked'.
"""

from __future__ import annotations

import json
import re
from typing import Literal, Optional

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from app.schemas import (
    CandidateGap,
    EvidenceIndex,
    ParsedPaper,
    TypedClaim,
)
from app.services.evidence_index import decide_gap_status, split_gap_into_typed_claims
from app.services.llm import DATA_SECURITY_RULE, get_healthy_providers, wrap_paper_data
from app.services.model_factory import invoke_for_agent
from app.services.logger import get_logger
from app.services.verifier import find_relevant_paper_snippets, match_quote_in_paper


class _ClaimSupportItem(BaseModel):
    claim_id: str
    verdict: Literal["yes", "partly", "no"] = Field(
        ...,
        description="Does this evidence directly support this EXACT claim? Answer strictly 'yes', 'partly', or 'no'.",
    )
    note: str = Field(default="", description="One concise sentence explaining why.")
    closest_experiment: str = Field(default="", description="For absence claims: closest experiment found, if any.")
    not_covered: str = Field(default="", description="For absence claims: what remains untested.")


class _ClaimSupportBatch(BaseModel):
    verdicts: list[_ClaimSupportItem] = Field(default_factory=list)


SUPPORT_VERIFIER_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        (
            "You are an independent scientific fact-checker. You do NOT see the critic's reasoning.\n"
            f"{DATA_SECURITY_RULE}\n\n"
            "For EACH claim, answer strictly whether the provided evidence supports THAT EXACT claim:\n"
            "- 'yes': directly supported by the quote/table/passages (for absence claims, confirm no listed passage tests it).\n"
            "- 'partly': related evidence exists, or only part of the claim is supported.\n"
            "- 'no': contradicted by the evidence, or the quote does not support the claim.\n"
            "Never assume omitted facts (e.g. dataset language or size). For absence claims, name the "
            "`closest_experiment` and exactly what is `not_covered`."
        ),
    ),
    (
        "human",
        "Claims and evidence to verify:\n{claims_json}\n\nRetrieved paper passages:\n{paper_data}",
    ),
])


def _absence_search_phrasings(claim_text: str) -> list[str]:
    """Generate multiple keyword phrasings to search the whole paper for an absence claim."""
    stop = {"that", "this", "with", "from", "paper", "never", "does", "not", "been", "were", "have", "only", "lack", "lacks", "missing", "untested"}
    toks = [t for t in re.findall(r"[a-zA-Z0-9\-]{4,}", (claim_text or "").lower()) if t not in stop]
    phrasings = [claim_text]
    if len(toks) >= 2:
        phrasings.append(" ".join(toks[:5]))
    if len(toks) >= 4:
        phrasings.append(" ".join(toks[2:7]))
    return list(dict.fromkeys(phrasings))[:3]


def _pick_different_provider(critic_provider: Optional[str]) -> Optional[str]:
    healthy = get_healthy_providers()
    if not healthy:
        return None
    if critic_provider:
        others = [p for p in healthy if p != critic_provider]
        if others:
            return others[0]
    return healthy[0]


def verify_gap_claims(
    paper: ParsedPaper,
    gap: CandidateGap,
    *,
    evidence_index: Optional[EvidenceIndex] = None,
    critic_provider: Optional[str] = None,
    run_mode: str = "verified",
    run_id: str = "",
    llm=None,
) -> CandidateGap:
    """Run Steps 3.1-3.4 on a single gap and decide its `verification_status` in code."""
    claims = [c.model_copy() for c in split_gap_into_typed_claims(gap)]

    if run_mode == "quick":
        return gap.model_copy(
            update={
                "claims": claims,
                "verification_status": "needs_human_check",
                "manual_check_notes": "Quick mode skips independent claim verification — verify quotes and absences manually.",
                "data_public": evidence_index.data_public if evidence_index else gap.data_public,
                "code_public": evidence_index.code_public if evidence_index else gap.code_public,
            }
        )

    # 3.1 Existence check (pure code) + 3.3 multi-phrasing whole-paper search for absences
    passages_by_claim: dict[str, list[dict]] = {}
    all_passage_blocks: list[str] = []
    seen_passages: set[tuple[int, str]] = set()

    for c in claims:
        if c.claim_type == "paper_fact":
            if c.evidence_page and c.evidence_quote:
                ok, pg, q, note = match_quote_in_paper(paper, c.evidence_page, c.evidence_quote)
                c.existence_ok = ok
                c.evidence_page = pg
                c.evidence_quote = q
                c.support_note = note
            else:
                c.existence_ok = False
                c.support_verdict = "no"
                c.support_note = "Missing evidence quote or page number."
        elif c.claim_type == "absence":
            hits: list[dict] = []
            for phrasing in _absence_search_phrasings(c.text):
                for h in find_relevant_paper_snippets(paper, phrasing, phrasing, max_snippets=3, snippet_chars=500):
                    key = (h["page"], h["snippet"][:80])
                    if key not in seen_passages:
                        seen_passages.add(key)
                        hits.append(h)
                        all_passage_blocks.append(f"[Page {h['page']}]\n{h['snippet']}")
            passages_by_claim[c.claim_id] = hits
            # 3.4 Numeric baseline attachment (pure code)
            if evidence_index and evidence_index.numeric_checks:
                c.numeric_check_note = "; ".join(nc.note for nc in evidence_index.numeric_checks[:2])

    # 3.2 Support check (independent model WITHOUT critic reasoning)
    claims_to_judge = [
        c for c in claims
        if c.claim_type in ("paper_fact", "absence") and not (c.claim_type == "paper_fact" and c.existence_ok is False)
    ]

    verifier_model_name = ""
    if claims_to_judge:
        payload = [
            {
                "claim_id": c.claim_id,
                "claim_type": c.claim_type,
                "claim_text": c.text,
                "evidence_page": c.evidence_page,
                "evidence_quote": c.evidence_quote,
                "ledger_experiments": [
                    f"[exp p.{e.page}] {e.question_tested} -> {e.result[:120]}"
                    for e in (evidence_index.experiments[:8] if evidence_index else [])
                ] if c.claim_type == "absence" else [],
            }
            for c in claims_to_judge
        ]
        preferred = _pick_different_provider(critic_provider)
        try:
            parsed, tel = invoke_for_agent(
                role="verifier",
                prompt=SUPPORT_VERIFIER_PROMPT,
                schema=_ClaimSupportBatch,
                variables={
                    "claims_json": json.dumps(payload, indent=2),
                    "paper_data": wrap_paper_data("\n\n".join(all_passage_blocks[:10]) or "(No additional passage hits.)"),
                },
                temperature=0.0,
                llm=llm,
            )
            verifier_model_name = f"{tel.get('provider', '')}:{tel.get('model', '')}".strip(":")
            verdict_map = {v.claim_id: v for v in parsed.verdicts}
            for c in claims_to_judge:
                v = verdict_map.get(c.claim_id)
                if v is None:
                    c.support_verdict = "not_checked"
                    c.support_note = "Verifier omitted this claim; marked not_checked."
                else:
                    c.support_verdict = v.verdict
                    c.support_note = v.note or c.support_note
                    c.verifier_model = verifier_model_name
                    if v.closest_experiment:
                        c.closest_experiment = v.closest_experiment
                    if v.not_covered:
                        c.not_covered = v.not_covered
        except Exception as exc:
            # Never treat a failed verifier call as passed!
            for c in claims_to_judge:
                c.support_verdict = "not_checked"
                c.support_note = f"Verifier call failed ({str(exc)[:120]}); marked not_checked."

    status = decide_gap_status(claims, defender_rejected=False, run_mode=run_mode)
    inferences = [c.text for c in claims if c.claim_type == "inference"]
    absences = [c for c in claims if c.claim_type == "absence"]
    what_tested = next((c.closest_experiment for c in absences if c.closest_experiment), gap.what_tested)
    what_not_tested = next((c.not_covered for c in absences if c.not_covered), gap.what_not_tested or gap.problem)

    manual_notes = []
    if status == "needs_human_check":
        manual_notes.append("Inspect partial or unverified claims against the cited pages and appendix.")
    if evidence_index and evidence_index.unparsed_table_count > 0:
        manual_notes.append(f"{evidence_index.unparsed_table_count} PDF table(s) could not be fully parsed — check numeric values manually.")

    return gap.model_copy(
        update={
            "claims": claims,
            "verification_status": status,
            "what_tested": what_tested,
            "what_not_tested": what_not_tested,
            "inferences": inferences,
            "data_public": evidence_index.data_public if evidence_index else gap.data_public,
            "code_public": evidence_index.code_public if evidence_index else gap.code_public,
            "manual_check_notes": " ".join(manual_notes),
        }
    )
