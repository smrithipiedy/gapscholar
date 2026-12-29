"""Stage 5: Verifier — checks every idea's quote exists on its page AND supports the claim."""

from __future__ import annotations

import json
from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from app.schemas import ParsedPaper
from app.schemas_v2 import GapIdea, InvestigationResult, VerifiedIdea
from app.services.llm import DATA_SECURITY_RULE
from app.services.model_factory import invoke_for_agent
from app.services.logger import get_logger
from app.services.verifier import match_quote_in_paper


class _SupportCheckItem(BaseModel):
    idea_id: str
    supports: Literal["yes", "no"]
    note: str = Field(default="", description="One concise sentence explaining why.")


class _SupportCheckBatch(BaseModel):
    checks: list[_SupportCheckItem] = Field(default_factory=list)


VERIFIER_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        (
            "You are the Verifier agent in GapScholar.\n"
            f"{DATA_SECURITY_RULE}\n\n"
            "For EACH idea, judge strictly whether its verified `quote` actually SUPPORTS "
            "the claim/question being made (not merely exists on the page or states unrelated context).\n"
            "Answer 'yes' only if the quote directly backs the premise of the idea; otherwise 'no'."
        ),
    ),
    (
        "human",
        "Ideas and their matched verbatim quotes:\n{ideas_json}",
    ),
])


def run_v2_verifier(state: dict, *, llm=None) -> dict:
    paper: ParsedPaper = state["paper"]
    ideas: list[GapIdea] = state.get("ideas", [])
    investigations: list[InvestigationResult] = state.get("investigations", [])
    inv_map = {inv.idea_id: inv for inv in investigations}

    if not ideas:
        return {"verified_ideas": []}

    # 1. Deterministic existence check in code (no LLM)
    prelim: list[VerifiedIdea] = []
    to_support_check: list[dict] = []

    for idea in ideas:
        inv = inv_map.get(idea.idea_id) or InvestigationResult(
            idea_id=idea.idea_id,
            idea_title=idea.title,
            status="not checked",
            summary="No investigation completed; marked not checked.",
        )
        ok, pg, q, note = match_quote_in_paper(paper, idea.evidence_page, idea.evidence_quote)
        vi = VerifiedIdea(
            idea=idea,
            investigation=inv,
            quote_exists=ok,
            quote_page=pg,
            quote_text=q,
            support_note=note,
        )
        prelim.append(vi)
        if ok:
            to_support_check.append({
                "idea_id": idea.idea_id,
                "title": idea.title,
                "question": idea.question,
                "quote": q,
                "page": pg,
            })

    # 2. Batched support check (one LLM call across all quote-verified ideas)
    support_map: dict[str, _SupportCheckItem] = {}
    telemetry: dict = {"elapsed_ms": 0, "total_tokens": 0}
    if to_support_check:
        try:
            parsed, telemetry = invoke_for_agent(
                role="verifier",
                prompt=VERIFIER_PROMPT,
                schema=_SupportCheckBatch,
                variables={"ideas_json": json.dumps(to_support_check, indent=2)},
                temperature=0.0,
                llm=llm,
            )
            support_map = {c.idea_id: c for c in parsed.checks}
        except Exception as exc:
            # Never pass unchecked items on failure
            support_map = {
                x["idea_id"]: _SupportCheckItem(
                    idea_id=x["idea_id"],
                    supports="no",
                    note=f"Support verification failed ({str(exc)[:100]}); dropped rather than assumed valid.",
                )
                for x in to_support_check
            }

    final: list[VerifiedIdea] = []
    for vi in prelim:
        if not vi.quote_exists:
            final.append(vi.model_copy(update={"kept": False, "drop_reason": f"Quote not found: {vi.support_note}"}))
            continue
        sc = support_map.get(vi.idea.idea_id)
        if sc is None or sc.supports != "yes":
            reason = sc.note if sc else "Verifier omitted this idea."
            final.append(vi.model_copy(update={"quote_supports_claim": False, "kept": False, "drop_reason": f"Quote does not support claim: {reason}"}))
            continue
        if vi.investigation.status == "already answered":
            final.append(vi.model_copy(update={"quote_supports_claim": True, "kept": False, "drop_reason": f"Already answered by prior work: {vi.investigation.summary}"}))
            continue
        final.append(vi.model_copy(update={"quote_supports_claim": True, "support_note": sc.note, "kept": True}))

    lg = get_logger(state.get("run_id", ""))
    if lg:
        lg.log_agent(
            "verifier",
            step="quote_and_support",
            **telemetry,
            input_data={"ideas": len(ideas)},
            output_data={
                "kept": sum(1 for v in final if v.kept),
                "dropped": sum(1 for v in final if not v.kept),
            },
        )
    return {"verified_ideas": final}
