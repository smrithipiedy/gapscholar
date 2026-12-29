"""Stage 4: Prior-Work Investigator — parallel tool-using loop (one per idea, max 4 searches).

Tries hard to PROVE the idea was already done:
1. Search academic APIs (Semantic Scholar -> OpenAlex fallback -> arXiv).
2. Read the returned titles + abstracts.
3. Refine the query and search again (up to 4 total searches per idea).
4. Decide honestly: 'open in searched sources' | 'partly studied' | 'already answered' | 'not checked'.
Rules:
- NEVER claim an idea is novel.
- NEVER present a failed or empty search as open — return 'not checked'.
- Read abstract/paper before citing; only cite IDs actually returned by APIs.
"""

from __future__ import annotations

import json
from typing import Literal, Optional

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from app.schemas import ExternalPaper
from app.schemas_v2 import GapIdea, InvestigatedPaper, InvestigationResult
from app.services.citation_apis import deduplicate_papers, search_academic_papers
from app.services.llm import DATA_SECURITY_RULE, wrap_external_papers
from app.services.model_factory import invoke_for_agent
from app.services.logger import get_logger
from app.services.verifier import normalize_for_match

MAX_SEARCHES_PER_IDEA = 4


class _InvestigatorStepLLM(BaseModel):
    action: Literal["search_more", "conclude"] = Field(
        ...,
        description="Choose 'search_more' to refine query and search again, or 'conclude' if you have enough evidence.",
    )
    refined_query: str = Field(default="", description="Next search query if action='search_more'.")
    status: Literal["open in searched sources", "partly studied", "already answered", "not checked"] = Field(
        default="not checked",
        description="Honest finding based ONLY on retrieved papers actually read.",
    )
    relevant_paper_ids: list[str] = Field(
        default_factory=list,
        description="ONLY paper_id strings from <external_papers> whose title/abstract you read and found relevant.",
    )
    evidence_sentence: str = Field(
        default="",
        description="Verbatim sentence from a relevant paper's abstract proving overlap or that it answers the idea.",
    )
    summary: str = Field(default="", description="1-2 sentence honest summary of what searched prior work shows.")


INVESTIGATOR_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        (
            "You are a skeptical Prior-Work Investigator trying to DISPROVE that this research idea is open.\n"
            f"{DATA_SECURITY_RULE}\n\n"
            "You have read the titles and abstracts returned so far. "
            "If fewer than {max_searches} searches have run and a sharper synonym/framing might find "
            "prior work that already solved this, choose `action='search_more'` with a concise `refined_query`.\n"
            "Otherwise choose `action='conclude'`.\n"
            "Rules:\n"
            "- NEVER claim an idea is novel or 'nobody did it'.\n"
            "- If no relevant paper was retrieved, do NOT invent one — label honestly.\n"
            "- Only cite `paper_id` strings copied verbatim from <external_papers>."
        ),
    ),
    (
        "human",
        (
            "Idea title: {title}\n"
            "Question: {question}\n"
            "Searches run so far: {searches_run}/{max_searches}\n"
            "Queries used: {queries_used}\n\n"
            "Papers retrieved (title + abstract):\n{external_papers}"
        ),
    ),
])


def _format_papers_for_reader(papers: list[ExternalPaper]) -> str:
    if not papers:
        return "(No papers returned.)"
    lines = []
    for p in papers[:12]:
        yr = f" ({p.year})" if p.year else ""
        abs_txt = (p.abstract or "(abstract not available)")[:650].strip()
        lines.append(f"- paper_id: {p.paper_id} | {p.title}{yr} [{p.source_api}] | Abstract: {abs_txt}")
    return "\n".join(lines)


def run_investigator(state: dict, *, llm=None) -> dict:
    idea: GapIdea = state["idea"]
    cutoff_date: Optional[str] = state.get("cutoff_date")
    preferred_provider: Optional[str] = state.get("preferred_provider")

    queries_used: list[str] = []
    seen_q: set[str] = set()
    pool: list[ExternalPaper] = []
    search_errors = 0

    def _exec_search(query: str) -> None:
        nonlocal search_errors
        q_clean = (query or "").strip()[:100]
        if not q_clean or q_clean.lower() in seen_q or len(queries_used) >= MAX_SEARCHES_PER_IDEA:
            return
        seen_q.add(q_clean.lower())
        queries_used.append(q_clean)
        try:
            found, _, warns = search_academic_papers(
                q_clean,
                limit_per_source=4,
                relation="novelty_match",
                include_arxiv=False,  # Avoid arXiv read timeouts stalling parallel workers
                cutoff_date=cutoff_date,
            )
            pool.extend(found)
            if not found and any("failed" in w.lower() or "429" in w for w in warns):
                search_errors += 1
        except Exception:
            search_errors += 1

    # Seed search with idea's initial query (or title)
    starter = idea.initial_queries[0] if idea.initial_queries else idea.title
    _exec_search(starter)

    # Tool-using search -> read -> refine loop (max 4 searches total)
    last_step: Optional[_InvestigatorStepLLM] = None
    total_tokens = 0
    total_elapsed = 0
    last_tel: dict = {}

    for _ in range(MAX_SEARCHES_PER_IDEA):
        unique_pool = deduplicate_papers(pool)
        try:
            step, tel = invoke_for_agent(
                role="investigator",
                prompt=INVESTIGATOR_PROMPT,
                schema=_InvestigatorStepLLM,
                variables={
                    "title": idea.title,
                    "question": idea.question,
                    "searches_run": len(queries_used),
                    "max_searches": MAX_SEARCHES_PER_IDEA,
                    "queries_used": "; ".join(queries_used),
                    "external_papers": wrap_external_papers(_format_papers_for_reader(unique_pool)),
                },
                temperature=0.1,
                llm=llm,
            )
            last_step = step
            total_tokens += tel.get("total_tokens", 0)
            total_elapsed += tel.get("elapsed_ms", 0)
            last_tel = tel
        except Exception as exc:
            # Never present a failed investigation as open!
            res = InvestigationResult(
                idea_id=idea.idea_id,
                idea_title=idea.title,
                status="not checked",
                queries_used=queries_used,
                searches_run=len(queries_used),
                search_failed=True,
                summary=f"Investigation call failed ({str(exc)[:140]}); marked not checked.",
            )
            return {"investigations": [res]}

        if step.action == "search_more" and step.refined_query and len(queries_used) < MAX_SEARCHES_PER_IDEA:
            before = len(queries_used)
            _exec_search(step.refined_query)
            if len(queries_used) == before:
                break
            continue
        break

    unique_pool = deduplicate_papers(pool)
    api_map = {p.paper_id: p for p in unique_pool}

    # Strict rule: failed or empty search is ALWAYS 'not checked', NEVER 'open in searched sources'
    if not unique_pool:
        res = InvestigationResult(
            idea_id=idea.idea_id,
            idea_title=idea.title,
            status="not checked",
            queries_used=queries_used,
            searches_run=len(queries_used),
            search_failed=search_errors > 0,
            summary=(
                "No papers were returned by the searched APIs; cannot assess whether this idea is open. "
                "Marked 'not checked' (never treating an empty or failed search as open)."
            ),
        )
    else:
        assert last_step is not None
        relevant = [
            InvestigatedPaper(
                paper_id=p.paper_id,
                title=p.title,
                year=p.year,
                url=p.url,
                source_api=p.source_api,
                abstract_snippet=(p.abstract or "")[:360],
            )
            for pid in last_step.relevant_paper_ids
            if (p := api_map.get(pid)) is not None
        ]
        # Verify evidence_sentence exists in a cited paper's abstract
        ev_sent = (last_step.evidence_sentence or "").strip()
        if ev_sent and relevant:
            ns = normalize_for_match(ev_sent)
            if not any(ns[:50] in normalize_for_match(api_map[r.paper_id].abstract or "") for r in relevant):
                ev_sent = ""

        status = last_step.status
        if status == "open in searched sources" and not unique_pool:
            status = "not checked"
        summary = last_step.summary or "Prior-work check completed over retrieved titles/abstracts only."
        if status == "open in searched sources":
            summary = f"{summary.rstrip('.')} (Not found in searched sources — not proof that nobody did it.)"

        res = InvestigationResult(
            idea_id=idea.idea_id,
            idea_title=idea.title,
            status=status,
            queries_used=queries_used,
            searches_run=len(queries_used),
            search_failed=search_errors > 0 and not unique_pool,
            closest_papers=relevant[:5],
            summary=summary,
            evidence_sentence=ev_sent,
        )

    lg = get_logger(state.get("run_id", ""))
    if lg:
        lg.log_agent(
            "investigator",
            step=idea.idea_id,
            elapsed_ms=total_elapsed,
            total_tokens=total_tokens,
            provider=last_tel.get("provider", ""),
            model=last_tel.get("model", ""),
            input_data={"idea_id": idea.idea_id, "queries": queries_used},
            output_data={"status": res.status, "searches_run": res.searches_run, "closest": len(res.closest_papers)},
        )

    return {"investigations": [res]}
