"""Generic literature-first opportunity discovery for a user research question.

Complements base-paper gap discovery by:
1. Generating complementary broad + recent keyword queries from `research_question`.
2. Retrieving current follow-up approaches across academic APIs (S2 -> OpenAlex, arXiv).
3. Proposing scoped opportunities strictly from VERBATIM excerpts of returned papers.
4. Deterministically verifying both the source paper ID (allowlist) and exact excerpt
   against the returned abstract/excerpt (never fabricating citations or base-paper quotes).
5. Running an independent competing-work check against the OTHER retrieved papers.
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from app.agents.novelty_checker import (
    _compute_freshness_status,
    _dedupe_query_terms,
    _extract_keywords,
    _format_papers_for_llm,
)
from app.schemas import (
    CandidateGap,
    EvidenceItem,
    ExternalPaper,
    NoveltyCheckedGap,
    NoveltyLLMResult,
    SourceEvidenceEntry,
)
from app.services.citation_apis import deduplicate_papers, search_academic_papers
from app.services.llm import DATA_SECURITY_RULE, invoke_structured, wrap_external_papers
from app.services.verifier import filter_verified_papers, sanitize_novelty_label


class FollowUpOpportunityDraft(BaseModel):
    title: str = Field(..., description="Short scoped title for the follow-up opportunity.")
    problem: str = Field(..., description="Scoped limitation or comparison grounded in the follow-up excerpt.")
    what_not_tested: str = Field(default="", description="Specific narrower question/condition left open.")
    source_paper_id: str = Field(..., description="EXACT paper_id copied from <external_papers>.")
    verbatim_excerpt: str = Field(..., description="EXACT verbatim excerpt (>=20 chars) from that paper's abstract.")
    suggested_experiment: str = Field(..., description="Concrete comparative test with matched baselines.")
    is_author_limitation: bool = Field(
        default=False,
        description="True if the excerpt explicitly states a limitation/assumption of that follow-up method.",
    )


class FollowUpDiscoveryOutput(BaseModel):
    opportunities: list[FollowUpOpportunityDraft] = Field(default_factory=list, max_length=3)


class CompetingCheckOutput(BaseModel):
    status: str = Field(
        ...,
        description="One of: 'already studied', 'partly studied', 'not found in searched sources', 'not checked'.",
    )
    broad_question_status: str = Field(default="not checked")
    remaining_test_scope: str = Field(default="")
    rationale: str = Field(default="")
    competing_paper_ids: list[str] = Field(default_factory=list)
    overlap_quote: str = Field(default="")
    source_evidence: list[SourceEvidenceEntry] = Field(default_factory=list)


FOLLOWUP_DISCOVERY_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        (
            "You are the Literature Discovery agent in GapScholar.\n"
            f"{DATA_SECURITY_RULE}\n\n"
            "Given a user's research question and retrieved follow-up papers, identify 0 to 3 scoped "
            "limitations, tradeoffs, or open comparisons that remain relevant in CURRENT approaches.\n"
            "Rules:\n"
            "1. Copy `source_paper_id` EXACTLY from <external_papers>. NEVER invent citations.\n"
            "2. Copy `verbatim_excerpt` character-for-character (>=20 chars) from THAT paper's abstract.\n"
            "3. Distinguish an individual paper's stated limitation from community-wide absence.\n"
            "4. Never claim global/exhaustive novelty. Prefer concrete, scoped experiments with matched baselines.\n"
            "5. Returning 0 opportunities is allowed if retrieved abstracts do not support a clear scoped question."
        ),
    ),
    (
        "human",
        "Research Question: {research_question}\n\nRetrieved Follow-Up Papers:\n{external_papers}",
    ),
])

COMPETING_CHECK_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        (
            "You are an independent competing-work verifier in GapScholar.\n"
            f"{DATA_SECURITY_RULE}\n\n"
            "Compare this candidate opportunity (derived from ONE follow-up paper) against the OTHER "
            "retrieved competing papers in <external_papers>. Cite ONLY paper_ids from <external_papers>.\n"
            "Choose `status` as exactly one of:\n"
            "- 'already studied' (requires exact `overlap_quote` from a competing paper's abstract)\n"
            "- 'partly studied' (competing work addresses part of the question; narrow `remaining_test_scope`)\n"
            "- 'not found in searched sources' (only if adequate competing abstracts were checked with no overlap)\n"
            "- 'not checked' (insufficient competing evidence)."
        ),
    ),
    (
        "human",
        "Candidate Opportunity:\n{candidate_json}\n\nCompeting Papers (excluding source paper):\n{external_papers}",
    ),
])


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "")).strip().lower()


def build_research_question_queries(research_question: str, *, max_queries: int = 3) -> list[str]:
    """Build complementary, non-redundant broad + recent queries from a research question."""
    rq = (research_question or "").strip()
    if not rq:
        return []
    kw = _dedupe_query_terms(_extract_keywords(rq, limit=8))
    if not kw:
        return []
    queries: list[str] = []
    # 1. Core concepts (unhyphenated form for broad API recall)
    broad_terms = [t.replace("-", " ") for t in kw[:3]]
    queries.append(" ".join(dict.fromkeys(broad_terms)))
    # 2. Hyphen-preserved / survey & limitations focus
    if len(kw) >= 2:
        queries.append(" ".join([*kw[:2], "limitations"]))
    # 3. Remaining distinct terms or recent advances
    if len(kw) > 3:
        queries.append(" ".join([kw[0], *kw[3:5]]))
    else:
        queries.append(" ".join([kw[0].replace("-", " "), "survey"]))
    return list(dict.fromkeys(q.strip() for q in queries if q.strip()))[:max_queries]


def verify_excerpt_in_paper(paper: ExternalPaper, excerpt: str, min_chars: int = 20) -> bool:
    """Deterministically verify that `excerpt` exists verbatim in `paper`'s abstract/excerpt."""
    nq = _norm_ws(excerpt).strip("\"'.,;:()[]")
    if len(nq) < min_chars:
        return False
    haystack = _norm_ws(f"{paper.abstract} {paper.excerpt}")
    return nq in haystack


def discover_followup_opportunities(
    research_question: str,
    *,
    source_titles: tuple[str, ...] = (),
    existing_pool: list[ExternalPaper] | None = None,
    llm=None,
) -> tuple[list[NoveltyCheckedGap], list[str], list[dict]]:
    """Run literature-first discovery for `research_question`.

    Returns (verified_checked_gaps, warnings, tool_calls).
    """
    rq = (research_question or "").strip()
    if not rq:
        return [], [], []

    queries = build_research_question_queries(rq, max_queries=3)
    if not queries:
        return [], [], []

    searched_at = datetime.now(timezone.utc).isoformat()
    search_date = searched_at[:10]
    warns: list[str] = []
    tool_calls: list[dict] = []
    sources_queried: list[str] = []
    searched_papers: list[ExternalPaper] = []

    for idx, q in enumerate(queries):
        recent = idx == len(queries) - 1 and len(queries) >= 2
        t0 = time.perf_counter()
        try:
            found, sources, w = search_academic_papers(
                q,
                limit_per_source=4,
                relation="novelty_match",
                include_arxiv=True,
                sort_by_recent=recent,
            )
        except Exception as exc:
            found, sources, w = [], [], [f"Literature discovery search failed for '{q}': {str(exc)[:100]}"]
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        sources_queried.extend(sources)
        warns.extend(w)
        searched_papers.extend(found)
        tool_calls.append({
            "tool": "literature_discovery_search",
            "query": q,
            "sort": "recent" if recent else "relevance",
            "sources": sources,
            "results": len(found),
            "cached_results": sum(1 for p in found if getattr(p, "from_cache", False)),
            "elapsed_ms": elapsed_ms,
        })

    def _title_key(t: str) -> str:
        return re.sub(r"[^\w]", "", (t or "").casefold())

    excluded_titles = {_title_key(t) for t in source_titles if t}
    pool = [
        p for p in deduplicate_papers(searched_papers + list(existing_pool or []))
        if _title_key(p.title) not in excluded_titles and (p.abstract or p.excerpt or "").strip()
    ]
    partial_failures = [
        w for w in warns
        if any(k in w.lower() for k in ("429", "failed", "unavailable", "timeout", "cooldown"))
    ]
    freshness = _compute_freshness_status(searched_papers, partial_failures)
    unique_sources = list(dict.fromkeys(sources_queried))

    if not pool:
        warns.append("Literature-first discovery returned no relevant abstracts for research question.")
        return [], warns, tool_calls

    api_map = {p.paper_id: p for p in pool}
    try:
        draft_out, _ = invoke_structured(
            prompt=FOLLOWUP_DISCOVERY_PROMPT,
            schema=FollowUpDiscoveryOutput,
            variables={
                "research_question": rq,
                "external_papers": wrap_external_papers(_format_papers_for_llm(pool[:14])),
            },
            temperature=0.15,
            llm=llm,
            agent_name="novelty_checker",
        )
    except Exception as exc:
        warns.append(f"Literature-first opportunity synthesis failed: {str(exc)[:120]}")
        return [], warns, tool_calls

    results: list[NoveltyCheckedGap] = []
    for idx, opp in enumerate(draft_out.opportunities[:3], start=1):
        pid = (opp.source_paper_id or "").strip()
        src_paper = api_map.get(pid)
        if src_paper is None:
            warns.append(f"Dropped follow-up candidate '{opp.title}': unverified citation ID '{pid}'.")
            continue
        if not verify_excerpt_in_paper(src_paper, opp.verbatim_excerpt):
            warns.append(f"Dropped follow-up candidate '{opp.title}': excerpt not found verbatim in {pid}.")
            continue

        # Competing-work check excludes the source paper itself so it is an independent check.
        competing_pool = [p for p in pool if p.paper_id != pid]
        comp_map = {p.paper_id: p for p in competing_pool}
        status = "not checked"
        broad_status = "not checked"
        remaining_scope = (opp.what_not_tested or "").strip()
        rationale = "No competing papers available for independent verification. Not established by this search."
        comp_papers: list[ExternalPaper] = []
        source_ev: list[SourceEvidenceEntry] = []

        if competing_pool:
            try:
                comp_res, _ = invoke_structured(
                    prompt=COMPETING_CHECK_PROMPT,
                    schema=CompetingCheckOutput,
                    variables={
                        "candidate_json": json.dumps({
                            "title": opp.title,
                            "problem": opp.problem,
                            "source_paper_id": pid,
                            "source_title": src_paper.title,
                            "what_not_tested": opp.what_not_tested,
                        }, indent=2),
                        "external_papers": wrap_external_papers(_format_papers_for_llm(competing_pool[:12])),
                    },
                    temperature=0.1,
                    llm=llm,
                    agent_name="novelty_checker",
                )
                status = sanitize_novelty_label(comp_res.status)
                broad_status = sanitize_novelty_label(comp_res.broad_question_status) if comp_res.broad_question_status else ""
                remaining_scope = (comp_res.remaining_test_scope or opp.what_not_tested or "").strip()
                rationale = comp_res.rationale or ""
                comp_papers = filter_verified_papers(comp_res.competing_paper_ids, comp_map)
                for se in comp_res.source_evidence or []:
                    spid = (se.paper_id or "").strip()
                    if spid in comp_map and ((se.supports or "").strip() or (se.does_not_cover or "").strip()):
                        source_ev.append(se.model_copy(update={"paper_id": spid, "title": se.title or comp_map[spid].title}))

                if status == "already studied" and comp_papers:
                    oq = _norm_ws(comp_res.overlap_quote)
                    matching = [p for p in comp_papers if len(oq) >= 20 and oq in _norm_ws(p.abstract)]
                    if not matching:
                        status = "not checked"
                        broad_status = "not checked"
                        remaining_scope = ""
                        source_ev = []
                        rationale = "Competing overlap suspected, but abstract passage could not be verified. Not established by this search."
                    else:
                        comp_papers = matching
                elif status == "partly studied" and broad_status in ("", "not checked"):
                    broad_status = "partly studied"
                elif status == "not found in searched sources" and (freshness == "stale_cache_only" or partial_failures):
                    status = "not checked"
                    broad_status = "not checked"
                    remaining_scope = ""
                    source_ev = []
                    rationale = "Stale cache or partial retrieval failure prevents claiming no competing work exists. Not established by this search."
            except Exception as exc:
                warns.append(f"Competing-work check failed for follow-up '{opp.title}': {str(exc)[:100]}")
                status = "not checked"
                broad_status = "not checked"
                remaining_scope = ""
                source_ev = []
                rationale = "Competing-work verification failed. Not established by this search."

        # Store follow-up excerpt with explicit provenance (NOT falsely marked as base-paper quote).
        src_note = f"Verified verbatim in follow-up source {src_paper.paper_id} ({src_paper.published_date or src_paper.year or 'date unknown'})."
        cand = CandidateGap(
            gap_id=f"lit-fu-{idx}",
            lens_id="literature_followup",
            lens_name="Literature follow-up",
            title=opp.title,
            problem=opp.problem,
            what_tested=f"Follow-up paper: {src_paper.title} ({src_paper.paper_id})",
            what_not_tested=opp.what_not_tested,
            evidence=[
                EvidenceItem(
                    page=1,
                    quote=opp.verbatim_excerpt,
                    verified=True,
                    match_note=src_note,
                )
            ],
            suggested_experiment=opp.suggested_experiment,
            related_paper_ids=[pid, *[p.paper_id for p in comp_papers]],
            origin="literature_followup",
            capability_type="evaluation",
        )
        # Always include the originating follow-up paper + verified competing papers.
        all_cited = deduplicate_papers([src_paper, *comp_papers])
        lit_verified = status != "not checked" and freshness != "stale_cache_only"
        coverage = "none" if not comp_papers and status == "not checked" else ("limited" if partial_failures or len(comp_papers) < 2 else "adequate")
        results.append(
            NoveltyCheckedGap(
                gap=cand,
                defender_action="keep" if opp.is_author_limitation else "narrow",
                defender_challenge=(
                    f"Follow-up source excerpt verified in {src_paper.title} ({src_paper.paper_id}); "
                    "does not require a base-paper quote. "
                    + ("Author-stated limitation of this follow-up method." if opp.is_author_limitation else "Community-scoped comparison.")
                ),
                closest_experiment=f"{src_paper.title} ({src_paper.published_date or src_paper.year or 'date unknown'})",
                citation_ref=f"{src_paper.paper_id}",
                quote_supports_claim=True,
                support_check_note=src_note,
                classification="not_evaluated",
                novelty_status=status,  # type: ignore[arg-type]
                novelty_rationale=rationale,
                retrieval_coverage=coverage,  # type: ignore[arg-type]
                literature_verified=lit_verified,
                search_date=search_date,
                searched_at=searched_at,
                freshness_status=freshness,
                sources_queried=unique_sources,
                partial_failures=partial_failures,
                search_queries=queries,
                tool_calls=tool_calls,
                closest_work=all_cited,
                broad_question_status=broad_status,
                remaining_test_scope=remaining_scope,
                source_evidence=source_ev,
            )
        )

    return results, warns, tool_calls
