"""Literature reviewer with bounded searches per candidate.

For each surviving gap:
1. Generates short keyword queries (never the full title).
2. Runs up to 3 searches across arXiv, Semantic Scholar, and OpenAlex, including recent papers.
3. Reads returned abstracts, optionally refines the query ONCE (max 3 searches total).
4. Cites ONLY papers returned by those tool calls (strict allowlist; never model memory).
5. Records paper publication date, link, and search date (`YYYY-MM-DD`).
6. Outputs exactly one status:
   - 'already studied'
   - 'partly studied'
   - 'not found in searched sources'
   - 'not checked' (when no relevant related work was returned or check failed)
"""

from __future__ import annotations

import json
import re
import time
from datetime import datetime, timezone

from langchain_core.prompts import ChatPromptTemplate

from app.schemas import (
    CitationScoutOutput,
    DefendedGap,
    ExternalPaper,
    NoveltyCheckedGap,
    NoveltyLLMResult,
    NoveltyRefineDecision,
    RejectedGap,
    RetrievalCoverage,
)
from app.services.citation_apis import deduplicate_papers, search_academic_papers
from app.services.llm import DATA_SECURITY_RULE, invoke_structured, wrap_external_papers
from app.services.logger import get_logger
from app.services.verifier import filter_verified_papers, sanitize_novelty_label

NOVELTY_REFINE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        (
            "You are the Novelty Checker query refiner in GapScholar.\n"
            f"{DATA_SECURITY_RULE}\n\n"
            "You ran initial searches for ONE research gap and read the returned abstracts.\n"
            "Decide whether ONE refined short keyword query (3-5 terms, never the full title) "
            "is needed to find closer or more recent work. If current abstracts already cover "
            "the space adequately, set `needs_refine=false`."
        ),
    ),
    (
        "human",
        (
            "Gap: {gap_title}\nProblem: {gap_problem}\n"
            "Queries already tried: {queries_tried}\n\n"
            "Abstracts returned so far:\n{external_papers}"
        ),
    ),
])

NOVELTY_SINGLE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        (
            "You are the Novelty Checker agent in GapScholar.\n"
            f"{DATA_SECURITY_RULE}\n\n"
            "Compare this ONE research gap against the returned paper abstracts.\n"
            "Cite ONLY `paper_id` strings copied verbatim from <external_papers> — NEVER cite papers from memory.\n"
            "SEPARATE three things explicitly:\n"
            "1. `broad_question_status`: has the BROAD underlying question already been studied or partly studied?\n"
            "2. `remaining_test_scope`: the narrower proposed experiment/condition that remains unresolved.\n"
            "3. `source_evidence`: for each relevant `paper_id`, state what it actually `supports` and what it `does_not_cover`.\n"
            "Compare each phase, metric, workload and condition of the proposed experiment separately. Partial coverage of one phase or metric is 'partly studied'. Never infer full coverage from a truncated abstract.\n"
            "Choose `status` as exactly ONE:\n"
            "- 'already studied': a paper directly covers the full question, scope and conditions. Copy the matching abstract passage into overlap_quote. A similar title is insufficient.\n"
            "- 'partly studied': returned papers cover part of the broad question or one phase/metric/protocol, leaving the narrower test open.\n"
            "- 'not found in searched sources': ONLY when adequate relevant papers were checked and NONE cover even part of this question. NEVER say 'proven novel'.\n"
            "- 'not checked': no relevant related work was returned.\n"
            "Exclude unrelated papers from `closest_paper_ids` and count them in `unrelated_count`."
        ),
    ),
    (
        "human",
        (
            "Gap to check:\n{gap_json}\n\n"
            "Retrieved Candidate Papers (with publication dates and abstracts):\n{external_papers}"
        ),
    ),
])

_QUERY_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "into", "over", "under", "more", "less",
    "missing", "lack", "lacks", "lacking", "limited", "limit", "absence", "without",
    "evaluation", "evaluate", "evaluated", "testing", "tested", "test", "study",
    "gap", "paper", "method", "model", "models", "approach", "using", "based",
    "across", "per", "impact", "effect", "role", "between", "empirical", "verification", "beyond", "authors", "realistic",
    "proposed", "although", "despite", "while", "systematic", "however", "claims", "claim", "notes", "hypothesize",
    "hypothesizes", "hypothesized", "suspect", "suspects", "suspected", "performs", "perform", "performed",
    "worse", "better", "faster", "slower", "suggest", "suggests", "argue", "argues", "state", "states",
    "believe", "believes", "appears", "seem", "seems", "verify", "verifies", "verified",
    "compare", "compares", "compared", "comparison", "versus", "tradeoff", "trade-off",
    "only", "single", "controlled", "ablation", "ablations", "experiment", "experiments", "experimental",
    "novel", "problem", "result", "results", "exclusively", "suffers", "diverse", "specifically",
    "future", "work", "restricting",
    "validation", "validate", "benchmark", "benchmarks", "assessment", "quantitative", "qualitative", "measurement", "measurements", "analysis", "framework", "approaches", "overview", "survey", "section", "discusses", "discuss",
})


def _extract_keywords(text: str, limit: int = 8) -> list[str]:
    tokens = re.findall(r"[a-zA-Z0-9][a-zA-Z0-9\-]{2,}", text or "")
    seen: set[str] = set()
    out: list[str] = []
    for tok in tokens:
        low = tok.lower()
        if low in _QUERY_STOPWORDS or low in seen or low.isdigit():
            continue
        seen.add(low)
        out.append(low)
        if len(out) >= limit:
            break
    return out


def _dedupe_query_terms(terms: list[str]) -> list[str]:
    """Keep order while dropping terms already contained inside a hyphenated/longer term."""
    out: list[str] = []
    for raw in terms:
        tok = raw.strip().lower()
        if not tok or tok in out:
            continue
        parts_already = {p for existing in out for p in existing.split("-")}
        if "-" not in tok and tok in parts_already:
            continue
        out.append(tok)
    return out


def _build_gap_keyword_queries(
    title: str,
    problem: str,
    source_title: str = "",
    research_question: str = "",
) -> list[str]:
    """Build 2-3 short, non-redundant keyword queries per gap (3-5 terms each)."""
    title_kw = _extract_keywords(title, limit=5)
    prob_kw = [k for k in _extract_keywords(problem, limit=8) if k not in title_kw]
    rq_kw = [k for k in _extract_keywords(research_question, limit=6) if k not in title_kw]
    # Include a named method from the problem when the proposal title is generic.
    names = re.findall(r"\b[A-Z][A-Za-z0-9-]{2,}\b", problem)
    subjects = [n.lower() for n in names if n.lower() not in _QUERY_STOPWORDS and
                (n.isupper() or any(c.isupper() for c in n[1:]))]
    # Preserve compound domain terms like multi-agent or efficient-attention.
    compound = next((w for w in _extract_keywords(f"{research_question} {source_title}", 12) if "-" in w), "")
    if not subjects and compound:
        subjects = [compound]
    queries: list[str] = []
    source_terms = [t for t in _extract_keywords(source_title, 8)
                    if t not in subjects and t not in ("systems", "system", "architectures", "framework")]
    if subjects and subjects[0] not in title_kw:
        queries.append(" ".join(_dedupe_query_terms([subjects[0], *title_kw[:3]])[:4]))
    if subjects and source_terms:
        queries.append(" ".join(_dedupe_query_terms([subjects[0], source_terms[0], *title_kw[:2]])[:4]))
    if title_kw:
        anchor = subjects[:1] if subjects and subjects[0] not in title_kw else []
        queries.append(" ".join(_dedupe_query_terms([*anchor, *title_kw[:4]])[:4]))
    if rq_kw:
        anchor = title_kw[:1] or subjects[:1]
        queries.append(" ".join(_dedupe_query_terms([*anchor, *rq_kw[:3]])[:4]))
    if len(prob_kw) >= 2:
        anchor = title_kw[:1]
        queries.append(" ".join(_dedupe_query_terms([*anchor, *prob_kw[:3]])[:4])[:60])
    elif len(title_kw) >= 3:
        queries.append(" ".join(_dedupe_query_terms(title_kw[-3:])))
    max_q = 3 if rq_kw else 2
    return list(dict.fromkeys(q.strip() for q in queries if q.strip()))[:max_q]


def _stem_term(term: str) -> str:
    s = re.sub(r"(ability|ibility|ization|ation|ition|ness|ment|ing|ies|es|ed|s)$", "", term.lower())
    return s if len(s) >= 4 else term.lower()


def _filter_by_abstract_relevance(
    papers: list[ExternalPaper],
    keywords: set[str],
    *,
    min_overlap: int = 1,
) -> list[ExternalPaper]:
    """Keep papers whose title + abstract overlap with the gap's keywords or stems."""
    if not keywords:
        return papers
    kept: list[ExternalPaper] = []
    for p in papers:
        haystack = f"{p.title} {p.abstract}".lower()
        hay_stems = {_stem_term(tok) for tok in re.findall(r"[a-z0-9\-]{3,}", haystack)}
        hits = sum(1 for kw, st in zip(keywords, [_stem_term(k) for k in keywords]) if kw in haystack or st in hay_stems)
        if hits >= min_overlap:
            kept.append(p)
    return kept


def _assess_retrieval_coverage(num_papers: int, warnings: list[str]) -> tuple[RetrievalCoverage, bool]:
    if num_papers == 0:
        return "none", False
    had_api_failure = any("failed" in w.lower() or "429" in w or "unavailable" in w for w in warnings)
    if num_papers < 3 or had_api_failure:
        return "limited", True
    return "adequate", True


def _format_papers_for_llm(papers: list[ExternalPaper]) -> str:
    lines: list[str] = []
    for p in papers:
        date_str = p.published_date or (str(p.year) if p.year else "unknown date")
        abs_snip = f" — {p.abstract[:900]}" if p.abstract else ""
        lines.append(
            f"- paper_id: {p.paper_id} | {p.title} ({date_str}) [{p.source_api}] {p.url}{abs_snip}"
        )
    return "\n".join(lines)


def _compute_freshness_status(searched_papers: list[ExternalPaper], partial_failures: list[str]) -> str:
    if not searched_papers:
        return "failed" if partial_failures else "unknown"
    cached_count = sum(1 for p in searched_papers if getattr(p, "from_cache", False))
    if cached_count == 0:
        return "live"
    if cached_count == len(searched_papers):
        return "stale_cache_only"
    return "mixed_live_and_cache"


def _check_single_gap_with_tools(
    d: DefendedGap,
    base_pool: list[ExternalPaper],
    search_date: str,
    *,
    source_titles: tuple[str, ...] = (),
    research_question: str = "",
    llm=None,
) -> tuple[NoveltyCheckedGap | None, RejectedGap | None, list[str], dict]:
    """Per-gap tool loop: search arXiv/S2/OpenAlex (incl. recent), read abstracts, refine once (max 3 searches)."""
    gap = d.gap
    searched_at = datetime.now(timezone.utc).isoformat()
    gap_keywords = set(
        _extract_keywords(gap.title, limit=5)
        + _extract_keywords(gap.problem, limit=5)
        + _extract_keywords(gap.what_not_tested, limit=4)
        + _extract_keywords(research_question, limit=4)
    )
    init_queries = _build_gap_keyword_queries(
        gap.title, gap.problem, " ".join(source_titles), research_question=research_question
    )
    queries_run: list[str] = []
    sources_queried: list[str] = []
    tool_calls: list[dict] = []
    warns: list[str] = []
    searched_papers: list[ExternalPaper] = []

    def _run_search_tool(query: str, *, recent: bool = False) -> list[ExternalPaper]:
        t0 = time.perf_counter()
        found, sources, w = search_academic_papers(
            query,
            limit_per_source=3,
            relation="novelty_match",
            include_arxiv=True,
            sort_by_recent=recent,
        )
        elapsed_ms = int((time.perf_counter() - t0) * 1000)
        queries_run.append(query)
        sources_queried.extend(sources)
        cached_hits = sum(1 for p in found if getattr(p, "from_cache", False))
        tool_calls.append({
            "tool": "search_academic_papers",
            "query": query,
            "sort": "recent" if recent else "relevance",
            "sources": sources,
            "results": len(found),
            "cached_results": cached_hits,
            "elapsed_ms": elapsed_ms,
        })
        warns.extend(w)
        return found

    def relevant_papers():
        def key(title):
            return re.sub(r"[^\w]", "", title.casefold())

        excluded = {key(t) for t in source_titles if t}
        pool = [p for p in deduplicate_papers(searched_papers + base_pool)
                if key(p.title) not in excluded and (p.abstract or "").strip()]
        context = set(_extract_keywords(" ".join(source_titles), 12))
        match_terms = gap_keywords | context
        matches = _filter_by_abstract_relevance(pool, match_terms, min_overlap=min(2, len(match_terms)))
        if not matches and gap_keywords:
            # Fallback to 1-term match only on distinctive technical/compound terms (>=6 chars or hyphenated)
            distinctive = {kw for kw in gap_keywords if "-" in kw or len(kw) >= 6}
            if distinctive:
                matches = _filter_by_abstract_relevance(pool, distinctive, min_overlap=1)
        if context:
            def contextual(p):
                words = (p.title + " " + p.abstract).lower().replace("-", " ")
                return any(term.replace("-", " ") in words for term in context)
            matches.sort(key=contextual, reverse=True)
        return matches[:12]

    # Search 1: primary short keyword query across S2/OpenAlex/arXiv
    if init_queries:
        searched_papers.extend(_run_search_tool(init_queries[0], recent=False))

    # Search 2: recent papers search using 2nd short keyword query (or 1st if only 1)
    recent_q = init_queries[1] if len(init_queries) > 1 else (init_queries[0] if init_queries else "")
    if recent_q and len(tool_calls) < 3:
        searched_papers.extend(_run_search_tool(recent_q, recent=True))

    # Search 3 (when research_question produced a 3rd competing/variant query)
    if len(init_queries) > 2 and len(tool_calls) < 3:
        searched_papers.extend(_run_search_tool(init_queries[2], recent=False))

    # Filter papers by abstract relevance before deciding whether to refine
    relevant_pool = relevant_papers()
    partial_failures = [
        w for w in warns
        if any(k in w.lower() for k in ("429", "failed", "unavailable", "timeout", "cooldown"))
    ]
    freshness_status = _compute_freshness_status(searched_papers, partial_failures)
    unique_sources = list(dict.fromkeys(sources_queried))

    total_prompt = 0
    total_completion = 0
    total_elapsed = 0
    last_tel: dict = {}

    # Optional 1-time refinement (Search 3 max) after reading abstracts
    targeted_ids = {p.paper_id for p in searched_papers}
    targeted_matches = sum(p.paper_id in targeted_ids for p in relevant_pool)
    if len(tool_calls) < 3 and llm is None and (targeted_matches < 3 or warns) and searched_papers:
        try:
            refine_res, r_tel = invoke_structured(
                prompt=NOVELTY_REFINE_PROMPT,
                schema=NoveltyRefineDecision,
                variables={
                    "gap_title": gap.title,
                    "gap_problem": gap.problem,
                    "queries_tried": ", ".join(queries_run),
                    "external_papers": wrap_external_papers(
                        _format_papers_for_llm(relevant_pool) if relevant_pool else "(No relevant abstracts yet.)"
                    ),
                },
                temperature=0.1,
                agent_name="novelty_checker",
            )
            total_prompt += r_tel.get("prompt_tokens", 0)
            total_completion += r_tel.get("completion_tokens", 0)
            total_elapsed += r_tel.get("elapsed_ms", 0)
            last_tel = r_tel
            if refine_res.needs_refine and refine_res.refined_query.strip():
                rq = " ".join(refine_res.refined_query.strip().split()[:5])
                if rq.lower() not in {q.lower() for q in queries_run}:
                    searched_papers.extend(_run_search_tool(rq, recent=False))
                    relevant_pool = relevant_papers()
        except Exception as exc:
            warns.append(f"Novelty refine skipped for {gap.gap_id}: {str(exc)[:100]}")

    tel_summary = {
        **last_tel,
        "prompt_tokens": total_prompt,
        "completion_tokens": total_completion,
        "total_tokens": total_prompt + total_completion,
        "elapsed_ms": total_elapsed,
    }

    if not relevant_pool:
        note = (
            f"No relevant related work returned after {len(tool_calls)} search(es) "
            f"(searched {search_date}); novelty not established by this search."
        )
        return (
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
                broad_question_status="not checked",
                novelty_rationale=note,
                retrieval_coverage="none",
                literature_verified=False,
                unrelated_count=0,
                search_date=search_date,
                searched_at=searched_at,
                freshness_status=freshness_status,
                sources_queried=unique_sources,
                partial_failures=partial_failures,
                search_queries=queries_run,
                tool_calls=tool_calls,
                closest_work=[],
            ),
            None,
            warns,
            tel_summary,
        )

    api_map = {p.paper_id: p for p in relevant_pool}

    try:
        res, e_tel = invoke_structured(
            prompt=NOVELTY_SINGLE_PROMPT,
            schema=NoveltyLLMResult,
            variables={
                "gap_json": json.dumps({"gap_id": gap.gap_id, "title": gap.title, "problem": gap.problem, "proposed_test": gap.suggested_experiment, "remaining_question": gap.what_not_tested}, indent=2),
                "external_papers": wrap_external_papers(_format_papers_for_llm(relevant_pool)),
            },
            temperature=0.1,
            llm=llm,
            agent_name="novelty_checker",
        )
        tel_summary = {
            **e_tel,
            "prompt_tokens": total_prompt + e_tel.get("prompt_tokens", 0),
            "completion_tokens": total_completion + e_tel.get("completion_tokens", 0),
            "total_tokens": total_prompt + total_completion + e_tel.get("total_tokens", 0),
            "elapsed_ms": total_elapsed + e_tel.get("elapsed_ms", 0),
        }
    except Exception as exc:
        warns.append(f"Novelty evaluation failed for {gap.gap_id}: {str(exc)[:120]}")
        return (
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
                broad_question_status="not checked",
                novelty_rationale=f"Novelty evaluation failed ({str(exc)[:80]}); marked 'not checked'.",
                retrieval_coverage="none",
                literature_verified=False,
                search_date=search_date,
                searched_at=searched_at,
                freshness_status="failed",
                sources_queried=unique_sources,
                partial_failures=[*partial_failures, str(exc)[:120]],
                search_queries=queries_run,
                tool_calls=tool_calls,
                closest_work=[],
            ),
            None,
            warns,
            tel_summary,
        )

    safe_status = sanitize_novelty_label(res.status)
    closest = filter_verified_papers(res.closest_paper_ids, api_map)
    item_coverage, item_lit_verified = _assess_retrieval_coverage(len(closest), warns)
    rationale = res.rationale
    broad_status = sanitize_novelty_label(res.broad_question_status) if res.broad_question_status else ""
    remaining_scope = (res.remaining_test_scope or gap.what_not_tested or "").strip()

    # Keep ONLY source_evidence entries backed by API-returned paper IDs (never invented)
    # and carrying substantive supports/does_not_cover content.
    verified_source_ev = []
    for se in (res.source_evidence or []):
        pid = (se.paper_id or "").strip()
        if pid in api_map and ((se.supports or "").strip() or (se.does_not_cover or "").strip()):
            p_obj = api_map[pid]
            verified_source_ev.append(
                se.model_copy(update={"paper_id": pid, "title": se.title or p_obj.title})
            )

    # Only credit returns from actual gap searches. One unavailable index should
    # limit confidence without erasing independent evidence from other indexes.
    def title_key(p):
        return re.sub(r"[^\w]", "", p.title.casefold())

    targeted_titles = {title_key(p) for p in searched_papers}
    independent = {title_key(p) for p in closest if title_key(p) in targeted_titles}
    distinct = {title_key(p) for p in closest if title_key(p)}
    degraded = any("429" in w or "unavailable" in w or "failed" in w.lower() for w in warns)

    if not closest:
        safe_status = "not checked"
        broad_status = "not checked"
        remaining_scope = ""
        verified_source_ev = []
        rationale = "No relevant citation could be matched to the retrieved abstracts. Not established by this search."
    elif safe_status == "partly studied" and broad_status in ("", "not checked"):
        broad_status = "partly studied"
    elif safe_status == "not found in searched sources":
        if freshness_status == "stale_cache_only":
            safe_status = "not checked"
            broad_status = "not checked"
            remaining_scope = ""
            verified_source_ev = []
            rationale = (
                "Returned results came solely from cached records (not verified live); "
                "cannot establish novelty. Not established by this search."
            )
        elif degraded and (not independent or len(distinct) < 2):
            safe_status = "not checked"
            broad_status = "not checked"
            remaining_scope = ""
            verified_source_ev = []
            rationale = (
                f"Limited search coverage ({len(distinct)} distinct related studies, "
                f"{len(independent)} from targeted searches) cannot establish worldwide novelty. "
                "Not established by this search."
            )
        elif (
            broad_status in ("partly studied", "already studied")
            or bool(verified_source_ev)
            or (len(closest) >= 1 and item_coverage == "adequate" and not degraded)
        ):
            safe_status = "partly studied"
            broad_status = "partly studied"
            rationale = (
                f"{rationale.rstrip('.')} (Related work covers parts of the broad question; "
                "downgraded from 'not found' to 'partly studied' so only the narrower test remains open.)"
            )

    if safe_status == "not checked":
        item_lit_verified = False

    if safe_status == "already studied" and closest:
        quote = " ".join(res.overlap_quote.split())
        matching = [p for p in closest if len(quote) >= 24 and quote in " ".join(p.abstract[:900].split())]
        if not matching:
            safe_status = "not checked"
            broad_status = "not checked"
            remaining_scope = ""
            verified_source_ev = []
            item_lit_verified = False
            rationale = "Possible overlap, but the abstract passage could not be verified. Not established by this search."
        else:
            closest = matching
            rationale = f'{rationale} Matching abstract passage: "{quote}"'

    if safe_status == "already studied" and closest:
        return (
            None,
            RejectedGap(
                gap_id=gap.gap_id,
                lens_name=gap.lens_name,
                title=gap.title,
                stage="novelty_checker",
                reason=f"Already studied in returned literature (searched {search_date}): {rationale}",
                evidence=gap.evidence,
                closest_work=closest,
            ),
            warns,
            tel_summary,
        )

    return (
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
            search_date=search_date,
            searched_at=searched_at,
            freshness_status=freshness_status,
            sources_queried=unique_sources,
            partial_failures=partial_failures,
            search_queries=queries_run,
            tool_calls=tool_calls,
            closest_work=closest,
            broad_question_status=broad_status,
            remaining_test_scope=remaining_scope,
            source_evidence=verified_source_ev,
        ),
        None,
        warns,
        tel_summary,
    )


def run_novelty_checker(state: dict, *, llm=None) -> dict:
    defended: list[DefendedGap] = state.get("defended_gaps", [])
    scout: CitationScoutOutput = state.get("citation_scout") or CitationScoutOutput()
    base_pool: list[ExternalPaper] = scout.related_papers + scout.citing_papers
    logger = get_logger(state.get("run_id", ""))
    search_date = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    if not defended:
        return {"novelty_gaps": [], "rejected_gaps": [], "warnings": []}

    checked: list[NoveltyCheckedGap] = []
    rejected: list[RejectedGap] = []
    all_warnings: list[str] = []
    all_tool_calls: list[dict] = []
    total_prompt = 0
    total_completion = 0
    total_elapsed = 0
    last_tel: dict = {}

    source_titles = tuple(x.title for x in (state.get("paper"), state.get("reader_output")) if x)
    research_question = (state.get("research_question") or "").strip()
    for d in defended:
        try:
            chk, rej, warns, tel = _check_single_gap_with_tools(
                d, base_pool, search_date,
                source_titles=source_titles,
                research_question=research_question,
                llm=llm,
            )
        except Exception as exc:
            warns = [f"Literature search failed for {d.gap.gap_id}: {str(exc)[:120]}"]
            chk = NoveltyCheckedGap(
                gap=d.gap, defender_action=d.defender_action, defender_challenge=d.challenge,
                classification=d.classification, quote_supports_claim=d.quote_supports_claim,
                novelty_status="not checked", novelty_rationale=warns[0],
                retrieval_coverage="none", literature_verified=False, search_date=search_date,
            )
            rej, tel = None, {}
        if chk is not None:
            checked.append(chk)
            all_tool_calls.extend({"gap_id": chk.gap.gap_id, **tc} for tc in chk.tool_calls)
        if rej is not None:
            rejected.append(rej)
        all_warnings.extend(warns)
        total_prompt += tel.get("prompt_tokens", 0)
        total_completion += tel.get("completion_tokens", 0)
        total_elapsed += tel.get("elapsed_ms", 0)
        if tel.get("model"):
            last_tel = tel

    if logger:
        logger.log_agent(
            "novelty_checker",
            step="tool_loop",
            provider=last_tel.get("provider", ""),
            model=last_tel.get("model", ""),
            started_at=last_tel.get("started_at", datetime.now(timezone.utc).isoformat()),
            elapsed_ms=total_elapsed,
            prompt_tokens=total_prompt,
            completion_tokens=total_completion,
            total_tokens=total_prompt + total_completion,
            input_data={"gap_ids": [d.gap.gap_id for d in defended], "search_date": search_date},
            output_data={
                "tool_calls": all_tool_calls,
                "checked": [
                    {
                        "gap_id": c.gap.gap_id,
                        "status": c.novelty_status,
                        "retrieval_coverage": c.retrieval_coverage,
                        "closest_count": len(c.closest_work),
                        "reason": c.novelty_rationale,
                        "paper_ids": [p.paper_id for p in c.closest_work],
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
