"""Agent 3: Citation Scout — fetches related, reference, and citing papers from academic APIs.

- Uses Semantic Scholar primary (with optional x-api-key), OpenAlex fallback, and arXiv.
- Excludes the input paper itself (by arXiv ID or normalized title).
- Fetches the input paper's references when a Semantic Scholar match is found.
- Filters out irrelevant candidates by comparing abstracts against the input paper profile.
- Logs exactly why every retrieved paper was kept or dropped in `filtering_log`.
"""

from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

from app.schemas import CitationScoutOutput, ExternalPaper, ParsedPaper, ReaderOutput, ReviewLens
from app.services.citation_apis import (
    deduplicate_papers,
    fetch_s2_citing_papers,
    fetch_s2_references,
    filter_papers_by_cutoff,
    search_academic_papers,
)
from app.services.logger import get_logger

_REL_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "they", "their", "them", "only", "also",
    "into", "over", "under", "more", "less", "very", "such", "when", "where",
    "which", "while", "about", "does", "did", "can", "could", "may", "might",
    "using", "based", "across", "paper", "method", "model", "models", "approach",
    "propose", "proposed", "show", "results", "data", "system", "task", "tasks",
    "new", "novel", "via", "towards", "through", "between", "study", "analysis",
})


def _norm_title(title: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (title or "").lower())


def _extract_arxiv_id(source: str) -> str:
    m = re.search(r"arxiv\.org/(?:abs|pdf)/(\d{4}\.\d{4,5})(?:v\d+)?", source or "", re.IGNORECASE)
    return m.group(1) if m else ""


def _keywords(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z]{4,}", (text or "").lower())
        if tok not in _REL_STOPWORDS
    }


def _bigrams(text: str) -> set[str]:
    toks = [t for t in re.findall(r"[a-z]{3,}", (text or "").lower()) if t not in _REL_STOPWORDS]
    return {f"{toks[i]} {toks[i + 1]}" for i in range(len(toks) - 1)}


def _matches_compared_baseline(paper: ExternalPaper, baselines: list[str]) -> Optional[str]:
    """Return the matched baseline name if a reference paper corresponds to a compared baseline."""
    if not baselines or paper.relation != "reference":
        return None
    title_low = (paper.title or "").lower()
    haystack = f"{title_low} {(paper.abstract or '').lower()}"
    for base in baselines:
        b = re.sub(r"\s+", " ", (base or "").strip())
        if len(b) < 3:
            continue
        b_low = b.lower()
        if b_low in title_low:
            return b
        # Match multi-word baseline names in title/abstract when distinctive tokens match
        b_tokens = [t for t in re.findall(r"[a-z0-9]{3,}", b_low) if t not in _REL_STOPWORDS]
        if len(b_tokens) >= 2 and all(t in haystack for t in b_tokens):
            return b
    return None


def _abstract_relevance_score(
    input_kw: set[str],
    input_bigrams: set[str],
    paper: ExternalPaper,
) -> tuple[float, int, int]:
    """Compare candidate title+abstract against input paper using unigrams, bigrams, and title bonus."""
    cand_text = f"{paper.title} {paper.abstract}"
    cand_kw = _keywords(cand_text)
    if not input_kw or not cand_kw:
        return 0.0, 0, 0
    uni_overlap = len(input_kw & cand_kw)
    uni_score = uni_overlap / max(1, min(len(input_kw), 25))

    cand_bg = _bigrams(cand_text)
    bg_overlap = len(input_bigrams & cand_bg) if input_bigrams and cand_bg else 0
    bg_score = bg_overlap / max(1, min(len(input_bigrams), 12)) if input_bigrams else 0.0

    title_kw = _keywords(paper.title)
    title_bonus = min(1.0, len(input_kw & title_kw) / 3.0) if title_kw else 0.0

    score = (0.55 * uni_score) + (0.35 * bg_score) + (0.10 * title_bonus)
    return round(score, 3), uni_overlap, bg_overlap


def _is_input_paper(candidate: ExternalPaper, input_title_norm: str, input_arxiv_id: str) -> bool:
    if input_arxiv_id and candidate.arxiv_id and candidate.arxiv_id.startswith(input_arxiv_id):
        return True
    cand_norm = _norm_title(candidate.title)
    if input_title_norm and cand_norm:
        if cand_norm == input_title_norm:
            return True
        if len(input_title_norm) >= 20 and (input_title_norm in cand_norm or cand_norm in input_title_norm):
            return True
    return False


def _filter_and_log(
    candidates: list[ExternalPaper],
    *,
    input_title: str,
    input_arxiv_id: str,
    input_kw: set[str],
    input_bigrams: Optional[set[str]] = None,
    baselines: Optional[list[str]] = None,
    min_overlap: int = 2,
) -> tuple[list[ExternalPaper], list[dict]]:
    input_title_norm = _norm_title(input_title)
    bg_set = input_bigrams or set()
    base_list = baselines or []
    kept: list[ExternalPaper] = []
    audit: list[dict] = []

    for p in candidates:
        if _is_input_paper(p, input_title_norm, input_arxiv_id):
            audit.append({
                "paper_id": p.paper_id,
                "title": p.title[:100],
                "relation": p.relation,
                "source_api": p.source_api,
                "action": "dropped",
                "reason": "excluded input paper itself",
            })
            continue

        # Always keep the paper's compared baselines from its references.
        matched_base = _matches_compared_baseline(p, base_list)
        if matched_base:
            kept.append(p)
            audit.append({
                "paper_id": p.paper_id,
                "title": p.title[:100],
                "relation": p.relation,
                "source_api": p.source_api,
                "action": "kept",
                "reason": f"kept compared baseline reference ({matched_base})",
                "score": 1.0,
            })
            continue

        score, overlap, bg_overlap = _abstract_relevance_score(input_kw, bg_set, p)
        if not p.abstract and overlap < 2 and bg_overlap == 0:
            audit.append({
                "paper_id": p.paper_id,
                "title": p.title[:100],
                "relation": p.relation,
                "source_api": p.source_api,
                "action": "dropped",
                "reason": f"missing abstract and low title overlap ({overlap})",
                "score": score,
            })
            continue

        # Keep if combined unigram+bigram relevance passes threshold
        if overlap < min_overlap and bg_overlap == 0 and score < 0.14:
            audit.append({
                "paper_id": p.paper_id,
                "title": p.title[:100],
                "relation": p.relation,
                "source_api": p.source_api,
                "action": "dropped",
                "reason": f"irrelevant abstract (overlap={overlap}, bigrams={bg_overlap}, score={score})",
                "score": score,
            })
            continue

        kept.append(p)
        audit.append({
            "paper_id": p.paper_id,
            "title": p.title[:100],
            "relation": p.relation,
            "source_api": p.source_api,
            "action": "kept",
            "reason": f"relevant abstract (overlap={overlap}, bigrams={bg_overlap}, score={score})",
            "score": score,
        })

    return kept, audit


def _build_queries(
    paper: ParsedPaper,
    reader: ReaderOutput,
    lenses: Optional[list[ReviewLens]] = None,
) -> list[str]:
    queries: list[str] = []
    seen_norm: set[str] = set()

    def _add(q: str) -> None:
        cleaned = re.sub(r"\s+", " ", (q or "")).strip()[:120]
        key = cleaned.lower()
        if cleaned and key not in seen_norm:
            seen_norm.add(key)
            queries.append(cleaned)

    title_clean = reader.title or paper.title or ""
    _add(title_clean)

    # Search using each Planner lens so literature covers the exact review angles
    title_anchor = " ".join(re.findall(r"[A-Za-z0-9\-]+", title_clean)[:4])
    for lens in (lenses or [])[:3]:
        lens_terms = f"{lens.name} {lens.description}"
        lens_kw = " ".join(sorted(_keywords(lens_terms))[:5])
        if lens_kw:
            _add(f"{title_anchor} {lens_kw}".strip())
    return queries


def run_citation_scout(state: dict) -> dict:
    started_at = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()

    paper: ParsedPaper = state["paper"]
    reader: ReaderOutput = state["reader_output"]
    lenses: list[ReviewLens] = state.get("lenses", [])
    cutoff_date: str | None = state.get("cutoff_date")
    queries = _build_queries(paper, reader, lenses)

    input_title = reader.title or paper.title or ""
    input_arxiv_id = _extract_arxiv_id(paper.source)
    input_profile_text = " ".join([
        input_title,
        reader.summary,
        reader.research_problem,
        *[c.text for c in reader.claims[:4]],
        *[m.text for m in reader.method[:4]],
    ])
    input_kw = _keywords(input_profile_text)
    input_bigrams = _bigrams(input_profile_text)

    raw_related: list[ExternalPaper] = []
    raw_references: list[ExternalPaper] = []
    raw_citing: list[ExternalPaper] = []
    sources_used: list[str] = []
    warnings: list[str] = []

    # 1. Search related papers IN PARALLEL across title + Planner lenses
    def _do_search(q: str):
        return search_academic_papers(
            q, limit_per_source=5, relation="related", include_arxiv=False, cutoff_date=cutoff_date
        )

    if queries:
        with ThreadPoolExecutor(max_workers=min(4, len(queries))) as pool:
            futs = [pool.submit(_do_search, q) for q in queries]
            for fut in as_completed(futs):
                try:
                    found, sources, warns = fut.result()
                except Exception as exc:
                    warnings.append(f"Search query failed ({exc}).")
                    continue
                raw_related.extend(found)
                sources_used.extend(sources)
                warnings.extend(warns)

    raw_related = deduplicate_papers(raw_related)

    # 2. Identify the input paper in Semantic Scholar (for fetching its REFERENCES & CITING papers)
    target_s2_id = ""
    input_norm = _norm_title(input_title)
    for p in raw_related:
        if p.source_api == "semantic_scholar" and _is_input_paper(p, input_norm, input_arxiv_id):
            target_s2_id = p.paper_id
            break
    if not target_s2_id:
        for p in raw_related:
            if p.source_api == "semantic_scholar":
                target_s2_id = p.paper_id
                break

    if target_s2_id:
        try:
            refs = fetch_s2_references(target_s2_id, limit=8)
            raw_references.extend(filter_papers_by_cutoff(refs, cutoff_date))
        except Exception as exc:
            warnings.append(f"Could not fetch references from Semantic Scholar ({exc}).")
        try:
            citing = fetch_s2_citing_papers(target_s2_id, limit=6)
            raw_citing.extend(filter_papers_by_cutoff(citing, cutoff_date))
        except Exception as exc:
            warnings.append(f"Could not fetch citing papers from Semantic Scholar ({exc}).")

    # 3. Exclude input paper itself + filter irrelevant papers by comparing abstracts
    all_raw = deduplicate_papers(raw_related + raw_references + raw_citing)
    kept_all, filtering_log = _filter_and_log(
        all_raw,
        input_title=input_title,
        input_arxiv_id=input_arxiv_id,
        input_kw=input_kw,
        input_bigrams=input_bigrams,
        baselines=reader.baselines,
    )

    related_papers = [p for p in kept_all if p.relation == "related"][:10]
    references = [p for p in kept_all if p.relation == "reference"][:8]
    citing_papers = [p for p in kept_all if p.relation == "citing"][:8]

    output = CitationScoutOutput(
        queries_used=queries,
        sources_used=list(dict.fromkeys(sources_used)),
        related_papers=related_papers,
        references=references,
        citing_papers=citing_papers,
        filtering_log=filtering_log,
        warnings=warnings,
    )

    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    logger = get_logger(state.get("run_id", ""))
    if logger:
        logger.log_agent(
            "citation_scout",
            step="search",
            started_at=started_at,
            elapsed_ms=elapsed_ms,
            input_data={"queries": queries, "input_arxiv_id": input_arxiv_id},
            output_data={
                "sources_used": output.sources_used,
                "related_count": len(related_papers),
                "reference_count": len(references),
                "citing_count": len(citing_papers),
                "dropped_count": sum(1 for x in filtering_log if x["action"] == "dropped"),
                "filtering_log": filtering_log,
                "warnings": warnings,
            },
        )

    return {"citation_scout": output, "warnings": warnings}
