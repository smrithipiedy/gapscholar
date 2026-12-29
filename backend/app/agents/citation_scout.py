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
from datetime import datetime, timezone

from app.schemas import CitationScoutOutput, ExternalPaper, ParsedPaper, ReaderOutput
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


def _abstract_relevance_score(input_kw: set[str], paper: ExternalPaper) -> tuple[float, int]:
    """Compare candidate title+abstract keywords against input paper profile keywords."""
    cand_kw = _keywords(f"{paper.title} {paper.abstract}")
    if not input_kw or not cand_kw:
        return 0.0, 0
    overlap = len(input_kw & cand_kw)
    score = overlap / max(1, min(len(input_kw), 25))
    return round(score, 3), overlap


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
    min_overlap: int = 2,
) -> tuple[list[ExternalPaper], list[dict]]:
    input_title_norm = _norm_title(input_title)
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

        score, overlap = _abstract_relevance_score(input_kw, p)
        if not p.abstract and overlap < 2:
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

        if overlap < min_overlap:
            audit.append({
                "paper_id": p.paper_id,
                "title": p.title[:100],
                "relation": p.relation,
                "source_api": p.source_api,
                "action": "dropped",
                "reason": f"irrelevant abstract (keyword overlap={overlap} < {min_overlap})",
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
            "reason": f"relevant abstract (keyword overlap={overlap}, score={score})",
            "score": score,
        })

    return kept, audit


def _build_queries(paper: ParsedPaper, reader: ReaderOutput) -> list[str]:
    title_clean = re.sub(r"\s+", " ", (reader.title or paper.title or "")).strip()
    if title_clean:
        return [title_clean[:120]]
    return []


def run_citation_scout(state: dict) -> dict:
    started_at = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()

    paper: ParsedPaper = state["paper"]
    reader: ReaderOutput = state["reader_output"]
    cutoff_date: str | None = state.get("cutoff_date")
    queries = _build_queries(paper, reader)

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

    raw_related: list[ExternalPaper] = []
    raw_references: list[ExternalPaper] = []
    raw_citing: list[ExternalPaper] = []
    sources_used: list[str] = []
    warnings: list[str] = []

    # 1. Search related papers via Semantic Scholar -> OpenAlex fallback -> arXiv
    for q in queries:
        found, sources, warns = search_academic_papers(
            q, limit_per_source=6, relation="related", include_arxiv=True, cutoff_date=cutoff_date
        )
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
