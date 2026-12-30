"""Agent 3: Citation Scout — fetches related and citing papers from academic APIs.

Uses Semantic Scholar as primary, OpenAlex as automatic fallback, and arXiv for
additional preprints. All requests are disk-cached and retried with exponential backoff.
"""

from __future__ import annotations

import re
import time
from datetime import datetime, timezone

from app.schemas import CitationScoutOutput, ExternalPaper, ParsedPaper, ReaderOutput
from app.services.citation_apis import (
    deduplicate_papers,
    fetch_s2_citing_papers,
    search_academic_papers,
)
from app.services.logger import get_logger


def _build_queries(paper: ParsedPaper, reader: ReaderOutput) -> list[str]:
    title_clean = re.sub(r"\s+", " ", (reader.title or paper.title or "")).strip()
    queries: list[str] = []
    if title_clean:
        # Strip trailing punctuation/subtitles if overly long
        queries.append(title_clean[:120])

    # Build a short topical query from key method/dataset phrases
    topic_bits = []
    if reader.method:
        topic_bits.append(reader.method[0].text)
    if reader.datasets:
        topic_bits.append(reader.datasets[0].text)
    if topic_bits:
        topic_query = " ".join(topic_bits)[:100]
        if topic_query.lower() != title_clean.lower():
            queries.append(topic_query)

    # Single focused query keeps Citation Scout fast (~2-4s) while still searching S2 -> OpenAlex -> arXiv.
    return queries[:1]


def run_citation_scout(state: dict) -> dict:
    started_at = datetime.now(timezone.utc).isoformat()
    t0 = time.perf_counter()

    paper: ParsedPaper = state["paper"]
    reader: ReaderOutput = state["reader_output"]
    queries = _build_queries(paper, reader)

    all_related: list[ExternalPaper] = []
    all_citing: list[ExternalPaper] = []
    sources_used: list[str] = []
    warnings: list[str] = []

    # 1. Search related papers via Semantic Scholar -> OpenAlex fallback -> arXiv
    for q in queries:
        found, sources, warns = search_academic_papers(
            q, limit_per_source=5, relation="related", include_arxiv=True
        )
        all_related.extend(found)
        sources_used.extend(sources)
        warnings.extend(warns)

    all_related = deduplicate_papers(all_related)

    # 2. If we found a Semantic Scholar paper ID matching the title, fetch citing papers too
    s2_candidates = [p for p in all_related if p.source_api == "semantic_scholar"]
    if s2_candidates:
        target_id = s2_candidates[0].paper_id
        try:
            citing = fetch_s2_citing_papers(target_id, limit=6)
            all_citing.extend(citing)
        except Exception as exc:
            warnings.append(f"Could not fetch citing papers from Semantic Scholar ({exc}).")

    # 3. Also run a lightweight OpenAlex/arXiv follow-up query if no citing papers were returned
    if not all_citing and queries:
        follow_q = f"{queries[0][:80]} benchmark evaluation"
        extra, extra_sources, extra_warns = search_academic_papers(
            follow_q, limit_per_source=4, relation="citing", include_arxiv=False
        )
        existing_ids = {p.paper_id for p in all_related}
        all_citing.extend([p for p in extra if p.paper_id not in existing_ids])
        sources_used.extend(extra_sources)
        warnings.extend(extra_warns)

    all_citing = deduplicate_papers(all_citing)[:8]
    # Keep paper pool compact and clean for downstream LLM prompts
    related_ids = {p.paper_id for p in all_citing}
    all_related = [p for p in all_related if p.paper_id not in related_ids][:10]

    output = CitationScoutOutput(
        queries_used=queries,
        sources_used=list(dict.fromkeys(sources_used)),
        related_papers=all_related,
        citing_papers=all_citing,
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
            input_data={"queries": queries},
            output_data={
                "sources_used": output.sources_used,
                "related_count": len(output.related_papers),
                "citing_count": len(output.citing_papers),
                "warnings": warnings,
            },
        )

    return {
        "citation_scout": output,
        "warnings": warnings,
    }
