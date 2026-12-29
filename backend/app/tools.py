"""Reusable LangChain @tool wrappers for GapScholar's deterministic utilities.

Design rule:
These tools expose our academic search, quote verification, and full-paper
evidence locator via standard LangChain `@tool` interfaces so they can be
inspected, tested, or composed in future agentic workflows. Critical checks
(quote verification, citation allowlisting, novelty capping) STILL run
deterministically in Python code outside the LLM so they can never be skipped.
"""

from __future__ import annotations

import json
from typing import Optional

from langchain_core.tools import tool

from app.schemas import PaperPage, ParsedPaper
from app.services.citation_apis import search_academic_papers
from app.services.verifier import find_relevant_paper_snippets, verify_quote_on_page


@tool
def search_academic_literature(
    query: str,
    limit_per_source: int = 4,
    include_arxiv: bool = True,
) -> str:
    """Search Semantic Scholar (with OpenAlex fallback) and optionally arXiv for papers.

    Returns a JSON string containing `papers`, `sources_used`, and `warnings`.
    """
    papers, sources_used, warnings = search_academic_papers(
        query,
        limit_per_source=limit_per_source,
        relation="related",
        include_arxiv=include_arxiv,
    )
    return json.dumps(
        {
            "sources_used": sources_used,
            "warnings": warnings,
            "papers": [p.model_dump() for p in papers],
        },
        ensure_ascii=False,
    )


@tool
def check_quote_on_page(page_text: str, page_number: int, quote: str) -> str:
    """Deterministically verify whether `quote` appears verbatim on a single page.

    Tolerates whitespace, ligatures, smart quotes, and line-break hyphens.
    """
    synthetic = ParsedPaper(
        title="",
        num_pages=max(1, page_number),
        pages=[PaperPage(page=i, text=page_text if i == page_number else "") for i in range(1, page_number + 1)],
    )
    verified, note = verify_quote_on_page(synthetic, page_number, quote)
    return json.dumps({"verified": verified, "note": note}, ensure_ascii=False)


@tool
def locate_paper_evidence(
    pages_json: str,
    gap_title: str,
    gap_problem: str,
    max_snippets: int = 3,
) -> str:
    """Scan all extracted pages of a paper for snippets relevant to a proposed gap.

    `pages_json` must be a JSON array of objects with `page` (int) and `text` (str).
    """
    raw_pages = json.loads(pages_json)
    pages = [PaperPage(page=int(p["page"]), text=str(p["text"])) for p in raw_pages]
    paper = ParsedPaper(title="", num_pages=max(1, len(pages)), pages=pages)
    hits = find_relevant_paper_snippets(paper, gap_title, gap_problem, max_snippets=max_snippets)
    return json.dumps({"hits": hits}, ensure_ascii=False)


ALL_TOOLS = [
    search_academic_literature,
    check_quote_on_page,
    locate_paper_evidence,
]


def get_tool_names() -> list[str]:
    """Return names of all registered LangChain tools."""
    return [t.name for t in ALL_TOOLS]
