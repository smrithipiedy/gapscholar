"""Agent 1: Reader — extracts claims, method, datasets, metrics, and limitations with page numbers."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from langchain_core.prompts import ChatPromptTemplate

from app.config import get_settings
from app.schemas import ParsedPaper, QuotedFact, ReaderOutput
from app.services.evidence_index import build_evidence_index
from app.services.llm import (
    DATA_SECURITY_RULE,
    get_effective_max_chars,
    wrap_paper_data,
)
from app.services.model_factory import invoke_for_agent
from app.services.logger import get_logger
from app.services.pdf_loader import format_paper_with_pages
from app.services.verifier import verify_quote_on_page

READER_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        (
            "You are the Reader agent in GapScholar, a scientific peer-review system.\n"
            f"{DATA_SECURITY_RULE}\n\n"
            "Construct a structured research profile (NOT a plain summary). Each page is labeled `[Page N]`.\n"
            "Extract:\n"
            "- `research_problem`, `assumptions`, `baselines`, and `conclusions`.\n"
            "- `experiments_and_ablations`: component ablations (e.g. Table N), model-level comparisons, "
            "correlation analyses, human evaluations, error analyses, case studies, and runtime/cost.\n"
            "- `experimental_matrix`: one row per experiment/ablation/analysis recording `research_question`, "
            "`method`, `variables`, `dataset`, `population`, `metrics`, `findings`, `not_established`, "
            "`evidence_page`, and `evidence_ref`. Do NOT confuse mentioning a topic with experimentally investigating it.\n"
            "- `limitations` and `future_work` statements stated by the authors.\n"
            "For EVERY item in claims, method, datasets, metrics, experiments_and_ablations, limitations, and future_work:\n"
            "- Copy a short, EXACT verbatim quote (15-120 characters) from the PDF text.\n"
            "- Set `page` to the exact integer 1-indexed `[Page N]` number where that quote appears.\n"
            "- Keep each list concise (at most 3-4 items per list) so JSON stays compact.\n"
            "- Never fabricate quotes or paraphrase inside the `quote` field.\n"
            "- NEVER state dataset language, size, domain, or other facts the paper omits. If not explicitly stated, omit it.\n"
            "Return a single JSON object with EXACTLY these keys:\n"
            '{{"title": "str", "summary": "2-sentence str", "research_problem": "str", '
            '"assumptions": ["str"], "baselines": ["str"], "conclusions": "str", '
            '"claims": [{{"text": "str", "quote": "str", "page": 1}}], '
            '"method": [{{"text": "str", "quote": "str", "page": 1}}], '
            '"datasets": [{{"text": "str", "quote": "str", "page": 1}}], '
            '"metrics": [{{"text": "str", "quote": "str", "page": 1}}], '
            '"experiments_and_ablations": [{{"text": "str", "quote": "str", "page": 1}}], '
            '"experimental_matrix": [{{"research_question": "str", "method": "str", "variables": "str", "dataset": "str", "population": "str", "metrics": "str", "findings": "str", "not_established": "str", "evidence_page": 1, "evidence_ref": "Table N"}}], '
            '"limitations": [{{"text": "str", "quote": "str", "page": 1}}], '
            '"future_work": [{{"text": "str", "quote": "str", "page": 1}}]}}'
        ),
    ),
    (
        "human",
        "Paper metadata title: {title}\n\n{paper_data}",
    ),
])


def _filter_verified_facts(paper: ParsedPaper, facts: list[QuotedFact]) -> tuple[list[QuotedFact], int, int]:
    kept: list[QuotedFact] = []
    dropped = 0
    for f in facts:
        ok, _ = verify_quote_on_page(paper, f.page, f.quote)
        if ok:
            kept.append(f)
        else:
            dropped += 1
    return kept, len(kept), dropped


def _merge_reader_outputs(base: ReaderOutput, extra: ReaderOutput) -> ReaderOutput:
    """Merge verified facts from two section chunks without duplicating identical quotes."""
    for field in ("claims", "method", "datasets", "metrics", "experiments_and_ablations", "limitations", "future_work"):
        existing = list(getattr(base, field, []))
        seen = {f.quote.strip().lower() for f in existing}
        for item in getattr(extra, field, []):
            key = item.quote.strip().lower()
            if key not in seen:
                seen.add(key)
                existing.append(item)
        setattr(base, field, existing)
    if not base.summary and extra.summary:
        base.summary = extra.summary
    if not base.research_problem and extra.research_problem:
        base.research_problem = extra.research_problem
    if not base.conclusions and extra.conclusions:
        base.conclusions = extra.conclusions
    base.assumptions = list(dict.fromkeys([*base.assumptions, *extra.assumptions]))
    base.baselines = list(dict.fromkeys([*base.baselines, *extra.baselines]))
    seen_exp = {(e.research_question.strip().lower(), e.evidence_page) for e in base.experimental_matrix}
    for row in extra.experimental_matrix:
        key = (row.research_question.strip().lower(), row.evidence_page)
        if key not in seen_exp:
            seen_exp.add(key)
            base.experimental_matrix.append(row)
    return base


def _chunk_paper_by_sections(paper: ParsedPaper, max_chars: int) -> list[str]:
    """Split a long paper into at most 2 high-signal section chunks (front vs. back) for Groq."""
    total_chars = sum(len(p.text) for p in paper.pages)
    if total_chars <= max_chars or len(paper.pages) < 4:
        return [format_paper_with_pages(paper, max_chars=max_chars)]

    mid = len(paper.pages) // 2
    front = ParsedPaper(
        title=paper.title,
        num_pages=mid,
        pages=paper.pages[:mid],
    )
    back = ParsedPaper(
        title=paper.title,
        num_pages=len(paper.pages) - mid,
        pages=paper.pages[mid:],
    )
    return [
        format_paper_with_pages(front, max_chars=max_chars),
        format_paper_with_pages(back, max_chars=max_chars),
    ]


def run_reader(state: dict, *, llm=None) -> dict:
    paper: ParsedPaper = state["paper"]
    max_chars = get_effective_max_chars("reader")
    paper_text = format_paper_with_pages(paper, max_chars=max_chars)

    # Always ONE LLM call for Reader to stay strictly within the 10-call / 30k-token budget.
    parsed, telemetry = invoke_for_agent(
        role="reader",
        prompt=READER_PROMPT,
        schema=ReaderOutput,
        variables={"title": paper.title, "paper_data": wrap_paper_data(paper_text)},
        temperature=0.1,
        llm=llm,
    )

    # Code-verify every extracted quote so downstream agents only see grounded facts
    total_verified = 0
    total_dropped = 0
    for field in ("claims", "method", "datasets", "metrics", "experiments_and_ablations", "limitations", "future_work"):
        raw_items = getattr(parsed, field, [])
        kept, ok_count, drop_count = _filter_verified_facts(paper, raw_items)
        setattr(parsed, field, kept)
        total_verified += ok_count
        total_dropped += drop_count

    parsed.verified_quotes = total_verified
    parsed.unverified_quotes_dropped = total_dropped
    if not parsed.title:
        parsed.title = paper.title

    logger = get_logger(state.get("run_id", ""))
    evidence_index = build_evidence_index(paper, parsed)

    if logger:
        logger.log_agent(
            "reader",
            step="extract",
            **telemetry,
            input_data={"title": paper.title, "num_pages": paper.num_pages},
            output_data={
                "claims": len(parsed.claims),
                "method": len(parsed.method),
                "datasets": len(parsed.datasets),
                "metrics": len(parsed.metrics),
                "experiments_and_ablations": len(parsed.experiments_and_ablations),
                "experimental_matrix": len(parsed.experimental_matrix),
                "limitations": len(parsed.limitations),
                "future_work": len(parsed.future_work),
                "verified_quotes": total_verified,
                "unverified_quotes_dropped": total_dropped,
                "tables_extracted": evidence_index.table_count,
                "unparsed_tables": evidence_index.unparsed_table_count,
                "numeric_checks": len(evidence_index.numeric_checks),
                "dataset_language": evidence_index.dataset_language,
            },
        )

    return {"reader_output": parsed, "evidence_index": evidence_index}
