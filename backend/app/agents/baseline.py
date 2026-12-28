"""Single-prompt baseline mode on the same paper for side-by-side comparison."""

from __future__ import annotations

import uuid

from langchain_core.prompts import ChatPromptTemplate

from app.config import get_settings
from app.schemas import BaselineGapResult, BaselineLLMOutput, BaselineResult, ParsedPaper
from app.services.llm import DATA_SECURITY_RULE, invoke_structured, wrap_paper_data
from app.services.logger import RunLogger
from app.services.markdown_export import build_baseline_markdown
from app.services.pdf_loader import format_paper_with_pages
from app.services.verifier import verify_quote_on_page

BASELINE_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        (
            "You are a research reviewer. Read the paper and list up to 5 concrete research gaps.\n"
            f"{DATA_SECURITY_RULE}\n\n"
            "For each gap, provide a title, problem description, one exact verbatim quote with "
            "1-indexed page number if possible, a suggested experiment, and confidence (low/medium/high)."
        ),
    ),
    (
        "human",
        "Paper title: {title}\n\n{paper_data}",
    ),
])


def run_baseline(paper: ParsedPaper, *, run_id: str | None = None, llm=None) -> BaselineResult:
    rid = run_id or f"base-{uuid.uuid4().hex[:10]}"
    settings = get_settings()
    run_logger = RunLogger(rid, metadata={"mode": "baseline", "source": paper.source})

    paper_text = format_paper_with_pages(paper, max_chars=settings.reader_max_chars)
    parsed, telemetry = invoke_structured(
        prompt=BASELINE_PROMPT,
        schema=BaselineLLMOutput,
        variables={"title": paper.title, "paper_data": wrap_paper_data(paper_text)},
        temperature=0.25,
        llm=llm,
    )

    gaps: list[BaselineGapResult] = []
    verified_count = 0
    for g in parsed.gaps[:5]:
        q_ok = None
        q_note = ""
        if g.evidence_quote and g.evidence_page:
            q_ok, q_note = verify_quote_on_page(paper, g.evidence_page, g.evidence_quote)
            if q_ok:
                verified_count += 1
        gaps.append(
            BaselineGapResult(
                title=g.title,
                problem=g.problem,
                evidence_quote=g.evidence_quote,
                evidence_page=g.evidence_page,
                quote_verified=q_ok,
                quote_note=q_note,
                suggested_experiment=g.suggested_experiment,
                confidence=g.confidence,
            )
        )

    run_logger.log_agent(
        "baseline_single_prompt",
        step="single_call",
        **telemetry,
        input_data={"title": paper.title, "num_pages": paper.num_pages},
        output_data={"gaps": len(gaps), "verified_quotes": verified_count},
    )
    run_logger.save()

    result = BaselineResult(
        run_id=rid,
        paper_title=paper.title,
        num_pages=paper.num_pages,
        summary=parsed.summary,
        gaps=gaps,
        verified_quote_count=verified_count,
        total_tokens=telemetry["total_tokens"],
        elapsed_ms=telemetry["elapsed_ms"],
        model=settings.groq_model,
    )
    result.markdown_report = build_baseline_markdown(result)
    return result
