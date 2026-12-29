"""Stage 2: Auditor — builds a claim-to-experiment table and marks unsupported / partly supported claims."""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

from app.schemas import ParsedPaper
from app.schemas_v2 import AuditorOutput
from app.services.llm import DATA_SECURITY_RULE, get_effective_max_chars, wrap_paper_data
from app.services.model_factory import invoke_for_agent
from app.services.logger import get_logger
from app.services.pdf_loader import format_paper_with_pages
from app.services.verifier import match_quote_in_paper

AUDITOR_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        (
            "You are the Auditor agent in GapScholar.\n"
            f"{DATA_SECURITY_RULE}\n\n"
            "Inspect the paper text (including tables, footnotes, and appendix) and build a "
            "claim-to-experiment table (`rows`).\n"
            "For each major author claim:\n"
            "- Copy a short verbatim `quote` and exact 1-indexed `page`.\n"
            "- Link the `matching_experiment` (table/section/page) or write 'none found'.\n"
            "- Set `support_level`: 'supported' (experiment directly tests it), 'partly_supported' "
            "(narrower/incomplete test), or 'unsupported' (no matching experiment).\n"
            "Also extract:\n"
            "- `hedged_statements`: exact hedged wording like 'we suspect', 'may', 'might', 'likely', 'suggests' (with page).\n"
            "- `single_run_notes`: results from a single run/seed or lacking variance/error bars (with page).\n"
            "- `confounded_changes`: places where multiple settings/components changed together (with page).\n"
            "NEVER invent facts the paper omits. Label anything uncertain as not stated."
        ),
    ),
    (
        "human",
        "Paper title: {title}\n\nFull / prioritized paper (with tables, footnotes & appendix):\n{paper_data}",
    ),
])


def _format_whole_paper_with_tables(paper: ParsedPaper, max_chars: int) -> str:
    base = format_paper_with_pages(paper, max_chars=max(2000, max_chars - 2500))
    extra_parts: list[str] = []
    if paper.tables:
        tbl_lines = []
        for t in paper.tables[:8]:
            if t.parse_failed:
                tbl_lines.append(f"[Table p.{t.page} PARSE_FAILED: {t.parse_note}]")
            else:
                hdr = " | ".join(t.headers[:10])
                sample = "\n  ".join(" | ".join(r[:10]) for r in t.rows[:5])
                tbl_lines.append(f"[Table p.{t.page}] {hdr}\n  {sample}")
        extra_parts.append("EXTRACTED TABLES:\n" + "\n".join(tbl_lines))
    if paper.appendix_pages:
        app_pages = [p for p in paper.pages if p.page in paper.appendix_pages][:3]
        for p in app_pages:
            extra_parts.append(f"[Appendix Page {p.page}]\n{p.text[:900]}")
    combined = base + ("\n\n" + "\n\n".join(extra_parts) if extra_parts else "")
    return combined[:max_chars]


def run_auditor(state: dict, *, llm=None) -> dict:
    paper: ParsedPaper = state["paper"]
    max_chars = max(get_effective_max_chars("reader"), 14000)
    paper_text = _format_whole_paper_with_tables(paper, max_chars=max_chars)

    parsed, telemetry = invoke_for_agent(
        role="auditor",
        prompt=AUDITOR_PROMPT,
        schema=AuditorOutput,
        variables={"title": paper.title, "paper_data": wrap_paper_data(paper_text)},
        temperature=0.1,
        llm=llm,
    )

    # Code-verify every quote in the claim-to-experiment table
    clean_rows = []
    for row in parsed.rows:
        ok, pg, q, _ = match_quote_in_paper(paper, row.page, row.quote)
        if ok:
            clean_rows.append(row.model_copy(update={"page": pg, "quote": q}))

    out = parsed.model_copy(update={"rows": clean_rows})
    lg = get_logger(state.get("run_id", ""))
    if lg:
        lg.log_agent(
            "auditor",
            step="claim_experiment_table",
            **telemetry,
            input_data={"title": paper.title, "num_pages": paper.num_pages},
            output_data={
                "rows": len(out.rows),
                "unsupported": sum(1 for r in out.rows if r.support_level == "unsupported"),
                "partly_supported": sum(1 for r in out.rows if r.support_level == "partly_supported"),
                "hedged_statements": len(out.hedged_statements),
                "single_run_notes": len(out.single_run_notes),
                "confounded_changes": len(out.confounded_changes),
            },
        )
    return {"auditor_output": out}
