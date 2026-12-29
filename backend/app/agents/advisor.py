"""Stage 7: Advisor — writes the final honest report in the exact requested format."""

from __future__ import annotations

import json

from langchain_core.prompts import ChatPromptTemplate

from app.schemas import ParsedPaper
from app.schemas_v2 import (
    AdvisorReportLLM,
    AuditorOutput,
    FeasibilityAssessment,
    FinalAdvisorReport,
    VerifiedIdea,
)
from app.services.llm import DATA_SECURITY_RULE
from app.services.model_factory import invoke_for_agent
from app.services.logger import get_logger

ADVISOR_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        (
            "You are the Advisor in GapScholar writing the final decision memo for a research scholar.\n"
            f"{DATA_SECURITY_RULE}\n\n"
            "Rules:\n"
            "- NEVER claim an idea is novel. 'Not found in searched sources' is NOT 'nobody did it'.\n"
            "- Zero good gaps is a valid, honest result.\n"
            "- If any point comes from your own memory rather than retrieved evidence, put it in "
            "`unverified_memory_notes` (it will be labeled UNVERIFIED).\n"
            "Provide:\n"
            "- `base_paper_verdict`: ONE honest line on how promising this base paper is.\n"
            "- `what_id_do`: the best 1-2 leads, first experiment, and risks — OR honest advice to pick another base paper if leads are weak."
        ),
    ),
    (
        "human",
        (
            "Base paper: {title} ({num_pages} pages)\n\n"
            "Kept ideas + feasibility:\n{kept_json}\n\n"
            "Dropped ideas:\n{dropped_json}"
        ),
    ),
])


def _render_markdown(report: FinalAdvisorReport) -> str:
    lines: list[str] = [
        f"# GapScholar Advisor Report: {report.paper_title}",
        "",
        f"**Source:** {report.paper_source} ({report.num_pages} pages) · **Run:** `{report.run_id}`",
        "",
        "## Honest Verdict",
        f"> {report.base_paper_verdict}",
        "",
        "## Ideas Summary",
        "| Idea | Status | Verdict |",
        "| --- | --- | --- |",
    ]
    if not report.kept_ideas:
        lines.append("| *(No verified open ideas survived)* | — | Zero good gaps is a valid result. |")
    else:
        for v in report.kept_ideas:
            f = report.feasibility.get(v.idea.idea_id)
            verdict = f.recommendation if f else "unassessed"
            lines.append(f"| {v.idea.title} | {v.investigation.status} | {verdict} |")

    lines.extend(["", "## Evidence & Feasibility"])
    if not report.kept_ideas:
        lines.append("No ideas survived quote verification, support checking, and prior-work investigation.")
    for v in report.kept_ideas:
        f = report.feasibility.get(v.idea.idea_id)
        lines.append(f"### {v.idea.title}")
        lines.append(f"- **Status:** `{v.investigation.status}` *(not proof of novelty; 'not found' ≠ 'nobody did it')*")
        lines.append(f"- **Question:** {v.idea.question}")
        lines.append(f"- **Evidence (p.{v.quote_page}):** \"{v.quote_text}\"")
        if v.investigation.summary:
            lines.append(f"- **Prior work:** {v.investigation.summary}")
        if v.investigation.closest_papers:
            links = ", ".join(
                f"[{p.title}]({p.url})" if p.url else p.title
                for p in v.investigation.closest_papers
            )
            lines.append(f"- **Closest papers read (abstract/title):** {links}")
        if f:
            lines.append(f"- **Who cares:** {f.who_cares}")
            lines.append(f"- **Data / Compute:** {f.data_needed} | {f.compute_needed}")
            lines.append(f"- **Smallest experiment:** {f.smallest_experiment}")
            lines.append(f"- **Cost arithmetic:** {f.cost_arithmetic}")
            if f.risk:
                lines.append(f"- **Main risk:** {f.risk}")
        lines.append("")

    lines.extend(["## Dropped Ideas and Why"])
    if not report.dropped_ideas:
        lines.append("None dropped.")
    else:
        for v in report.dropped_ideas:
            lines.append(f"- **{v.idea.title}** (`{v.investigation.status}`): {v.drop_reason}")

    lines.extend(["", "## Process and Search Queries Used"])
    if report.queries_used:
        for q in report.queries_used:
            lines.append(f"- `{q}`")
    else:
        lines.append("- *(No external searches run)*")

    lines.extend(["", "## What I'd Do", report.what_id_do or "*(No recommendation produced)*"])

    if report.unverified_memory_notes:
        lines.extend(["", "## Unverified Notes (From Model Memory)"])
        for n in report.unverified_memory_notes:
            lines.append(f"- **[UNVERIFIED]** {n}")

    return "\n".join(lines).strip() + "\n"


def run_advisor(state: dict, *, llm=None) -> dict:
    paper: ParsedPaper = state["paper"]
    verified: list[VerifiedIdea] = state.get("verified_ideas", [])
    feasibility: dict[str, FeasibilityAssessment] = state.get("feasibility", {})
    auditor: AuditorOutput | None = state.get("auditor_output")
    run_id = state.get("run_id", "")
    lg = get_logger(run_id)

    kept = [v for v in verified if v.kept]
    dropped = [v for v in verified if not v.kept]
    all_queries = list(dict.fromkeys(q for v in verified for q in v.investigation.queries_used))

    kept_payload = [
        {
            "title": v.idea.title,
            "question": v.idea.question,
            "status": v.investigation.status,
            "quote_page": v.quote_page,
            "prior_work": v.investigation.summary,
            "feasibility": feasibility[v.idea.idea_id].model_dump() if v.idea.idea_id in feasibility else None,
        }
        for v in kept
    ]
    dropped_payload = [{"title": v.idea.title, "reason": v.drop_reason} for v in dropped]

    # Deterministic honest report when 0 ideas survived (prevents fallback LLM hallucination!)
    if not kept and llm is None:
        verdict = (
            f"No verified research gaps survived auditing and prior-work checks on '{paper.title}'; "
            "consider selecting a different base paper or manually reviewing the Auditor table."
        )
        what_id_do = (
            "Zero good gaps survived verification — this is a valid result. "
            "Inspect the dropped ideas and Auditor claim-to-experiment table below, or pick another base paper."
        )
        report = FinalAdvisorReport(
            run_id=run_id,
            paper_title=paper.title,
            paper_source=paper.source,
            num_pages=paper.num_pages,
            base_paper_verdict=verdict,
            kept_ideas=[],
            dropped_ideas=dropped,
            feasibility={},
            auditor_rows=auditor.rows if auditor else [],
            queries_used=all_queries,
            what_id_do=what_id_do,
            unverified_memory_notes=[],
            elapsed_ms=lg.elapsed_ms if lg else 0,
            total_tokens=lg.total_tokens if lg else 0,
        )
        report.markdown_report = _render_markdown(report)
        if lg:
            lg.log_agent(
                "advisor",
                step="final_report_deterministic_zero",
                elapsed_ms=0,
                total_tokens=0,
                input_data={"kept": 0, "dropped": len(dropped)},
                output_data={"verdict": verdict[:180]},
            )
        return {"report": report}

    reader_summary = ""
    ro = state.get("reader_output")
    if ro is not None and getattr(ro, "summary", ""):
        reader_summary = ro.summary

    try:
        parsed, telemetry = invoke_for_agent(
            role="advisor",
            prompt=ADVISOR_PROMPT,
            schema=AdvisorReportLLM,
            variables={
                "title": f"{paper.title}\nSummary: {reader_summary}" if reader_summary else paper.title,
                "num_pages": paper.num_pages,
                "kept_json": json.dumps(kept_payload, indent=2),
                "dropped_json": json.dumps(dropped_payload, indent=2),
            },
            temperature=0.2,
            llm=llm,
        )
        verdict = parsed.base_paper_verdict
        what_id_do = parsed.what_id_do
        mem_notes = parsed.unverified_memory_notes
    except Exception as exc:
        telemetry = {"elapsed_ms": 0, "total_tokens": 0}
        verdict = f"Advisor LLM call failed ({str(exc)[:100]}); see verified table below."
        what_id_do = "Review kept ideas manually or re-run when LLM providers recover."
        mem_notes = []

    report = FinalAdvisorReport(
        run_id=run_id,
        paper_title=paper.title,
        paper_source=paper.source,
        num_pages=paper.num_pages,
        base_paper_verdict=verdict,
        kept_ideas=kept,
        dropped_ideas=dropped,
        feasibility=feasibility,
        auditor_rows=auditor.rows if auditor else [],
        queries_used=all_queries,
        what_id_do=what_id_do,
        unverified_memory_notes=mem_notes,
        elapsed_ms=lg.elapsed_ms if lg else 0,
        total_tokens=lg.total_tokens if lg else 0,
    )
    report.markdown_report = _render_markdown(report)

    if lg:
        lg.log_agent(
            "advisor",
            step="final_report",
            **telemetry,
            input_data={"kept": len(kept), "dropped": len(dropped)},
            output_data={"verdict": verdict[:180], "queries": len(all_queries)},
        )

    return {"report": report}
