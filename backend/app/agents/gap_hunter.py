"""Stage 3: Gap Hunter — proposes up to 8 testable ideas from the Auditor's table."""

from __future__ import annotations

import json

from langchain_core.prompts import ChatPromptTemplate

from app.schemas import ParsedPaper
from app.schemas_v2 import AuditorOutput, GapHunterOutput
from app.services.llm import DATA_SECURITY_RULE, wrap_paper_data
from app.services.model_factory import invoke_for_agent
from app.services.logger import get_logger

GAP_HUNTER_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        (
            "You are the Gap Hunter agent in GapScholar.\n"
            f"{DATA_SECURITY_RULE}\n\n"
            "Propose UP TO 8 concrete, testable research ideas grounded strictly in the Auditor's "
            "claim-to-experiment table, hedged wording ('we suspect', 'may'), single-run results, "
            "confounded settings changed together, stated limitations, and future work.\n"
            "Rules:\n"
            "1. Every idea MUST include a verbatim `evidence_quote` and exact 1-indexed `evidence_page`.\n"
            "2. NEVER claim an idea is novel.\n"
            "3. NEVER invent facts the paper omits (e.g. dataset language, unstated size).\n"
            "4. Prefer fewer strong ideas over weak filler — returning 0 ideas is valid."
        ),
    ),
    (
        "human",
        (
            "Paper title: {title}\n\n"
            "Auditor claim-to-experiment table & signals:\n{auditor_json}\n\n"
            "Stated limitations & future work:\n{limitations_text}"
        ),
    ),
])


def run_gap_hunter(state: dict, *, llm=None) -> dict:
    paper: ParsedPaper = state["paper"]
    auditor: AuditorOutput = state["auditor_output"]
    reader = state.get("reader_output")

    lim_lines = []
    if reader is not None:
        for f in reader.limitations:
            lim_lines.append(f"- [Limitation p.{f.page}] {f.text} | \"{f.quote}\"")
        for f in reader.future_work:
            lim_lines.append(f"- [Future work p.{f.page}] {f.text} | \"{f.quote}\"")

    auditor_payload = {
        "rows": [r.model_dump() for r in auditor.rows[:16]],
        "hedged_statements": auditor.hedged_statements[:10],
        "single_run_notes": auditor.single_run_notes[:10],
        "confounded_changes": auditor.confounded_changes[:10],
    }

    parsed, telemetry = invoke_for_agent(
        role="gap_hunter",
        prompt=GAP_HUNTER_PROMPT,
        schema=GapHunterOutput,
        variables={
            "title": paper.title,
            "auditor_json": wrap_paper_data(json.dumps(auditor_payload, indent=2)),
            "limitations_text": "\n".join(lim_lines) or "(None extracted.)",
        },
        temperature=0.25,
        llm=llm,
    )

    ideas = []
    for idx, idea in enumerate(parsed.ideas[:8], start=1):
        ideas.append(idea.model_copy(update={"idea_id": f"idea-{idx}"}))

    lg = get_logger(state.get("run_id", ""))
    if lg:
        lg.log_agent(
            "gap_hunter",
            step="propose_ideas",
            **telemetry,
            input_data={"auditor_rows": len(auditor.rows)},
            output_data={"ideas": [i.idea_id for i in ideas]},
        )
    return {"ideas": ideas}
