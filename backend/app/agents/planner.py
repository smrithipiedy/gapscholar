"""Agent 2: Planner — chooses 3 review lenses tailored specifically to this paper."""

from __future__ import annotations

import json
import re

from langchain_core.prompts import ChatPromptTemplate

from app.schemas import PlannerOutput, ReaderOutput
from app.services.llm import DATA_SECURITY_RULE, wrap_paper_data
from app.services.model_factory import invoke_for_agent
from app.services.logger import get_logger

PLANNER_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        (
            "You are the Planner agent in GapScholar.\n"
            f"{DATA_SECURITY_RULE}\n\n"
            "Given the structured research profile and experimental coverage matrix of a paper, "
            "design EXACTLY 3 distinct, non-overlapping review lenses SPECIFIC to this paper.\n"
            "Draw from distinct dimensions (e.g., methodological completeness, experimental coverage, "
            "generalization & robustness, evaluation validity, efficiency & scalability, unresolved "
            "failure modes, practical applicability) — tie each lens directly to what the paper's "
            "experiments establish vs. leave untested.\n"
            "For each lens provide:\n"
            "- a short snake_case `id`\n"
            "- a clear `name`\n"
            "- a `description` of what it inspects\n"
            "- a paper-specific `rationale`\n"
            "- 2 to 3 concrete `questions` the Critic should investigate."
        ),
    ),
    (
        "human",
        "Structured paper digest:\n{paper_digest}",
    ),
])


def _slugify_id(raw: str, fallback_idx: int) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", raw.lower()).strip("_")
    return slug[:32] or f"lens_{fallback_idx}"


def run_planner(state: dict, *, llm=None) -> dict:
    reader: ReaderOutput = state["reader_output"]
    digest = {
        "title": reader.title,
        "summary": reader.summary,
        "research_problem": reader.research_problem,
        "assumptions": reader.assumptions[:6],
        "baselines": reader.baselines[:8],
        "claims": [c.text for c in reader.claims[:8]],
        "method": [m.text for m in reader.method[:8]],
        "datasets": [d.text for d in reader.datasets[:6]],
        "metrics": [m.text for m in reader.metrics[:6]],
        "experiments_and_ablations": [
            f"[p.{e.page}] {e.text}" for e in reader.experiments_and_ablations[:10]
        ],
        "experimental_matrix": [
            {
                "question": row.research_question,
                "method": row.method,
                "variables": row.variables,
                "population": row.population,
                "findings": row.findings,
                "not_established": row.not_established,
                "page": row.evidence_page,
            }
            for row in reader.experimental_matrix[:10]
        ],
        "limitations": [l.text for l in reader.limitations[:6]],
        "future_work": [fw.text for fw in reader.future_work[:6]],
        "conclusions": reader.conclusions,
    }

    parsed, telemetry = invoke_for_agent(
        role="gap_hunter",
        prompt=PLANNER_PROMPT,
        schema=PlannerOutput,
        variables={"paper_digest": wrap_paper_data(json.dumps(digest, indent=2))},
        temperature=0.3,
        llm=llm,
    )

    # Ensure unique snake_case lens IDs
    seen: set[str] = set()
    clean_lenses = []
    for idx, lens in enumerate(parsed.lenses[:3], start=1):
        lid = _slugify_id(lens.id or lens.name, idx)
        if lid in seen:
            lid = f"{lid}_{idx}"
        seen.add(lid)
        clean_lenses.append(lens.model_copy(update={"id": lid}))

    logger = get_logger(state.get("run_id", ""))
    if logger:
        logger.log_agent(
            "planner",
            step="select_lenses",
            **telemetry,
            input_data={"title": reader.title},
            output_data={"lenses": [l.model_dump() for l in clean_lenses]},
        )

    return {"lenses": clean_lenses}
