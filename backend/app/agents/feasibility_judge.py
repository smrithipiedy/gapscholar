"""Stage 6: Feasibility Judge — who cares, data/compute, smallest experiment, cost arithmetic."""

from __future__ import annotations

import json

from langchain_core.prompts import ChatPromptTemplate

from app.schemas_v2 import FeasibilityBatchOutput, VerifiedIdea
from app.services.llm import DATA_SECURITY_RULE
from app.services.model_factory import invoke_for_agent
from app.services.logger import get_logger

FEASIBILITY_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        (
            "You are the Feasibility Judge in GapScholar.\n"
            f"{DATA_SECURITY_RULE}\n\n"
            "For EACH kept idea, evaluate honestly:\n"
            "- `who_cares`: which researchers/practitioners care about the answer.\n"
            "- `data_needed`: datasets needed (explicitly write 'not stated' if availability is unknown).\n"
            "- `compute_needed`: realistic GPU/CPU/API resources.\n"
            "- `smallest_experiment`: the smallest experiment that would usefully test the idea.\n"
            "- `cost_arithmetic`: SHOW THE ARITHMETIC explicitly (e.g. '3 models x 500 items x 1,000 tok = 1.5M tok @ $0.20/M = $0.30', or GPU-hours x $/hr).\n"
            "- `recommendation`: 'strong_lead', 'worth_trying', or 'weak_lead'.\n"
            "- `risk`: the single biggest risk or confounder.\n"
            "Mark any assumed unit price or model memory estimate clearly as an assumption."
        ),
    ),
    (
        "human",
        "Kept ideas to evaluate:\n{ideas_json}",
    ),
])


def run_feasibility_judge(state: dict, *, llm=None) -> dict:
    verified: list[VerifiedIdea] = state.get("verified_ideas", [])
    kept = [v for v in verified if v.kept]

    if not kept:
        return {"feasibility": {}}

    payload = [
        {
            "idea_id": v.idea.idea_id,
            "title": v.idea.title,
            "question": v.idea.question,
            "status": v.investigation.status,
            "quote": v.quote_text,
            "page": v.quote_page,
        }
        for v in kept
    ]

    try:
        parsed, telemetry = invoke_for_agent(
            role="feasibility_judge",
            prompt=FEASIBILITY_PROMPT,
            schema=FeasibilityBatchOutput,
            variables={"ideas_json": json.dumps(payload, indent=2)},
            temperature=0.15,
            llm=llm,
        )
        fmap = {a.idea_id: a for a in parsed.assessments}
    except Exception as exc:
        telemetry = {"elapsed_ms": 0, "total_tokens": 0}
        fmap = {}

    lg = get_logger(state.get("run_id", ""))
    if lg:
        lg.log_agent(
            "feasibility_judge",
            step="judge",
            **telemetry,
            input_data={"kept": len(kept)},
            output_data={"assessed": len(fmap)},
        )
    return {"feasibility": fmap}
