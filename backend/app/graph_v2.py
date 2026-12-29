"""Restructured 7-stage GapScholar LangGraph workflow.

Plain-language guide:
- Every node is a Python function that receives `state` and returns only the keys it updates.
- `operator.add` on `investigations` tells LangGraph to APPEND results when parallel
  Prior-Work Investigators finish at the same time (instead of overwriting each other).
- `Send("investigator", payload)` spawns ONE parallel Prior-Work Investigator per idea.
- LangGraph waits until ALL parallel Investigators finish before running Verifier.

Flow:
  START -> reader -> auditor -> gap_hunter
        -> [investigator x N in parallel via Send] (or straight to advisor if 0 ideas)
        -> verifier -> feasibility_judge -> advisor -> END
"""

from __future__ import annotations

import operator
import threading
from typing import Annotated, Callable, Optional, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from app.schemas import EvidenceIndex, ParsedPaper, ReaderOutput
from app.schemas_v2 import (
    AuditorOutput,
    FeasibilityAssessment,
    FinalAdvisorReport,
    GapIdea,
    InvestigationResult,
    VerifiedIdea,
)


class GapScholarV2State(TypedDict, total=False):
    # Inputs
    run_id: str
    paper: ParsedPaper
    cutoff_date: Optional[str]

    # Stage outputs
    reader_output: ReaderOutput
    evidence_index: EvidenceIndex
    auditor_output: AuditorOutput
    ideas: list[GapIdea]

    # Fan-out reducer: parallel Investigators append their InvestigationResult here
    investigations: Annotated[list[InvestigationResult], operator.add]

    # Final stages
    verified_ideas: list[VerifiedIdea]
    feasibility: dict[str, FeasibilityAssessment]
    report: FinalAdvisorReport


def fan_out_investigators(state: GapScholarV2State) -> list[Send] | str:
    """Spawn one parallel Prior-Work Investigator per idea (or jump to Advisor if 0 ideas)."""
    from app.services.llm import get_healthy_providers

    ideas = state.get("ideas", [])
    if not ideas:
        return "advisor"

    healthy = get_healthy_providers()
    return [
        Send(
            "investigator",
            {
                "run_id": state["run_id"],
                "idea": idea,
                "cutoff_date": state.get("cutoff_date"),
                "preferred_provider": healthy[idx % len(healthy)] if healthy else None,
            },
        )
        for idx, idea in enumerate(ideas)
    ]


def build_v2_graph(
    *,
    reader_fn: Optional[Callable] = None,
    auditor_fn: Optional[Callable] = None,
    gap_hunter_fn: Optional[Callable] = None,
    investigator_fn: Optional[Callable] = None,
    verifier_fn: Optional[Callable] = None,
    feasibility_fn: Optional[Callable] = None,
    advisor_fn: Optional[Callable] = None,
    use_checkpointer: bool = False,
):
    """Compile and return the restructured 7-node LangGraph workflow."""
    from app.agents.advisor import run_advisor
    from app.agents.auditor import run_auditor
    from app.agents.feasibility_judge import run_feasibility_judge
    from app.agents.gap_hunter import run_gap_hunter
    from app.agents.investigator import run_investigator
    from app.agents.reader import run_reader
    from app.agents.v2_verifier import run_v2_verifier

    from app.config import get_settings

    # Cap concurrent model-heavy Investigator loops (default: MAX_PARALLEL_INVESTIGATORS=2)
    inv_base_fn = investigator_fn or run_investigator
    inv_sem = threading.BoundedSemaphore(max(1, get_settings().max_parallel_investigators))

    def _throttled_investigator(state: dict) -> dict:
        with inv_sem:
            return inv_base_fn(state)

    g = StateGraph(GapScholarV2State)

    g.add_node("reader", reader_fn or run_reader)
    g.add_node("auditor", auditor_fn or run_auditor)
    g.add_node("gap_hunter", gap_hunter_fn or run_gap_hunter)
    g.add_node("investigator", _throttled_investigator)
    g.add_node("verifier", verifier_fn or run_v2_verifier)
    g.add_node("feasibility_judge", feasibility_fn or run_feasibility_judge)
    g.add_node("advisor", advisor_fn or run_advisor)

    g.add_edge(START, "reader")
    g.add_edge("reader", "auditor")
    g.add_edge("auditor", "gap_hunter")
    g.add_conditional_edges("gap_hunter", fan_out_investigators, ["investigator", "advisor"])
    g.add_edge("investigator", "verifier")
    g.add_edge("verifier", "feasibility_judge")
    g.add_edge("feasibility_judge", "advisor")
    g.add_edge("advisor", END)

    return g.compile(checkpointer=MemorySaver() if use_checkpointer else None)
