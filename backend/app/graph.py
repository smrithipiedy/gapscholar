"""GapScholar LangGraph orchestration.

Quick LangGraph primer (if you already know LangChain):
- A LangGraph is just a state machine where every node is a Python function:
      def my_node(state: GapScholarState) -> dict: ...
  It reads fields from `state` and returns a dict of fields to update.
- `Annotated[list[X], operator.add]` is a "reducer": instead of overwriting the
  list, LangGraph APPENDS each node's returned items to the existing list.
  This is essential when parallel Critic nodes finish at the same time.
- `Send("node_name", payload)` dynamically spawns parallel copies of a node
  (like a map step). Here we use `Send` to run 3 Critics in parallel — one per
  review lens — and again to send weak-but-promising gaps back to their Critic
  for ONE revision.
- `add_conditional_edges(source, router_fn)` decides where to go next based on
  the current state.

Flow:
  Reader -> Planner -> Citation Scout -> [Critics in parallel via Send]
         -> Defender -> (if any gap needs 1 revision: Send back to Critic)
         -> Novelty Checker -> Ranker -> END
"""

from __future__ import annotations

import operator
from typing import Annotated, Callable, Optional, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy, Send

from app.schemas import (
    CandidateGap,
    CitationScoutOutput,
    DefendedGap,
    EvidenceIndex,
    FinalGapCard,
    NoveltyCheckedGap,
    ParsedPaper,
    ReaderOutput,
    RejectedGap,
    ReviewLens,
    RunMode,
)


def merge_gaps_by_id(
    existing: list[CandidateGap],
    incoming: list[CandidateGap],
) -> list[CandidateGap]:
    """LangGraph reducer that merges parallel Critic outputs by `gap_id`.

    Instead of blindly appending (`operator.add`), if a retried gap arrives with the
    same `gap_id`, we keep the version with the higher `revision_count` so retries
    never create duplicates in graph state.
    """
    merged: dict[str, CandidateGap] = {}
    for g in existing or []:
        merged[g.gap_id] = g
    for g in incoming or []:
        prev = merged.get(g.gap_id)
        if prev is None or g.revision_count >= prev.revision_count:
            merged[g.gap_id] = g
    return list(merged.values())


# ---------------------------------------------------------------------------
# 1. Shared Graph State
#    Every node receives a dict matching this shape and returns partial updates.
# ---------------------------------------------------------------------------

class GapScholarState(TypedDict, total=False):
    # Inputs (set once when the graph starts)
    run_id: str
    paper: ParsedPaper
    cutoff_date: Optional[str]  # Optional YYYY-MM-DD filter for external literature searches
    run_mode: RunMode  # "verified" (default) or "quick" (unverified candidates)

    # Linear stage outputs (each node overwrites its own field)
    reader_output: ReaderOutput
    evidence_index: EvidenceIndex
    lenses: list[ReviewLens]
    citation_scout: CitationScoutOutput

    # Fan-out stage outputs:
    # - candidate_gaps merges by gap_id so parallel Critics & retries never duplicate gaps.
    # - defended_gaps / rejected_gaps append safely with operator.add.
    candidate_gaps: Annotated[list[CandidateGap], merge_gaps_by_id]
    defended_gaps: Annotated[list[DefendedGap], operator.add]
    rejected_gaps: Annotated[list[RejectedGap], operator.add]

    # Revision queue: OVERWRITTEN by Defender on each pass so gaps only bounce
    # back to their critic once (never an infinite loop).
    gaps_to_revise: list[CandidateGap]

    # Final stage outputs
    novelty_gaps: list[NoveltyCheckedGap]
    final_gaps: list[FinalGapCard]

    # Optional non-fatal warnings collected across stages
    warnings: Annotated[list[str], operator.add]


class CriticTaskState(TypedDict, total=False):
    """Per-worker payload passed by `Send("critic", payload)` to each parallel Critic."""
    run_id: str
    paper: ParsedPaper
    reader_output: ReaderOutput
    citation_scout: CitationScoutOutput
    lens: ReviewLens
    revision_gap: Optional[CandidateGap]  # None on first pass; populated on 1-time revision
    critic_index: int  # 0, 1, or 2 for UI chip identification
    preferred_provider: Optional[str]  # Round-robin across healthy LLM providers


# ---------------------------------------------------------------------------
# 2. Routing functions (used by add_conditional_edges)
# ---------------------------------------------------------------------------

def fan_out_critics(state: GapScholarState) -> list[Send]:
    """After Planner & Citation Scout, launch one Critic node per ReviewLens in parallel.

    Spreads parallel Critics across healthy LLM providers (never waiting on an
    exhausted provider in daily/TPD cooldown).
    """
    from app.services.llm import get_healthy_providers

    lenses = state.get("lenses", [])
    healthy = get_healthy_providers()
    return [
        Send(
            "critic",
            {
                "run_id": state["run_id"],
                "paper": state["paper"],
                "reader_output": state["reader_output"],
                "citation_scout": state["citation_scout"],
                "lens": lens,
                "revision_gap": None,
                "critic_index": idx,
                "preferred_provider": healthy[idx % len(healthy)] if healthy else None,
            },
        )
        for idx, lens in enumerate(lenses)
    ]


def route_after_defender(state: GapScholarState) -> list[Send] | str:
    """After Defender:
    - If Defender flagged any weak-but-promising gap (with revision_count == 0),
      send each back to the Critic node ONCE using Send.
    - Otherwise proceed straight to Novelty Checker.
    """
    to_revise = [
        g for g in state.get("gaps_to_revise", []) if g.revision_count == 0
    ][:1]  # Keep total LLM calls strictly within budget (8 base + max 1 revise + 1 defender pass = 10)
    if not to_revise:
        return "novelty_checker"

    from app.services.llm import get_healthy_providers

    lens_by_id = {l.id: l for l in state.get("lenses", [])}
    healthy = get_healthy_providers()
    lens_index = {l.id: i for i, l in enumerate(state.get("lenses", []))}
    sends: list[Send] = []
    for idx, gap in enumerate(to_revise):
        lens = lens_by_id.get(gap.lens_id)
        if lens is None:
            continue
        sends.append(
            Send(
                "critic",
                {
                    "run_id": state["run_id"],
                    "paper": state["paper"],
                    "reader_output": state["reader_output"],
                    "citation_scout": state["citation_scout"],
                    "lens": lens,
                    "revision_gap": gap,
                    "critic_index": lens_index.get(gap.lens_id, idx % 3),
                    "preferred_provider": healthy[idx % len(healthy)] if healthy else None,
                },
            )
        )
    return sends if sends else "novelty_checker"


# ---------------------------------------------------------------------------
# 3. Graph Builder
#    Accepts callables for each node so we can plug in stubs first, then swap
#    in real LLM agents one at a time without changing the graph wiring.
# ---------------------------------------------------------------------------

def _dispatch_critics_barrier(state: GapScholarState) -> dict:
    """Join barrier so LangGraph waits for BOTH Planner and Citation Scout before fan-out."""
    return {}


def build_gapscholar_graph(
    *,
    reader_fn: Callable,
    planner_fn: Callable,
    citation_scout_fn: Callable,
    critic_fn: Callable,
    defender_fn: Callable,
    novelty_checker_fn: Callable,
    ranker_fn: Callable,
    checkpointer=None,
):
    """Compile and return the GapScholar StateGraph.

    Pass `checkpointer=MemorySaver()` to enable per-node state snapshots and
    debugging/replay without requiring a database.
    """
    graph = StateGraph(GapScholarState)

    # Register every node (Citation Scout uses RetryPolicy for transient API blips)
    graph.add_node("reader", reader_fn)
    graph.add_node("planner", planner_fn)
    graph.add_node(
        "citation_scout",
        citation_scout_fn,
        retry_policy=RetryPolicy(max_attempts=2, initial_interval=1.0),
    )
    graph.add_node("critic", critic_fn)
    graph.add_node("dispatch_critics", _dispatch_critics_barrier)
    graph.add_node("defender", defender_fn)
    graph.add_node("novelty_checker", novelty_checker_fn)
    graph.add_node("ranker", ranker_fn)

    # Linear discovery order: Reader -> Planner -> Citation Scout (searches using each lens)
    # Then fan out 3 Critics in parallel via Send.
    graph.add_edge(START, "reader")
    graph.add_edge("reader", "planner")
    graph.add_edge("planner", "citation_scout")
    graph.add_edge("citation_scout", "dispatch_critics")
    graph.add_conditional_edges("dispatch_critics", fan_out_critics, ["critic"])

    # LangGraph waits for ALL parallel Critic workers to finish before Defender runs
    graph.add_edge("critic", "defender")

    # Conditional loop: Defender either sends weak-but-promising gaps back to
    # their Critic ONCE, or advances directly to Novelty Checker.
    graph.add_conditional_edges(
        "defender",
        route_after_defender,
        ["critic", "novelty_checker"],
    )

    # Final linear edges: Novelty Checker -> Ranker -> END
    graph.add_edge("novelty_checker", "ranker")
    graph.add_edge("ranker", END)

    return graph.compile(checkpointer=checkpointer)


def build_stub_graph(*, use_checkpointer: bool = False, node_wrapper: Optional[Callable] = None):
    """Convenience builder wired with all 7 stub agents."""
    from app.agents.stubs import (
        stub_citation_scout,
        stub_critic,
        stub_defender,
        stub_novelty_checker,
        stub_planner,
        stub_ranker,
        stub_reader,
    )

    def _wrap(name: str, fn: Callable) -> Callable:
        return node_wrapper(name, fn) if node_wrapper is not None else fn

    return build_gapscholar_graph(
        reader_fn=_wrap("reader", stub_reader),
        planner_fn=_wrap("planner", stub_planner),
        citation_scout_fn=_wrap("citation_scout", stub_citation_scout),
        critic_fn=_wrap("critic", stub_critic),
        defender_fn=_wrap("defender", stub_defender),
        novelty_checker_fn=_wrap("novelty_checker", stub_novelty_checker),
        ranker_fn=_wrap("ranker", stub_ranker),
        checkpointer=MemorySaver() if use_checkpointer else None,
    )


def build_live_graph(*, use_checkpointer: bool = False, node_wrapper: Optional[Callable] = None):
    """Convenience builder wired with all 7 real agents (Groq / Gemini / OpenRouter)."""
    from app.agents.citation_scout import run_citation_scout
    from app.agents.critic import run_critic
    from app.agents.defender import run_defender
    from app.agents.novelty_checker import run_novelty_checker
    from app.agents.planner import run_planner
    from app.agents.ranker import run_ranker
    from app.agents.reader import run_reader

    def _wrap(name: str, fn: Callable) -> Callable:
        return node_wrapper(name, fn) if node_wrapper is not None else fn

    return build_gapscholar_graph(
        reader_fn=_wrap("reader", run_reader),
        planner_fn=_wrap("planner", run_planner),
        citation_scout_fn=_wrap("citation_scout", run_citation_scout),
        critic_fn=_wrap("critic", run_critic),
        defender_fn=_wrap("defender", run_defender),
        novelty_checker_fn=_wrap("novelty_checker", run_novelty_checker),
        ranker_fn=_wrap("ranker", run_ranker),
        checkpointer=MemorySaver() if use_checkpointer else None,
    )


def export_graph_mermaid() -> str:
    """Return an auto-generated Mermaid diagram directly from the compiled LangGraph."""
    return build_stub_graph().get_graph().draw_mermaid()
