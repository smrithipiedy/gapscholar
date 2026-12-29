"""Hierarchical Parent -> Child Multi-Agent Orchestration for GapScholar.

Uses TWO LangGraph parent subgraphs coordinating the 7 child agents with
deterministic code-based routing (zero wasted LLM tokens on supervisor chatter):

  Parent 1: Discovery Orchestrator (`discovery_parent`)
      -> Child: Reader            (openai/gpt-oss-120b)
      -> Child: Planner           (openai/gpt-oss-20b)
      -> Child: Citation Scout    (Semantic Scholar -> OpenAlex)
      -> Children: Critics x3     (openai/gpt-oss-20b, parallel via Send)

  Parent 2: Verification & Synthesis Orchestrator (`verification_parent`)
      -> Child: Defender          (openai/gpt-oss-120b, high reasoning)
         [conditional: weak-but-promising gap sent back to Critic ONCE]
      -> Child: Novelty Checker   (openai/gpt-oss-20b)
      -> Child: Ranker            (openai/gpt-oss-120b, high reasoning)
"""

from __future__ import annotations

from typing import Callable, Optional

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy, Send

from app.graph import (
    GapScholarState,
    _dispatch_critics_barrier,
    fan_out_critics,
    route_after_defender,
)
from app.services.logger import emit_run_event

# Explicit Parent -> Child ownership map (surfaced in logs, UI, and documentation)
AGENT_HIERARCHY: dict[str, list[str]] = {
    "discovery_parent": ["reader", "planner", "citation_scout", "critic"],
    "verification_parent": ["defender", "novelty_checker", "ranker"],
}


def build_discovery_parent(
    *,
    reader_fn: Callable,
    planner_fn: Callable,
    citation_scout_fn: Callable,
    critic_fn: Callable,
):
    """Parent Agent 1 subgraph: coordinates extraction, lens planning, search, and parallel Critics."""
    sub = StateGraph(GapScholarState)
    sub.add_node("reader", reader_fn)
    sub.add_node("planner", planner_fn)
    sub.add_node(
        "citation_scout",
        citation_scout_fn,
        retry_policy=RetryPolicy(max_attempts=2, initial_interval=1.0),
    )
    sub.add_node("dispatch_critics", _dispatch_critics_barrier)
    sub.add_node("critic", critic_fn)

    sub.add_edge(START, "reader")
    sub.add_edge("reader", "planner")
    sub.add_edge("planner", "citation_scout")
    sub.add_edge("citation_scout", "dispatch_critics")
    sub.add_conditional_edges("dispatch_critics", fan_out_critics, ["critic"])
    sub.add_edge("critic", END)
    return sub.compile()


def build_verification_parent(
    *,
    defender_fn: Callable,
    critic_fn: Callable,
    novelty_checker_fn: Callable,
    ranker_fn: Callable,
):
    """Parent Agent 2 subgraph: coordinates defense, bounded 1-time revision, novelty check, and ranking."""
    sub = StateGraph(GapScholarState)
    sub.add_node("defender", defender_fn)
    sub.add_node("critic", critic_fn)
    sub.add_node("novelty_checker", novelty_checker_fn)
    sub.add_node("ranker", ranker_fn)

    sub.add_edge(START, "defender")
    sub.add_conditional_edges("defender", route_after_defender, ["critic", "novelty_checker"])
    sub.add_edge("critic", "defender")
    sub.add_edge("novelty_checker", "ranker")
    sub.add_edge("ranker", END)
    return sub.compile()


def build_hierarchical_graph(
    *,
    reader_fn: Optional[Callable] = None,
    planner_fn: Optional[Callable] = None,
    citation_scout_fn: Optional[Callable] = None,
    critic_fn: Optional[Callable] = None,
    defender_fn: Optional[Callable] = None,
    novelty_checker_fn: Optional[Callable] = None,
    ranker_fn: Optional[Callable] = None,
    use_checkpointer: bool = False,
    node_wrapper: Optional[Callable] = None,
):
    """Build top-level LangGraph connecting Parent 1 (`discovery_parent`) -> Parent 2 (`verification_parent`)."""
    from app.agents.citation_scout import run_citation_scout
    from app.agents.critic import run_critic
    from app.agents.defender import run_defender
    from app.agents.novelty_checker import run_novelty_checker
    from app.agents.planner import run_planner
    from app.agents.ranker import run_ranker
    from app.agents.reader import run_reader

    def _wrap(name: str, fn: Callable) -> Callable:
        return node_wrapper(name, fn) if node_wrapper is not None else fn

    c_fn = _wrap("critic", critic_fn or run_critic)
    discovery = build_discovery_parent(
        reader_fn=_wrap("reader", reader_fn or run_reader),
        planner_fn=_wrap("planner", planner_fn or run_planner),
        citation_scout_fn=_wrap("citation_scout", citation_scout_fn or run_citation_scout),
        critic_fn=c_fn,
    )
    verification = build_verification_parent(
        defender_fn=_wrap("defender", defender_fn or run_defender),
        critic_fn=c_fn,
        novelty_checker_fn=_wrap("novelty_checker", novelty_checker_fn or run_novelty_checker),
        ranker_fn=_wrap("ranker", ranker_fn or run_ranker),
    )

    def _run_discovery_parent(state: GapScholarState) -> dict:
        emit_run_event(state.get("run_id", ""), "parent_update", {
            "parent": "discovery_parent",
            "status": "running",
            "children": AGENT_HIERARCHY["discovery_parent"],
        })
        out = discovery.invoke(state)
        emit_run_event(state.get("run_id", ""), "parent_update", {
            "parent": "discovery_parent",
            "status": "done",
            "children": AGENT_HIERARCHY["discovery_parent"],
        })
        return out

    def _run_verification_parent(state: GapScholarState) -> dict:
        emit_run_event(state.get("run_id", ""), "parent_update", {
            "parent": "verification_parent",
            "status": "running",
            "children": AGENT_HIERARCHY["verification_parent"],
        })
        out = verification.invoke(state)
        emit_run_event(state.get("run_id", ""), "parent_update", {
            "parent": "verification_parent",
            "status": "done",
            "children": AGENT_HIERARCHY["verification_parent"],
        })
        return out

    root = StateGraph(GapScholarState)
    root.add_node("discovery_parent", _run_discovery_parent)
    root.add_node("verification_parent", _run_verification_parent)
    root.add_edge(START, "discovery_parent")
    root.add_edge("discovery_parent", "verification_parent")
    root.add_edge("verification_parent", END)
    return root.compile(checkpointer=MemorySaver() if use_checkpointer else None)


def export_hierarchical_mermaid() -> str:
    """Return a Mermaid diagram of the 2-parent -> 7-child orchestration."""
    return build_hierarchical_graph().get_graph(xray=True).draw_mermaid()
