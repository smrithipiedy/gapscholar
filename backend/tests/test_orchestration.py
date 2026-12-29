"""Tests verifying the 2-parent -> 7-child hierarchical LangGraph orchestration."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agents.stubs import (
    stub_citation_scout,
    stub_critic,
    stub_defender,
    stub_novelty_checker,
    stub_planner,
    stub_ranker,
    stub_reader,
)
from app.orchestration import AGENT_HIERARCHY, build_hierarchical_graph
from app.schemas import PaperPage, ParsedPaper


def test_agent_hierarchy_covers_all_7_child_agents():
    assert list(AGENT_HIERARCHY.keys()) == ["discovery_parent", "verification_parent"]
    assert AGENT_HIERARCHY["discovery_parent"] == ["reader", "planner", "citation_scout", "critic"]
    assert AGENT_HIERARCHY["verification_parent"] == ["defender", "novelty_checker", "ranker"]


def test_hierarchical_graph_runs_both_parents_end_to_end():
    paper = ParsedPaper(
        title="Hierarchical Test Paper",
        num_pages=2,
        source="test.pdf",
        pages=[
            PaperPage(page=1, text="We propose a sparse attention model evaluated on WikiText-103."),
            PaperPage(page=2, text="Future work includes multilingual and long-context evaluations."),
        ],
    )
    graph = build_hierarchical_graph(
        reader_fn=stub_reader,
        planner_fn=stub_planner,
        citation_scout_fn=stub_citation_scout,
        critic_fn=stub_critic,
        defender_fn=stub_defender,
        novelty_checker_fn=stub_novelty_checker,
        ranker_fn=stub_ranker,
        use_checkpointer=True,
    )
    final = graph.invoke(
        {"run_id": "hier-test", "paper": paper},
        config={"configurable": {"thread_id": "hier-test"}},
    )
    assert "reader_output" in final
    assert len(final.get("lenses", [])) == 3
    assert "citation_scout" in final
    assert len(final.get("final_gaps", [])) >= 1
