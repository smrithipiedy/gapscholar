"""Tests for idiomatic LangChain/LangGraph upgrades: @tool wrappers, callbacks, MemorySaver, Mermaid, OpenRouter."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch
from uuid import uuid4

from langchain_core.outputs import LLMResult
from langgraph.checkpoint.memory import MemorySaver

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
from app.graph import build_gapscholar_graph, export_graph_mermaid
from app.schemas import PaperPage, ParsedPaper
from app.services import llm
from app.services.callbacks import GapScholarCallbackHandler
from app.tools import check_quote_on_page, get_tool_names, locate_paper_evidence


def test_langchain_tools_work_deterministically():
    names = get_tool_names()
    assert "search_academic_literature" in names
    assert "check_quote_on_page" in names
    assert "locate_paper_evidence" in names

    out = json.loads(
        check_quote_on_page.invoke({
            "page_text": "We evaluate SparseAttn on WikiText-103 with 12% lower perplexity.",
            "page_number": 1,
            "quote": "on WikiText-103 with 12% lower perplexity",
        })
    )
    assert out["verified"] is True

    pages_json = json.dumps([
        {"page": 1, "text": "Intro text."},
        {"page": 2, "text": "Table 5: Ablation removing the rebuttal module lowers specificity."},
    ])
    ev = json.loads(
        locate_paper_evidence.invoke({
            "pages_json": pages_json,
            "gap_title": "Missing rebuttal ablation",
            "gap_problem": "No ablation study for the rebuttal module.",
        })
    )
    assert any(h["page"] == 2 for h in ev["hits"])


def test_callback_handler_records_latency_and_tokens():
    handler = GapScholarCallbackHandler(run_id="cb-test")
    uid = uuid4()
    handler.on_chat_model_start({}, [], run_id=uid)
    fake_res = LLMResult(
        generations=[],
        llm_output={"model_name": "test-model", "token_usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20}},
    )
    handler.on_llm_end(fake_res, run_id=uid)
    assert handler.call_count == 1
    assert handler.summary["total_tokens"] == 20
    assert handler.summary["errors"] == 0


def test_graph_memory_saver_checkpointer_and_mermaid():
    compiled = build_gapscholar_graph(
        reader_fn=stub_reader,
        planner_fn=stub_planner,
        citation_scout_fn=stub_citation_scout,
        critic_fn=stub_critic,
        defender_fn=stub_defender,
        novelty_checker_fn=stub_novelty_checker,
        ranker_fn=stub_ranker,
        checkpointer=MemorySaver(),
    )
    paper = ParsedPaper(
        title="Checkpointer Paper",
        num_pages=1,
        pages=[PaperPage(page=1, text="We evaluate Checkpointer Paper on synthetic text benchmarks.")],
    )
    cfg = {"configurable": {"thread_id": "test-thread-1"}}
    compiled.invoke({"run_id": "chk-1", "paper": paper}, config=cfg)

    snapshot = compiled.get_state(cfg)
    assert snapshot.values["final_gaps"]
    mermaid = export_graph_mermaid()
    assert "reader" in mermaid
    assert "defender" in mermaid


def test_openrouter_joins_candidate_fallback_chain():
    llm._clear_cooldowns()
    fake_settings = MagicMock(
        active_provider="openrouter",
        openrouter_api_key="sk-or-test",
        gemini_api_key="AIza-test",
        groq_api_key="gsk-test",
    )
    with patch.object(llm, "get_settings", return_value=fake_settings):
        assert llm._candidate_providers() == ["openrouter", "gemini", "groq"]
        llm._set_cooldown("openrouter")
        assert llm._candidate_providers() == ["gemini", "groq", "openrouter"]
    llm._clear_cooldowns()
