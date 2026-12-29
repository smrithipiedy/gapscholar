"""Tests for centralized dual-model factory, role routing, client caching, and concurrency cap."""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agents import advisor
from app.graph_v2 import build_v2_graph
from app.schemas import PaperPage, ParsedPaper, ReaderOutput
from app.schemas_v2 import AuditorOutput, GapIdea, InvestigationResult
from app.services import model_factory as mf


def test_role_routing_matches_allocation_table():
    for fast_role in ("gap_hunter", "investigator", "feasibility_judge"):
        spec = mf.get_role_spec(fast_role)
        assert spec["tier"] == "fast"
        assert spec["model"] == "openai/gpt-oss-20b"
        assert spec["reasoning_effort"] == "default"
        assert spec["is_critical"] is False

    reader_spec = mf.get_role_spec("reader")
    assert reader_spec["tier"] == "primary"
    assert reader_spec["model"] == "openai/gpt-oss-120b"
    assert reader_spec["reasoning_effort"] == "default"

    for primary_role in ("auditor", "verifier", "advisor"):
        spec = mf.get_role_spec(primary_role)
        assert spec["tier"] == "primary"
        assert spec["model"] == "openai/gpt-oss-120b"
        assert spec["reasoning_effort"] == "high"
        assert spec["is_critical"] is True


def test_groq_client_caching_and_reasoning_effort():
    mf._clear_client_cache()
    fake_settings = MagicMock(
        groq_api_key="gsk-test-1234",
        primary_model="openai/gpt-oss-120b",
        fast_model="qwen/qwen3.8-27b",
        primary_reasoning_effort="high",
        fast_reasoning_effort="default",
        llm_max_output_tokens=1500,
        llm_timeout_seconds=14.0,
    )
    with patch.object(mf, "get_settings", return_value=fake_settings):
        c1 = mf.get_groq_client_for_role("auditor", temperature=0.1)
        c2 = mf.get_groq_client_for_role("verifier", temperature=0.1)
        f1 = mf.get_groq_client_for_role("reader", temperature=0.1)

    assert c1 is c2  # Reused cached client for identical (model, effort, temp, max_tokens)
    assert c1.model_name == "openai/gpt-oss-120b"
    assert c1.reasoning_effort == "high"
    assert f1.model_name == "openai/gpt-oss-120b"
    assert getattr(f1, "reasoning_effort", None) is None  # Omitted for 'default'


def test_parallel_investigator_concurrency_capped_at_2():
    active = 0
    max_seen = 0
    lock = threading.Lock()

    def slow_inv(state):
        nonlocal active, max_seen
        with lock:
            active += 1
            max_seen = max(max_seen, active)
        time.sleep(0.05)
        with lock:
            active -= 1
        idea = state["idea"]
        return {"investigations": [InvestigationResult(
            idea_id=idea.idea_id, idea_title=idea.title, status="not checked", summary="ok"
        )]}

    ideas = [
        GapIdea(
            idea_id=f"idea-{i}", title=f"Idea {i}", question="Q?",
            source_type="limitation", evidence_quote="valid quote text", evidence_page=1, why_suspect="w",
        )
        for i in range(1, 7)
    ]
    paper = ParsedPaper(title="Test", num_pages=1, pages=[PaperPage(page=1, text="valid quote text")])
    g = build_v2_graph(
        reader_fn=lambda s: {"reader_output": ReaderOutput(title="Test", summary="s")},
        auditor_fn=lambda s: {"auditor_output": AuditorOutput()},
        gap_hunter_fn=lambda s: {"ideas": ideas},
        investigator_fn=slow_inv,
        verifier_fn=lambda s: {"verified_ideas": []},
        feasibility_fn=lambda s: {"feasibility": {}},
    )
    g.invoke({"run_id": "conc-test", "paper": paper})
    assert max_seen <= 2


def test_advisor_zero_gap_is_deterministic_without_llm():
    paper = ParsedPaper(title="Personal Memory Study", num_pages=1, pages=[PaperPage(page=1, text="x")])
    with patch.object(advisor, "invoke_for_agent", side_effect=AssertionError("Should NOT call LLM for 0 kept ideas")):
        out = advisor.run_advisor({
            "run_id": "zero-det",
            "paper": paper,
            "verified_ideas": [],
            "feasibility": {},
        })["report"]
    assert out.kept_ideas == []
    assert "Personal Memory Study" in out.base_paper_verdict
    assert "Zero good gaps survived verification" in out.what_id_do
