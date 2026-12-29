"""Tests for seamless Groq <-> Gemini fallback on 429/413 TPM exhaustion."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services import llm


class _TinySchema(BaseModel):
    answer: str


def test_invoke_structured_falls_back_from_groq_429_to_gemini():
    llm._clear_cooldowns()
    prompt = ChatPromptTemplate.from_messages([("human", "{q}")])
    fake_settings = MagicMock(
        active_provider="groq",
        groq_api_key="gsk-test-key",
        groq_model="openai/gpt-oss-120b",
        gemini_api_key="AIza-test-key",
        gemini_model="gemini-2.5-flash",
        openrouter_api_key="",
        groq_rpm=30,
        groq_tpm=8000,
        gemini_rpm=15,
        gemini_tpm=250000,
        openrouter_rpm=20,
        openrouter_tpm=100000,
        llm_max_output_tokens=1800,
        llm_timeout_seconds=14.0,
        max_rate_limit_wait_seconds=5.0,
        max_llm_calls_per_run=10,
        max_tokens_per_run=30000,
        overall_deadline_seconds=60.0,
    )

    calls: list[str] = []

    def fake_build(provider: str, temperature: float = 0.2, max_retries: int = 2, timeout_override=None):
        calls.append(provider)
        return provider

    def fake_once(model, p, schema, vars_, provider=""):
        if model == "groq":
            raise RuntimeError(
                "Error code: 429 - {'error': {'message': 'Rate limit reached ... tokens per minute (TPM)', 'code': 'rate_limit_exceeded'}}"
            )
        return _TinySchema(answer="from-gemini"), {
            "started_at": "2026-12-28T00:00:00+00:00",
            "elapsed_ms": 50,
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
        }

    with (
        patch.object(llm, "get_settings", return_value=fake_settings),
        patch.object(llm, "_build_chat_model", side_effect=fake_build),
        patch.object(llm, "_invoke_once", side_effect=fake_once),
    ):
        parsed, tel = llm.invoke_structured(prompt=prompt, schema=_TinySchema, variables={"q": "hi"})

    assert parsed.answer == "from-gemini"
    assert tel["total_tokens"] == 15
    assert calls == ["groq", "gemini"]

    # Next call during cooldown skips straight to gemini without stalling on groq again!
    calls.clear()
    with (
        patch.object(llm, "get_settings", return_value=fake_settings),
        patch.object(llm, "_build_chat_model", side_effect=fake_build),
        patch.object(llm, "_invoke_once", side_effect=fake_once),
    ):
        parsed2, _ = llm.invoke_structured(prompt=prompt, schema=_TinySchema, variables={"q": "next"})

    assert parsed2.answer == "from-gemini"
    assert calls == ["gemini"]
    llm._clear_cooldowns()


def test_parse_cooldown_handles_tpd_and_retry_window():
    tpd_err = RuntimeError(
        "Rate limit reached on tokens per day (TPD): Limit 200000, Used 198679. Please try again in 39m23.04s."
    )
    assert llm._parse_cooldown_seconds(tpd_err) >= 2300.0

    short_err = RuntimeError("Please try again in 2m15.5s.")
    assert 134.0 <= llm._parse_cooldown_seconds(short_err) <= 136.0


def test_tpd_exhausted_groq_is_excluded_from_fallback_candidates():
    llm._clear_cooldowns()
    fake_settings = MagicMock(
        active_provider="groq",
        groq_api_key="gsk-test-key",
        groq_model="openai/gpt-oss-120b",
        gemini_api_key="AIza-test-key",
        gemini_model="gemini-3.1-flash-lite",
        openrouter_api_key="",
    )
    with patch.object(llm, "get_settings", return_value=fake_settings):
        llm._set_cooldown("groq", 2363.0)  # 39m TPD exhaustion
        assert llm._candidate_providers() == ["gemini"]
    llm._clear_cooldowns()


def test_fit_variables_trims_gemini_prompt_for_groq_8k_tpm():
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a reviewer."),
        ("human", "Paper:\n{paper_data}"),
    ])
    big_paper = "<paper_data>\n" + ("word " * 6000) + "\n</paper_data>"
    fake_settings = MagicMock(
        gemini_tpm=250000,
        openrouter_tpm=100000,
        groq_tpm=8000,
        llm_max_output_tokens=1800,
    )
    with patch.object(llm, "get_settings", return_value=fake_settings):
        groq_vars, groq_est = llm._fit_variables_to_provider(prompt, {"paper_data": big_paper}, "groq")
        gem_vars, gem_est = llm._fit_variables_to_provider(prompt, {"paper_data": big_paper}, "gemini")

    assert len(groq_vars["paper_data"]) < len(big_paper)
    assert groq_est <= 8000
    assert gem_vars["paper_data"] == big_paper


def test_parse_structured_output_recovers_json_from_raw_content_and_tool_calls():
    from types import SimpleNamespace

    # 1. Fenced JSON inside raw.content when parsed is None
    raw_fenced = SimpleNamespace(content='Here is the result:\n```json\n{"answer": "ok-fenced"}\n```', tool_calls=[])
    parsed, _ = llm._parse_structured_output({"parsed": None, "raw": raw_fenced, "parsing_error": None}, _TinySchema)
    assert parsed.answer == "ok-fenced"

    # 2. tool_calls dict when parsed is None
    raw_tc = SimpleNamespace(content="", tool_calls=[{"args": {"answer": "ok-tc"}}])
    parsed2, _ = llm._parse_structured_output({"parsed": None, "raw": raw_tc, "parsing_error": None}, _TinySchema)
    assert parsed2.answer == "ok-tc"

    # 3. Non-JSON raw content gives an informative error (never ': None')
    raw_bad = SimpleNamespace(content="not json at all", tool_calls=[])
    try:
        llm._parse_structured_output({"parsed": None, "raw": raw_bad, "parsing_error": None}, _TinySchema)
        raise AssertionError("Expected RuntimeError")
    except RuntimeError as exc:
        msg = str(exc)
        assert ": None" not in msg
        assert "not json at all" in msg


