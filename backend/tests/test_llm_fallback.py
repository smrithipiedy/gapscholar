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
    )

    calls: list[str] = []

    def fake_build(provider: str, temperature: float = 0.2, max_retries: int = 2):
        calls.append(provider)
        return provider

    def fake_once(model, p, schema, vars_):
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
