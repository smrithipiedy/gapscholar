"""Hosted requests with fake credentials and mocked HTTP."""
import sys
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.services import llm
from app.config import Settings


class Answer(BaseModel):
    answer: str


def invoke(agent):
    return llm.invoke_structured(prompt=ChatPromptTemplate.from_template("{q}"),
                                 schema=Answer, agent_name=agent, variables={"q": "hi"})


@pytest.mark.parametrize("agent,model", [
    ("critic", "openai/gpt-oss-120b"), ("baseline", "openai/gpt-oss-120b"),
    ("defender", "qwen/qwen3.8-27b"), ("reader", "openai/gpt-oss-120b"),
])
def test_groq_routing(agent, model):
    settings = Settings(_env_file=None, groq_api_key="fake", groq_model="", defender_model="", gemini_model="")
    with patch.object(llm, "get_settings", return_value=settings), patch.object(llm.httpx, "Client") as factory:
        post = factory.return_value.__enter__.return_value.post
        post.return_value.status_code = 200
        post.return_value.json.return_value = {
            "choices": [{"finish_reason": "stop", "message": {"content": '{"answer":"ok"}'}}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 4},
        }
        result, usage = invoke(agent)
        post.assert_called_once()
        assert post.call_args.kwargs["json"]["model"] == model
        assert result.answer == "ok" and usage["total_tokens"] == 7


def test_reader_opt_in():
    settings = Settings(_env_file=None, gemini_model="gemini-test", gemini_api_key="fake")
    with patch.object(llm, "get_settings", return_value=settings), patch.object(llm.httpx, "Client") as factory:
        post = factory.return_value.__enter__.return_value.post
        post.return_value.status_code = 200
        post.return_value.json.return_value = {
            "candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": '{"answer":"ok"}'}]}}]}
        assert invoke("reader")[1]["provider"] == "gemini"
        assert post.call_args.kwargs["headers"] == {"x-goog-api-key": "fake"}


def test_quota_never_switches_provider_or_retries_baseline():
    with patch.object(llm.httpx, "Client") as factory:
        post = factory.return_value.__enter__.return_value.post
        post.return_value.status_code = 429
        with pytest.raises(RuntimeError, match="quota"):
            invoke("baseline")
        post.assert_called_once()


def test_reader_retries_temporary_503_before_switching():
    settings = Settings(_env_file=None, gemini_model="gemini-test", gemini_api_key="fake")
    with (patch.object(llm, "get_settings", return_value=settings),
          patch.object(llm.time, "sleep"), patch.object(llm.httpx, "Client") as factory):
        post = factory.return_value.__enter__.return_value.post
        post.side_effect = [
            httpx.Response(503),
            httpx.Response(200, json={"candidates": [{"finishReason": "STOP", "content": {
                "parts": [{"text": '{"answer":"ok"}'}]}}]}),
        ]
        assert invoke("reader")[0].answer == "ok"
        assert post.call_count == 2


def test_provider_prefixed_overrides():
    settings = Settings(_env_file=None, defender_model="gemini:gemini-test", ranker_model="groq:test")
    assert settings.route("defender") == ("gemini", "gemini-test")
    assert settings.route("orchestrator") == ("groq", "test")
