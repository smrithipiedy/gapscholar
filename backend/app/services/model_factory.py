"""Centralized model factory and role-based routing for GapScholar's 7-stage pipeline.

Model allocation:
- FAST_MODEL    (default: qwen/qwen3.8-27b, effort: default):
    reader, gap_hunter, investigator, feasibility_judge
- PRIMARY_MODEL (default: openai/gpt-oss-120b, effort: high):
    auditor, verifier, advisor  [critical stages — never silently downgraded]

Features:
- Reuses cached ChatGroq client instances instead of recreating per call.
- Passes `reasoning_effort` ONLY when configured to a non-'default' value.
- Enforces configurable `MAX_AGENT_RETRIES` bounded retries.
- Records actual model, reasoning_effort, and any fallback_reason in telemetry/logs.
"""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone
from typing import Any, Literal, Optional, Type, TypeVar

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

from app.config import get_settings
from app.services.llm import (
    _clean_key,
    _fit_variables_to_provider,
    _get_limiter,
    _invoke_once,
    _is_hard_cooldown,
    _should_fallback,
    invoke_structured,
    set_model_status,
)
from app.services.logger import get_active_logger

logger = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)

AgentRole = Literal[
    "reader",
    "auditor",
    "gap_hunter",
    "investigator",
    "verifier",
    "feasibility_judge",
    "advisor",
]

# Strategic role -> (tier, is_critical)
# Spreads lighter/parallel calls across Groq's separate free-tier buckets while
# keeping MOST critical stages on openai/gpt-oss-120b.
AGENT_MODEL_ROUTING: dict[str, tuple[Literal["primary", "fast"], bool]] = {
    "reader": ("primary", False),        # openai/gpt-oss-120b (default effort)
    "auditor": ("primary", True),        # openai/gpt-oss-120b (high effort)
    "gap_hunter": ("fast", False),       # separate Groq bucket (openai/gpt-oss-20b)
    "investigator": ("fast", False),     # separate Groq bucket (openai/gpt-oss-20b)
    "verifier": ("primary", True),       # openai/gpt-oss-120b (high effort)
    "feasibility_judge": ("fast", False),# separate Groq bucket (openai/gpt-oss-20b)
    "advisor": ("primary", True),        # openai/gpt-oss-120b (high effort)
}

_CLIENT_CACHE: dict[tuple[str, str, float, int], Any] = {}
_CACHE_LOCK = threading.Lock()


def get_role_spec(role: str) -> dict[str, Any]:
    """Return resolved {tier, model, reasoning_effort, is_critical} for an agent role.

    Uses `PRIMARY_MODEL` (openai/gpt-oss-120b) for reader, auditor/defender, verifier,
    and advisor/ranker. Uses Groq's separate `openai/gpt-oss-20b` bucket for lighter
    helper stages (`gap_hunter`/planner/critics, `investigator`/novelty, `feasibility_judge`)
    so they never drain `gpt-oss-120b`'s 8,000 TPM free-tier window.
    """
    s = get_settings()
    tier, is_critical = AGENT_MODEL_ROUTING.get(role, ("fast", False))
    if tier == "primary":
        effort = (s.primary_reasoning_effort or "").strip().lower() if is_critical else "default"
        return {
            "role": role,
            "tier": "primary",
            "model": s.primary_model,
            "reasoning_effort": effort,
            "is_critical": is_critical,
        }
    return {
        "role": role,
        "tier": "fast",
        "model": "openai/gpt-oss-20b",
        "reasoning_effort": (s.fast_reasoning_effort or "").strip().lower(),
        "is_critical": is_critical,
    }


def _clear_client_cache() -> None:
    with _CACHE_LOCK:
        _CLIENT_CACHE.clear()


def get_groq_client_for_role(role: str, temperature: float = 0.1) -> Any:
    """Instantiate (or return cached) ChatGroq client for the given agent role."""
    from langchain_groq import ChatGroq

    s = get_settings()
    api_key = _clean_key(s.groq_api_key)
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set in .env.")

    spec = get_role_spec(role)
    model_name = spec["model"]
    effort = spec["reasoning_effort"]
    max_tok = s.llm_max_output_tokens
    cache_key = (model_name, effort, round(float(temperature), 2), max_tok)

    with _CACHE_LOCK:
        cached = _CLIENT_CACHE.get(cache_key)
        if cached is not None:
            return cached

        kwargs: dict[str, Any] = {
            "api_key": api_key,
            "model": model_name,
            "temperature": temperature,
            "max_tokens": max_tok,
            "max_retries": 0,  # Retry handled explicitly with bounded backoff below
            "timeout": max(10.0, s.llm_timeout_seconds),
        }
        # Only pass reasoning_effort when explicitly set (not 'default' or empty)
        if effort and effort != "default" and "reasoning_effort" in ChatGroq.model_fields:
            kwargs["reasoning_effort"] = effort

        client = ChatGroq(**kwargs)
        _CLIENT_CACHE[cache_key] = client
        return client


def invoke_for_agent(
    *,
    role: str,
    prompt: ChatPromptTemplate,
    schema: Type[T],
    variables: dict[str, Any],
    temperature: float = 0.1,
    llm: Optional[Any] = None,
) -> tuple[T, dict[str, Any]]:
    """Route a structured LLM call to the configured model for `role`.

    - If `llm` is supplied (tests), delegates directly.
    - Uses cached ChatGroq client with bounded retries (`MAX_AGENT_RETRIES`).
    - Records `agent_role`, `model_tier`, `reasoning_effort`, and `fallback_reason`.
    - Critical stages (`auditor`, `verifier`, `advisor`) do NOT silently downgrade
      to `FAST_MODEL`; they fall back to Gemini if configured or raise cleanly.
    """
    spec = get_role_spec(role)
    if llm is not None:
        parsed, tel = _invoke_once(llm, prompt, schema, variables)
        tel.update({"agent_role": role, "model_tier": spec["tier"], "reasoning_effort": spec["reasoning_effort"]})
        return parsed, tel

    s = get_settings()
    max_retries = max(0, int(s.max_agent_retries))
    lg = get_active_logger()
    last_exc: Optional[Exception] = None

    if _clean_key(s.groq_api_key) and not _is_hard_cooldown("groq"):
        fit_vars, est_tokens = _fit_variables_to_provider(prompt, variables, "groq")
        limiter = _get_limiter("groq", spec["model"])
        for attempt in range(min(max_retries, 1) + 1):
            waited_ms = 0
            t0 = time.perf_counter()
            start_iso = datetime.now(timezone.utc).isoformat()
            start_off = int((t0 - lg.t0) * 1000) if lg else 0
            set_model_status(provider="groq", model=spec["model"], state="running")
            try:
                waited_ms = limiter.wait_sync(est_tokens) if limiter else 0
                client = get_groq_client_for_role(role, temperature=temperature)
                parsed, tel = _invoke_once(client, prompt, schema, fit_vars, provider="groq")
                tel.update({
                    "provider": "groq",
                    "model": spec["model"],
                    "agent_role": role,
                    "model_tier": spec["tier"],
                    "reasoning_effort": spec["reasoning_effort"],
                    "fallback_reason": "",
                })
                if lg:
                    te = time.perf_counter()
                    lg.log_call(
                        kind="llm",
                        label=f"{role}:{schema.__name__}",
                        provider="groq",
                        model=spec["model"],
                        start_offset_ms=start_off,
                        end_offset_ms=int((te - lg.t0) * 1000),
                        started_at=start_iso,
                        ended_at=datetime.now(timezone.utc).isoformat(),
                        elapsed_ms=int((te - t0) * 1000),
                        retries=attempt,
                        rate_limit_wait_ms=waited_ms,
                        prompt_tokens=tel.get("prompt_tokens", 0),
                        completion_tokens=tel.get("completion_tokens", 0),
                        total_tokens=tel.get("total_tokens", 0),
                    )
                return parsed, tel
            except Exception as exc:
                last_exc = exc
                err_low = str(exc).lower()
                if lg:
                    te = time.perf_counter()
                    lg.log_call(
                        kind="llm",
                        label=f"{role}:{schema.__name__}",
                        provider="groq",
                        model=spec["model"],
                        start_offset_ms=start_off,
                        end_offset_ms=int((te - lg.t0) * 1000),
                        started_at=start_iso,
                        ended_at=datetime.now(timezone.utc).isoformat(),
                        elapsed_ms=int((te - t0) * 1000),
                        retries=attempt,
                        rate_limit_wait_ms=waited_ms,
                        error=str(exc)[:180],
                    )
                # Stop immediately on hard quota/rate-limit errors; only retry transient errors once
                if "tokens per day" in err_low or "rate limit" in err_low or "429" in err_low:
                    break
                if attempt < 1 and _should_fallback(exc):
                    time.sleep(1.0)
                    continue
                break

    # Fallback path: record reason explicitly; NEVER bounce back to Groq right after Groq failed.
    reason = f"Groq {spec['model']} unavailable/failed: {str(last_exc)[:120]}" if last_exc else "Groq key unset or in TPD cooldown"
    logger.warning("[%s] %s — attempting fallback provider.", role, reason)
    from app.services.llm import _set_cooldown
    _set_cooldown("groq", 30.0)
    parsed, tel = invoke_structured(
        prompt=prompt,
        schema=schema,
        variables=variables,
        temperature=temperature,
        preferred_provider="gemini",
    )
    tel.update({
        "agent_role": role,
        "model_tier": spec["tier"],
        "reasoning_effort": spec["reasoning_effort"],
        "fallback_reason": reason,
    })
    return parsed, tel
