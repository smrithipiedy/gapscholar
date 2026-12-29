"""Centralized LangChain callback handler (middleware) for observability.

Captures LLM call start/end, elapsed latency, token usage, and errors via
LangChain's standard `BaseCallbackHandler` interface so telemetry works
consistently across every runnable and LangGraph node without duplicating
instrumentation logic.
"""

from __future__ import annotations

import threading
import time
from typing import Any, Optional
from uuid import UUID

from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.outputs import LLMResult


class GapScholarCallbackHandler(BaseCallbackHandler):
    """Lightweight thread-safe callback collecting per-run LLM call metrics."""

    def __init__(self, run_id: str = "") -> None:
        super().__init__()
        self.run_id = run_id
        self._lock = threading.Lock()
        self._starts: dict[UUID, float] = {}
        self.calls: list[dict[str, Any]] = []

    def on_chat_model_start(
        self,
        serialized: dict[str, Any],
        messages: list[list[Any]],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        with self._lock:
            self._starts[run_id] = time.perf_counter()

    def on_llm_end(self, response: LLMResult, *, run_id: UUID, **kwargs: Any) -> None:
        elapsed_ms = 0
        with self._lock:
            t0 = self._starts.pop(run_id, None)
            if t0 is not None:
                elapsed_ms = int((time.perf_counter() - t0) * 1000)

        llm_output = response.llm_output or {}
        usage = llm_output.get("token_usage") or {}
        prompt_t = int(usage.get("prompt_tokens") or 0)
        comp_t = int(usage.get("completion_tokens") or 0)
        total_t = int(usage.get("total_tokens") or (prompt_t + comp_t))

        with self._lock:
            self.calls.append(
                {
                    "elapsed_ms": elapsed_ms,
                    "prompt_tokens": prompt_t,
                    "completion_tokens": comp_t,
                    "total_tokens": total_t,
                    "model": str(llm_output.get("model_name") or ""),
                    "error": None,
                }
            )

    def on_llm_error(self, error: BaseException, *, run_id: UUID, **kwargs: Any) -> None:
        elapsed_ms = 0
        with self._lock:
            t0 = self._starts.pop(run_id, None)
            if t0 is not None:
                elapsed_ms = int((time.perf_counter() - t0) * 1000)
            self.calls.append(
                {
                    "elapsed_ms": elapsed_ms,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                    "model": "",
                    "error": str(error)[:240],
                }
            )

    @property
    def call_count(self) -> int:
        with self._lock:
            return len(self.calls)

    @property
    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "run_id": self.run_id,
                "llm_calls": len(self.calls),
                "errors": sum(1 for c in self.calls if c["error"]),
                "total_elapsed_ms": sum(c["elapsed_ms"] for c in self.calls),
                "total_tokens": sum(c["total_tokens"] for c in self.calls),
            }
