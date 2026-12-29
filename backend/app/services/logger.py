"""JSON run logger recording each agent's input, output, tokens, and timing."""

from __future__ import annotations

import json
import threading
import time
from contextvars import ContextVar
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from app.config import get_settings
from app.schemas import AgentLogEntry


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _to_jsonable(value: Any) -> Any:
    if hasattr(value, "model_dump"):
        return value.model_dump()
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


class RunLogger:
    """Thread-safe per-run logger that persists structured JSON to backend/logs/."""

    def __init__(
        self,
        run_id: str,
        metadata: Optional[dict[str, Any]] = None,
        event_sink: Optional[Callable[[str, dict[str, Any]], None]] = None,
    ) -> None:
        self.run_id = run_id
        self.started_at = _utc_now_iso()
        self.t0 = time.perf_counter()
        self.deadline_ts = self.t0 + get_settings().overall_deadline_seconds
        self.metadata = _to_jsonable(metadata or {})
        self.entries: list[AgentLogEntry] = []
        self.calls: list[dict[str, Any]] = []
        self._event_sink = event_sink
        self._lock = threading.Lock()
        settings = get_settings()
        self.path: Path = settings.logs_dir / f"{run_id}.json"

    @property
    def llm_call_count(self) -> int:
        with self._lock:
            return sum(1 for c in self.calls if c.get("kind") == "llm" and not c.get("error"))

    @property
    def total_call_tokens(self) -> int:
        with self._lock:
            return sum(int(c.get("total_tokens") or 0) for c in self.calls if c.get("kind") == "llm")

    @property
    def remaining_deadline_seconds(self) -> float:
        return max(0.0, self.deadline_ts - time.perf_counter())

    def emit_event(self, event: str, data: dict[str, Any]) -> None:
        sink = self._event_sink
        if sink is not None:
            try:
                sink(event, data)
            except Exception:
                pass

    def log_call(
        self,
        *,
        kind: str,
        label: str,
        provider: str,
        model: str = "",
        start_offset_ms: int,
        end_offset_ms: int,
        started_at: str,
        ended_at: str,
        elapsed_ms: int,
        retries: int = 0,
        rate_limit_wait_ms: int = 0,
        cache_hit: bool = False,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
        error: Optional[str] = None,
    ) -> dict[str, Any]:
        rec = {
            "kind": kind,
            "label": label,
            "provider": provider,
            "model": model,
            "start_ms": start_offset_ms,
            "end_ms": end_offset_ms,
            "started_at": started_at,
            "ended_at": ended_at,
            "elapsed_ms": elapsed_ms,
            "retries": retries,
            "rate_limit_wait_ms": rate_limit_wait_ms,
            "cache_hit": cache_hit,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens or (prompt_tokens + completion_tokens),
            "error": error,
        }
        with self._lock:
            self.calls.append(rec)
            self._flush_unlocked()
        return rec

    def log_agent(
        self,
        agent: str,
        *,
        step: str = "",
        started_at: Optional[str] = None,
        elapsed_ms: int = 0,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        total_tokens: int = 0,
        provider: str = "",
        model: str = "",
        input_data: Any = None,
        output_data: Any = None,
        error: Optional[str] = None,
        **_extra: Any,
    ) -> AgentLogEntry:
        entry = AgentLogEntry(
            agent=agent,
            step=step,
            started_at=started_at or _utc_now_iso(),
            elapsed_ms=elapsed_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens or (prompt_tokens + completion_tokens),
            provider=provider,
            model=model,
            input_data=_to_jsonable(input_data or {}),
            output_data=_to_jsonable(output_data or {}),
            error=error,
        )
        with self._lock:
            self.entries.append(entry)
            self._flush_unlocked()
        return entry

    @property
    def total_tokens(self) -> int:
        with self._lock:
            return sum(e.total_tokens for e in self.entries)

    @property
    def elapsed_ms(self) -> int:
        return int((time.perf_counter() - self.t0) * 1000)

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "run_id": self.run_id,
                "started_at": self.started_at,
                "total_elapsed_ms": self.elapsed_ms,
                "total_tokens": sum(e.total_tokens for e in self.entries),
                "metadata": self.metadata,
                "agents": [e.model_dump() for e in self.entries],
                "calls": list(self.calls),
            }

    def save(self) -> Path:
        with self._lock:
            self._flush_unlocked()
        return self.path

    def _flush_unlocked(self) -> None:
        payload = {
            "run_id": self.run_id,
            "started_at": self.started_at,
            "total_elapsed_ms": int((time.perf_counter() - self.t0) * 1000),
            "total_tokens": sum(e.total_tokens for e in self.entries),
            "metadata": self.metadata,
            "agents": [e.model_dump() for e in self.entries],
            "calls": list(self.calls),
        }
        self.path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


# Lightweight in-memory registry for active run loggers (no database required).
_LOGGER_REGISTRY: dict[str, RunLogger] = {}
_REG_LOCK = threading.Lock()
_ACTIVE_LOGGER: ContextVar[Optional[RunLogger]] = ContextVar("_ACTIVE_LOGGER", default=None)


def get_active_logger() -> Optional[RunLogger]:
    """Return the logger for the current execution context (or the sole active logger if threaded)."""
    lg = _ACTIVE_LOGGER.get()
    if lg is not None:
        return lg
    with _REG_LOCK:
        if len(_LOGGER_REGISTRY) == 1:
            return next(iter(_LOGGER_REGISTRY.values()))
        return None


def register_logger(run_logger: RunLogger) -> None:
    _ACTIVE_LOGGER.set(run_logger)
    with _REG_LOCK:
        _LOGGER_REGISTRY[run_logger.run_id] = run_logger


def get_logger(run_id: str) -> Optional[RunLogger]:
    with _REG_LOCK:
        return _LOGGER_REGISTRY.get(run_id)


def unregister_logger(run_id: str) -> None:
    cur = _ACTIVE_LOGGER.get()
    if cur is not None and cur.run_id == run_id:
        _ACTIVE_LOGGER.set(None)
    with _REG_LOCK:
        _LOGGER_REGISTRY.pop(run_id, None)


def emit_run_event(run_id: str, event: str, data: dict[str, Any]) -> None:
    """Safely emit a live SSE event for a run if a logger with an event sink is registered."""
    lg = get_logger(run_id)
    if lg is not None:
        lg.emit_event(event, data)
