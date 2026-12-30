"""JSON run logger recording each agent's input, output, tokens, and timing."""

from __future__ import annotations

import json
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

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

    def __init__(self, run_id: str, metadata: Optional[dict[str, Any]] = None) -> None:
        self.run_id = run_id
        self.started_at = _utc_now_iso()
        self.t0 = time.perf_counter()
        self.metadata = _to_jsonable(metadata or {})
        self.entries: list[AgentLogEntry] = []
        self._lock = threading.Lock()
        settings = get_settings()
        self.path: Path = settings.logs_dir / f"{run_id}.json"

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
        }
        self.path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


# Lightweight in-memory registry for active run loggers (no database required).
_LOGGER_REGISTRY: dict[str, RunLogger] = {}
_REG_LOCK = threading.Lock()


def register_logger(run_logger: RunLogger) -> None:
    with _REG_LOCK:
        _LOGGER_REGISTRY[run_logger.run_id] = run_logger


def get_logger(run_id: str) -> Optional[RunLogger]:
    with _REG_LOCK:
        return _LOGGER_REGISTRY.get(run_id)


def unregister_logger(run_id: str) -> None:
    with _REG_LOCK:
        _LOGGER_REGISTRY.pop(run_id, None)
