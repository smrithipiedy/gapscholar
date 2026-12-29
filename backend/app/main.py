"""FastAPI backend for GapScholar (no login, no database).

Endpoints:
- GET  /api/health                 — status, model, key presence
- POST /api/analyze                — SSE stream of live agent status + final GapScholarResult
- POST /api/baseline               — single-prompt baseline comparison on the same paper
- GET  /api/logs/{run_id}          — JSON log with every agent's input, output, tokens & timing
- GET  /api/report/{run_id}.md     — downloadable Markdown report
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from typing import AsyncIterator, Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, StreamingResponse

from app.agents.baseline import run_baseline
from app.config import get_settings
from app.graph import build_live_graph
from app.schemas import GapScholarResult, ParsedPaper
from app.services.callbacks import GapScholarCallbackHandler
from app.services.llm import get_active_model_status, set_model_status
from app.services.logger import RunLogger, register_logger, unregister_logger
from app.services.markdown_export import build_markdown_report
from app.services.paper_ingestion import (
    RestrictedPaperError,
    ingest_paper_from_url,
)
from app.services.pdf_loader import (
    PDFValidationError,
    parse_pdf_bytes,
)

settings = get_settings()

app = FastAPI(
    title="GapScholar API",
    version="1.0.0",
    description="Multi-agent system: one research paper in, ranked and verified research gaps out.",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Lightweight in-memory store for Markdown downloads & background runs (no DB)
_REPORT_STORE: dict[str, str] = {}
_REPORT_LOCK = threading.Lock()
_RUN_STORE: dict[str, dict] = {}
_RUN_LOCK = threading.Lock()


def _sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


async def _load_paper(
    file: Optional[UploadFile],
    url: Optional[str],
) -> ParsedPaper:
    if file is not None and file.filename:
        raw = await file.read()
        if len(raw) > settings.max_pdf_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"PDF exceeds the {settings.max_pdf_mb} MB size limit.",
            )
        try:
            return parse_pdf_bytes(raw, source=file.filename)
        except PDFValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    if url and url.strip():
        try:
            return ingest_paper_from_url(url.strip())
        except RestrictedPaperError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except PDFValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    raise HTTPException(status_code=400, detail="Upload a PDF file or provide a public research paper URL.")


def _node_status_message(node_name: str, update: dict) -> str:
    if node_name == "reader":
        ro = update.get("reader_output")
        if ro:
            return f"Extracted {ro.verified_quotes} verified facts ({ro.unverified_quotes_dropped} unverified dropped)."
        return "Reading paper and verifying quotes..."
    if node_name == "planner":
        lenses = update.get("lenses", [])
        return f"Selected {len(lenses)} review lenses: " + ", ".join(l.name for l in lenses)
    if node_name == "citation_scout":
        cs = update.get("citation_scout")
        if cs:
            return f"Found {len(cs.related_papers)} related and {len(cs.citing_papers)} citing papers."
        return "Searching academic citation APIs..."
    if node_name == "critic":
        c = len(update.get("candidate_gaps", []))
        r = len(update.get("rejected_gaps", []))
        return f"Critic finished: {c} verified gap(s), {r} rejected at quote check."
    if node_name == "defender":
        s = len(update.get("defended_gaps", []))
        rev = len(update.get("gaps_to_revise", []))
        rej = len(update.get("rejected_gaps", []))
        if rev:
            return f"Defender: {s} survived, {rev} sent back for 1 revision, {rej} rejected."
        return f"Defender: {s} survived, {rej} rejected."
    if node_name == "novelty_checker":
        n = len(update.get("novelty_gaps", []))
        rej = len(update.get("rejected_gaps", []))
        return f"Novelty checked {n} surviving gap(s); {rej} rejected as likely solved."
    if node_name == "ranker":
        top = len(update.get("final_gaps", []))
        return f"Ranked top {top} verified research gap(s)."
    return f"Completed {node_name}."


@app.get("/api/health")
def health():
    s = get_settings()
    live = get_active_model_status()
    return {
        "status": "ok",
        "provider": live["provider"],
        "model": live["model"],
        "model_state": live["state"],
        "groq_key_configured": s.active_api_key_configured,
        "api_key_configured": s.active_api_key_configured,
        "max_pdf_mb": s.max_pdf_mb,
    }


@app.post("/api/analyze")
async def analyze_paper(
    file: Optional[UploadFile] = File(default=None),
    url: Optional[str] = Form(default=None),
    run_mode: Literal["verified", "quick"] = Form(default="verified"),
    cutoff_date: Optional[str] = Form(default=None),
):
    """Stream live SSE updates as each LangGraph node executes, then emit final result."""
    paper = await _load_paper(file, url)
    s = get_settings()

    if not s.active_api_key_configured:
        key_name = "GEMINI_API_KEY" if s.active_provider == "gemini" else "GROQ_API_KEY"
        raise HTTPException(
            status_code=503,
            detail=(
                f"{key_name} is not configured in .env for provider '{s.active_provider}'. "
                "Add your API key to .env and restart the backend."
            ),
        )

    run_id = f"live-{uuid.uuid4().hex[:10]}"

    async def event_stream() -> AsyncIterator[str]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[Optional[str]] = asyncio.Queue()

        def _push(ev: str, data: dict) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, _sse_event(ev, data))

        run_logger = RunLogger(
            run_id,
            metadata={"mode": "live", "source": paper.source, "title": paper.title, "num_pages": paper.num_pages},
            event_sink=_push,
        )
        register_logger(run_logger)
        set_model_status(provider=s.active_provider, model=s.active_model, state="running")

        _push(
            "start",
            {
                "run_id": run_id,
                "mode": "live",
                "paper_title": paper.title,
                "num_pages": paper.num_pages,
                "source": paper.source,
                "ingestion": paper.ingestion.model_dump() if paper.ingestion else None,
                "provider": s.active_provider,
                "model": s.active_model,
                "model_state": "running",
            },
        )

        def _worker() -> None:
            accumulated: dict = {
                "candidate_gaps": [],
                "defended_gaps": [],
                "rejected_gaps": [],
                "warnings": [],
            }
            try:
                wrapper = _make_event_node_wrapper(run_logger, _push)
                compiled = build_live_graph(use_checkpointer=True, node_wrapper=wrapper)
                cb_handler = GapScholarCallbackHandler(run_id=run_id)
                run_config = {
                    "configurable": {"thread_id": run_id},
                    "callbacks": [cb_handler],
                }
                initial_state = {
                    "run_id": run_id,
                    "paper": paper,
                    "cutoff_date": (cutoff_date or "").strip() or None,
                    "run_mode": run_mode,
                }

                for chunk in compiled.stream(initial_state, config=run_config, stream_mode="updates"):
                    for node_name, update in chunk.items():
                        if not isinstance(update, dict):
                            continue
                        for k, v in update.items():
                            if k in ("candidate_gaps", "defended_gaps", "rejected_gaps", "warnings"):
                                accumulated[k].extend(v or [])
                            else:
                                accumulated[k] = v
                        if node_name == "planner":
                            _push("lenses", {"lenses": [{"id": l.id, "name": l.name} for l in update.get("lenses", [])]})

                live = get_active_model_status()
                set_model_status(provider=live["provider"], model=live["model"], state="ready")
                reader_out = accumulated.get("reader_output")
                result = GapScholarResult(
                    run_id=run_id,
                    mode="live",
                    paper_title=(reader_out.title if reader_out and reader_out.title else paper.title),
                    paper_source=paper.source,
                    num_pages=paper.num_pages,
                    summary=(reader_out.summary if reader_out else ""),
                    reader=reader_out,
                    lenses=accumulated.get("lenses", []),
                    citation_scout=accumulated.get("citation_scout"),
                    top_gaps=accumulated.get("final_gaps", []),
                    rejected_gaps=accumulated.get("rejected_gaps", []),
                    warnings=list(dict.fromkeys(accumulated.get("warnings", []))),
                    total_tokens=run_logger.total_tokens,
                    elapsed_ms=run_logger.elapsed_ms,
                    model=f"{live['provider']}:{live['model']}",
                    agent_logs_path=str(run_logger.path),
                )
                result.markdown_report = build_markdown_report(result)
                run_logger.save()

                with _REPORT_LOCK:
                    _REPORT_STORE[run_id] = result.markdown_report

                _push("result", result.model_dump())

            except Exception as exc:
                live = get_active_model_status()
                set_model_status(provider=live["provider"], model=live["model"], state="error")
                run_logger.log_agent("pipeline", step="error", error=str(exc))
                _push(
                    "error",
                    {
                        "message": str(exc),
                        "run_id": run_id,
                        "provider": live["provider"],
                        "model": live["model"],
                        "model_state": "error",
                    },
                )
            finally:
                unregister_logger(run_id)
                loop.call_soon_threadsafe(queue.put_nowait, None)

        threading.Thread(target=_worker, daemon=True).start()

        while True:
            item = await queue.get()
            if item is None:
                break
            yield item

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@app.post("/api/baseline")
async def baseline_paper(
    file: Optional[UploadFile] = File(default=None),
    url: Optional[str] = Form(default=None),
):
    """Run the single-prompt baseline comparison on the same paper."""
    paper = await _load_paper(file, url)
    s = get_settings()
    if not s.active_api_key_configured:
        key_name = "GEMINI_API_KEY" if s.active_provider == "gemini" else "GROQ_API_KEY"
        raise HTTPException(
            status_code=503,
            detail=f"{key_name} is not configured in .env for provider '{s.active_provider}'.",
        )

    result = run_baseline(paper)
    with _REPORT_LOCK:
        _REPORT_STORE[result.run_id] = result.markdown_report
    return result


@app.get("/api/logs/{run_id}")
def get_run_log(run_id: str):
    """Return the persisted JSON agent log for a run."""
    safe_id = "".join(ch for ch in run_id if ch.isalnum() or ch in ("-", "_"))
    log_path = get_settings().logs_dir / f"{safe_id}.json"
    if not log_path.exists():
        raise HTTPException(status_code=404, detail="Run log not found.")
    return json.loads(log_path.read_text(encoding="utf-8"))


@app.get("/api/report/{run_id}.md", response_class=PlainTextResponse)
def download_markdown_report(run_id: str):
    """Download the Markdown report for a completed run."""
    with _REPORT_LOCK:
        md = _REPORT_STORE.get(run_id)
    if not md:
        raise HTTPException(status_code=404, detail="Report not found in current session.")
    return PlainTextResponse(
        content=md,
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="gapscholar-{run_id}.md"'},
    )


# ---------------------------------------------------------------------------
# Master-prompt background run endpoints (page-refresh recovery via GET /api/runs/{id})
# ---------------------------------------------------------------------------

def _make_event_node_wrapper(run_logger: RunLogger, emit_fn):
    """Wrap every LangGraph node to emit accurate start / done / failed SSE events."""
    def _wrap(node_name: str, fn):
        def _wrapped(state: dict):
            live = get_active_model_status()
            extra = {}
            if node_name == "critic":
                lens = state.get("lens")
                extra = {
                    "critic_index": int(state.get("critic_index", 0)),
                    "lens_id": getattr(lens, "id", ""),
                    "lens_name": getattr(lens, "name", ""),
                    "is_revision": state.get("revision_gap") is not None,
                }
            emit_fn(
                "agent_update",
                {
                    "agent": node_name,
                    "status": "running",
                    "message": (
                        f"Revising {extra['lens_name']}..."
                        if extra.get("is_revision")
                        else (f"Analyzing {extra['lens_name']}..." if node_name == "critic" else f"Starting {node_name}...")
                    ),
                    "tokens": run_logger.total_tokens,
                    "elapsed_ms": run_logger.elapsed_ms,
                    "provider": live["provider"],
                    "model": live["model"],
                    "model_state": live["state"],
                    **extra,
                },
            )
            try:
                update = fn(state)
            except Exception as exc:
                live = get_active_model_status()
                emit_fn(
                    "agent_update",
                    {
                        "agent": node_name,
                        "status": "failed",
                        "message": f"{node_name} failed: {str(exc)[:180]}",
                        "tokens": run_logger.total_tokens,
                        "elapsed_ms": run_logger.elapsed_ms,
                        "provider": live["provider"],
                        "model": live["model"],
                        "model_state": live["state"],
                        **extra,
                    },
                )
                raise
            live = get_active_model_status()
            emit_fn(
                "agent_update",
                {
                    "agent": node_name,
                    "status": "done",
                    "message": _node_status_message(node_name, update if isinstance(update, dict) else {}),
                    "tokens": run_logger.total_tokens,
                    "elapsed_ms": run_logger.elapsed_ms,
                    "provider": live["provider"],
                    "model": live["model"],
                    "model_state": live["state"],
                    **extra,
                },
            )
            return update
        return _wrapped
    return _wrap


def _execute_background_run(
    run_id: str,
    paper: ParsedPaper,
    mode: str,
    cutoff_date: Optional[str],
    run_mode: str = "verified",
) -> None:
    s = get_settings()

    def _emit(event: str, data: dict) -> None:
        with _RUN_LOCK:
            rec = _RUN_STORE.get(run_id)
            if rec is not None:
                rec["events"].append({"event": event, "data": data, "ts": time.time()})

    run_logger = RunLogger(
        run_id,
        metadata={
            "mode": mode,
            "source": paper.source,
            "title": paper.title,
            "num_pages": paper.num_pages,
            "cutoff_date": cutoff_date,
        },
        event_sink=_emit,
    )
    register_logger(run_logger)

    try:
        if mode == "baseline":
            set_model_status(provider=s.active_provider, model=s.active_model, state="running")
            _emit("start", {"run_id": run_id, "mode": "baseline", "paper_title": paper.title, "num_pages": paper.num_pages})
            b_res = run_baseline(paper, run_id=run_id)
            with _REPORT_LOCK:
                _REPORT_STORE[run_id] = b_res.markdown_report
            with _RUN_LOCK:
                _RUN_STORE[run_id]["status"] = "done"
                _RUN_STORE[run_id]["result"] = b_res.model_dump()
            _emit("result", b_res.model_dump())
            set_model_status(provider=s.active_provider, model=s.active_model, state="ready")
            return

        set_model_status(provider=s.active_provider, model=s.active_model, state="running")
        _emit(
            "start",
            {
                "run_id": run_id,
                "mode": "full",
                "paper_title": paper.title,
                "num_pages": paper.num_pages,
                "cutoff_date": cutoff_date,
                "ingestion": paper.ingestion.model_dump() if paper.ingestion else None,
                "provider": s.active_provider,
                "model": s.active_model,
                "model_state": "running",
            },
        )
        accumulated: dict = {"candidate_gaps": [], "defended_gaps": [], "rejected_gaps": [], "warnings": []}
        wrapper = _make_event_node_wrapper(run_logger, _emit)
        compiled = build_live_graph(use_checkpointer=True, node_wrapper=wrapper)
        cb_handler = GapScholarCallbackHandler(run_id=run_id)
        cfg = {"configurable": {"thread_id": run_id}, "callbacks": [cb_handler]}
        init_state = {"run_id": run_id, "paper": paper, "cutoff_date": cutoff_date, "run_mode": run_mode}

        for chunk in compiled.stream(init_state, config=cfg, stream_mode="updates"):
            for node_name, update in chunk.items():
                if not isinstance(update, dict):
                    continue
                for k, v in update.items():
                    if k in ("candidate_gaps", "defended_gaps", "rejected_gaps", "warnings"):
                        accumulated[k].extend(v or [])
                    else:
                        accumulated[k] = v
                if node_name == "planner":
                    lenses_payload = [{"id": l.id, "name": l.name} for l in update.get("lenses", [])]
                    _emit("lenses", {"lenses": lenses_payload})

        live = get_active_model_status()
        set_model_status(provider=live["provider"], model=live["model"], state="ready")
        reader_out = accumulated.get("reader_output")
        result = GapScholarResult(
            run_id=run_id,
            mode="live",
            paper_title=(reader_out.title if reader_out and reader_out.title else paper.title),
            paper_source=paper.source,
            num_pages=paper.num_pages,
            summary=(reader_out.summary if reader_out else ""),
            reader=reader_out,
            lenses=accumulated.get("lenses", []),
            citation_scout=accumulated.get("citation_scout"),
            top_gaps=accumulated.get("final_gaps", []),
            rejected_gaps=accumulated.get("rejected_gaps", []),
            warnings=list(dict.fromkeys(accumulated.get("warnings", []))),
            total_tokens=run_logger.total_tokens,
            elapsed_ms=run_logger.elapsed_ms,
            model=f"{live['provider']}:{live['model']}",
            agent_logs_path=str(run_logger.path),
        )
        result.markdown_report = build_markdown_report(result)
        run_logger.save()
        with _REPORT_LOCK:
            _REPORT_STORE[run_id] = result.markdown_report
        with _RUN_LOCK:
            _RUN_STORE[run_id]["status"] = "done"
            _RUN_STORE[run_id]["result"] = result.model_dump()
        _emit("result", result.model_dump())
    except Exception as exc:
        live = get_active_model_status()
        set_model_status(provider=live["provider"], model=live["model"], state="error")
        run_logger.log_agent("pipeline", step="error", error=str(exc))
        with _RUN_LOCK:
            _RUN_STORE[run_id]["status"] = "error"
            _RUN_STORE[run_id]["error"] = str(exc)
        _emit("error", {"message": str(exc), "run_id": run_id})
    finally:
        unregister_logger(run_id)


@app.post("/api/runs")
async def create_run(
    file: Optional[UploadFile] = File(default=None),
    url: Optional[str] = Form(default=None),
    mode: Literal["full", "baseline"] = Form(default="full"),
    run_mode: Literal["verified", "quick"] = Form(default="verified"),
    cutoff_date: Optional[str] = Form(default=None),
):
    """Start a background GapScholar run (full pipeline or baseline) with refresh recovery."""
    paper = await _load_paper(file, url)
    s = get_settings()
    if not s.active_api_key_configured:
        raise HTTPException(status_code=503, detail=f"No API key configured for provider '{s.active_provider}'.")

    prefix = "base" if mode == "baseline" else "live"
    run_id = f"{prefix}-{uuid.uuid4().hex[:10]}"
    clean_cutoff = (cutoff_date or "").strip() or None
    with _RUN_LOCK:
        _RUN_STORE[run_id] = {
            "run_id": run_id,
            "mode": mode,
            "cutoff_date": clean_cutoff,
            "status": "running",
            "events": [],
            "result": None,
            "error": None,
        }

    thread = threading.Thread(
        target=_execute_background_run,
        args=(run_id, paper, mode, clean_cutoff, run_mode),
        daemon=True,
    )
    thread.start()
    return {"run_id": run_id, "status": "running", "mode": mode, "cutoff_date": clean_cutoff}


@app.get("/api/runs/{run_id}")
def get_run(run_id: str):
    """Fetch full state and results for a run (supports page refresh recovery)."""
    with _RUN_LOCK:
        rec = _RUN_STORE.get(run_id)
    if rec is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    return rec


@app.get("/api/runs/{run_id}/events")
async def stream_run_events(run_id: str):
    """Replay recorded events and stream live SSE updates until the run finishes."""
    with _RUN_LOCK:
        if run_id not in _RUN_STORE:
            raise HTTPException(status_code=404, detail="Run not found.")

    async def gen() -> AsyncIterator[str]:
        idx = 0
        while True:
            with _RUN_LOCK:
                rec = _RUN_STORE.get(run_id)
                if rec is None:
                    break
                events = rec["events"][idx:]
                status = rec["status"]
            for ev in events:
                idx += 1
                yield _sse_event(ev["event"], ev["data"])
            if status in ("done", "error") and not events:
                break
            await asyncio.sleep(0.25)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "Connection": "keep-alive", "X-Accel-Buffering": "no"},
    )


@app.get("/api/runs/{run_id}/report.md", response_class=PlainTextResponse)
def download_run_markdown(run_id: str):
    return download_markdown_report(run_id)
