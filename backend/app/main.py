"""FastAPI backend for GapScholar (no login, no database).

Endpoints:
- GET  /api/health                 — status, model, key presence
- POST /api/analyze                — SSE stream of live agent status + final GapScholarResult
- POST /api/baseline               — single-prompt baseline comparison on the same paper
- GET  /api/logs/{run_id}          — JSON log with every agent's input, output, tokens & timing
- GET  /api/report/{run_id}.md     — downloadable Markdown report
"""

from __future__ import annotations

import json
import threading
import uuid
from typing import AsyncIterator, Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, StreamingResponse

from app.agents.baseline import run_baseline
from app.config import get_settings
from app.graph import build_live_graph
from app.schemas import AI_DISCLAIMER, GapScholarResult, ParsedPaper
from app.services.llm import get_active_model_status, set_model_status
from app.services.logger import RunLogger, register_logger, unregister_logger
from app.services.markdown_export import build_markdown_report
from app.services.pdf_loader import (
    PDFValidationError,
    fetch_pdf_bytes_from_url,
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

# Lightweight in-memory store for Markdown downloads during the server session (no DB)
_REPORT_STORE: dict[str, str] = {}
_REPORT_LOCK = threading.Lock()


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
            raw, final_url = fetch_pdf_bytes_from_url(url.strip())
            return parse_pdf_bytes(raw, source=final_url)
        except PDFValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    raise HTTPException(status_code=400, detail="Upload a PDF file or provide a public PDF URL.")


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
        run_logger = RunLogger(
            run_id,
            metadata={"mode": "live", "source": paper.source, "title": paper.title, "num_pages": paper.num_pages},
        )
        register_logger(run_logger)
        set_model_status(provider=s.active_provider, model=s.active_model, state="running")

        yield _sse_event(
            "start",
            {
                "run_id": run_id,
                "mode": "live",
                "paper_title": paper.title,
                "num_pages": paper.num_pages,
                "source": paper.source,
                "provider": s.active_provider,
                "model": s.active_model,
                "model_state": "running",
            },
        )

        # Accumulate final state from LangGraph hierarchical subgraph stream chunks
        accumulated: dict = {
            "candidate_gaps": [],
            "defended_gaps": [],
            "rejected_gaps": [],
            "routing_trace": [],
            "warnings": [],
        }
        try:
            compiled = build_live_graph()
            initial_state = {"run_id": run_id, "paper": paper}

            # subgraphs=True emits (namespace_tuple, {node_name: partial_state_dict})
            # so the UI sees BOTH supervisors and every child agent live as it runs.
            for namespace, chunk in compiled.stream(
                initial_state,
                stream_mode="updates",
                subgraphs=True,
            ):
                if not isinstance(chunk, dict):
                    continue
                # Extract supervisor name from namespace tuple (e.g. ('analysis_supervisor:...',))
                supervisor_name = ""
                if namespace:
                    supervisor_name = str(namespace[0]).split(":")[0]

                for node_name, update in chunk.items():
                    if not isinstance(update, dict):
                        continue
                    # Skip top-level duplicate subgraph completion events for state accumulation
                    # (child nodes already streamed their individual updates above).
                    if not namespace:
                        continue
                    for k, v in update.items():
                        if k in ("candidate_gaps", "defended_gaps", "rejected_gaps", "routing_trace", "warnings"):
                            accumulated[k].extend(v or [])
                        else:
                            accumulated[k] = v

                    live = get_active_model_status()
                    new_routes = [
                        r.model_dump() if hasattr(r, "model_dump") else r
                        for r in (update.get("routing_trace") or [])
                    ]
                    if new_routes:
                        for rt in new_routes:
                            yield _sse_event(
                                "routing_decision",
                                {
                                    **rt,
                                    "tokens": run_logger.total_tokens,
                                    "elapsed_ms": run_logger.elapsed_ms,
                                    "provider": live["provider"],
                                    "model": live["model"],
                                    "model_state": live["state"],
                                },
                            )
                        continue

                    if node_name in ("critics_done_node", "revision_done_node"):
                        continue

                    yield _sse_event(
                        "agent_update",
                        {
                            "supervisor": supervisor_name,
                            "agent": node_name,
                            "status": "done",
                            "message": _node_status_message(node_name, update),
                            "tokens": run_logger.total_tokens,
                            "elapsed_ms": run_logger.elapsed_ms,
                            "provider": live["provider"],
                            "model": live["model"],
                            "model_state": live["state"],
                        },
                    )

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
                disclaimer=AI_DISCLAIMER,
                reader=reader_out,
                lenses=accumulated.get("lenses", []),
                citation_scout=accumulated.get("citation_scout"),
                top_gaps=accumulated.get("final_gaps", []),
                rejected_gaps=accumulated.get("rejected_gaps", []),
                routing_trace=accumulated.get("routing_trace", []),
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

            yield _sse_event("result", result.model_dump())

        except Exception as exc:
            live = get_active_model_status()
            set_model_status(provider=live["provider"], model=live["model"], state="error")
            run_logger.log_agent("pipeline", step="error", error=str(exc))
            yield _sse_event(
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
