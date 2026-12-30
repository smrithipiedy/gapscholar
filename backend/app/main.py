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
import base64
import secrets
import os
import threading
import uuid
from pathlib import Path
from typing import Iterator, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app.services.baseline import run_baseline
from app.config import get_settings
from app.graph import build_live_graph
from app.schemas import AI_DISCLAIMER, ExecutionAccounting, GapScholarResult, ParsedPaper
from app.services.llm import get_active_model_status, set_model_status, configuration_error
from starlette.concurrency import run_in_threadpool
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

# A private pilot shares one quota. Require an explicit decision before public access.
@app.middleware("http")
async def pilot_access(request, call_next):
    if request.url.path == "/api/health":
        return await call_next(request)
    password = os.getenv("GAPSCHOLAR_PASSWORD")
    if password:
        token = base64.b64encode(f"scholar:{password}".encode()).decode()
        if not secrets.compare_digest(request.headers.get("authorization", "").encode(), f"Basic {token}".encode()):
            return PlainTextResponse("Private pilot", 401, headers={"WWW-Authenticate": 'Basic realm="GapScholar"'})
    elif (os.getenv("PORT") or os.getenv("SPACE_ID") or os.getenv("RAILWAY_ENVIRONMENT")) and os.getenv("ALLOW_PUBLIC_DEMO") != "true":
        return PlainTextResponse("Set GAPSCHOLAR_PASSWORD in the server environment.", 503)
    return await call_next(request)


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
        raw = await file.read(settings.max_pdf_bytes + 1)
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
            raw, final_url = await run_in_threadpool(fetch_pdf_bytes_from_url, url.strip())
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
    if node_name == "critic":
        c = len(update.get("candidate_gaps", []))
        r = len(update.get("rejected_gaps", []))
        return f"Critic finished: {c} quote-backed proposal(s), {r} rejected at quote check."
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
    return f"Completed {node_name}."


@app.get("/api/health")
def health():
    s = get_settings()
    error = configuration_error()
    live = get_active_model_status()
    return {
        "status": "ok",
        "provider": live["provider"],
        "model": live["model"],
        "model_state": "error" if error else live["state"],
        "model_ready": error is None,
        "model_error": error,
        "max_pdf_mb": s.max_pdf_mb,
    }


@app.post("/api/analyze")
async def analyze_paper(
    file: Optional[UploadFile] = File(default=None),
    url: Optional[str] = Form(default=None),
    research_question: Optional[str] = Form(default=None),
):
    """Stream live SSE updates as each LangGraph node executes, then emit final result."""
    paper = await _load_paper(file, url)
    rq = (research_question or "").strip()
    s = get_settings()

    error = configuration_error()
    if error:
        raise HTTPException(status_code=503, detail=error)

    run_id = f"live-{uuid.uuid4().hex}"

    def event_stream() -> Iterator[str]:
        run_logger = RunLogger(
            run_id,
            metadata={"mode": "live", "source": paper.source, "title": paper.title, "num_pages": paper.num_pages, "research_question": rq},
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
            initial_state = {"run_id": run_id, "paper": paper, "research_question": rq}

            for chunk in compiled.stream(initial_state, stream_mode="updates"):
                for node_name, update in chunk.items():
                    if not isinstance(update, dict):
                        continue
                    for k, v in update.items():
                        if k in ("rejected_gaps", "defended_gaps", "routing_trace", "warnings"):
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

                    yield _sse_event(
                        "agent_update",
                        {
                            "supervisor": "orchestrator",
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
            models_used: dict[str, list[str]] = {}
            for entry in run_logger.entries:
                if entry.model:
                    label = f"{entry.provider}:{entry.model}" if entry.provider else entry.model
                    models_used.setdefault(entry.agent, [])
                    if label not in models_used[entry.agent]:
                        models_used[entry.agent].append(label)
            all_real_models = list(dict.fromkeys(m for ms in models_used.values() for m in ms))
            model_summary = ", ".join(all_real_models) if all_real_models else f"{live['provider']}:{live['model']}"
            all_final = accumulated.get("final_gaps", [])
            all_rejected = accumulated.get("rejected_gaps", [])
            all_candidates = accumulated.get("candidate_gaps", [])
            all_defended = accumulated.get("defended_gaps", [])
            all_novelty = accumulated.get("novelty_gaps", [])
            # Only findings with verified external novelty checks belong in top_gaps;
            # paper-grounded items with unverified novelty ("not established by this search")
            # stay visible in unverified_candidates rather than being ranked as novel.
            recommendations = [
                g for g in all_final
                if g.paper_grounded
                and g.novelty_status != "not checked"
                and g.literature_verified
                and g.finding_kind in (
                    "research_opportunity",
                    "partially_addressed_opportunity",
                )
            ]
            rec_ids = {g.gap_id for g in recommendations}
            unverified_cands = [g for g in all_final if g.gap_id not in rec_ids]
            stage_errors = [
                f"{e.agent}: {e.error[:140]}" for e in run_logger.entries if e.error
            ]
            # Deduplicate defended by gap_id (revision pass may append)
            unique_def_ids = {d.gap.gap_id for d in all_defended}
            unique_cand_ids = {g.gap_id for g in all_candidates}
            unique_rej_ids = {r.gap_id for r in all_rejected}
            unique_final_ids = {g.gap_id for g in all_final}
            resolved_ids = unique_final_ids | unique_rej_ids
            lost_to_errors = len(unique_cand_ids - resolved_ids)
            if lost_to_errors:
                stage_errors.append("Some candidates have no final decision.")
            accounting = ExecutionAccounting(
                candidates_generated=len(unique_cand_ids | unique_rej_ids),
                candidates_investigated=len(unique_def_ids | {r.gap_id for r in all_rejected if r.stage == "defender"}),
                candidates_verified=sum(g.literature_verified and g.novelty_status != "not checked" and g.defender_action != "not checked" for g in all_novelty),
                candidates_accepted=len(recommendations),
                candidates_rejected=len(all_rejected),
                candidates_unresolved=len(unverified_cands),
                candidates_lost_to_errors=lost_to_errors,
                stage_errors=stage_errors,
            )
            result = GapScholarResult(
                run_id=run_id,
                mode="live",
                paper_title=(reader_out.title if reader_out and reader_out.title else paper.title),
                paper_source=paper.source,
                num_pages=paper.num_pages,
                research_question=rq,
                summary=(reader_out.summary if reader_out else ""),
                disclaimer=AI_DISCLAIMER,
                reader=reader_out,
                lenses=accumulated.get("lenses", []),
                citation_scout=accumulated.get("citation_scout"),
                top_gaps=[g.model_copy(update={"rank": i}) for i, g in enumerate(recommendations, 1)],
                unverified_candidates=unverified_cands,
                rejected_gaps=all_rejected,
                accounting=accounting,
                routing_trace=accumulated.get("routing_trace", []),
                warnings=list(dict.fromkeys(accumulated.get("warnings", []))),
                total_tokens=run_logger.total_tokens,
                elapsed_ms=run_logger.elapsed_ms,
                model=model_summary,
                models_used=models_used,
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
    error = configuration_error(baseline=True)
    if error:
        raise HTTPException(status_code=503, detail=error)

    try:
        result = await run_in_threadpool(run_baseline, paper)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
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


# Register the built frontend last so API endpoints take precedence.
_dist = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if _dist.is_dir():
    app.mount("/", StaticFiles(directory=_dist, html=True), name="frontend")
