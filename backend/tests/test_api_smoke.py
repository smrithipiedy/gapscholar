"""End-to-end smoke test for the FastAPI SSE endpoint using a real PyMuPDF-generated PDF."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pymupdf
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import main as main_mod
from app.graph import build_stub_graph


def _make_sample_pdf_bytes() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text(
        (72, 72),
        (
            "SparseAttn: Linear Attention for Long Documents\n\n"
            "We propose SparseAttn, reducing GPU memory by 40% on WikiText-103.\n"
            "A key limitation is that we only evaluate on English Wikipedia text."
        ),
    )
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_api_health_and_live_sse_stream():
    client = TestClient(main_mod.app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    body = r_health.json()
    assert body["status"] == "ok"
    assert isinstance(body["max_pdf_mb"], int) and body["max_pdf_mb"] > 0
    assert "model_state" in body

    fake_settings = MagicMock(

        active_provider="groq",
        active_model="openai/gpt-oss-120b",
        max_pdf_mb=50,
        max_pdf_bytes=50 * 1024 * 1024,
    )
    pdf_bytes = _make_sample_pdf_bytes()
    with (
        patch.object(main_mod, "configuration_error", return_value=None),
        patch.object(main_mod, "get_settings", return_value=fake_settings),
        patch.object(main_mod, "build_live_graph", side_effect=build_stub_graph),
    ):
        r = client.post(
            "/api/analyze",
            files={"file": ("sample.pdf", pdf_bytes, "application/pdf")},
        )

    assert r.status_code == 200
    assert "text/event-stream" in r.headers["content-type"]

    # Parse SSE frames
    events = []
    for frame in r.text.strip().split("\n\n"):
        ev_name = None
        ev_data = None
        for line in frame.splitlines():
            if line.startswith("event:"):
                ev_name = line[6:].strip()
            elif line.startswith("data:"):
                ev_data = json.loads(line[5:].strip())
        if ev_name and ev_data is not None:
            events.append((ev_name, ev_data))

    event_names = [e[0] for e in events]
    assert "start" in event_names
    assert "agent_update" in event_names
    assert "result" in event_names

    result_payload = next(data for name, data in events if name == "result")
    assert result_payload["mode"] == "live"
    assert len(result_payload["top_gaps"]) == 1
    assert {d["agent"] for n, d in events if n == "agent_update"} == {"reader", "critic", "defender", "novelty_checker"}
    assert "GapScholar Report" in result_payload["markdown_report"]

    run_id = result_payload["run_id"]
    r_log = client.get(f"/api/logs/{run_id}")
    assert r_log.status_code == 200
    assert len(r_log.json()["agents"]) >= 6

    r_md = client.get(f"/api/report/{run_id}.md")
    assert r_md.status_code == 200
    assert "attachment;" in r_md.headers["content-disposition"]


def test_api_rejects_non_pdf_upload():
    client = TestClient(main_mod.app)
    r = client.post(
        "/api/analyze",
        files={"file": ("fake.pdf", b"not a real pdf at all", "application/pdf")},
    )
    assert r.status_code == 400
    assert "pdf" in r.json()["detail"].lower()


def test_private_pilot(monkeypatch):
    client = TestClient(main_mod.app)
    monkeypatch.setenv("GAPSCHOLAR_PASSWORD", "test-only")
    assert client.get("/api/health").status_code == 200
    assert client.get("/api/logs/missing").status_code == 401
    assert client.get("/api/logs/missing", auth=("scholar", "test-only")).status_code == 404
