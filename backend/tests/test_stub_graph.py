"""Test the complete stub LangGraph pipeline end-to-end before implementing real agents."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.graph import build_stub_graph
from app.schemas import PaperPage, ParsedPaper
from app.services.logger import RunLogger, register_logger, unregister_logger
from app.services.pdf_loader import normalize_pdf_url, assert_public_url, PDFValidationError
from app.services.verifier import verify_quote_on_page, sanitize_novelty_label
import pytest


def _sample_paper() -> ParsedPaper:
    return ParsedPaper(
        title="Sample Paper on Efficient Sparse Attention",
        authors=["Alice Doe", "Bob Smith"],
        num_pages=2,
        source="sample.pdf",
        pages=[
            PaperPage(
                page=1,
                text=(
                    "We introduce SparseAttn, a linear-time attention mechanism for long documents. "
                    "Experiments on WikiText-103 show a 12% perplexity reduction over standard baselines."
                ),
            ),
            PaperPage(
                page=2,
                text=(
                    "A key limitation is that our evaluation focuses solely on English Wikipedia text "
                    "and does not test multilingual or code-generation benchmarks."
                ),
            ),
        ],
    )


def test_arxiv_url_normalization():
    assert normalize_pdf_url("https://arxiv.org/abs/2401.12345") == "https://arxiv.org/pdf/2401.12345"
    assert normalize_pdf_url("http://arxiv.org/abs/2401.12345v2") == "https://arxiv.org/pdf/2401.12345v2"
    assert normalize_pdf_url("https://arxiv.org/pdf/2401.12345.pdf") == "https://arxiv.org/pdf/2401.12345"
    with pytest.raises(PDFValidationError):
        normalize_pdf_url("file:///etc/passwd")
    with pytest.raises(PDFValidationError):
        assert_public_url("http://127.0.0.1:8000/secret.pdf")
    with pytest.raises(PDFValidationError):
        assert_public_url("http://192.168.1.1/paper.pdf")


def test_quote_verification_rules():
    paper = _sample_paper()
    ok, _ = verify_quote_on_page(paper, 1, "a 12% perplexity reduction over standard baselines")
    assert ok is True

    # Wrong page must fail
    ok_wrong, note = verify_quote_on_page(paper, 2, "a 12% perplexity reduction over standard baselines")
    assert ok_wrong is False
    assert "page 1" in note.lower()

    # Fabricated quote must fail
    ok_fake, _ = verify_quote_on_page(paper, 1, "our model achieves 99.9% accuracy on ImageNet")
    assert ok_fake is False

    # Novelty label sanitizer forbids "proven novel"
    assert sanitize_novelty_label("proven novel") == "not found in searched sources"
    assert sanitize_novelty_label("definitely novel") == "not found in searched sources"


def test_smart_paper_excerpt_keeps_intro_and_limitations():
    from app.services.pdf_loader import format_paper_with_pages

    pages = [
        PaperPage(page=1, text="Title and abstract. " + ("intro " * 300)),
        PaperPage(page=2, text="Method overview. " + ("method " * 300)),
        PaperPage(page=3, text="Filler appendix table. " + ("data " * 300)),
        PaperPage(page=4, text="References\n[1] Someone 2020. " + ("ref " * 300)),
        PaperPage(page=5, text="Conclusion and Limitations. Future work must test multilingual datasets. " + ("end " * 250)),
    ]
    big = ParsedPaper(title="Big", num_pages=5, pages=pages)
    excerpt = format_paper_with_pages(big, max_chars=5200)
    assert "[Page 1]" in excerpt
    assert "[Page 5]" in excerpt  # high-signal Limitations/Conclusion page prioritized!
    assert "omitted to fit token limit" in excerpt


def test_single_parent_and_four_specialists_with_revision():
    paper = _sample_paper()
    run_id = "test-stub-run"
    run_logger = RunLogger(run_id, metadata={"mode": "stub"})
    register_logger(run_logger)
    try:
        app = build_stub_graph()
        final_state = app.invoke({"run_id": run_id, "paper": paper})
    finally:
        unregister_logger(run_id)

    assert {r.supervisor for r in final_state["routing_trace"]} == {
        "orchestrator"
    }
    assert set(app.nodes) - {"__start__"} == {"orchestrator", "reader", "critic", "defender", "novelty_checker"}
    assert len(final_state["final_gaps"]) == 1
    eval_gap = next(g for g in final_state["final_gaps"] if g.gap_id == "review-g1")
    assert eval_gap.revision_count == 1
    assert "(revised)" in eval_gap.title

    # Every quote verified by code
    for gap in final_state["final_gaps"]:
        assert all(ev.verified for ev in gap.evidence)
        assert gap.novelty_status != "proven novel"

    # Log file written with all agent steps (including 2 defender passes & 2 critic runs)
    log_path = run_logger.path
    assert log_path.exists()
    data = json.loads(log_path.read_text(encoding="utf-8"))
    agent_names = [a["agent"] for a in data["agents"]]
    assert agent_names.count("critic") == 2  # discovery + revision
    assert agent_names.count("defender") == 2  # initial + after revision
    assert "reader" in agent_names
    assert set(agent_names) == {"orchestrator", "reader", "critic", "defender", "novelty_checker"}


def test_reader_preserves_long_page_and_late_evidence():
    from app.agents.reader import _reader_chunks
    paper = _sample_paper()
    paper.pages[0].text = "x" * 2000 + "late evidence"
    chunks = _reader_chunks(paper, 100)
    assert len(chunks) > 6 and all(len(chunk) <= 100 for chunk in chunks)
    assert "late evidence" in "".join(chunks)
    assert "".join(chunks).count("x") >= 2000
