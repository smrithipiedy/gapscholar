r"""Run the full GapScholar LangGraph skeleton using stub agents and print each step.

Usage:
    backend\.venv\Scripts\python.exe backend/run_stub_demo.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.graph import build_stub_graph
from app.schemas import PaperPage, ParsedPaper
from app.services.logger import RunLogger, register_logger, unregister_logger


def main() -> None:
    paper = ParsedPaper(
        title="Sample Paper on Sparse Attention",
        authors=["Alice Doe", "Bob Smith"],
        num_pages=2,
        source="sample.pdf",
        pages=[
            PaperPage(
                page=1,
                text=(
                    "1. Introduction\n"
                    "We introduce SparseAttn, a linear-time attention mechanism for long documents. "
                    "Experiments on WikiText-103 show a 12% perplexity reduction over standard baselines."
                ),
            ),
            PaperPage(
                page=2,
                text=(
                    "2. Limitations\n"
                    "Our evaluation focuses solely on English Wikipedia text and does not test "
                    "multilingual or code-generation benchmarks."
                ),
            ),
        ],
    )

    run_id = "cli-stub-demo"
    run_logger = RunLogger(run_id, metadata={"mode": "stub"})
    register_logger(run_logger)
    try:
        graph = build_stub_graph()
        print(f"Running GapScholar stub graph (run_id={run_id})...\n")
        for chunk in graph.stream({"run_id": run_id, "paper": paper}, stream_mode="updates"):
            for node_name, update in chunk.items():
                keys = list(update.keys()) if isinstance(update, dict) else []
                print(f"  [node] {node_name:16s} -> updated {keys}")
        print(f"\nDone! Log written to: {run_logger.path}")
    finally:
        unregister_logger(run_id)


if __name__ == "__main__":
    main()
