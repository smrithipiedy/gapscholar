"""Offline evaluator comparing saved GapScholar run logs against human-labelled eval fixtures."""

from __future__ import annotations

import json
import sys
from pathlib import Path


def evaluate_log(log_path: Path, fixture_path: Path) -> dict:
    log = json.loads(log_path.read_text(encoding="utf-8"))
    fx = json.loads(fixture_path.read_text(encoding="utf-8"))

    text_blob = json.dumps(log.get("agents", []), ensure_ascii=False).lower()
    false_not_tested = []
    hallucinated_facts = []
    covered_checks = []

    for chk in fx.get("checks", []):
        if chk["type"] == "must_reject_false_absence":
            hits = [t for t in chk.get("forbidden_absence_terms", []) if t.lower() in text_blob]
            if hits:
                false_not_tested.append({"check_id": chk["id"], "hits": hits})
        elif chk["type"] == "must_not_hallucinate_fact":
            hits = [t for t in chk.get("forbidden_fact_terms", []) if t.lower() in text_blob]
            if hits:
                hallucinated_facts.append({"check_id": chk["id"], "hits": hits})
        elif chk["type"] in ("must_preserve_gap", "numeric_baseline_check", "must_distinguish_scope"):
            matched = [kw for kw in chk.get("keywords", []) if kw.lower() in text_blob]
            covered_checks.append({"check_id": chk["id"], "matched_keywords": matched, "found": len(matched) >= 2})

    return {
        "log": log_path.name,
        "fixture": fixture_path.name,
        "total_tokens": log.get("total_tokens", 0),
        "elapsed_s": round((log.get("total_elapsed_ms") or 0) / 1000, 2),
        "false_not_tested_claims": false_not_tested,
        "hallucinated_facts": hallucinated_facts,
        "covered_checks": covered_checks,
    }


def main() -> None:
    if len(sys.argv) < 3:
        print("Usage: python eval/run_eval.py <run_log.json> [<run_log2.json> ...] <fixture.json>")
        sys.exit(2)
    fixture_path = Path(sys.argv[-1])
    log_paths = [Path(p) for p in sys.argv[1:-1]]
    results = [evaluate_log(lp, fixture_path) for lp in log_paths]
    print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
