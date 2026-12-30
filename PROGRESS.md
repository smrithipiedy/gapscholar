# GapScholar Progress

## Completed Improvements

### Round 1 — Grounding, Limitations, Deduplication & Calibration
- Strengthened Defender to cross-check full/prioritized paper and Reader's verified facts digest (`contradiction_type`, 1-revision cap).
- Added `future_work` extraction to Reader and passed verified `limitations` / `future_work` to Critics (`origin`, `capability_type`).
- Added generalizable underlying-problem deduplication (`deduplicate_candidate_gaps`).
- Enhanced Novelty Checker (`direct overlap`, `partial overlap`, `likely solved`, `no match found`, `retrieval_coverage`, `literature_verified`, `unrelated_count`).
- Added deterministic Ranker novelty/confidence capping and DIAGPaper regression tests.

### Round 2 — Gap Classification, Evaluation Awareness & Distinct Dimensions
- Added `GapClassification` (`not_evaluated`, `partially_evaluated`, `methodological_limitation`, `already_addressed`, `unsupported`) and `partially_addresses`.
- Updated Critic/Defender prompts for cross-LLM vs. cross-benchmark vs. cross-domain distinction, ranking formula vs. upstream LLM variance, and overall vs. category-wise Rebuttal effectiveness.
- Added distinct evaluation dimension guards in deduplication and independent `evidence_score` calibration.

### Round 3 — Root-Cause Fix for Live Truncation Blindspot & Strict Action Matrix
- **Root Cause Found (`backend/logs/live-cd30cabfb7.json`)**:
  - Even after failing over from Groq → Gemini, `config.py` kept tiny Groq char limits (`9500` / `5000` / `7000`), leaving Reader with `0` limitations, Critics seeing ~page 1 only, and Defender missing Table 5 and model-level comparison tables.
- **Fixes Applied**:
  - Added `get_effective_max_chars()` in `backend/app/services/llm.py` so switching to Gemini unlocks full-paper budgets (42k chars Reader/Defender, 30k Critic) dynamically.
  - Boosted `table N`, `ablation`, `limitation`, `human eval`, `correlation`, `precision`, `recall`, `specificity`, `open-source`, `closed-source`, and `runtime` scoring in `backend/app/services/pdf_loader.py`.
  - Added deterministic full-paper evidence locator `find_relevant_paper_snippets()` in `backend/app/services/verifier.py`, passed to Defender for every gap so tables/ablations on ANY page are surfaced even when excerpts are truncated.
  - Added `ReaderOutput.experiments_and_ablations` (code-verified) and passed it to both Critics and Defender.
  - Added `contradictory_evidence` and `is_hypothesis` fields in `backend/app/schemas.py`.
  - Enforced the exact 5-class action matrix in `backend/app/agents/defender.py`: `already_addressed` → reject; `unsupported` → reject; `partially_evaluated` → rewrite once (`revision_count == 0`); `not_evaluated` / `methodological_limitation` → eligible.
  - Hard-blocked `already_addressed` and `unsupported` in `backend/app/agents/ranker.py` and capped `is_hypothesis=True` confidence below `high`.
  - Added `paper_length`, `model_scale`, `statistical_sig`, and `speculative_bias` dimensions to `_primary_eval_dimensions()`.
- **Tests (`backend/tests/test_regression_diagpaper.py`)**: `30 passed in 1.47s`.

### Round 4 — Zero-Candidate Root-Cause Fix, Accounting & Multi-Type Paper Support
- **Root Cause Found (`backend/logs/live-5fbff6ce38.json`, `https://arxiv.org/pdf/2601.13671`)**:
  - `Reader` (`5` verified quotes), `Planner` (`3` lenses), `Critics` (`3` accepted incl. 1 quote-fix revision), `Citation Scout` (`8` related, `6` citing), `Defender` (`3/3` survived), and `Novelty Checker` (`3/3` checked) all succeeded.
  - **`Ranker` failed** with Groq `HTTP 400 tool_use_failed`. Because `"tool_use_failed"` was missing from `_FALLBACK_ERROR_MARKERS` in `services/llm.py`, it did not fall back to Gemini.
  - `safe_ranker()` in `graph.py` caught the error and returned `final_gaps: []`, causing the UI to display `Top Gaps: 0 | Rejected: 0 | "No gaps survived verification."`.
  - Earlier diagnostic run `diag-2601-13671-136fa4.json` also caught an inverted `quote_supports_claim` rejection in `defender.py` (fixed).
- **Fixes Applied**:
  - Added `"tool_use_failed"`, `"failed_generation"`, and `"structured output parsing failed"` to `_FALLBACK_ERROR_MARKERS` in `backend/app/services/llm.py`.
  - Updated `safe_ranker()` in `backend/app/graph.py` to preserve surviving `novelty_gaps` as low-confidence unresolved cards with explicit failure notes instead of silently discarding them.
  - Added `ExecutionAccounting` (`candidates_generated`, `candidates_investigated`, `candidates_verified`, `candidates_accepted`, `candidates_rejected`, `candidates_unresolved`, `candidates_lost_to_errors`, `stage_errors`) in `schemas.py`, `main.py` (using `merge_gaps_by_id` and `merge_rejected_gaps` during SSE streaming), and `markdown_export.py`.
  - Updated `frontend/src/App.jsx` to show accounting counters, canonical novelty badges, and honest empty-state error messaging when a stage fails.
  - Explicitly enabled experimental, theoretical, conceptual, architectural, and survey paper support in `reader.py` and `critic.py`.
- **Verification**:
  - `pytest backend\tests -v`: **`35 passed in 15.92s`**.
  - `frontend` `npm run build`: **succeeded (`dist/assets/index-C0zS9OHb.js`, `2.31s`)**.
  - Live regression:
    - `2601.13671`: `49.1s`, `38,952` toks, `cand=2, def=2, nov=2, final=2, unv=1, rej=0` (`1` transient Critic `503`).
    - `1706.03762`: `63.6s`, `37,904` toks, `cand=2, def=2, nov=2, final=2, unv=2, rej=0` (`2` transient Critic `503`/`429`).
    - `2602.11607`: raised `ReaderFailedError` cleanly after all Reader retries/fallback hit transient Gemini `503` / Groq `429` (prior passing run `diag-2602-11607-89bbc7.json`: `cand=3, def=3, nov=3, final=3, unv=3, rej=0`).

## Remaining Limitations
- Semantic Scholar unauthenticated endpoints frequently return HTTP 429; GapScholar fast-fails to OpenAlex + arXiv via circuit breaker, which can yield `retrieval_coverage="limited"` and cap novelty scores.
- Complex multi-column PDF table layouts extracted via PyMuPDF plain text can occasionally split headers from numeric cells; adding structured table extraction (`page.find_tables()`) would further improve precision.
