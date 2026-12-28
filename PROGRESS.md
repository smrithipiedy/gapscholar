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

## Remaining Limitations
- Semantic Scholar unauthenticated endpoints frequently return HTTP 429; GapScholar fast-fails to OpenAlex + arXiv via circuit breaker, which can yield `retrieval_coverage="limited"` and cap novelty scores.
- Complex multi-column PDF table layouts extracted via PyMuPDF plain text can occasionally split headers from numeric cells; adding structured table extraction (`page.find_tables()`) would further improve precision.
