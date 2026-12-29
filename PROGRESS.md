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

### Round 3 — Root-Cause Fix for Live Truncation Blindspot & LangChain Upgrades
- Fixed truncation blindspot with `get_effective_max_chars()` and boosted table/ablation/limitation page scoring in `pdf_loader.py`.
- Added `find_relevant_paper_snippets()` in `verifier.py` and `ReaderOutput.experiments_and_ablations`.
- Added `merge_gaps_by_id` reducer, `MemorySaver` checkpointer, `RetryPolicy`, `export_graph_mermaid()`, `@tool` wrappers (`tools.py`), `GapScholarCallbackHandler` middleware (`callbacks.py`), and optional OpenRouter provider (`llm.py`).
- Added section detection (`detect_sections`), chunked Reader pass, and CLI stub demo (`run_stub_demo.py`).

### Round 4 — Evidence-Driven Scientific Review & Anti-False-Negative Overhaul
- **Root Cause Found (`backend/logs/live-03e2300c5e.json` — SWE-agent run)**:
  - Defender rejected **6/6** valid SWE-agent candidates as `[already_addressed]` using vague excuses ("implicitly covered by SWE-bench", "standard evaluation harness", "paper discusses ACI design"), yielding `top_gaps: 0` with no zero-gap recovery and no Experimental Coverage Matrix.
- **Changes Made**:
  - `schemas.py`: Added `ExperimentCoverageEntry`, `ReaderOutput.experimental_matrix` / `research_problem` / `assumptions` / `baselines` / `conclusions`, `OutputCategory` (`research_gap`, `improvement_opportunity`, `research_hypothesis`), `reformulated_question`, and expanded `GapClassification` (`addressed`, `partially_addressed`, `related_but_not_evaluated`, `scope_mismatch`, retaining backwards-compatible aliases).
  - `reader.py`: Builds structured research profile and Experimental Coverage Matrix (recording what each experiment establishes vs. does NOT establish) and merges matrix rows across section chunks.
  - `planner.py`: Selects 3 distinct lenses grounded in what the experimental coverage matrix establishes vs. leaves untested.
  - `critic.py`: Uses the Experimental Coverage Matrix and classifies `output_type` (`research_gap` / `improvement_opportunity` / `research_hypothesis`).
  - `defender.py`: Anti-false-negative rules forbidding vague "implicitly covered" rejections; requires verified `defense_quote` / `partially_addresses` evidence to mark `addressed` on pass 0 (otherwise downgrades to `partially_addressed` reformulation); preserves `related_but_not_evaluated`; adds **zero-gap recovery** revisiting up to 2 pass-0 candidates rejected without verified contradictory quotes.
  - `novelty_checker.py`: Uses exact non-overclaiming phrasing (`"No directly matching work was found in the sources searched."`, `"Related work addresses part of this question."`, `"The distinction from existing work requires further verification."`).
  - `ranker.py`: Hard-blocks `addressed`, `already_addressed`, `unsupported`, and `scope_mismatch`; preserves `output_type`.
  - `verifier.py`: Added `trajectory_length`, `repo_structure`, `task_complexity`, and `harness_validity` to `_primary_eval_dimensions()`.
  - `frontend/src/App.jsx`: Displays `Research Gap` / `Improvement` / `Hypothesis` badge on each card.
  - `backend/tests/test_regression_swe_agent.py`: Added SWE-agent regression tests covering Experimental Coverage Matrix, `partially_addressed` reformulation, `related_but_not_evaluated` preservation, vague implicit-rejection downgrade, zero-gap recovery, distinct question separation, `output_type` preservation, and non-overclaiming novelty phrasing.

## Known Limitations
- Complex multi-column PDF tables extracted as plain text via PyMuPDF can occasionally split headers from numeric cells.
- On Groq's 8,000 TPM free tier, long papers rely on chunking and automatic fallback to Gemini / OpenRouter when configured.
- The uploaded SWE-agent PDF was not persisted inside the repo (only its run log `live-03e2300c5e.json` was available), so regression tests use deterministic synthetic fixtures modeled on the actual SWE-agent run rather than re-reading the binary PDF.
