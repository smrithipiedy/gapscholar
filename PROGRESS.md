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

## Numbered Improvements

### 1. Code/Test Fixes, Per-Provider Rate Limiting & Crash Prevention (`AUDIT.md`)
- **Broken code fixed** (`backend/app/services/citation_apis.py`):
  - Defined missing `_GLOBAL_RATE_LIMITER = _GlobalRateLimiter()` before `_PROVIDER_API_LIMITERS`.
  - Fixed stray indentation on `params = {` inside `search_semantic_scholar`.
  - Removed 4 duplicate `fetch_s2_references` definitions (1 remains).
- **Offline test isolation & test fixes**:
  - `backend/tests/conftest.py`: Added autouse `_block_network_calls` fixture blocking all non-loopback `socket.socket.connect` calls (allowing loopback for Windows `ProactorEventLoop` / FastAPI `TestClient`) and blocking `httpx.Client.send` & `httpx.AsyncClient.send`.
  - Fixed `test_citation_rate_limit.py` (patched `_wait_for_api_provider`), `test_llm_fallback.py` (added `provider=""`, numeric RPM/TPM/`llm_max_output_tokens`, and `test_fit_variables_trims_gemini_prompt_for_groq_8k_tpm`), and switched Defender mocks in `test_agents.py`, `test_regression_diagpaper.py`, and `test_regression_swe_agent.py` to `AsyncMock` on `defender.ainvoke_structured`.
- **Dynamic prompt budgeting & sliding-window RPM/TPM limiters** (`config.py`, `llm.py`, `logger.py`):
  - Added configurable limits: Gemini (`15 RPM` / `250,000 TPM`), Groq (`30 RPM` / `8,000 TPM`), OpenRouter (`20 RPM` / `100,000 TPM`), and `llm_max_output_tokens=1800`.
  - Recalculates `system + input + max_output_tokens <= provider_tpm` on every attempt **including fallbacks** (`_fit_variables_to_provider`) to prevent HTTP `413` errors on Gemini → Groq fallback.
  - Passed `max_tokens` / `max_output_tokens` to all LLM clients and logged `prompt_tokens`, `completion_tokens`, and `total_tokens` in `RunLogger.log_call()`.
- **Passage-scoped Defender & per-gap error resilience** (`defender.py`, `novelty_checker.py`):
  - Scoped each concurrent Defender call to only gap-relevant passages via `find_relevant_paper_snippets()` across all pages including tables/ablations/limitations (~2.6k–3.4k tokens/gap).
  - Wrapped per-gap calls in `try/except` so a single failure continues the run (failed Novelty Checker gaps marked `"not checked"`).
  - Fixed duplicate `gap_id` kwarg on `DefenderBatchItem` / `NoveltyBatchItem`.
- **Verification**:
  - `pytest backend/tests -v`: `46 passed in 2.27s` (with network calls blocked).
  - Live run `complete-2602-11607` (`https://arxiv.org/pdf/2602.11607`): exited `0`, `errors: None`, `274.02s`, `83,783` tokens, `24` LLM calls, **0 HTTP 413/429 crashes** (revision Critics waited safely on Groq's `8,000 TPM` sliding window because `route_after_defender()` did not yet spread `preferred_provider`).

### 2. Universal Research Paper URL Ingestion System
- **New service** (`backend/app/services/paper_ingestion.py`):
  1. **Publisher / library identification:** `identify_publisher()` recognizes 30+ publishers, preprint servers, and libraries (arXiv, PubMed Central, PubMed, Europe PMC, bioRxiv, medRxiv, ACL Anthology, OpenReview, PMLR, Nature, Springer, Elsevier/ScienceDirect, IEEE Xplore, ACM Digital Library, Wiley, Taylor & Francis, Oxford Academic, Cambridge Core, SAGE, PLOS, Frontiers, MDPI, Cell Press, Science, PNAS, JSTOR, SSRN, Zenodo, HAL, Semantic Scholar, OpenAlex, DOI Resolver, Direct PDF).
  2. **DOI & metadata extraction:** Extracts normalized DOIs, arXiv IDs, PMCIDs, PMIDs, titles, authors, year, venue, and declared XML/HTML/PDF links from URLs, Highwire/Dublin Core `<meta>` tags, and JSON-LD.
  3. **Full-text XML / HTML parsing:** `parse_jats_xml()` (fixed `given-names surname` author ordering) and `parse_fulltext_html()` (rejects paywall/login/bot-challenge pages; requires substantial multi-section body text) paginate content into `[Page N]` `ParsedPaper` objects for unchanged quote verification.
  4. **Authorized open-access lookup:** `find_open_access_candidates()` checks Europe PMC, arXiv, OpenAlex, Semantic Scholar (`openAccessPdf`), and Unpaywall (only when `OPENALEX_EMAIL` is configured).
  5. **Accessible PDF fallback:** Uses existing `verify_pdf_bytes()` and `parse_pdf_bytes()` for direct PDFs, arXiv `/abs/` → `/pdf/`, `citation_pdf_url` metadata links, and discovered OA PDFs.
  6. **Restricted-paper handling:** Raises `RestrictedPaperError` on paywalls, `401`/`403`/`451`, or CAPTCHA/bot gates when no authorized OA version exists — never bypassing them — asking the user to upload a copy they are authorized to use.
- **Schema, API & frontend integration**:
  - `backend/app/schemas.py`: Added optional `PaperIngestionInfo` on `ParsedPaper`.
  - `backend/app/main.py`: `_load_paper()` uses `ingest_paper_from_url()`, returns HTTP `403` for `RestrictedPaperError`, and emits `ingestion` metadata in the SSE `start` event.
  - `frontend/src/App.jsx`: Updated URL input label/placeholder/hint and logs publisher, DOI, `source_type`, and OA source in the live activity log.
- **Tests & verification**:
  - Added `backend/tests/test_paper_ingestion.py` (26 offline unit tests covering all 6 steps, paywall/bot-gate refusal, SSRF protection, and HTTP `403` API response).
  - `pytest backend/tests -v`: **`72 passed in 1.77s`** (network calls blocked).
  - `npm --prefix frontend run build`: **`✓ built in 816ms`**.

### 3. Fix Research Quality
- **Novelty Checker** (`backend/app/agents/novelty_checker.py`):
  - Always runs **2 distinct targeted searches for EVERY gap**, even when the Citation Scout pool is large, with per-run query caching and deduplication.
  - Sends useful abstract lengths (`800` chars instead of `200`).
  - Rejects both `"direct overlap"` and `"likely solved"`.
- **Citation Scout after Planner + lens-guided search** (`backend/app/graph.py`, `backend/app/agents/citation_scout.py`):
  - Reordered graph to `Reader → Planner → Citation Scout → dispatch_critics → Critics (×3 parallel)` so Citation Scout searches using the paper title AND each Planner lens.
  - Also spreads revision Critics across healthy LLM providers in `route_after_defender()`.
  - **Always keeps compared baselines from references** (`_matches_compared_baseline()` checks `reader.baselines` against reference titles/abstracts).
  - Improved relevance filtering beyond raw keyword overlap using weighted unigram overlap + bigram phrase overlap + title bonus.
- **Critics & Planner context** (`backend/app/agents/critic.py`, `backend/app/agents/planner.py`):
  - Gives Critics short abstracts (`260` chars) of related/reference/citing papers.
  - Includes `research_problem`, `assumptions`, `baselines`, `experiments_and_ablations`, `experimental_matrix`, `future_work`, and `conclusions` in Planner's input digest.
- **Zero-gap recovery removed & generalized prompts** (`backend/app/agents/defender.py`, `backend/app/agents/critic.py`):
  - Removed zero-gap recovery block completely from Defender; returning zero gaps is allowed.
  - Replaced test-paper-specific wording in Critic rules 8–9 and Defender rule 2 with general scientific-review instructions.

### 4. Make Parallel Work Visible
- **Off-event-loop execution & accurate `start`/`done`/`failed` events** (`backend/app/main.py`, `backend/app/services/logger.py`, `backend/app/graph.py`):
  - Runs both `/api/runs` and `/api/analyze` off the FastAPI event loop via background threads (`asyncio.Queue` for `/api/analyze`).
  - Added `RunLogger.event_sink` + `emit_run_event()` and `_make_event_node_wrapper()` so every LangGraph node emits real `running`, `done`, and `failed` SSE events (including `critic_index`, `lens_id`, `lens_name`, and `is_revision`).
  - Defender and Novelty Checker emit live per-gap `agent_progress` events (`completed/total`, `gap_id`, `status`).
  - Defender's `running` event is emitted strictly when the Defender node starts (after all Critics finish).
  - `build_live_graph()` and `build_stub_graph()` accept optional `node_wrapper`.
- **Frontend refresh recovery & parallel chips** (`frontend/src/App.jsx`):
  - Switched `handleAnalyze()` to `POST /api/runs` + `GET /api/runs/{id}/events` with `sessionStorage` recovery on page refresh via `GET /api/runs/{id}`.
  - Displays 3 separate Critic chips (`4a. Critic 1`, `4b. Critic 2`, `4c. Critic 3`) labeled with their Planner lens names.
  - Displays per-gap progress for Defender and Novelty Checker, keeping Defender `Waiting...` until all Critics complete.
- **Tests & verification**:
  - Added `backend/tests/test_research_quality.py` (6 tests covering Planner digest, lens-guided Citation Scout + baseline preservation, Critic abstracts, Novelty 2-search + 800-char abstracts + `direct overlap` rejection, zero-gap allowance, and SSE ordering where Defender waits for Critics).
  - `pytest backend/tests -v`: **`78 passed in 2.47s`** (network calls blocked).
  - `npm --prefix frontend run build`: **`✓ built in 477ms`**.

### 5. Verify and Document
- **Per-call logging verified**: Both LLM calls (`llm.py`) and academic API calls (`citation_apis.py`) record `provider`, `model`, `prompt_tokens`, `completion_tokens`, `total_tokens`, `rate_limit_wait_ms`, `elapsed_ms`, `retries`, `cache_hit`, and `error` in `backend/logs/<run_id>.json`.
- **Timeout bug caught & fixed during live verification** (`backend/app/services/citation_apis.py`):
  - `search_arxiv()` previously used default `max_retries=3, timeout=15.0` (~60s/query), stalling `citation_scout` for `161.45s`. Tightened to `max_retries=1, timeout=8.0`, reducing `citation_scout` to `32.26s` (5× faster).
- **3 real end-to-end paper runs** (executed with `LLM_PROVIDER=gemini` override; `.env` left untouched):
  - `verify-2602-11607` (*Scene-Aware Memory Discrimination*, 18p): `578.58s` | `101,702` tok | `630.56s` cumulative wait | `59` calls (`14` failed/retried: S2 `429`, arXiv timeouts, Gemini `504` → Groq revision queueing) | **5 kept, 2 rejected** (`defender: 2`) | **10/10 links OK**.
  - `verify-2601-07611` (*DIAGPaper*, 11p): `212.58s` | `58,870` tok | `12.23s` cumulative wait | `40` calls (`7` failed/retried: arXiv timeouts, Groq TPD `429` → Gemini fallback) | **3 kept, 2 rejected** (`quote_verification: 1, defender: 1`) | **19/19 links OK**.
  - `verify-2405-15793` (*SWE-agent*, 118p): `256.30s` | `75,843` tok | `8.84s` cumulative wait | `39` calls (`5` failed/retried: arXiv timeouts, S2 `429` → OpenAlex fallback) | **2 kept, 6 rejected** (`quote_verification: 1, defender: 5`) | **19/20 links OK** (`https://doi.org/10.52202/087202-0699` returned HTTP `403`).
- **README updated** (`README.md`) to match the actual codebase: universal URL ingestion, `Reader → Planner → Citation Scout → Critics (×3) → Defender → Novelty Checker → Ranker`, per-provider RPM/TPM limiters, `/api/runs` + SSE + refresh recovery, `78` offline tests, and honest known limitations.
- **Post-fix verification**: `pytest backend/tests -q` → **`78 passed in 2.20s`**.

### 6. Accuracy & Verification Pipeline (Steps 1–6 + `eval/`)
- **Step 1 — Evidence Index & Table Extraction** (`backend/app/services/evidence_index.py`, `backend/app/services/pdf_loader.py`, `backend/app/schemas.py`):
  - Added PyMuPDF `find_tables()` extraction (flagging unparseable tables), figure/table caption extraction, and appendix page detection in `parse_pdf_bytes()`.
  - Added `EvidenceIndex` (experiment ledger, linked author claims, numeric baseline checks, `dataset_language`, `data_public`, `code_public` defaulting to `"not stated"`), built automatically in `reader.py`.
  - Added `compute_majority_baselines()` in pure Python to recompute trivial majority-class accuracy from binary counts (fixed regex to avoid matching decimal accuracy values) with explicit stated assumptions.
- **Steps 2–4 — Typed Claims & Independent Claim Verifier** (`backend/app/agents/claim_verifier.py`):
  - Added `TypedClaim` (`paper_fact`, `absence`, `inference`), `SupportVerdict` (`yes`, `partly`, `no`, `not_checked`), and `VerificationStatus` (`verified_in_paper`, `needs_human_check`, `rejected`).
  - `verify_gap_claims()` checks existence in code, calls an independent verifier **without the critic's reasoning** (preferring a different provider/model), searches the full paper with multiple phrasings + experiment ledger for absence claims, attaches recomputed numeric checks, and marks failures `not_checked` (never passing).
- **Steps 5–6 — Abstract-only Prior Work & Pure-Code Decision** (`backend/app/agents/novelty_checker.py`, `backend/app/agents/ranker.py`, `backend/app/services/verifier.py`):
  - Supports `"already solved"`, `"partly covered"`, `"none found in searched sources"`, and `"not checked"` labels; verifies `overlap_evidence_sentence` against the closest paper's abstract; always sets `check_scope="abstract_only"`.
  - Added `decide_gap_status()` (pure code — model scores never change a status) keeping `verification_status` and `novelty_status` strictly separate.
- **`quick` vs. `verified` mode + API/UI** (`backend/app/main.py`, `frontend/src/App.jsx`):
  - Added `run_mode` (`verified` default, `quick` unverified candidates) to `/api/runs`, `/api/analyze`, and the frontend selector.
  - Displays separate **Paper** (`Verified in paper` / `Needs human check` / `Rejected`) and **Novelty** (`abstract-only`) badges on every gap card.
- **Evaluation Harness (`eval/`)**:
  - Added `eval/arxiv_2602_11607.json`, `eval/run_eval.py`, and `eval/README.md` (kept strictly out of all runtime prompts/code).
  - Running `eval/run_eval.py` against saved `verify-2602-11607.json` reported `0` false "not tested" claims and `0` hallucinated facts; `iid_10k_majority_baseline` not yet covered in that pre-update log.
- **Verification**:
  - `backend/tests/test_accuracy_verification.py`: **`5 passed in 0.60s`** (total suite **`83` tests passing** offline).
  - `npm --prefix frontend run build`: **`✓ built in 1.28s`**.

### 7. Restructured 7-Node LangGraph Workflow (`graph_v2.py`)
- Built the exact 7-stage LangGraph workflow (`backend/app/schemas_v2.py`, `backend/app/graph_v2.py`):
  1. **Reader** (`reader.py`): whole paper including tables, captions, footnotes, and appendix.
  2. **Auditor** (`auditor.py`): claim-to-experiment table marking `supported`, `partly_supported`, or `unsupported` + hedged statements, single-run notes, and confounded changes.
  3. **Gap Hunter** (`gap_hunter.py`): up to 8 testable ideas with verbatim quotes & page numbers.
  4. **Prior-Work Investigators** (`investigator.py`, parallel via LangGraph `Send`, one per idea): tool-using search → read abstracts → refine query loop (max 4 searches each). Failed or empty searches are strictly marked `not checked` (never `open in searched sources`).
  5. **Verifier** (`v2_verifier.py`): deterministic existence check + support check (drops non-supporting quotes and `already answered` ideas with reasons).
  6. **Feasibility Judge** (`feasibility_judge.py`): who cares, data & compute needed, smallest useful experiment, and explicit cost arithmetic.
  7. **Advisor** (`advisor.py`): final Markdown + structured report (`Honest Verdict`, `| Idea | Status | Verdict |`, evidence/links, dropped ideas, search queries, `What I'd Do`, unverified memory notes).
- **Zero-hardcoding rules enforced**: status validator forbids `"novel"`/`"proven"`, zero good gaps routes straight to Advisor, failed searches never appear as open.
- **Verification**:
  - `backend/tests/test_graph_v2.py`: **`4 passed in 1.77s`** (offline).
  - Live tests (`run_v2_live.py`, `LLM_PROVIDER=gemini`):
    - `v2-2602-11607`: Completed end-to-end (`141.27s`, `13,124` tokens, `3` verified Auditor rows, valid 0-gap Advisor report generated).
    - `v2-1706-03762`: Failed cleanly at Reader because all 3 configured providers failed simultaneously (`gemini` `504 DEADLINE_EXCEEDED`, `openrouter` structured-output parse failure, `groq` daily TPD `429`).

### 8. Dual-Model Routing, Client Caching & Concurrency Optimization
- **Compatibility verified**: `langchain_groq 1.2.1` + `groq 1.7.0` both support `reasoning_effort` and `reasoning_format` directly on `ChatGroq`.
- **Configurable settings added** (`backend/app/config.py`, `.env.example`):
  - `PRIMARY_MODEL=openai/gpt-oss-120b`, `FAST_MODEL=qwen/qwen3.8-27b`
  - `PRIMARY_REASONING_EFFORT=high`, `FAST_REASONING_EFFORT=default`
  - `MAX_PARALLEL_INVESTIGATORS=2`, `MAX_AGENT_RETRIES=2`
- **Centralized model factory** (`backend/app/services/model_factory.py`):
  - Reuses cached `ChatGroq` client instances by `(model, reasoning_effort, temperature, max_tokens)`.
  - Passes `reasoning_effort="high"` to primary roles (`auditor`, `verifier`, `advisor`) and omits it cleanly for `"default"` fast roles (`reader`, `gap_hunter`, `investigator`, `feasibility_judge`).
  - Records `agent_role`, `model_tier`, `reasoning_effort`, and `fallback_reason` in telemetry and JSON call logs.
  - Critical stages (`auditor`, `verifier`, `advisor`) do NOT silently downgrade to `FAST_MODEL`; they fall back to Gemini if configured or fail cleanly.
- **Bug fixes & concurrency guard**:
  - `backend/app/graph_v2.py`: Capped concurrent parallel `Send` Investigator workers with `threading.BoundedSemaphore(MAX_PARALLEL_INVESTIGATORS)` (default `2`).
  - `backend/app/agents/advisor.py`: Fixed zero-gap fallback hallucination — returns a deterministic non-LLM report when `kept_ideas == []` and passes `reader_output.summary` into `ADVISOR_PROMPT`.
  - `backend/app/services/llm.py`: Fixed fallback order to `("gemini", "groq", "openrouter")`, clamped Gemini min timeout to `10.0s`, removed duplicate OpenRouter retry when a fallback exists, and raised `overall_deadline_seconds` to `120.0s`.
- **Verification**:
  - Added `backend/tests/test_model_factory.py` (role routing, `reasoning_effort`, client caching, `MAX_PARALLEL_INVESTIGATORS=2`, deterministic zero-gap Advisor).
  - Updated `backend/tests/test_graph_v2.py` to mock `invoke_for_agent`.
  - `backend\.venv\Scripts\python.exe -m pytest backend/tests -q`: **`91 passed in 9.05s`** (offline, network calls blocked).

### 9. Full Application Recovery Audit
- **Verified locally (working):**
  - Backend imports cleanly (`app.main`, all 9 `/api/*` routes).
  - Frontend builds cleanly (`npm --prefix frontend run build` → `548ms`).
  - All **`92` offline unit tests pass** (`12.56s`, network calls blocked).
- **Root causes identified & fixed:**
  1. `schemas.py`: Added `_coerce_page_int` / `_coerce_str` validators on `QuotedFact`, `ExperimentCoverageEntry`, `ReaderOutput`, `EvidenceItem`, and `DefenderLLMResult` to handle Groq `json_mode` variations (`"[Page 2]"`, dict lists, missing `summary`/`text`).
  2. `reader.py`: Added explicit compact JSON key skeleton inside `READER_PROMPT` for Groq `json_mode`.
  3. `llm.py`: `_parse_structured_output()` now recovers JSON from `raw.tool_calls` and `raw.content` (plain or fenced ````json````), clamped Gemini min timeout to `10.0s`, fixed fallback order to `("gemini", "groq", "openrouter")`, switched Groq to `method="json_mode"`, and split Groq rate limiters per model (`groq:<model>`).
  4. `model_factory.py`: Removed double retry loop and prevented immediate Groq → Gemini → Groq bounce.
  5. `citation_scout.py` / `novelty_checker.py`: Disabled slow `include_arxiv=True` in parallel search workers so OpenAlex/S2 respond cleanly without hanging.
- **External API availability (verified live with 5-token probe + live Reader check):**
  - **Groq `/models` (HTTP 200):** `openai/gpt-oss-120b`, `qwen/qwen3.8-27b`, `openai/gpt-oss-20b`, `openai/gpt-oss-safeguard-20b` all respond HTTP 200 on tiny pings; however, `openai/gpt-oss-120b` is currently hitting its org-level **`429` daily/TPM rate limit** on full `ReaderOutput` calls.
  - **Gemini:** `gemini-helium` times out / returns empty JSON / `503`; `gemini-2.5-flash` and `gemini-2.0-flash` return HTTP `404` (deprecated for new users).
  - **OpenRouter:** `nvidia/nemotron-3.5-lightning:free` returns empty `raw=''` after `49–162s` on `ReaderOutput`.
- **Remaining blocker for live end-to-end runs:** All three configured primary/fallback external free-tier endpoints are simultaneously quota-limited or degraded right now; once Groq's quota resets (or a healthy Gemini model ID is set in `.env`), the full pipeline is ready to execute cleanly.

### 10. Hierarchical 2-Parent → 7-Child LangGraph Orchestration
- Added `backend/app/orchestration.py` restructuring live execution from a flat peer graph into two explicit LangGraph parent subgraphs with deterministic routing (zero extra LLM tokens for supervisor chatter):
  - **Parent 1 (`discovery_parent`)**: `reader` (`openai/gpt-oss-120b`) → `planner` (`openai/gpt-oss-20b`) → `citation_scout` (APIs) → `critic` ×3 parallel via `Send` (`openai/gpt-oss-20b`).
  - **Parent 2 (`verification_parent`)**: `defender` (`openai/gpt-oss-120b`, `high`, bounded 1-time revision loop) → `novelty_checker` (`openai/gpt-oss-20b`) → `ranker` (`openai/gpt-oss-120b`, `high`).
- Emits `parent_update` SSE events (`running`/`done`) with child ownership lists and provides `export_hierarchical_mermaid()`.
- Updated `build_live_graph()` in `backend/app/graph.py` to delegate to `build_hierarchical_graph()`.
- Added `backend/tests/test_orchestration.py` (`2 passed in 0.70s`).

## Known Limitations
- Complex multi-column PDF tables extracted as plain text via PyMuPDF can occasionally split headers from numeric cells.
- On Groq's 8,000 TPM free tier, long papers rely on chunking and automatic fallback to Gemini / OpenRouter when configured.
- The uploaded SWE-agent PDF was not persisted inside the repo (only its run log `live-03e2300c5e.json` was available), so regression tests use deterministic synthetic fixtures modeled on the actual SWE-agent run rather than re-reading the binary PDF.
