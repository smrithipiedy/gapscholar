# GapScholar

**One research paper in, ranked and code-verified research gaps out.**

GapScholar is a multi-agent LangGraph + LangChain + FastAPI + React system that accepts a research PDF upload or research paper URL (DOI, publisher landing page, arXiv, PMC, OpenReview, ACL Anthology, direct PDF), extracts structured research profiles and experimental coverage matrices, searches academic citation APIs, verifies every quote and citation deterministically in Python, checks novelty with targeted searches without overclaiming, and ranks the top 5 surviving gaps.

## Architecture

```mermaid
flowchart LR
    U["PDF Upload / Research Paper URL"] --> ING["Universal Ingestion (Publisher, DOI, HTML/XML, OA, PyMuPDF)"]
    ING --> R["1. Reader (chunked)"]
    R --> PL["2. Planner (3 lenses + matrix)"]
    PL --> CS["3. Citation Scout (lens search + baseline refs)"]
    CS --> DC["dispatch_critics"]
    DC --> C1["4a. Critic 1 (Send)"]
    DC --> C2["4b. Critic 2 (Send)"]
    DC --> C3["4c. Critic 3 (Send)"]
    C1 --> D["5. Defender (concurrent, passage-scoped)"]
    C2 --> D
    C3 --> D
    D -- "revise once (Send)" --> C1
    D --> N["6. Novelty Checker (2 searches/gap, cached)"]
    N --> RK["7. Ranker (dedup + calibrate + top 5)"]
    RK --> OUT["UI (/api/runs + SSE) + Markdown + JSON Log"]
```

- **Universal URL Ingestion** (`backend/app/services/paper_ingestion.py`):
  1. Identifies the publisher or research library (30+ sources including arXiv, PMC, PubMed, Europe PMC, bioRxiv, ACL Anthology, OpenReview, PMLR, Nature, Springer, Elsevier/ScienceDirect, IEEE Xplore, ACM, Wiley, DOI Resolver).
  2. Extracts DOI, arXiv ID, PMCID, PMID, and metadata from URLs, `<meta>` tags, and JSON-LD.
  3. Parses open full-text JATS XML or semantic HTML into `[Page N]` paginated `ParsedPaper` objects.
  4. Falls back to authorized open-access repositories (Europe PMC, arXiv, OpenAlex, Semantic Scholar `openAccessPdf`, optional Unpaywall when `OPENALEX_EMAIL` is set).
  5. Processes accessible PDFs via PyMuPDF (`backend/app/services/pdf_loader.py`).
  6. Returns HTTP `403` asking the user to upload an authorized copy if the paper is restricted, paywalled, or gated by CAPTCHA/bot verification.
- **Reader** (`backend/app/agents/reader.py`): Extracts research problem, assumptions, baselines, claims, method, datasets, metrics, `experiments_and_ablations`, `experimental_matrix`, `limitations`, `future_work`, and conclusions with code-verified quotes and page numbers.
- **Planner** (`backend/app/agents/planner.py`): Designs 3 distinct review lenses grounded in the paper's experiments, experimental coverage matrix, baselines, limitations, and future work.
- **Citation Scout** (`backend/app/agents/citation_scout.py`): Runs after Planner, searches using the paper title and each lens (Semantic Scholar with 429 cooldown circuit breaker → OpenAlex fallback → arXiv), excludes the input paper, fetches references/citing papers, always keeps reference papers matching compared baselines, filters relevance via unigram + bigram + title scoring, and logs keep/drop decisions in `filtering_log`.
- **Critics** (`backend/app/agents/critic.py`): 3 parallel workers spawned via LangGraph `Send` (round-robin across healthy providers). Receives short abstracts (`260` chars) of external papers, outputs `output_type` (`research_gap`, `improvement_opportunity`, `research_hypothesis`), and runs deterministic quote verification with 1 repair retry.
- **Defender** (`backend/app/agents/defender.py`): Runs concurrently (configurable `CONCURRENCY_LIMIT=3`) with **passage-scoped context** searched across all pages (including tables, ablations, and limitations). Classifies gaps as `addressed`/`already_addressed`, `partially_addressed`/`partially_evaluated`, `related_but_not_evaluated`, `not_evaluated`, `methodological_limitation`, `unsupported`, or `scope_mismatch`. Sends `partially_addressed` gaps back for **one** revision max. Returning zero gaps is allowed.
- **Novelty Checker** (`backend/app/agents/novelty_checker.py`): Runs **2 distinct targeted searches per gap** (cached and deduplicated per run), sends `800`-char abstracts, labels `no match found`, `partial overlap`, `direct overlap`, `likely solved`, or `not checked` (never `proven novel`), and rejects both `direct overlap` and `likely solved`.
- **Ranker** (`backend/app/agents/ranker.py`): Hard-blocks `addressed`/`already_addressed`/`unsupported`/`scope_mismatch`, deduplicates by underlying research problem (keeping distinct dimensions separate), independently calibrates `evidence_score`, `novelty_score`, and `confidence`, computes `0.40*evidence + 0.35*novelty + 0.25*feasibility`, and returns up to top 5 gaps.
- **Single-Prompt Baseline** (`backend/app/agents/baseline.py`): Runs one prompt on the same paper for side-by-side comparison in the UI and JSON logs.

## API Endpoints

- `GET /api/health` — Backend status, active provider/model/state, PDF size limit.
- `POST /api/runs` — Start a background run (`file` or `url`, `mode=full|baseline`, optional `cutoff_date`).
- `GET /api/runs/{run_id}` — Recover run state, events, and results (used on page refresh).
- `GET /api/runs/{run_id}/events` — Replay recorded events and stream live SSE updates (`start`, `lenses`, `agent_update`, `agent_progress`, `result`, `error`).
- `GET /api/runs/{run_id}/report.md` — Downloadable Markdown report.
- `POST /api/analyze` — Direct SSE endpoint (runs off the FastAPI event loop via background thread + queue).
- `POST /api/baseline` — Single-prompt baseline endpoint.
- `GET /api/logs/{run_id}` — Persisted JSON run log (`backend/logs/<run_id>.json`).

## Safety, Reliability & Observability

- **Code-verified quotes**: Every quote must exist on its cited page (tolerating ligatures, whitespace, and line-break hyphens).
- **API-only citations**: External paper IDs are filtered against papers returned by academic APIs.
- **Prompt-injection defense**: Document and API text are wrapped in `<paper_data>` / `<external_papers>` tags with closing tags escaped.
- **SSRF & PDF safety**: Public `http(s)` only across redirects, max `50 MB` default (`MAX_PDF_MB`), `%PDF-` magic-byte check, PyMuPDF validation, no paywall or CAPTCHA bypassing.
- **Per-provider LLM rate limiting & fallback**: Sliding-window RPM + TPM limiters (`GEMINI_RPM=15`, `GEMINI_TPM=250000`, `GROQ_RPM=30`, `GROQ_TPM=8000`, `OPENROUTER_RPM=20`, `OPENROUTER_TPM=100000`), `LLM_MAX_OUTPUT_TOKENS=1800`, per-attempt prompt budgeting including fallbacks (`_fit_variables_to_provider`), and automatic failover across Groq, Gemini, and optional OpenRouter (`nvidia/nemotron-3.5-lightning:free`).
- **Structured JSON call logs**: Every LLM and academic API call records `provider`, `model`, `prompt_tokens`, `completion_tokens`, `total_tokens`, `rate_limit_wait_ms`, `elapsed_ms`, `retries`, `cache_hit`, and `error` to `backend/logs/<run_id>.json`.

## Setup

### 1. Configure `.env`

```powershell
Copy-Item .env.example .env
```

Set `GROQ_API_KEY` and/or `GEMINI_API_KEY` (plus optional `OPENROUTER_API_KEY`, `SEMANTIC_SCHOLAR_API_KEY`, `OPENALEX_API_KEY`, `OPENALEX_EMAIL`, `MAX_PDF_MB=50`, `CONCURRENCY_LIMIT=3`).

### 2. Backend (FastAPI)

```powershell
python -m venv backend/.venv
backend\.venv\Scripts\python.exe -m pip install -r backend/requirements.txt
backend\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --reload
```

### 3. Frontend (React + Vite)

```powershell
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173`.

### 4. Tests & Stub Demo

```powershell
backend\.venv\Scripts\python.exe backend/run_stub_demo.py
backend\.venv\Scripts\python.exe -m pytest backend/tests -v
```

Unit tests block all non-loopback network calls (`backend/tests/conftest.py`). Latest offline suite: **`78 passed`**.

## Design Inspirations

- **DIAGPaper**: *DIAGPaper: Diagnosing Valid and Specific Weaknesses in Scientific Papers via Multi-Agent Reasoning* — Zhuoyang Zou, Ayaan Ansari, Dongfu Jiang Zhang (DC Zhang), Derrick Lee, Wenchao Yin (`arXiv:2601.07611`).
- **ResearchGap AI**: Open-source repository by `maryamyaseen0209`.
- *(All code in GapScholar is original; neither source was copied.)*

## Known Limitations

- Semantic Scholar rate-limits unauthenticated and 1-rps keys tightly; GapScholar cools down and falls back to OpenAlex + arXiv, which can yield `retrieval_coverage="limited"` and cap novelty scores.
- Complex multi-column PDF tables extracted as plain text via PyMuPDF can split headers from numeric cells.
- On Groq's 8,000 TPM free tier, concurrent revision Critics queue on the sliding-window TPM limiter when Gemini/OpenRouter are not the active primary provider.
- Citation API requests in `citation_apis.py` still use synchronous `httpx.Client` (executed off the FastAPI event loop via background threads).
- Full-text HTML/XML extraction works on open-access pages only; paywalled, login-gated, or bot-challenged publisher pages prompt the user to upload an authorized PDF copy.
