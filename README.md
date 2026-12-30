# GapScholar

**One research paper in, ranked and code-verified research gaps out.**

GapScholar is a multi-agent LangGraph + LangChain + FastAPI + React system that takes a research PDF (upload or public URL, auto-converting arXiv `/abs/` links to `/pdf/`), extracts structured facts and sections, searches academic citation APIs, verifies every quote and citation deterministically in Python, checks novelty without overclaiming, and ranks the top 5 surviving research gaps.

## Architecture

```mermaid
flowchart LR
    U["PDF Upload / URL"] --> P["PyMuPDF + Section Detection"]
    P --> R["1. Reader (chunked)"]
    R --> PL["2. Planner (3 lenses)"]
    PL --> CS["3. Citation Scout (S2 → OpenAlex → arXiv)"]
    CS --> C1["4a. Critic (Lens 1)"]
    CS --> C2["4b. Critic (Lens 2)"]
    CS --> C3["4c. Critic (Lens 3)"]
    C1 --> D["5. Defender (full-paper cross-check)"]
    C2 --> D
    C3 --> D
    D -- "revise once (Send)" --> C1
    D --> N["6. Novelty Checker"]
    N --> RK["7. Ranker (dedup + top 5)"]
    RK --> OUT["UI + SSE + Markdown + JSON Log"]
```

- **Reader** (`backend/app/agents/reader.py`): Extracts claims, method, datasets, metrics, `experiments_and_ablations`, `limitations`, and `future_work` with page numbers and code-verified quotes. Splits long papers into front/back section chunks under tight token budgets.
- **Planner** (`backend/app/agents/planner.py`): Selects 3 review lenses tailored to the paper.
- **Citation Scout** (`backend/app/agents/citation_scout.py`): Searches Semantic Scholar (with 429 cooldown circuit breaker), falls back to OpenAlex, and supplements with arXiv. Disk-cached, retried with backoff, and globally rate-limited to `ACADEMIC_API_RPS=1.0`.
- **Critics** (`backend/app/agents/critic.py`): Run in parallel via LangGraph `Send` (one per lens). Outputs merge by `gap_id` via `merge_gaps_by_id` reducer so retries never duplicate gaps. Every quote is verified by Python code (`app/services/verifier.py`).
- **Defender** (`backend/app/agents/defender.py`): Cross-checks each gap against the active-provider paper excerpt, Reader's verified facts/ablations digest, and deterministic full-paper snippet hits (`find_relevant_paper_snippets`). Classifies each gap as `not_evaluated`, `partially_evaluated`, `methodological_limitation`, `already_addressed`, or `unsupported`. Rejects `already_addressed`/`unsupported` and sends `partially_evaluated` (or weak context-only) gaps back for **one** revision max.
- **Novelty Checker** (`backend/app/agents/novelty_checker.py`): Compares gaps against retrieved API papers and labels `no match found`, `partial overlap`, `direct overlap`, or `likely solved` — never `proven novel`. Tracks `retrieval_coverage` and `literature_verified`.
- **Ranker** (`backend/app/agents/ranker.py`): Hard-blocks `already_addressed`/`unsupported`, merges duplicates by underlying research question (keeping distinct evaluation dimensions separate), independently calibrates `evidence_score`, `novelty_score`, and `confidence`, and returns the top 5.
- **Single-Prompt Baseline** (`backend/app/agents/baseline.py`): Runs one prompt on the same paper for side-by-side comparison in the UI and JSON logs.

## Safety & Guarantees

- **Code-verified quotes**: Every quote must exist on its cited page (tolerating ligatures, whitespace, and line-break hyphens).
- **API-only citations**: External paper IDs are filtered against papers returned by academic APIs.
- **Prompt-injection defense**: Document and API text are wrapped in `<paper_data>` / `<external_papers>` tags (with closing tags escaped) and explicitly treated as untrusted data.
- **Safe URL ingestion**: Public `http(s)` only (blocks private/loopback/link-local IPs across redirects), configurable max size (default `50 MB`), `%PDF-` magic-byte check, and PyMuPDF parsing.
- **Automatic LLM fallback**: Seamlessly fails over between Groq and Gemini on `429`/`413`/quota/timeout errors with a 45s cooldown and live model/state indicator in the UI header.
- **Structured JSON logging**: Per-agent input, output, provider, model, token counts, and timing saved to `backend/logs/<run_id>.json`.

## Setup

### 1. Configure `.env`

```powershell
Copy-Item .env.example .env
```

Set `GROQ_API_KEY` (and optionally `GEMINI_API_KEY`, `SEMANTIC_SCHOLAR_API_KEY`, `OPENALEX_API_KEY`, `MAX_PDF_MB=50`).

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

### 4. CLI Stub Graph Demo & Tests

```powershell
backend\.venv\Scripts\python.exe backend/run_stub_demo.py
backend\.venv\Scripts\python.exe -m pytest backend/tests -v
```

## Design Inspirations (Pending Final Citation Confirmation)

- **DIAGPaper**: *DIAGPaper: Diagnosing Valid and Specific Weaknesses in Scientific Papers via Multi-Agent Reasoning* — Zhuoyang Zou, Ayaan Ansari, Dongfu Jiang Zhang (DC Zhang), Derrick Lee, Wenchao Yin (`arXiv:2601.07611`).
- **ResearchGap AI**: Open-source multi-agent deep-research web platform pattern (no single canonical peer-reviewed arXiv paper found — please confirm which specific repository/reference you want cited).

## Known Limitations

- Semantic Scholar unauthenticated endpoints frequently return HTTP 429; GapScholar fast-fails to OpenAlex + arXiv, which can yield `retrieval_coverage="limited"` and cap novelty scores.
- Complex multi-column PDF tables extracted as plain text via PyMuPDF can split headers from numeric cells.
- On Groq's 8,000 TPM free tier, very long papers rely on prioritized chunking unless Gemini fallback is configured.
