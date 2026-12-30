# GapScholar

Upload a PDF or provide a public PDF URL to investigate research gaps, flaws and potential improvements. Treat the resulting recommendations as leads for independent verification. GapScholar cannot guarantee novelty or publishability.

## Agent routing

One LangGraph orchestrator routes four reusable specialists. The parent builds a paper-specific assignment from the reader's evidence. It handles routing with explicit conditions and uses the hosted model for final prioritisation.

~~~mermaid
flowchart TD
    P[PDF] --> O[Research orchestrator]
    O <-->|Extract claims and evidence| R[Evidence reader]
    O <-->|Discover or revise| C[Research critic]
    O <-->|Check the paper for counterevidence| D[Counterevidence reviewer]
    O <-->|Investigate surviving proposals| L[Literature reviewer]
    O --> OUT[Ranked findings, unresolved proposals and rejections]
~~~

One critic reviews multiple questions in one discovery call. Each proposal can return once for a quote correction or a narrower claim. Only new or revised proposals go to the counterevidence reviewer. When no proposals survive, the parent skips literature retrieval and ranking. Citation lookup is a tool of the literature reviewer. Searches use titles and abstracts and cannot establish exhaustive coverage.

The separate single-prompt baseline uses the same hosted model, without specialist feedback or literature tools. Its report discloses truncation and counts excluded proposals whose evidence could not be matched to the cited page. Neither a matching quote nor an abstract overlap guarantees scientific correctness.

## Deploy a private pilot

Use the repository root Dockerfile for Railway or a Docker Space. One service builds React and serves both the frontend and API. Set GROQ_API_KEY and a strong GAPSCHOLAR_PASSWORD as platform secrets. Use HTTPS and sign in as scholar. Health checks use /api/health. On Railway use the assigned PORT. For a Docker Space use 7860 and set app_port in Space metadata. Hosted access fails closed without a password unless ALLOW_PUBLIC_DEMO=true is deliberately set. Keep the pilot private until per-user limits and data isolation are implemented.

Only use free-plan credentials with billing disabled. The application cannot detect the billing tier of a key. Quota errors stop or limit the affected investigation. No automatic cross-provider fallback. Reports and logs are temporary and shared within the pilot. Do not submit confidential material. Hosted models receive extracted text and evidence. Literature indexes receive search terms and paper titles. Never commit .env.

## Development setup

### 1. Hosted model settings

Set GROQ_API_KEY in the root .env. Blank model settings use openai/gpt-oss-120b for reading, discovery, literature review, synthesis and baseline, and qwen/qwen3.8-27b for counterevidence. Per-role overrides READER_MODEL, CRITIC_MODEL, DEFENDER_MODEL, NOVELTY_CHECKER_MODEL, RANKER_MODEL and BASELINE_MODEL accept provider:model values. The reader can retry smaller sections with Groq if Gemini fails and a Groq key is configured. A baseline request makes one call. To opt into Gemini for reading, set both GEMINI_MODEL and GEMINI_API_KEY after checking free eligibility and [Google's terms](https://ai.google.dev/gemini-api/terms). SEMANTIC_SCHOLAR_API_KEY is optional and sent only to Semantic Scholar. OpenAlex and arXiv searches remain keyless.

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

## Known Limitations

- Semantic Scholar unauthenticated endpoints frequently return HTTP 429; GapScholar fast-fails to OpenAlex + arXiv, which can yield `retrieval_coverage="limited"` and cap novelty scores.
- Complex multi-column PDF tables extracted as plain text via PyMuPDF can split headers from numeric cells.
- Large inputs can exceed model context. Check quoted evidence against the paper and verify overlap against the original studies.


## Public-paper evaluation

Run from backend with the virtual environment active. The following commands use the configured Gemini API and public literature services, consuming quota. Only run with free-tier credentials. The harness selects Gemini for all roles to control for model differences. It saves responses in data/evaluation and skips already completed reports.

    python check_public.py 1606.08415 1710.05941 1706.03762
    python check_public.py --controls 1606.08415 1710.05941 1706.03762

Controls are deliberately false claims submitted to the counterevidence reviewer alone. See EVALUATION.md for interpretation and limitations.
