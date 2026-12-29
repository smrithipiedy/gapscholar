# GapScholar Evaluation Harness (`eval/`)

Human-written expected results kept **strictly out of all runtime prompts and production code**.

## Fixtures
- `arxiv_2602_11607.json`: Human-written checks against the `arXiv:2602.11607` PDF (SVD clustering time reported, intent label removal vs. incorrect intents, IID-10K majority-class baseline, dataset language `not stated`, flipped labels/irrelevant rules vs. malicious inputs).
- Add two additional papers from distinct areas using the same JSON schema, labelled by a human **before** running — do not tune prompts on them.

## Running
```powershell
backend\.venv\Scripts\python.exe eval/run_eval.py backend/logs/verify-2602-11607.json eval/arxiv_2602_11607.json
```
Reports:
- Confirmed output claims share
- False "not tested" claims detected (target: 0)
- Forbidden hallucinated facts detected (e.g. unstated dataset language)
- Irrelevant related papers shown
- Variation across 3 runs (when multiple log paths are passed)
