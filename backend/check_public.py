"""Opt-in live public-paper evaluation. Results stay in ignored backend/data."""
import json
import sys
from pathlib import Path
from fastapi.testclient import TestClient
from app.main import app
from app.config import get_settings
if not get_settings().gemini_model or not get_settings().gemini_api_key.get_secret_value():
    raise SystemExit("Configure a free Gemini model and key for the matched comparison.")
get_settings().prefer_gemini = True
from app.services.pdf_loader import fetch_pdf_bytes_from_url, parse_pdf_bytes

out = Path(__file__).resolve().parent / "data" / "evaluation"
out.mkdir(exist_ok=True, parents=True)
client = TestClient(app, raise_server_exceptions=False)
for arxiv in sys.argv[1:]:
    if arxiv == "--controls":
        continue
    import re
    if not re.fullmatch(r"[0-9]{4}[.][0-9]{4,5}", arxiv):
        raise SystemExit("Expected a numeric arXiv identifier")
    try:
        pdf, url = fetch_pdf_bytes_from_url("https://arxiv.org/pdf/" + arxiv)
        paper = parse_pdf_bytes(pdf, url)
        print(arxiv, paper.title, paper.num_pages)
        (out / (arxiv + ".txt")).write_text("\n".join(f"[{p.page}] {p.text}" for p in paper.pages), encoding="utf8")
        if "--controls" in sys.argv:
            from app.agents.defender import run_defender
            from app.schemas import CandidateGap, EvidenceItem, ReaderOutput
            claim, anchor = {
                "1606.08415": ("No robustness test on MNIST under uniform input noise", "MNIST"),
                "1710.05941": ("No machine translation evaluation on WMT English to German", "machine translation"),
                "1706.03762": ("No ablation varying the number of attention heads", "attention heads"),
            }[arxiv]
            page = next(p for p in paper.pages if anchor.lower() in p.text.lower())
            start = max(0, page.text.lower().index(anchor.lower()) - 45)
            gap = CandidateGap(gap_id="control", lens_id="review", lens_name="Review",
                title=claim, problem=claim, suggested_experiment="Test this condition.",
                evidence=[EvidenceItem(page=page.page, quote=page.text[start:start+120], verified=True)])
            decision = run_defender({"paper":paper, "reader_output": ReaderOutput(title=paper.title, summary=""),
                                    "candidate_gaps":[gap], "run_id":"control"})
            for key, items in decision.items():
                if items:
                    print(key, str(items[0])[:340])
                    (out / (arxiv+"-control.json")).write_text(json.dumps({key:[item.model_dump() for item in items]}), encoding="utf8")
            continue
        for mode in ("analyze", "baseline"):
            path = out / (arxiv + "-" + mode + ".json")
            if path.exists():
                continue
            r = client.post("/api/" + mode, files={"file": (arxiv+".pdf", pdf, "application/pdf")})
            if not r.is_success:
                print(mode, r.status_code, r.text[:200])
                continue
            data = r.json() if mode == "baseline" else json.loads([x[6:] for x in r.text.splitlines() if x.startswith("data: ")][-1])
            if "markdown_report" in data:
                path.write_text(json.dumps(data, indent=2), encoding="utf8")
            print(mode, data.get("message", data.get("accounting", len(data.get("gaps", [])))))
    except Exception as exc:
        print(type(exc).__name__, str(exc)[:180])
