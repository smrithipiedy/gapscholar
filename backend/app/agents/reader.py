"""Agent 1: Reader — extracts claims, method, datasets, metrics, and limitations with page numbers."""

from __future__ import annotations

from langchain_core.prompts import ChatPromptTemplate

from app.config import get_settings
from app.schemas import ParsedPaper, QuotedFact, ReaderOutput
from app.services.llm import (
    DATA_SECURITY_RULE,
    get_effective_max_chars,
    invoke_structured,
    wrap_paper_data,
)
from app.services.logger import get_logger
from app.services.pdf_loader import format_paper_with_pages
from app.services.verifier import verify_quote_on_page

READER_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        (
            "You are the Reader agent in GapScholar, a scientific peer-review system.\n"
            f"{DATA_SECURITY_RULE}\n\n"
            "Read the FULL provided paper text and build an accurate evidence ledger. "
            "Each page is labeled `[Page N]`.\n"
            "Extract:\n"
            "1. `evidence_ledger`: list EVERY experiment in the paper — including EVERY table row "
            "and EVERY 'with/without' (w/o) ablation condition. For each row record: "
            "`experiment_id` (unique short ID like 't1-r1'), `question`, `conditions`, `datasets`, "
            "`baselines` (or 'none'), `metrics`, `result`, `page`, `source_ref` (e.g. 'Table 2 row 3'), "
            "and a short verbatim `quote` if present.\n"
            "2. `claim_support`: list EACH claim the authors make and the `supporting_experiment` "
            "(matching experiment_id/table ref, or 'none'), `support_strength` ('direct', 'partial', "
            "or 'none'), verbatim `quote`, and `page`.\n"
            "3. `experiments_and_ablations`: component ablations (e.g. Table N), model-level comparisons, "
            "correlation analyses, human evaluations, error analyses, case studies, and runtime/cost.\n"
            "4. `claims`, `method`, `datasets`, `metrics`, `limitations`, and `future_work`.\n"
            "For EVERY item in claims, method, datasets, metrics, experiments_and_ablations, limitations, and future_work:\n"
            "- Copy a short, EXACT verbatim quote (15-160 characters) from the PDF text.\n"
            "- Set `page` to the exact 1-indexed `[Page N]` where that quote appears.\n"
            "- Never fabricate quotes, paraphrase inside `quote`, or invent facts not in the paper.\n"
            "If a category is not mentioned in this chunk, return an empty list for it."
        ),
    ),
    (
        "human",
        "Paper metadata title: {title}\n\n{paper_data}",
    ),
])


def _filter_verified_facts(paper: ParsedPaper, facts: list[QuotedFact]) -> tuple[list[QuotedFact], int, int]:
    kept: list[QuotedFact] = []
    dropped = 0
    for f in facts:
        ok, _ = verify_quote_on_page(paper, f.page, f.quote)
        if ok:
            kept.append(f)
        else:
            dropped += 1
    return kept, len(kept), dropped


def _merge_reader_outputs(base: ReaderOutput, extra: ReaderOutput) -> ReaderOutput:
    """Merge verified facts, evidence ledger, and claim support across chunks without duplicating rows."""
    for field in ("claims", "method", "datasets", "metrics", "experiments_and_ablations", "limitations", "future_work"):
        existing = list(getattr(base, field, []))
        seen = {f.quote.strip().lower() for f in existing}
        for item in getattr(extra, field, []):
            key = item.quote.strip().lower()
            if key not in seen:
                seen.add(key)
                existing.append(item)
        setattr(base, field, existing)

    # Merge evidence ledger rows (dedupe on source_ref + conditions + result + page)
    ledger = list(base.evidence_ledger)
    seen_rows = {
        (r.source_ref.strip().lower(), r.conditions.strip().lower(), r.result.strip().lower(), r.page)
        for r in ledger
    }
    for row in extra.evidence_ledger:
        key = (row.source_ref.strip().lower(), row.conditions.strip().lower(), row.result.strip().lower(), row.page)
        if key not in seen_rows:
            seen_rows.add(key)
            # Keep experiment IDs unique across merged chunks
            if any(existing.experiment_id == row.experiment_id for existing in ledger):
                row = row.model_copy(update={"experiment_id": f"{row.experiment_id}-p{row.page}"})
            ledger.append(row)
    base.evidence_ledger = ledger

    # Merge claim_support entries
    claims_sup = list(base.claim_support)
    seen_cs = {(c.claim.strip().lower(), c.page) for c in claims_sup}
    for cs in extra.claim_support:
        key = (cs.claim.strip().lower(), cs.page)
        if key not in seen_cs:
            seen_cs.add(key)
            claims_sup.append(cs)
    base.claim_support = claims_sup

    if not base.summary and extra.summary:
        base.summary = extra.summary
    return base


def _chunk_paper_by_sections(paper: ParsedPaper, max_chars: int, *, max_chunks: int = 6) -> tuple[list[str], bool]:
    """Split a paper sequentially so ALL pages are read without dropping middle sections.

    Returns (chunks, full_paper_read).
    """
    blocks = [f"[Page {p.page}]\n{p.text}\n" for p in paper.pages]
    total_chars = sum(len(b) for b in blocks)
    if total_chars <= max_chars:
        return ["\n".join(blocks)], True

    chunks: list[str] = []
    cur: list[str] = []
    cur_len = 0
    for block in blocks:
        if cur and cur_len + len(block) > max_chars:
            chunks.append("\n".join(cur))
            cur = []
            cur_len = 0
            if len(chunks) >= max_chunks:
                return chunks, False
        if len(block) > max_chars:
            cur.append(block[:max_chars])
            cur_len = max_chars
        else:
            cur.append(block)
            cur_len += len(block)
    if cur:
        chunks.append("\n".join(cur))
    return chunks, True


def run_reader(state: dict, *, llm=None) -> dict:
    paper: ParsedPaper = state["paper"]
    max_chars = get_effective_max_chars("reader")
    if llm is None:
        chunks, full_paper_read = _chunk_paper_by_sections(paper, max_chars)
    else:
        chunks, full_paper_read = [format_paper_with_pages(paper, max_chars=max_chars)], True

    merged: ReaderOutput | None = None
    total_prompt = 0
    total_completion = 0
    total_elapsed = 0
    last_telemetry: dict = {}

    for chunk_text in chunks:
        parsed, telemetry = invoke_structured(
            prompt=READER_PROMPT,
            schema=ReaderOutput,
            variables={"title": paper.title, "paper_data": wrap_paper_data(chunk_text)},
            temperature=0.1,
            llm=llm,
        )
        total_prompt += telemetry.get("prompt_tokens", 0)
        total_completion += telemetry.get("completion_tokens", 0)
        total_elapsed += telemetry.get("elapsed_ms", 0)
        last_telemetry = telemetry
        merged = parsed if merged is None else _merge_reader_outputs(merged, parsed)

    assert merged is not None
    parsed = merged
    telemetry = {
        **last_telemetry,
        "elapsed_ms": total_elapsed,
        "prompt_tokens": total_prompt,
        "completion_tokens": total_completion,
        "total_tokens": total_prompt + total_completion,
    }

    # Code-verify every extracted quote so downstream agents only see grounded facts
    total_verified = 0
    total_dropped = 0
    for field in ("claims", "method", "datasets", "metrics", "experiments_and_ablations", "limitations", "future_work"):
        raw_items = getattr(parsed, field, [])
        kept, ok_count, drop_count = _filter_verified_facts(paper, raw_items)
        setattr(parsed, field, kept)
        total_verified += ok_count
        total_dropped += drop_count

    # Verify optional quotes inside evidence_ledger and claim_support (clear invalid quotes,
    # keep rows whose page number is inside the extracted paper range).
    clean_ledger = []
    for row in parsed.evidence_ledger:
        if row.page < 1 or row.page > len(paper.pages):
            continue
        if row.quote:
            ok, _ = verify_quote_on_page(paper, row.page, row.quote)
            if not ok:
                row = row.model_copy(update={"quote": ""})
        clean_ledger.append(row)
    parsed.evidence_ledger = clean_ledger

    clean_claims_sup = []
    for cs in parsed.claim_support:
        if cs.page < 1 or cs.page > len(paper.pages):
            continue
        if cs.quote:
            ok, _ = verify_quote_on_page(paper, cs.page, cs.quote)
            if not ok:
                cs = cs.model_copy(update={"quote": ""})
        clean_claims_sup.append(cs)
    parsed.claim_support = clean_claims_sup

    parsed.full_paper_read = full_paper_read
    parsed.verified_quotes = total_verified
    parsed.unverified_quotes_dropped = total_dropped
    if not parsed.title:
        parsed.title = paper.title

    logger = get_logger(state.get("run_id", ""))
    if logger:
        logger.log_agent(
            "reader",
            step="extract",
            **telemetry,
            input_data={"title": paper.title, "num_pages": paper.num_pages, "chunks": len(chunks)},
            output_data={
                "claims": len(parsed.claims),
                "method": len(parsed.method),
                "datasets": len(parsed.datasets),
                "metrics": len(parsed.metrics),
                "experiments_and_ablations": len(parsed.experiments_and_ablations),
                "evidence_ledger_rows": len(parsed.evidence_ledger),
                "claim_support_entries": len(parsed.claim_support),
                "full_paper_read": full_paper_read,
                "limitations": len(parsed.limitations),
                "future_work": len(parsed.future_work),
                "verified_quotes": total_verified,
                "unverified_quotes_dropped": total_dropped,
            },
        )

    return {"reader_output": parsed}
