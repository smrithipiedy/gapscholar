"""Agent 1: Reader — extracts claims, method, datasets, metrics, and limitations with page numbers."""

from __future__ import annotations


from langchain_core.prompts import ChatPromptTemplate

from app.schemas import ParsedPaper, QuotedFact, ReaderOutput
from app.services.llm import (
    DATA_SECURITY_RULE,
    get_effective_max_chars,
    invoke_structured,
    wrap_paper_data,
)
from app.services.logger import get_logger
from app.services.verifier import verify_quote_on_page


class ReaderFailedError(RuntimeError):
    """Raised when Reader fails on both chunk sizes."""

READER_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        (
            "You are the Reader agent in GapScholar, a scientific peer-review system.\n"
            f"{DATA_SECURITY_RULE}\n\n"
            "Read the FULL provided paper text and build an accurate evidence ledger. "
            "Support ALL paper types: experimental, theoretical, conceptual, architectural, and survey papers "
            "(do NOT require experiments — extract assumptions, unvalidated proposals, missing evaluations, "
            "limitations, and future-work directions even when no tables exist). "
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
            "3. `component_io`: for EACH component/module in the proposed method, list its REAL `inputs` "
            "and `outputs` exactly as defined in the paper (and `page`).\n"
            "4. `experiments_and_ablations`: component ablations (e.g. Table N), model-level comparisons, "
            "correlation analyses, human evaluations, error analyses, case studies, and runtime/cost.\n"
            "5. `claims`, `method`, `datasets`, `metrics`, `limitations`, and `future_work`.\n"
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

    # Merge component_io entries
    comp_io = list(base.component_io)
    seen_io = {c.component.strip().lower() for c in comp_io}
    for c in extra.component_io:
        key = c.component.strip().lower()
        if key not in seen_io:
            seen_io.add(key)
            comp_io.append(c)
    base.component_io = comp_io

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


def _reader_chunks(paper: ParsedPaper, limit: int) -> list[str]:
    """Keep the page reference on every fragment, including oversized pages."""
    chunks = []
    current = ""
    for page in paper.pages:
        label = f"[Page {page.page}]\n"
        width = limit - len(label) - 1
        for offset in range(0, len(page.text), width):
            block = label + page.text[offset:offset + width] + "\n"
            if len(current) + len(block) > limit:
                chunks.append(current)
                current = ""
            current += block
    if current:
        chunks.append(current)
    return chunks


def run_reader(state: dict, *, llm=None) -> dict:
    paper: ParsedPaper = state["paper"]
    limit = get_effective_max_chars("reader")
    from app.config import get_settings
    settings = get_settings()
    use_backup = settings.route("reader")[0] == "gemini" and bool(settings.groq_api_key.get_secret_value())
    warnings = []
    for size in (limit, min(7000, limit // 2)):
        chunks = _reader_chunks(paper, size)
        if not chunks:
            raise ReaderFailedError("No readable paper text.")
        parsed = None
        totals = dict(prompt_tokens=0, completion_tokens=0, total_tokens=0, elapsed_ms=0)
        try:
            for chunk in chunks:
                part, telemetry = invoke_structured(
                    prompt=READER_PROMPT, schema=ReaderOutput,
                    variables={"title": paper.title, "paper_data": wrap_paper_data(chunk)},
                    temperature=0.1, llm=llm, agent_name="reader", force_groq=use_backup and size != limit,
                )
                for key in totals:
                    totals[key] += telemetry.get(key, 0)
                parsed = part if parsed is None else _merge_reader_outputs(parsed, part)
            telemetry = {**telemetry, **totals}
            break
        except Exception as exc:
            if size != limit:
                raise ReaderFailedError(f"{warnings[0]} Second pass failed: {exc}") from exc
            target = "Groq" if use_backup else "the same provider"
            warnings.append(f"First reading pass failed ({str(exc)[:120]}). Retried smaller sections on {target}.")

    full_paper_read = len(paper.pages) == paper.num_pages and all(p.text.strip() for p in paper.pages)
    # Code-verify every extracted quote so downstream agents only see grounded facts
    total_verified = 0
    total_dropped = 0
    for field in ("claims", "method", "datasets", "metrics", "experiments_and_ablations", "limitations", "future_work"):
        raw_items = getattr(parsed, field, [])
        kept, ok_count, drop_count = _filter_verified_facts(paper, raw_items)
        setattr(parsed, field, kept)
        total_verified += ok_count
        total_dropped += drop_count

    # Discard rows with fabricated quotations instead of preserving their claims.
    clean_ledger = []
    for row in parsed.evidence_ledger:
        if row.page < 1 or row.page > len(paper.pages):
            continue
        if row.quote:
            ok, _ = verify_quote_on_page(paper, row.page, row.quote)
            if not ok:
                total_dropped += 1
                continue
        clean_ledger.append(row)
    parsed.evidence_ledger = clean_ledger

    clean_claims_sup = []
    for cs in parsed.claim_support:
        if cs.page < 1 or cs.page > len(paper.pages):
            continue
        if cs.quote:
            ok, _ = verify_quote_on_page(paper, cs.page, cs.quote)
            if not ok:
                total_dropped += 1
                continue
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

    return {"reader_output": parsed, "warnings": warnings if full_paper_read else [*warnings,
        "Some pages had no extracted text. Review figures, scans and tables manually."
    ]}
