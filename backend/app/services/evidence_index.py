"""Pre-critic Evidence Index, numeric baseline recomputation, and deterministic gap decision.

All functions here are pure Python (zero LLM calls, zero paper-specific wording):
- Builds `EvidenceIndex` from `ParsedPaper` + `ReaderOutput` (tables, captions,
  appendix pages, experiment ledger, linked author claims, unknown facts as 'not stated').
- Recomputes trivial majority-class baselines when class counts/percentages are reported.
- Deterministically decides each gap's `verification_status` ('verified_in_paper',
  'needs_human_check', or 'rejected') — a model's score NEVER changes a status.
"""

from __future__ import annotations

import re
from typing import Optional

from app.schemas import (
    AuthorClaim,
    CandidateGap,
    EvidenceIndex,
    ExperimentLedgerRow,
    ExtractedTable,
    NumericBaselineCheck,
    ParsedPaper,
    ReaderOutput,
    TypedClaim,
    VerificationStatus,
)


_CODE_PUBLIC_RE = re.compile(r"https?://(?:www\.)?(?:github\.com|gitlab\.com|huggingface\.co)/\S+", re.I)
_DATA_PUBLIC_RE = re.compile(r"\b(?:publicly\s+available|open[- ]source\s+dataset|released\s+on\s+huggingface|zenodo\.org)\b", re.I)
_LANG_STATED_RE = re.compile(r"\b(english|multilingual|chinese|mandarin|french|german|spanish|japanese|korean|arabic|hindi)\s+(?:dataset|benchmark|corpus|conversations?|dialogues?|text|data)\b", re.I)


def _detect_public_availability(paper: ParsedPaper) -> tuple[str, str]:
    full = "\n".join(p.text for p in paper.pages)
    code_public = "yes" if _CODE_PUBLIC_RE.search(full) else "not stated"
    data_public = "yes" if _DATA_PUBLIC_RE.search(full) else "not stated"
    return data_public, code_public


def _detect_dataset_language(paper: ParsedPaper) -> str:
    """Only report dataset language if explicitly stated in the paper; otherwise 'not stated'."""
    full = "\n".join(p.text for p in paper.pages)
    hits = sorted({m.group(1).lower() for m in _LANG_STATED_RE.finditer(full)})
    return ", ".join(hits) if hits else "not stated"


def compute_majority_baselines(paper: ParsedPaper, tables: list[ExtractedTable]) -> list[NumericBaselineCheck]:
    """Recompute trivial majority-class accuracy from explicitly reported class counts.

    States every assumption clearly. Returns empty list if no binary counts/percentages
    are cleanly parseable (never guesses missing numbers).
    """
    checks: list[NumericBaselineCheck] = []
    # Match either "<count> <class>" or "<class>[:= ]<count>", never capturing percentages/decimals
    num = r"(?<!\.)\b(\d{1,3}(?:,\d{3})+|\d{2,7})\b(?!\.\d|\s*%)"
    pos_re = re.compile(rf"(?:{num}\s+(?:memorable|positive|true)\b|\b(?:positive|memorable|true)\s*(?:samples?|examples?|items?)?[:=\s]{{1,6}}{num})", re.I)
    neg_re = re.compile(rf"(?:{num}\s+(?:non[- ]memorable|negative|false)\b|\b(?:negative|non[- ]memorable|false)\s*(?:samples?|examples?|items?)?[:=\s]{{1,6}}{num})", re.I)
    acc_re = re.compile(r"\baccuracy[^0-9]{0,20}(\d{1,2}(?:\.\d{1,2})?)\s*%", re.I)

    for p in paper.pages:
        mp = pos_re.search(p.text)
        mn = neg_re.search(p.text)
        if not mp or not mn:
            continue
        pos = int((mp.group(1) or mp.group(2)).replace(",", ""))
        neg = int((mn.group(1) or mn.group(2)).replace(",", ""))
        total = pos + neg
        if total < 20:
            continue
        maj_acc = round(max(pos, neg) / total * 100.0, 2)
        reported_acc: Optional[float] = None
        beats: Optional[bool] = None
        m_acc = acc_re.search(p.text)
        if m_acc:
            reported_acc = float(m_acc.group(1))
            beats = maj_acc > reported_acc
        checks.append(
            NumericBaselineCheck(
                dataset=f"Page {p.page} reported split",
                page=p.page,
                metric="accuracy",
                reported_value=reported_acc,
                majority_class_value=maj_acc,
                beats_reported=beats,
                assumption=f"Assumes binary class distribution ({pos} vs {neg}, n={total}) with 0/1 accuracy.",
                note=(
                    f"Majority-class baseline scores {maj_acc:.2f}% "
                    + (f"vs reported {reported_acc:.2f}%." if reported_acc is not None else "(no accuracy value found on same page).")
                ),
            )
        )
    return checks


def _link_claim_to_experiments(claim_text: str, experiments: list[ExperimentLedgerRow]) -> list[str]:
    stop = {"that", "this", "with", "from", "paper", "model", "method", "using", "across", "more", "than"}
    c_toks = {t for t in re.findall(r"[a-z]{4,}", (claim_text or "").lower()) if t not in stop}
    if not c_toks:
        return []
    linked: list[str] = []
    for exp in experiments:
        e_text = f"{exp.question_tested} {' '.join(exp.datasets)} {' '.join(exp.metrics)} {exp.result}".lower()
        e_toks = {t for t in re.findall(r"[a-z]{4,}", e_text) if t not in stop}
        if len(c_toks & e_toks) >= 2:
            linked.append(exp.experiment_id)
    return linked


def build_evidence_index(paper: ParsedPaper, reader: Optional[ReaderOutput] = None) -> EvidenceIndex:
    """Construct the pre-critic EvidenceIndex from extracted PDF structures and Reader facts."""
    experiments: list[ExperimentLedgerRow] = []
    claims: list[AuthorClaim] = []

    if reader is not None:
        for i, row in enumerate(reader.experimental_matrix, start=1):
            experiments.append(
                ExperimentLedgerRow(
                    experiment_id=f"exp-{i}",
                    question_tested=row.research_question,
                    datasets=[row.dataset] if row.dataset else [],
                    baselines=[b for b in reader.baselines[:6]],
                    metrics=[row.metrics] if row.metrics else [],
                    result=row.findings or "not stated",
                    page=row.evidence_page,
                    evidence_ref=row.evidence_ref,
                )
            )
        if not experiments:
            for i, fact in enumerate(reader.experiments_and_ablations, start=1):
                experiments.append(
                    ExperimentLedgerRow(
                        experiment_id=f"exp-{i}",
                        question_tested=fact.text,
                        datasets=[],
                        baselines=[],
                        metrics=[],
                        result=fact.quote or "not stated",
                        page=fact.page,
                    )
                )

        for i, fact in enumerate(reader.claims, start=1):
            sec = "abstract" if fact.page == 1 else ("conclusion" if fact.page >= max(1, paper.num_pages - 2) else "introduction")
            claims.append(
                AuthorClaim(
                    claim_id=f"claim-{i}",
                    text=fact.text,
                    section=sec,  # type: ignore[arg-type]
                    page=fact.page,
                    quote=fact.quote,
                    linked_experiment_ids=_link_claim_to_experiments(fact.text, experiments),
                )
            )

    data_public, code_public = _detect_public_availability(paper)
    dataset_language = _detect_dataset_language(paper)
    numeric_checks = compute_majority_baselines(paper, paper.tables)

    return EvidenceIndex(
        table_count=len(paper.tables),
        unparsed_table_count=sum(1 for t in paper.tables if t.parse_failed),
        tables=paper.tables,
        figure_captions=paper.figure_captions,
        appendix_pages=paper.appendix_pages,
        experiments=experiments,
        claims=claims,
        numeric_checks=numeric_checks,
        dataset_language=dataset_language,
        data_public=data_public,
        code_public=code_public,
    )


def decide_gap_status(
    claims: list[TypedClaim],
    *,
    defender_rejected: bool = False,
    run_mode: str = "verified",
) -> VerificationStatus:
    """Pure code decision for a gap's paper verification status (Step 6).

    - Model scores NEVER influence this status.
    - Quick mode ALWAYS returns 'needs_human_check'.
    - Rejected if Defender rejected with exact contradicting experiment, or any paper_fact
      failed existence or received support_verdict='no'.
    - Verified in paper ONLY if all paper_fact claims exist and have support_verdict='yes'
      AND all absence checks passed ('yes').
    - Otherwise 'needs_human_check'.
    """
    if defender_rejected:
        return "rejected"
    if run_mode == "quick":
        return "needs_human_check"
    if not claims:
        return "needs_human_check"

    paper_facts = [c for c in claims if c.claim_type == "paper_fact"]
    absences = [c for c in claims if c.claim_type == "absence"]

    # Any failed existence or contradicted paper fact -> rejected
    for c in paper_facts:
        if c.existence_ok is False or c.support_verdict == "no":
            return "rejected"
    for c in absences:
        if c.support_verdict == "no":
            return "rejected"

    # Any partial or unchecked claim -> needs_human_check
    for c in [*paper_facts, *absences]:
        if c.support_verdict in ("partly", "not_checked"):
            return "needs_human_check"

    if all(c.existence_ok is True and c.support_verdict == "yes" for c in paper_facts) and all(
        c.support_verdict == "yes" for c in absences
    ):
        return "verified_in_paper"
    return "needs_human_check"


def split_gap_into_typed_claims(gap: CandidateGap) -> list[TypedClaim]:
    """Deterministically decompose a CandidateGap into single typed claims if Critic didn't."""
    if gap.claims:
        return gap.claims

    out: list[TypedClaim] = []
    for idx, ev in enumerate(gap.evidence, start=1):
        out.append(
            TypedClaim(
                claim_id=f"{gap.gap_id}-f{idx}",
                claim_type="paper_fact",
                text=f"Evidence quote on page {ev.page} supports: {gap.title}",
                evidence_page=ev.page,
                evidence_quote=ev.quote,
                existence_ok=ev.verified,
            )
        )
    out.append(
        TypedClaim(
            claim_id=f"{gap.gap_id}-a1",
            claim_type="absence",
            text=gap.problem,
        )
    )
    if gap.why_it_matters:
        out.append(
            TypedClaim(
                claim_id=f"{gap.gap_id}-i1",
                claim_type="inference",
                text=gap.why_it_matters,
                support_verdict="yes",
                support_note="System inference (clearly marked as reasoning, not a paper fact).",
            )
        )
    return out
