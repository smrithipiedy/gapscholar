"""Pydantic schemas shared across agents, API responses, and logging."""

from __future__ import annotations

import re
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field, field_validator


def _coerce_page_int(v: Any) -> int:
    """Accept ints or strings like '[Page 2]', 'p.2', '2' safely."""
    if isinstance(v, int) and v >= 1:
        return v
    if isinstance(v, str):
        m = re.search(r"\d+", v)
        if m:
            n = int(m.group(0))
            if n >= 1:
                return n
    return 1


def _coerce_str(v: Any) -> str:
    """Accept string, list of strings/dicts with 'quote'/'text', or dict safely."""
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    if isinstance(v, dict):
        return str(v.get("text") or v.get("quote") or "").strip()
    if isinstance(v, list):
        parts = [_coerce_str(x) for x in v]
        return " ".join(p for p in parts if p).strip()
    return str(v)

# Novelty labels: STRICTLY forbids "proven novel" anywhere in the system.
NoveltyStatus = Literal[
    "no match found",
    "partial overlap",
    "direct overlap",
    "likely solved",
    "not checked",
    "already solved",
    "partly covered",
    "none found in searched sources",
]
ClaimType = Literal["paper_fact", "absence", "inference"]
SupportVerdict = Literal["yes", "partly", "no", "not_checked"]
VerificationStatus = Literal["verified_in_paper", "needs_human_check", "rejected"]
RunMode = Literal["quick", "verified"]
RetrievalCoverage = Literal["none", "limited", "adequate"]
GapOrigin = Literal["author_acknowledged", "discovered"]
CapabilityType = Literal["missing", "untested", "methodological", "evaluation"]
OutputCategory = Literal["research_gap", "improvement_opportunity", "research_hypothesis"]
GapClassification = Literal[
    "not_evaluated",
    "partially_evaluated",
    "partially_addressed",
    "related_but_not_evaluated",
    "methodological_limitation",
    "already_addressed",
    "addressed",
    "unsupported",
    "scope_mismatch",
]
DefenderVerdict = Literal["survives", "revise", "rejected"]
ContradictionType = Literal[
    "none",
    "already_addressed",
    "contradicted_by_experiment",
    "weak_evidence_context_only",
    "untested_not_missing",
]
ConfidenceLevel = Literal["low", "medium", "high"]
PaperSourceAPI = Literal["semantic_scholar", "openalex", "arxiv"]


# ---------------------------------------------------------------------------
# Parsed PDF structures
# ---------------------------------------------------------------------------

class PaperPage(BaseModel):
    page: int = Field(..., ge=1, description="1-indexed PDF page number")
    text: str


class PaperSection(BaseModel):
    title: str
    start_page: int = Field(..., ge=1)
    end_page: int = Field(..., ge=1)
    text: str


class PaperIngestionInfo(BaseModel):
    """Metadata describing how a paper URL was resolved and ingested."""
    original_url: str = ""
    final_url: str = ""
    publisher: str = "Unknown"
    source_type: Literal["uploaded_pdf", "direct_pdf", "open_access_pdf", "fulltext_html", "fulltext_xml"] = "uploaded_pdf"
    doi: Optional[str] = None
    arxiv_id: Optional[str] = None
    pmcid: Optional[str] = None
    pmid: Optional[str] = None
    venue: str = ""
    year: Optional[int] = None
    oa_source: Optional[str] = None
    steps_taken: list[str] = Field(default_factory=list)


class ExtractedTable(BaseModel):
    page: int = Field(..., ge=1)
    table_index: int = Field(default=0, ge=0)
    caption: str = ""
    headers: list[str] = Field(default_factory=list)
    rows: list[list[str]] = Field(default_factory=list)
    parse_failed: bool = False
    parse_note: str = ""


class ExperimentLedgerRow(BaseModel):
    experiment_id: str
    question_tested: str
    datasets: list[str] = Field(default_factory=list)
    baselines: list[str] = Field(default_factory=list)
    metrics: list[str] = Field(default_factory=list)
    result: str = "not stated"
    page: int = Field(default=1, ge=1)
    evidence_ref: str = ""


class AuthorClaim(BaseModel):
    claim_id: str
    text: str
    section: Literal["abstract", "introduction", "conclusion", "other"] = "other"
    page: int = Field(default=1, ge=1)
    quote: str = ""
    linked_experiment_ids: list[str] = Field(default_factory=list)


class NumericBaselineCheck(BaseModel):
    dataset: str
    page: int = Field(default=1, ge=1)
    metric: str = "accuracy"
    reported_value: Optional[float] = None
    majority_class_value: Optional[float] = None
    beats_reported: Optional[bool] = None
    assumption: str = ""
    note: str = ""


class EvidenceIndex(BaseModel):
    """Structured pre-critic index of pages, sections, tables, captions, appendix, ledger, and claims."""
    table_count: int = 0
    unparsed_table_count: int = 0
    tables: list[ExtractedTable] = Field(default_factory=list)
    figure_captions: list[dict] = Field(default_factory=list)
    appendix_pages: list[int] = Field(default_factory=list)
    experiments: list[ExperimentLedgerRow] = Field(default_factory=list)
    claims: list[AuthorClaim] = Field(default_factory=list)
    numeric_checks: list[NumericBaselineCheck] = Field(default_factory=list)
    dataset_language: str = "not stated"
    data_public: str = "not stated"
    code_public: str = "not stated"


class TypedClaim(BaseModel):
    """Single atomic claim extracted from a candidate gap."""
    claim_id: str
    claim_type: ClaimType
    text: str
    evidence_page: Optional[int] = None
    evidence_quote: str = ""
    existence_ok: Optional[bool] = None
    support_verdict: SupportVerdict = "not_checked"
    support_note: str = ""
    verifier_model: str = ""
    closest_experiment: str = ""
    not_covered: str = ""
    numeric_check_note: str = ""


class ParsedPaper(BaseModel):
    title: str = ""
    authors: list[str] = Field(default_factory=list)
    num_pages: int = Field(..., ge=1)
    source: str = ""  # filename or normalized URL
    pages: list[PaperPage] = Field(default_factory=list)
    sections: list[PaperSection] = Field(default_factory=list)
    tables: list[ExtractedTable] = Field(default_factory=list)
    figure_captions: list[dict] = Field(default_factory=list)
    appendix_pages: list[int] = Field(default_factory=list)
    full_text_preview: str = ""
    ingestion: Optional[PaperIngestionInfo] = None


# ---------------------------------------------------------------------------
# Reader Agent output
# ---------------------------------------------------------------------------

class QuotedFact(BaseModel):
    text: str = Field(default="", description="Concise statement in your own words.")
    quote: str = Field(..., description="Exact verbatim quote copied from the cited page.")
    page: int = Field(default=1, ge=1, description="1-indexed page number where the quote appears.")

    @field_validator("page", mode="before")
    @classmethod
    def coerce_page(cls, v: Any) -> int:
        return _coerce_page_int(v)

    @field_validator("text", mode="before")
    @classmethod
    def coerce_text(cls, v: Any) -> str:
        return _coerce_str(v)


class ExperimentCoverageEntry(BaseModel):
    """One row of the Experimental Coverage Matrix built by the Reader."""
    research_question: str = Field(..., description="What this experiment/ablation/analysis tries to establish.")
    method: str = Field(default="", description="How it was investigated (e.g. ablation, benchmark eval, correlation).")
    variables: str = Field(default="", description="What factors were changed, controlled, or compared.")
    dataset: str = Field(default="", description="Dataset or benchmark used.")
    population: str = Field(default="", description="Domain, repositories, users, or models evaluated.")
    metrics: str = Field(default="", description="What was measured.")
    findings: str = Field(default="", description="What the results actually establish.")
    not_established: str = Field(default="", description="What this experiment does NOT establish.")
    evidence_page: int = Field(default=1, ge=1)
    evidence_ref: str = Field(default="", description="Exact Table/Figure/Section/passage reference.")

    @field_validator("evidence_page", mode="before")
    @classmethod
    def coerce_evidence_page(cls, v: Any) -> int:
        return _coerce_page_int(v)


class ReaderOutput(BaseModel):
    title: str = Field(default="", description="Paper title as written in the PDF.")
    summary: str = Field(default="", description="2-3 sentence summary of the paper's goal and contribution.")
    research_problem: str = Field(default="", description="Core research problem the paper addresses.")
    assumptions: list[str] = Field(default_factory=list, description="Key methodological assumptions.")
    baselines: list[str] = Field(default_factory=list, description="Baselines or comparison methods used.")

    @field_validator("summary", "research_problem", "conclusions", mode="before")
    @classmethod
    def coerce_text_fields(cls, v: Any) -> str:
        return _coerce_str(v)

    @field_validator("assumptions", "baselines", mode="before")
    @classmethod
    def coerce_str_list(cls, v: Any) -> list[str]:
        if not v:
            return []
        if isinstance(v, list):
            return [s for s in (_coerce_str(x) for x in v) if s]
        s = _coerce_str(v)
        return [s] if s else []
    claims: list[QuotedFact] = Field(default_factory=list, description="Main claims and findings.")
    method: list[QuotedFact] = Field(default_factory=list, description="Key methodology components.")
    datasets: list[QuotedFact] = Field(default_factory=list, description="Datasets or benchmarks used.")
    metrics: list[QuotedFact] = Field(default_factory=list, description="Evaluation metrics and key results.")
    experiments_and_ablations: list[QuotedFact] = Field(
        default_factory=list,
        description="Key component ablations, model-level comparisons, correlation analyses, human evaluations, error analyses, tables, and runtime/cost measurements.",
    )
    experimental_matrix: list[ExperimentCoverageEntry] = Field(
        default_factory=list,
        description="Structured Experimental Coverage Matrix distinguishing what each experiment establishes vs. does not establish.",
    )
    limitations: list[QuotedFact] = Field(default_factory=list, description="Limitations stated by the authors.")
    future_work: list[QuotedFact] = Field(default_factory=list, description="Future-work directions stated by the authors.")
    conclusions: str = Field(default="", description="Authors' main conclusions.")
    verified_quotes: int = 0
    unverified_quotes_dropped: int = 0


# ---------------------------------------------------------------------------
# Planner Agent output
# ---------------------------------------------------------------------------

class ReviewLens(BaseModel):
    id: str = Field(..., description="Short snake_case identifier, e.g. 'eval_validity'.")
    name: str = Field(..., description="Human-readable lens name.")
    description: str = Field(..., description="What weaknesses or blind spots this lens inspects.")
    rationale: str = Field(..., description="Why this lens matters specifically for this paper.")
    questions: list[str] = Field(default_factory=list, description="2-3 concrete questions for the critic.")


class PlannerOutput(BaseModel):
    lenses: list[ReviewLens] = Field(
        ...,
        min_length=3,
        max_length=3,
        description="Exactly 3 review lenses tailored to this paper.",
    )


# ---------------------------------------------------------------------------
# Citation Scout / External Paper API output
# ---------------------------------------------------------------------------

class ExternalPaper(BaseModel):
    paper_id: str = Field(..., description="Canonical ID returned by the source API.")
    title: str
    authors: list[str] = Field(default_factory=list)
    year: Optional[int] = None
    publication_date: str = ""  # YYYY-MM-DD or YYYY when provided by API
    venue: str = ""
    abstract: str = ""
    url: str = ""
    doi: str = ""
    arxiv_id: str = ""
    citation_count: Optional[int] = None
    relation: Literal["related", "citing", "reference", "novelty_match"] = "related"
    source_api: PaperSourceAPI


class CitationScoutOutput(BaseModel):
    queries_used: list[str] = Field(default_factory=list)
    sources_used: list[str] = Field(default_factory=list)
    related_papers: list[ExternalPaper] = Field(default_factory=list)
    citing_papers: list[ExternalPaper] = Field(default_factory=list)
    references: list[ExternalPaper] = Field(default_factory=list)
    filtering_log: list[dict] = Field(
        default_factory=list,
        description="Audit trail recording why each retrieved paper was kept or dropped.",
    )
    warnings: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Critic Agent output
# ---------------------------------------------------------------------------

class EvidenceItem(BaseModel):
    page: int = Field(default=1, ge=1, description="1-indexed page number in the paper.")
    quote: str = Field(..., description="Exact verbatim quote copied from that page.")
    verified: Optional[bool] = Field(default=None, description="Set by deterministic Python code, never LLM.")
    match_note: str = Field(default="", description="Reason why verification passed or failed.")

    @field_validator("page", mode="before")
    @classmethod
    def coerce_page(cls, v: Any) -> int:
        return _coerce_page_int(v)


class CandidateGap(BaseModel):
    gap_id: str = Field(..., description="Unique ID for this gap, e.g. 'lens1-g1'.")
    lens_id: str
    lens_name: str
    title: str = Field(..., description="Short, specific title for the research gap.")
    problem: str = Field(..., description="Clear description of what is missing or flawed.")
    why_it_matters: str = Field(default="", description="Why solving this gap matters scientifically or practically.")
    evidence: list[EvidenceItem] = Field(default_factory=list, description="At least 1 verbatim quote with page.")
    suggested_experiment: str = Field(..., description="Concrete experiment to address or test this gap.")
    compute_needed: str = Field(default="", description="Estimated GPU/compute needed (e.g. '1x T4/A10G, few hours').")
    difficulty: str = Field(default="", description="Estimated difficulty (low/medium/high).")
    preliminary_feasibility: int = Field(default=3, ge=1, le=5)
    related_paper_ids: list[str] = Field(
        default_factory=list,
        description="IDs from the provided Citation Scout paper list ONLY.",
    )
    origin: GapOrigin = "discovered"
    capability_type: CapabilityType = "evaluation"
    output_type: OutputCategory = "research_gap"
    is_hypothesis: bool = False
    merged_from: list[str] = Field(default_factory=list)
    revision_count: int = 0
    defender_feedback: str = ""
    revision_history: list[str] = Field(default_factory=list)
    claims: list[TypedClaim] = Field(default_factory=list)
    verification_status: VerificationStatus = "needs_human_check"
    what_tested: str = ""
    what_tested_page: Optional[int] = None
    what_not_tested: str = ""
    inferences: list[str] = Field(default_factory=list)
    data_public: str = "not stated"
    code_public: str = "not stated"
    manual_check_notes: str = ""


class CriticDraftGap(BaseModel):
    """Schema the LLM outputs directly for each gap (no internal tracking fields)."""
    title: str = Field(..., description="Short, specific title for the research gap.")
    problem: str = Field(..., description="Clear explanation of what is missing, unverified, or fragile.")
    why_it_matters: str = Field(default="", description="Why addressing this gap matters.")
    evidence: list[EvidenceItem] = Field(
        ...,
        min_length=1,
        description="1 to 3 exact verbatim quotes with 1-indexed page numbers.",
    )
    suggested_experiment: str = Field(..., description="Concrete follow-up experiment, dataset, or ablation.")
    compute_needed: str = Field(default="", description="Rough compute needed (e.g. 'API only' or '1x A10G').")
    difficulty: str = Field(default="", description="low, medium, or high.")
    preliminary_feasibility: int = Field(default=3, ge=1, le=5, description="1=very hard, 5=straightforward.")
    related_paper_ids: list[str] = Field(
        default_factory=list,
        description="Only paper_id strings copied verbatim from the provided API paper list.",
    )
    origin: GapOrigin = Field(
        default="discovered",
        description="'author_acknowledged' if directly stated in paper limitations/future work, else 'discovered'.",
    )
    capability_type: CapabilityType = Field(
        default="evaluation",
        description="'untested' if capability is simply not evaluated yet; 'missing' if demonstrably absent; 'methodological' or 'evaluation'.",
    )
    output_type: OutputCategory = Field(
        default="research_gap",
        description=(
            "'research_gap' for an unanswered scientific question; "
            "'improvement_opportunity' for a practical engineering/method improvement; "
            "'research_hypothesis' for a plausible hypothesis needing more evidence."
        ),
    )
    is_hypothesis: bool = Field(
        default=False,
        description="True when proposing a speculative research hypothesis (e.g. potential bias) not yet empirically demonstrated in the paper.",
    )


    @field_validator("evidence", mode="before")
    @classmethod
    def coerce_evidence_list(cls, v: Any) -> list:
        if isinstance(v, dict):
            return [v]
        return v or []

    @field_validator("title", mode="before")
    @classmethod
    def coerce_title(cls, v: Any) -> str:
        return _coerce_str(v)


class CriticOutput(BaseModel):
    gaps: list[CriticDraftGap] = Field(default_factory=list, max_length=3)

    @classmethod
    def wrap_list(cls, items: list) -> dict:
        wrapped = []
        for x in items:
            if isinstance(x, dict):
                d = dict(x)
                if "problem" not in d and "description" in d:
                    d["problem"] = d["description"]
                if "title" not in d and "problem" in d:
                    d["title"] = str(d["problem"])[:80]
                if isinstance(d.get("evidence"), dict):
                    d["evidence"] = [d["evidence"]]
                wrapped.append(d)
        return {"gaps": wrapped[:3]}


# ---------------------------------------------------------------------------
# Defender Agent output
# ---------------------------------------------------------------------------

class DefenderLLMResult(BaseModel):
    verdict: DefenderVerdict = Field(
        ...,
        description=(
            "'survives' if the gap genuinely holds after reading the paper; "
            "'revise' if it is weak/imprecise but promising and worth one revision; "
            "'rejected' if the paper already addresses it or the argument is flawed."
        ),
    )
    challenge: str = Field(..., description="Strongest counter-argument using the paper's own text.")
    defense_quote: str = Field(
        default="",
        description="Optional verbatim quote from the paper that supports your challenge.",
    )
    defense_page: Optional[int] = Field(
        default=None,
        description="1-indexed page number for defense_quote if provided.",
    )

    @field_validator("defense_page", mode="before")
    @classmethod
    def coerce_defense_page(cls, v: Any) -> Optional[int]:
        if v is None or v == "":
            return None
        return _coerce_page_int(v)
    feedback_for_critic: str = Field(
        default="",
        description="Actionable instructions if verdict is 'revise'.",
    )
    contradiction_type: ContradictionType = Field(
        default="none",
        description="Type of issue found when cross-checking the full paper.",
    )
    classification: GapClassification = Field(
        default="not_evaluated",
        description=(
            "Classify strictly as one of: 'addressed'/'already_addressed', "
            "'partially_addressed'/'partially_evaluated', 'related_but_not_evaluated', "
            "'not_evaluated', 'methodological_limitation', 'unsupported', or 'scope_mismatch'."
        ),
    )
    partially_addresses: str = Field(
        default="",
        description="Exact existing experiment, ablation, correlation, human eval, case study, or error analysis that partially or fully addresses this gap.",
    )
    reformulated_question: str = Field(
        default="",
        description="For partially_addressed candidates, a narrower unanswered research question preserving what remains untested.",
    )
    contradictory_evidence: list[EvidenceItem] = Field(default_factory=list)


class DefendedGap(BaseModel):
    gap: CandidateGap
    verdict: DefenderVerdict
    challenge: str
    defense_quote: str = ""
    defense_page: Optional[int] = None
    defense_quote_verified: Optional[bool] = None
    feedback_for_critic: str = ""
    contradiction_type: ContradictionType = "none"
    classification: GapClassification = "not_evaluated"
    partially_addresses: str = ""
    reformulated_question: str = ""
    contradictory_evidence: list[EvidenceItem] = Field(default_factory=list)


class DefenderBatchItem(DefenderLLMResult):
    gap_id: str = Field(..., description="The exact gap_id being defended.")


class DefenderBatchOutput(BaseModel):
    reviews: list[DefenderBatchItem] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Novelty Checker Agent output
# ---------------------------------------------------------------------------

class NoveltyLLMResult(BaseModel):
    status: Literal[
        "no match found",
        "partial overlap",
        "direct overlap",
        "likely solved",
        "already solved",
        "partly covered",
        "none found in searched sources",
    ] = Field(
        ...,
        description=(
            "Use 'none found in searched sources' when no match was found (NEVER 'proven novel'); "
            "'partly covered' when adjacent work covers part of the problem; "
            "'already solved' when retrieved work directly solves the gap."
        ),
    )
    rationale: str = Field(..., description="Brief explanation distinguishing direct overlap, partial overlap, and unrelated work.")
    closest_paper_ids: list[str] = Field(
        default_factory=list,
        description="Only paper_id strings from the retrieved candidate list that are actually relevant (not unrelated).",
    )
    overlap_evidence_sentence: str = Field(
        default="",
        description="Verbatim sentence from the closest paper's abstract proving overlap (required for 'already solved' or 'partly covered').",
    )
    unrelated_count: int = Field(
        default=0,
        ge=0,
        description="How many retrieved candidate papers were unrelated to the actual gap.",
    )

    @field_validator("status", mode="before")
    @classmethod
    def forbid_proven_novel(cls, v: str) -> str:
        if isinstance(v, str) and "proven" in v.lower():
            return "no match found"
        return v


class NoveltyCheckedGap(BaseModel):
    gap: CandidateGap
    defender_challenge: str = ""
    classification: GapClassification = "not_evaluated"
    partially_addresses: str = ""
    contradictory_evidence: list[EvidenceItem] = Field(default_factory=list)
    verification_status: VerificationStatus = "needs_human_check"
    claims: list[TypedClaim] = Field(default_factory=list)
    check_scope: str = "abstract_only"
    overlap_evidence_sentence: str = ""
    what_tested: str = ""
    what_tested_page: Optional[int] = None
    what_not_tested: str = ""
    inferences: list[str] = Field(default_factory=list)
    data_public: str = "not stated"
    code_public: str = "not stated"
    manual_check_notes: str = ""
    novelty_status: NoveltyStatus = "not checked"
    novelty_rationale: str = ""
    retrieval_coverage: RetrievalCoverage = "adequate"
    literature_verified: bool = True
    check_scope: str = "abstract_only"
    overlap_evidence_sentence: str = ""
    unrelated_count: int = 0
    search_queries: list[str] = Field(default_factory=list)
    closest_work: list[ExternalPaper] = Field(default_factory=list)


class NoveltyBatchItem(NoveltyLLMResult):
    gap_id: str = Field(..., description="The exact gap_id being checked.")


class NoveltyBatchOutput(BaseModel):
    checks: list[NoveltyBatchItem] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Ranker Agent output
# ---------------------------------------------------------------------------

class GapScoreLLM(BaseModel):
    gap_id: str
    evidence_score: int = Field(..., ge=1, le=5)
    novelty_score: int = Field(..., ge=1, le=5)
    feasibility_score: int = Field(..., ge=1, le=5)
    confidence: ConfidenceLevel
    ranking_note: str = Field(..., description="One concise sentence explaining this gap's rank.")
    suggested_experiment: str = Field(default="", description="Refined concrete experiment if helpful.")
    duplicate_of_gap_id: str = Field(
        default="",
        description="If this gap describes the same underlying research problem as a higher-ranked gap, set that gap_id here.",
    )


class RankerLLMOutput(BaseModel):
    ranked: list[GapScoreLLM] = Field(default_factory=list)


class FinalGapCard(BaseModel):
    rank: int
    gap_id: str
    lens_name: str
    title: str
    problem: str
    why_it_matters: str = ""
    evidence: list[EvidenceItem]
    defender_challenge: str = ""
    novelty_status: NoveltyStatus
    novelty_rationale: str = ""
    closest_work: list[ExternalPaper] = Field(default_factory=list)
    suggested_experiment: str
    compute_needed: str = ""
    difficulty: str = ""
    confidence: ConfidenceLevel
    evidence_score: int = Field(..., ge=1, le=5)
    novelty_score: int = Field(..., ge=1, le=5)
    feasibility_score: int = Field(..., ge=1, le=5)
    overall_score: float
    ranking_note: str = ""
    revision_count: int = 0
    origin: GapOrigin = "discovered"
    capability_type: CapabilityType = "evaluation"
    output_type: OutputCategory = "research_gap"
    is_hypothesis: bool = False
    retrieval_coverage: RetrievalCoverage = "adequate"
    literature_verified: bool = True
    merged_from: list[str] = Field(default_factory=list)
    classification: GapClassification = "not_evaluated"
    partially_addresses: str = ""
    contradictory_evidence: list[EvidenceItem] = Field(default_factory=list)
    verification_status: VerificationStatus = "needs_human_check"
    claims: list[TypedClaim] = Field(default_factory=list)
    check_scope: str = "abstract_only"
    overlap_evidence_sentence: str = ""
    what_tested: str = ""
    what_tested_page: Optional[int] = None
    what_not_tested: str = ""
    inferences: list[str] = Field(default_factory=list)
    data_public: str = "not stated"
    code_public: str = "not stated"
    manual_check_notes: str = ""


class RejectedGap(BaseModel):
    gap_id: str
    lens_name: str
    title: str
    stage: Literal["quote_verification", "defender", "duplicate", "novelty_checker", "ranker_overflow"]
    reason: str
    evidence: list[EvidenceItem] = Field(default_factory=list)
    closest_work: list[ExternalPaper] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Single-prompt Baseline output
# ---------------------------------------------------------------------------

class BaselineGapLLM(BaseModel):
    title: str
    problem: str
    evidence_quote: str = ""
    evidence_page: Optional[int] = None
    suggested_experiment: str = ""
    confidence: ConfidenceLevel = "medium"


class BaselineLLMOutput(BaseModel):
    summary: str = ""
    gaps: list[BaselineGapLLM] = Field(default_factory=list, max_length=5)


class BaselineGapResult(BaseModel):
    title: str
    problem: str
    evidence_quote: str = ""
    evidence_page: Optional[int] = None
    quote_verified: Optional[bool] = None
    quote_note: str = ""
    suggested_experiment: str = ""
    confidence: ConfidenceLevel = "medium"


class BaselineResult(BaseModel):
    run_id: str
    paper_title: str
    num_pages: int
    summary: str
    gaps: list[BaselineGapResult] = Field(default_factory=list)
    verified_quote_count: int = 0
    total_tokens: int = 0
    elapsed_ms: int = 0
    model: str = ""
    markdown_report: str = ""


# ---------------------------------------------------------------------------
# Agent Log + Full Run Result
# ---------------------------------------------------------------------------

class AgentLogEntry(BaseModel):
    agent: str
    step: str = ""
    provider: str = ""
    model: str = ""
    started_at: str
    elapsed_ms: int
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    input_data: dict = Field(default_factory=dict)
    output_data: dict = Field(default_factory=dict)
    error: Optional[str] = None


class GapScholarResult(BaseModel):
    run_id: str
    mode: Literal["stub", "live"] = "live"
    paper_title: str
    paper_source: str
    num_pages: int
    summary: str = ""
    reader: Optional[ReaderOutput] = None
    lenses: list[ReviewLens] = Field(default_factory=list)
    citation_scout: Optional[CitationScoutOutput] = None
    top_gaps: list[FinalGapCard] = Field(default_factory=list)
    rejected_gaps: list[RejectedGap] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    total_tokens: int = 0
    elapsed_ms: int = 0
    model: str = ""
    markdown_report: str = ""
    agent_logs_path: str = ""
