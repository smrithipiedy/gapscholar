"""Pydantic schemas for GapScholar's restructured 7-stage LangGraph workflow.

Flow:
  Reader -> Auditor -> Gap Hunter -> [Prior-Work Investigators (parallel via Send)]
         -> Verifier -> Feasibility Judge -> Advisor
"""

from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

IdeaStatus = Literal[
    "open in searched sources",
    "partly studied",
    "already answered",
    "not checked",
]
ClaimSupportLevel = Literal["supported", "partly_supported", "unsupported"]
IdeaSourceType = Literal[
    "unsupported_claim",
    "partly_supported_claim",
    "hedged_wording",
    "single_run_result",
    "confounded_settings",
    "limitation",
    "future_work",
]


# ---------------------------------------------------------------------------
# Stage 2: Auditor (claim-to-experiment table)
# ---------------------------------------------------------------------------

class ClaimExperimentRow(BaseModel):
    claim_id: str = Field(..., description="Short unique ID, e.g. 'c1'.")
    claim: str = Field(..., description="Author claim copied concisely from the paper.")
    section: str = Field(default="", description="Section where claim appears (abstract, intro, results, conclusion, footnote, appendix).")
    page: int = Field(..., ge=1)
    quote: str = Field(..., description="Exact verbatim quote supporting that the authors make this claim.")
    matching_experiment: str = Field(default="", description="Experiment/table/ablation testing this claim, or 'none found'.")
    experiment_page: Optional[int] = Field(default=None)
    support_level: ClaimSupportLevel = Field(
        ...,
        description="'supported' if experiment directly tests claim; 'partly_supported' if narrower/incomplete; 'unsupported' if no experiment tests it.",
    )
    reason: str = Field(..., description="One concise sentence explaining the support assessment.")


class AuditorOutput(BaseModel):
    rows: list[ClaimExperimentRow] = Field(default_factory=list)
    hedged_statements: list[str] = Field(default_factory=list, description="Exact hedged phrases like 'we suspect', 'may', 'might', 'suggests' with page.")
    single_run_notes: list[str] = Field(default_factory=list, description="Results reported from a single run/seed or without variance/error bars.")
    confounded_changes: list[str] = Field(default_factory=list, description="Places where multiple settings/components changed together.")


# ---------------------------------------------------------------------------
# Stage 3: Gap Hunter (up to 8 ideas)
# ---------------------------------------------------------------------------

class GapIdea(BaseModel):
    idea_id: str = Field(..., description="Short ID, e.g. 'idea-1'.")
    title: str = Field(..., description="Concise, testable idea title.")
    question: str = Field(..., description="Specific research question or hypothesis to investigate.")
    source_type: IdeaSourceType
    linked_claim_ids: list[str] = Field(default_factory=list)
    evidence_quote: str = Field(..., description="Exact verbatim quote from the paper motivating this idea.")
    evidence_page: int = Field(..., ge=1)
    why_suspect: str = Field(..., description="One concise sentence explaining what the paper leaves unresolved.")
    initial_queries: list[str] = Field(default_factory=list, max_length=2, description="1-2 starter search queries.")


class GapHunterOutput(BaseModel):
    ideas: list[GapIdea] = Field(default_factory=list, max_length=8)


# ---------------------------------------------------------------------------
# Stage 4: Prior-Work Investigator (parallel via Send, max 4 searches each)
# ---------------------------------------------------------------------------

class InvestigatedPaper(BaseModel):
    paper_id: str
    title: str
    year: Optional[int] = None
    url: str = ""
    source_api: str = ""
    abstract_snippet: str = ""
    relevance_note: str = ""


class InvestigationResult(BaseModel):
    idea_id: str
    idea_title: str
    status: IdeaStatus
    queries_used: list[str] = Field(default_factory=list)
    searches_run: int = 0
    search_failed: bool = False
    closest_papers: list[InvestigatedPaper] = Field(default_factory=list)
    summary: str = Field(..., description="Honest finding based ONLY on papers actually read (abstract/title).")
    evidence_sentence: str = Field(default="", description="Sentence from a cited paper's abstract proving overlap/answer if applicable.")

    @field_validator("status", mode="before")
    @classmethod
    def forbid_novelty_overclaim(cls, v: str) -> str:
        low = str(v or "").strip().lower()
        if "novel" in low or "proven" in low:
            return "open in searched sources"
        if low in ("open in searched sources", "partly studied", "already answered", "not checked"):
            return low
        if "already" in low or "solved" in low:
            return "already answered"
        if "part" in low:
            return "partly studied"
        if "not checked" in low or "fail" in low:
            return "not checked"
        return "open in searched sources"


# ---------------------------------------------------------------------------
# Stage 5: Verifier
# ---------------------------------------------------------------------------

class VerifiedIdea(BaseModel):
    idea: GapIdea
    investigation: InvestigationResult
    quote_exists: bool = False
    quote_page: int = 1
    quote_text: str = ""
    quote_supports_claim: bool = False
    support_note: str = ""
    kept: bool = False
    drop_reason: str = ""


# ---------------------------------------------------------------------------
# Stage 6: Feasibility Judge
# ---------------------------------------------------------------------------

class FeasibilityAssessment(BaseModel):
    idea_id: str
    who_cares: str = Field(..., description="Which community/practitioners/researchers care about the answer.")
    data_needed: str = Field(..., description="Datasets needed and whether public or 'not stated'.")
    compute_needed: str = Field(..., description="GPU/API resources needed.")
    smallest_experiment: str = Field(..., description="Smallest useful experiment to test this idea.")
    cost_arithmetic: str = Field(..., description="Explicit arithmetic for cost/time estimate (e.g. '3 models x 500 samples x 1k tok = 1.5M tok @ $0.20/M = $0.30').")
    recommendation: Literal["strong_lead", "worth_trying", "weak_lead"] = "worth_trying"
    risk: str = Field(default="", description="Main risk or confounder.")


class FeasibilityBatchOutput(BaseModel):
    assessments: list[FeasibilityAssessment] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Stage 7: Advisor (final report)
# ---------------------------------------------------------------------------

class AdvisorReportLLM(BaseModel):
    base_paper_verdict: str = Field(..., description="Honest one-line verdict on how promising this base paper is.")
    what_id_do: str = Field(
        ...,
        description="The best 1-2 leads, first experiment, main risks — OR honest advice to pick another base paper if leads are weak.",
    )
    unverified_memory_notes: list[str] = Field(
        default_factory=list,
        description="Any note from model memory (explicitly labeled unverified).",
    )


class FinalAdvisorReport(BaseModel):
    run_id: str
    paper_title: str
    paper_source: str
    num_pages: int
    base_paper_verdict: str
    kept_ideas: list[VerifiedIdea] = Field(default_factory=list)
    dropped_ideas: list[VerifiedIdea] = Field(default_factory=list)
    feasibility: dict[str, FeasibilityAssessment] = Field(default_factory=dict)
    auditor_rows: list[ClaimExperimentRow] = Field(default_factory=list)
    queries_used: list[str] = Field(default_factory=list)
    what_id_do: str = ""
    unverified_memory_notes: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    elapsed_ms: int = 0
    total_tokens: int = 0
    markdown_report: str = ""
