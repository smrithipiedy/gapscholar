"""Deterministic (non-LLM) verification helpers.

Rules enforced in Python code:
1. Every quote must actually exist on its cited page number.
2. Every cited external paper ID must come from the API-returned paper pool.
3. Novelty labels must never say "proven novel".
"""

from __future__ import annotations

import re
import unicodedata
from typing import Iterable, Optional

from app.schemas import EvidenceItem, ExternalPaper, ParsedPaper

# Map common PDF ligatures & smart punctuation to plain ASCII equivalents
_CHAR_REPLACEMENTS = str.maketrans({
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\ufb05": "st",
    "\ufb06": "st",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u2010": "-",
    "\u2011": "-",
    "\u2012": "-",
    "\u2013": "-",
    "\u2014": "-",
    "\u2212": "-",
    "\u00a0": " ",
    "\u00ad": "",  # soft hyphen
})


def normalize_for_match(text: str) -> str:
    """Normalize PDF text and quotes so minor formatting artifacts don't cause false failures.

    Still requires the actual words/characters to appear on the cited page.
    """
    if not text:
        return ""
    s = unicodedata.normalize("NFKC", text).translate(_CHAR_REPLACEMENTS)
    # Join words split across line breaks with a hyphen, e.g. "opti-\nmization" -> "optimization"
    s = re.sub(r"([a-zA-Z])-\s*\n\s*([a-zA-Z])", r"\1\2", s)
    # Collapse all whitespace to single space
    s = re.sub(r"\s+", " ", s)
    return s.strip().lower()


def _strip_edge_punctuation(s: str) -> str:
    return s.strip(" \"'`.,;:()[]{}<>…")


def _match_quote_on_text(page_text: str, norm_quote: str, raw_quote: str) -> tuple[bool, str]:
    norm_page = normalize_for_match(page_text)
    if norm_quote in norm_page:
        return True, "Exact match"

    if "..." in norm_quote or "…" in raw_quote:
        raw_parts = re.split(r"\.\.\.|…", norm_quote)
        segments = [_strip_edge_punctuation(p) for p in raw_parts if len(_strip_edge_punctuation(p)) >= 12]
        if segments and all(seg in norm_page for seg in segments):
            pos = 0
            ordered = True
            for seg in segments:
                found = norm_page.find(seg, pos)
                if found == -1:
                    ordered = False
                    break
                pos = found + len(seg)
            if ordered:
                return True, "Ordered ellipsis quote segments"

    quote_tokens = re.findall(r"[a-z0-9]+", norm_quote)
    page_tokens = re.findall(r"[a-z0-9]+", norm_page)
    if len(quote_tokens) >= 4:
        q_joined = " ".join(quote_tokens)
        p_joined = " ".join(page_tokens)
        if q_joined in p_joined:
            return True, "Token-sequence match"

    return False, ""


def find_quote_page(paper: ParsedPaper, quote: str, min_chars: int = 12) -> tuple[Optional[int], str]:
    """Search ALL pages of the paper for `quote`.

    Returns (matching_1_indexed_page, match_kind) or (None, reason).
    """
    norm_quote = _strip_edge_punctuation(normalize_for_match(quote))
    if len(norm_quote) < min_chars:
        return None, f"Quote is too short ({len(norm_quote)} chars; minimum {min_chars}) to verify reliably."

    for p in paper.pages:
        ok, kind = _match_quote_on_text(p.text, norm_quote, quote)
        if ok:
            return p.page, kind
    return None, "Quote not found verbatim on any page of the paper."


def verify_quote_on_page(paper: ParsedPaper, page_num: int, quote: str, min_chars: int = 12) -> tuple[bool, str]:
    """Check deterministically whether `quote` appears verbatim on `page_num`.

    Returns (is_verified, note).
    """
    if page_num < 1 or page_num > len(paper.pages):
        return False, f"Page {page_num} is out of range (paper has {len(paper.pages)} extracted pages)."

    norm_quote = _strip_edge_punctuation(normalize_for_match(quote))
    if len(norm_quote) < min_chars:
        return False, f"Quote is too short ({len(norm_quote)} chars; minimum {min_chars}) to verify reliably."

    ok, kind = _match_quote_on_text(paper.pages[page_num - 1].text, norm_quote, quote)
    if ok:
        return True, f"{kind} verified on page {page_num}."

    found_page, _ = find_quote_page(paper, quote, min_chars=min_chars)
    if found_page is not None and found_page != page_num:
        return False, f"Quote not found on page {page_num} (appears on page {found_page} instead)."

    # Distinguish math/footnote formatting differences from completely missing text
    # WITHOUT weakening strict verbatim verification (still returns False).
    math_stripped_q = re.sub(r"[^a-z]+", " ", norm_quote).strip()
    math_stripped_p = re.sub(r"[^a-z]+", " ", normalize_for_match(paper.pages[page_num - 1].text)).strip()
    q_words = [w for w in math_stripped_q.split() if len(w) >= 3]
    if len(q_words) >= 5:
        hits = sum(1 for w in q_words if w in math_stripped_p.split())
        if hits / len(q_words) >= 0.85:
            return (
                False,
                f"Not a verbatim match on page {page_num} (substantively similar text exists after ignoring math/footnote symbols; verify manually).",
            )

    return False, f"Quote not found verbatim on page {page_num}."


def verify_evidence_list(
    paper: ParsedPaper,
    evidence: list[EvidenceItem],
    *,
    auto_correct_page: bool = False,
) -> tuple[list[EvidenceItem], bool, str]:
    """Verify every EvidenceItem in a gap's evidence list.

    When `auto_correct_page=True`, search all pages; if a quote is found on a
    different page than cited, correct `page` to the true page and mark verified.
    Returns (updated_evidence, all_passed, failure_reason).
    """
    if not evidence:
        return [], False, "No evidence quotes provided."

    updated: list[EvidenceItem] = []
    reasons: list[str] = []
    all_passed = True

    for item in evidence:
        ok, note = verify_quote_on_page(paper, item.page, item.quote)
        page_out = item.page
        if not ok and auto_correct_page:
            found_page, kind = find_quote_page(paper, item.quote)
            if found_page is not None:
                ok = True
                page_out = found_page
                note = f"{kind} verified — auto-corrected page {item.page} -> {found_page}."
        updated.append(
            item.model_copy(update={"page": page_out, "verified": ok, "match_note": note})
        )
        if not ok:
            all_passed = False
            reasons.append(f"p.{item.page}: {note}")

    failure_reason = "; ".join(reasons)
    return updated, all_passed, failure_reason


def filter_verified_papers(
    candidate_ids: Iterable[str],
    api_paper_map: dict[str, ExternalPaper],
) -> list[ExternalPaper]:
    """Keep ONLY paper IDs that genuinely came from our external API responses."""
    seen: set[str] = set()
    verified: list[ExternalPaper] = []
    for pid in candidate_ids:
        key = (pid or "").strip()
        if not key or key in seen:
            continue
        if key in api_paper_map:
            seen.add(key)
            verified.append(api_paper_map[key])
    return verified


def sanitize_novelty_label(label: str) -> str:
    """Normalize novelty label to the 4 allowed statuses; never output 'proven novel'."""
    low = (label or "").strip().lower()
    if low == "not checked":
        return "not checked"
    if "proven" in low or low in (
        "novel",
        "definitely novel",
        "confirmed novel",
        "no match",
        "no match found",
        "not found in searched sources",
        "not found",
    ):
        return "not found in searched sources"
    if low in ("already studied", "direct overlap", "likely solved", "already solved") or "direct" in low or "solved" in low:
        return "already studied"
    if low in ("partly studied", "partial overlap", "partially studied") or "partial" in low or "overlap" in low or "related" in low:
        return "partly studied"
    return "not checked"


# ---------------------------------------------------------------------------
# Generalizable underlying-problem duplicate detection & evidence merging
# ---------------------------------------------------------------------------

_STOPWORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were",
    "have", "has", "had", "not", "but", "they", "their", "them", "only", "also",
    "into", "over", "under", "more", "less", "very", "such", "when", "where",
    "which", "while", "about", "does", "did", "can", "could", "may", "might",
    "should", "would", "will", "been", "being", "than", "then", "there", "these",
    "those", "paper", "authors", "model", "method", "system", "approach", "work",
    "study", "gap", "lack", "lacks", "lacking", "missing", "limited", "limit",
    "evaluate", "evaluated", "evaluation", "test", "tested", "testing", "using",
    "based", "across", "without", "beyond", "outside", "within", "show", "shown",
})

# Canonical concept mapping so paraphrased formulations of the same underlying
# research problem merge reliably across any scientific domain.
_CONCEPT_MAP = {
    "domain": "domain",
    "domains": "domain",
    "cross": "cross_domain",
    "generalize": "generalization",
    "generalization": "generalization",
    "generalizability": "generalization",
    "generalizes": "generalization",
    "transfer": "generalization",
    "ood": "generalization",
    "distribution": "generalization",
    "shift": "generalization",
    "unseen": "generalization",
    "runtime": "compute_overhead",
    "latency": "compute_overhead",
    "overhead": "compute_overhead",
    "cost": "compute_overhead",
    "efficiency": "compute_overhead",
    "compute": "compute_overhead",
    "computational": "compute_overhead",
    "speed": "compute_overhead",
    "human": "human_eval",
    "humans": "human_eval",
    "expert": "human_eval",
    "experts": "human_eval",
    "user": "human_eval",
    "annotator": "human_eval",
    "severity": "severity_rank",
    "ranking": "severity_rank",
    "rank": "severity_rank",
    "prioritize": "severity_rank",
    "prioritizer": "severity_rank",
    "prioritization": "severity_rank",
    "correlation": "correlation",
    "correlates": "correlation",
    "calibration": "correlation",
    "calibrated": "correlation",
    "ablation": "ablation",
    "ablations": "ablation",
    "baseline": "baseline",
    "baselines": "baseline",
    "reproduce": "reproducibility",
    "reproducibility": "reproducibility",
    "multilingual": "multilingual",
    "language": "multilingual",
    "languages": "multilingual",
    "dataset": "dataset",
    "datasets": "dataset",
    "benchmark": "dataset",
    "benchmarks": "dataset",
    "corpus": "dataset",
    "corpora": "dataset",
    "retrieval": "retrieval",
    "literature": "retrieval",
    "citation": "retrieval",
    "citations": "retrieval",
    "external": "external",
    "scalability": "scalability",
    "scale": "scalability",
    "scaling": "scalability",
    "robust": "robustness",
    "robustness": "robustness",
    "bias": "bias",
    "biases": "bias",
    "fairness": "bias",
}


def problem_concept_set(title: str, problem: str) -> set[str]:
    """Extract normalized concept tokens representing a gap's underlying research problem."""
    raw_text = f"{title} {title} {problem}".lower()
    raw_text = raw_text.replace("cross-domain", "cross_domain").replace("out-of-distribution", "generalization")
    raw_text = raw_text.replace("real-world", "generalization")
    tokens = re.findall(r"[a-z_]{3,}", raw_text)
    concepts: set[str] = set()
    for tok in tokens:
        if tok in _STOPWORDS:
            continue
        mapped = _CONCEPT_MAP.get(tok)
        if mapped:
            concepts.add(mapped)
        elif len(tok) >= 4:
            # Lightweight suffix trim so "evaluating"/"evaluations" collapse
            concepts.add(re.sub(r"(ing|tion|s)$", "", tok))
    return concepts


def _evidence_strength_key(gap) -> tuple[int, int, int]:
    verified_items = [e for e in gap.evidence if e.verified]
    total_chars = sum(len(e.quote) for e in verified_items)
    # Prefer gaps with more verified quotes, longer verified evidence, and author-acknowledged precision
    return (len(verified_items), total_chars, int(getattr(gap, "preliminary_feasibility", 0)))


def merge_two_gaps(primary, secondary):
    """Merge `secondary` into `primary`, retaining unique verified evidence and paper IDs."""
    seen_quotes = {normalize_for_match(e.quote) for e in primary.evidence}
    merged_evidence = list(primary.evidence)
    for ev in secondary.evidence:
        nq = normalize_for_match(ev.quote)
        if ev.verified and nq not in seen_quotes:
            seen_quotes.add(nq)
            merged_evidence.append(ev)

    merged_related = list(dict.fromkeys([*primary.related_paper_ids, *secondary.related_paper_ids]))
    merged_from = list(dict.fromkeys([*getattr(primary, "merged_from", []), secondary.gap_id]))
    origin = (
        "author_acknowledged"
        if getattr(primary, "origin", "discovered") == "author_acknowledged"
        or getattr(secondary, "origin", "discovered") == "author_acknowledged"
        else "discovered"
    )
    return primary.model_copy(
        update={
            "evidence": merged_evidence[:4],
            "related_paper_ids": merged_related,
            "merged_from": merged_from,
            "origin": origin,
        }
    )


def _primary_eval_dimensions(title: str, problem: str) -> set[str]:
    """Identify distinct evaluation dimensions so unrelated research questions are never merged."""
    low = f"{title} {problem}".lower()
    dims: set[str] = set()
    if any(k in low for k in ("cross-llm", "cross llm", "different llm", "backbone", "multiple models", "model families")):
        dims.add("cross_llm")
    if any(k in low for k in ("cross-benchmark", "cross benchmark", "additional benchmark", "other benchmarks")):
        dims.add("cross_benchmark")
    if any(k in low for k in ("cross-domain", "cross domain", "other domains", "clinical", "biomedical", "engineering")):
        dims.add("cross_domain")
    if any(k in low for k in ("reproduc", "open-source", "code release", "replication")):
        dims.add("reproducibility")
    if any(k in low for k in ("error-correction", "error correction", "category-wise", "per-category", "rebuttal")):
        dims.add("error_correction")
    if any(k in low for k in ("ranking stability", "severity", "prioritizer", "rank instability", "scoring formula")):
        dims.add("ranking_stability")
    if any(k in low for k in ("runtime", "latency", "overhead", "compute cost", "token cost")):
        dims.add("compute_overhead")
    if any(k in low for k in ("paper length", "document length", "longer paper", "length-dependent", "length robustness")):
        dims.add("paper_length")
    if any(k in low for k in ("model size", "model-size", "model scale", "parameter count", "scale-dependent")):
        dims.add("model_scale")
    if any(k in low for k in ("statistical significance", "confidence interval", "p-value", "error bar")):
        dims.add("statistical_sig")
    if any(k in low for k in ("author-agent bias", "author agent bias", "sycophanc", "self-preference")):
        dims.add("speculative_bias")
    return dims


def _dimensions_conflict(dims_a: set[str], dims_b: set[str]) -> bool:
    """Return True when two gaps explicitly target DIFFERENT primary evaluation dimensions."""
    if not dims_a or not dims_b:
        return False
    # If they share at least one dimension, they may overlap; if disjoint, keep separate!
    return dims_a.isdisjoint(dims_b)


def deduplicate_candidate_gaps(gaps: list, *, similarity_threshold: float = 0.42) -> tuple[list, list]:
    """Merge gaps that share the same underlying research problem (concept Jaccard / overlap).

    Never merges gaps that target distinct primary evaluation dimensions (e.g.,
    cross-LLM vs. cross-benchmark generalization, reproducibility vs. error-correction).
    Returns (unique_merged_gaps, rejected_duplicate_entries).
    """
    from app.schemas import RejectedGap

    if len(gaps) <= 1:
        return list(gaps), []

    # Sort strongest evidence first so the best-supported gap becomes the canonical entry
    ordered = sorted(gaps, key=_evidence_strength_key, reverse=True)
    kept: list = []
    kept_concepts: list[set[str]] = []
    kept_dims: list[set[str]] = []
    rejected_dups: list[RejectedGap] = []

    for gap in ordered:
        concepts = problem_concept_set(gap.title, gap.problem)
        dims = _primary_eval_dimensions(gap.title, gap.problem)
        matched_idx = None
        best_score = 0.0
        for idx, existing_c in enumerate(kept_concepts):
            if not concepts or not existing_c:
                continue
            if _dimensions_conflict(dims, kept_dims[idx]):
                continue
            inter = len(concepts & existing_c)
            union = len(concepts | existing_c)
            jaccard = inter / union if union else 0.0
            # Also catch subset paraphrases (e.g. short title repeating a core problem)
            min_len = min(len(concepts), len(existing_c))
            containment = inter / min_len if min_len else 0.0
            score = max(jaccard, containment * 0.78 if inter >= 3 else 0.0)
            # Strong title-level match for paraphrases within the same evaluation dimension
            title_c = problem_concept_set(gap.title, "")
            exist_title_c = problem_concept_set(kept[idx].title, "")
            if title_c and exist_title_c:
                t_inter = len(title_c & exist_title_c)
                if t_inter >= 2 and (t_inter / min(len(title_c), len(exist_title_c))) >= 0.65:
                    score = max(score, 0.7)
            if score >= similarity_threshold and score > best_score:
                best_score = score
                matched_idx = idx

        if matched_idx is not None:
            canonical = kept[matched_idx]
            kept[matched_idx] = merge_two_gaps(canonical, gap)
            kept_concepts[matched_idx] = kept_concepts[matched_idx] | concepts
            kept_dims[matched_idx] = kept_dims[matched_idx] | dims
            rejected_dups.append(
                RejectedGap(
                    gap_id=gap.gap_id,
                    lens_name=gap.lens_name,
                    title=gap.title,
                    stage="duplicate",
                    reason=(
                        f"Merged into '{canonical.title}' ({canonical.gap_id}) — same underlying "
                        f"research problem (similarity {best_score:.2f}); strongest evidence retained."
                    ),
                    evidence=gap.evidence,
                )
            )
        else:
            kept.append(gap)
            kept_concepts.append(concepts)
            kept_dims.append(dims)

    return kept, rejected_dups


def find_relevant_paper_snippets(
    paper: ParsedPaper,
    title: str,
    problem: str,
    *,
    max_snippets: int = 5,
    snippet_chars: int = 460,
) -> list[dict]:
    """Deterministically scan ALL extracted pages of the paper using several phrasings.

    Expands concepts into related synonyms and also searches for table rows and
    'with/without' ablation conditions so Defender never misses evidence phrased
    differently from the proposed gap.
    """
    concepts = problem_concept_set(title, problem)
    # Also include raw content keywords from title/problem (e.g. "table", "rebuttal", "length")
    raw_terms = {
        t for t in re.findall(r"[a-z0-9\-]{4,}", f"{title} {problem}".lower())
        if t not in _STOPWORDS
    }
    # Expand phrasings using reverse concept map so alternate wordings match
    expanded_terms: set[str] = set(raw_terms)
    for word, canon in _CONCEPT_MAP.items():
        if canon in concepts:
            expanded_terms.add(word)
    eval_markers = (
        "table ", "ablation", "correlation", "spearman", "pearson", "human eval",
        "precision", "recall", "specificity", "limitation", "future work",
        "open-source", "closed-source", "non-ai", "error analysis", "runtime",
        "w/o ", "without ", "with ", "baseline", "random", "majority",
    )

    scored: list[tuple[int, int, str]] = []
    for p in paper.pages:
        lines = [ln.strip() for ln in p.text.split("\n") if ln.strip()]
        # Build sliding windows of ~5 lines so table headers + values stay together
        step = 3
        for start in range(0, max(1, len(lines)), step):
            chunk = " ".join(lines[start : start + 5])
            if len(chunk) < 25:
                continue
            low = chunk.lower()
            term_hits = sum(2 for t in raw_terms if t in low)
            expanded_hits = sum(1 for t in expanded_terms if t not in raw_terms and t in low)
            concept_hits = sum(1 for c in concepts if c.replace("_", " ") in low or c.split("_")[0] in low)
            eval_hits = sum(1 for m in eval_markers if m in low)
            total = term_hits + expanded_hits + concept_hits + eval_hits
            if (term_hits >= 1 or expanded_hits >= 2) and total >= 3:
                scored.append((total, p.page, chunk[:snippet_chars]))

    scored.sort(key=lambda x: (-x[0], x[1]))
    results: list[dict] = []
    seen_pages_prefix: set[tuple[int, str]] = set()
    for score, pg, text in scored:
        key = (pg, text[:45].lower())
        if key in seen_pages_prefix:
            continue
        seen_pages_prefix.add(key)
        results.append({"page": pg, "score": score, "snippet": text})
        if len(results) >= max_snippets:
            break
    return results


def format_evidence_ledger(reader, *, max_rows: int = 80) -> str:
    """Format the Reader's evidence ledger and claim-support map for Critics and Defender."""
    if reader is None:
        return "(No evidence ledger available.)"
    lines: list[str] = []
    ledger = getattr(reader, "evidence_ledger", []) or []
    if ledger:
        lines.append("EXPERIMENTS LEDGER (every table row / with-without condition):")
        for row in ledger[:max_rows]:
            ref = f" [{row.source_ref}]" if row.source_ref else ""
            lines.append(
                f"- {row.experiment_id} (p.{row.page}{ref}) | Q: {row.question} | "
                f"Cond: {row.conditions} | Data: {row.datasets} | Baselines: {row.baselines} | "
                f"Metrics: {row.metrics} | Result: {row.result}"
            )
    claim_support = getattr(reader, "claim_support", []) or []
    if claim_support:
        lines.append("\nAUTHOR CLAIMS & SUPPORTING EXPERIMENTS:")
        for cs in claim_support[:max_rows]:
            lines.append(
                f"- [{cs.support_strength.upper()}] (p.{cs.page}) Claim: {cs.claim} "
                f"-> Supported by: {cs.supporting_experiment}"
            )
    return "\n".join(lines) if lines else "(Evidence ledger is empty — inspect full paper text.)"


def format_component_io(reader) -> str:
    """Format each component's real inputs and outputs for Critics and Defender."""
    if reader is None:
        return "(No component I/O map available.)"
    items = getattr(reader, "component_io", []) or []
    if not items:
        return "(No explicit component I/O entries extracted — verify against full paper method text.)"
    lines = ["COMPONENT INPUTS & OUTPUTS (do NOT propose experiments changing inputs a component never uses):"]
    for c in items:
        lines.append(f"- {c.component} (p.{c.page}) | Inputs: {c.inputs} | Outputs: {c.outputs}")
    return "\n".join(lines)
