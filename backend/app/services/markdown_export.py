"""Markdown report generator for GapScholar multi-agent and baseline outputs."""

from __future__ import annotations

from app.schemas import AI_DISCLAIMER, BaselineResult, ExternalPaper, GapScholarResult


def _format_paper_line(p: ExternalPaper) -> str:
    date_str = p.published_date or (str(p.year) if p.year else "date unknown")
    link = f" — {p.url}" if p.url else ""
    return f"{p.title} ({date_str}) [{p.source_api}]{link}"


def build_markdown_report(result: GapScholarResult) -> str:
    lines: list[str] = [
        f"# GapScholar Report: {result.paper_title}",
        "",
        f"> **Disclaimer:** {AI_DISCLAIMER}",
        "",
        f"- **Run ID:** `{result.run_id}`",
        f"- **Mode:** `{result.mode}`",
        f"- **Source:** {result.paper_source}",
        f"- **Pages:** {result.num_pages}",
        *([f"- **Research Question:** {result.research_question}"] if result.research_question else []),
        f"- **Model:** `{result.model}`",
        f"- **Total Tokens:** {result.total_tokens:,}",
        f"- **Elapsed Time:** {result.elapsed_ms / 1000:.2f}s",
        "",
        "## Paper Summary",
        "",
        result.summary or "_No summary available._",
        "",
    ]

    if result.accounting:
        a = result.accounting
        lines.append("## Execution Accounting")
        lines.append("")
        lines.append(
            f"- Generated: **{a.candidates_generated}** · Investigated: **{a.candidates_investigated}** · "
            f"Verified: **{a.candidates_verified}** · Accepted: **{a.candidates_accepted}** · "
            f"Unresolved: **{a.candidates_unresolved}** · Rejected: **{a.candidates_rejected}** · "
            f"Lost to errors: **{a.candidates_lost_to_errors}**"
        )
        if a.stage_errors:
            lines.append("- Stage errors:")
            for err in a.stage_errors:
                lines.append(f"  - {err}")
        lines.append("")

    if result.models_used:
        lines.append("## Models Used by Agent")
        lines.append("")
        for agent_name, model_list in result.models_used.items():
            lines.append(f"- **`{agent_name}`**: {', '.join(f'`{m}`' for m in model_list)}")
        lines.append("")

    if result.lenses:
        lines.append("## Review Lenses")
        lines.append("")
        for lens in result.lenses:
            lines.append(f"- **{lens.name}** (`{lens.id}`): {lens.rationale}")
        lines.append("")

    if result.routing_trace:
        lines.append("## Supervisor Routing Trace")
        lines.append("")
        for entry in result.routing_trace:
            lines.append(
                f"- `{entry.supervisor}` step {entry.step} → **`{entry.next_agent}`** "
                f"({entry.decided_by}): {entry.reason}"
            )
        lines.append("")

    lines.append(f"## Top Ranked Research Gaps ({len(result.top_gaps)})")
    lines.append("")
    if not result.top_gaps:
        lines.append("_No confirmed recommendations. See unresolved findings and investigation warnings below._")
        lines.append("")
    else:
        for gap in result.top_gaps:
            lines.append(f"### {gap.rank}. {gap.title}")
            lines.append(
                f"- **Lens:** {gap.lens_name} | **Type:** `{gap.finding_kind}` | "
                f"**Confidence:** `{gap.confidence}` | **Novelty:** `{gap.novelty_status}`"
            )
            if gap.novelty_caveat:
                lines.append(f"- **Scope note:** {gap.novelty_caveat}")
            lines.append(
                f"- **Scores:** Evidence {gap.evidence_score}/5 · Novelty {gap.novelty_score}/5 · "
                f"Feasibility {gap.feasibility_score}/5 · Overall **{gap.overall_score:.2f}/5**"
            )
            if gap.search_queries:
                lines.append("- **Searches:** " + " / ".join(gap.search_queries))
            if gap.searched_at or gap.freshness_status != "unknown" or gap.sources_queried:
                src = ", ".join(gap.sources_queried) if gap.sources_queried else "none"
                ts = gap.searched_at or gap.search_date or "unknown time"
                lines.append(f"- **Literature Provenance:** `{gap.freshness_status}` · searched `{ts}` · sources: {src}")
            if gap.partial_failures:
                lines.append(f"- **Partial retrieval failures:** {'; '.join(gap.partial_failures)}")
            if gap.revision_count:
                lines.append(f"- **Revised after Defender review:** {gap.revision_count}x")
            lines.append("")
            lines.append(f"**Problem:** {gap.problem}")
            lines.append("")
            lines.append("**Supporting Quotes:**")
            for ev in gap.evidence:
                badge = "quote found in paper" if ev.verified else "not checked / quote not found"
                lines.append(f'- (p.{ev.page}, {badge}) "{ev.quote}"')
            lines.append("")
            if gap.what_tested:
                lines.append(f"**What Was Tested:** {gap.what_tested}")
            if gap.what_not_tested:
                lines.append(f"**What Was Not Tested:** {gap.what_not_tested}")
            if gap.closest_experiment:
                cite = f" ({gap.citation_ref})" if gap.citation_ref else ""
                lines.append(f"**Closest Experiment{cite}:** {gap.closest_experiment}")
            if gap.defender_challenge:
                lines.append(f"**Defender Verdict (`{gap.defender_action}`):** {gap.defender_challenge}")
                lines.append("")
            if gap.novelty_rationale:
                sd = f", searched {gap.search_date}" if gap.search_date else ""
                lines.append(f"**Novelty Check (`{gap.novelty_status}`{sd}):** {gap.novelty_rationale}")
                if gap.broad_question_status:
                    lines.append(f"- **Broad question status:** `{gap.broad_question_status}`")
                if gap.remaining_test_scope:
                    lines.append(f"- **Narrower unresolved test:** {gap.remaining_test_scope}")
                lines.append("")
            if gap.source_evidence:
                lines.append("**Per-Source Evidence:**")
                for se in gap.source_evidence:
                    lines.append(f"- **{se.title or se.paper_id}** (`{se.paper_id}`) — supports: {se.supports} | does not cover: {se.does_not_cover}")
                lines.append("")
            if gap.closest_work:
                lines.append("**Closest Work (returned by APIs):**")
                for p in gap.closest_work:
                    lines.append(f"- {_format_paper_line(p)}")
                lines.append("")
            lines.append(f"**Suggested Experiment:** {gap.suggested_experiment}")
            if gap.ranking_note:
                lines.append(f"\n_Ranker note: {gap.ranking_note}_")
            lines.append("")

    if result.unverified_candidates:
        lines.append(f"## Unverified Candidates ({len(result.unverified_candidates)})")
        lines.append("")
        lines.append("_Supported or flagged items whose external novelty was not established by this search (not rejected)._")
        lines.append("")
        for uc in result.unverified_candidates:
            lines.append(f"### {uc.title} ({uc.lens_name})")
            lines.append(f"- **Type:** `{uc.finding_kind}` | **Defender:** `{uc.defender_action}` | **Novelty:** `{uc.novelty_status}` | **Confidence:** `{uc.confidence}`")
            if uc.novelty_caveat:
                lines.append(f"- **Scope note:** {uc.novelty_caveat}")
            lines.append(f"- **Problem:** {uc.problem}")
            if uc.evidence:
                for ev in uc.evidence:
                    badge = "quote found in paper" if ev.verified else "not verbatim"
                    lines.append(f'  - (p.{ev.page}, {badge}) "{ev.quote}"')
            if uc.suggested_experiment:
                lines.append(f"- **Suggested Experiment:** {uc.suggested_experiment}")
            if uc.search_queries:
                lines.append("- **Searches:** " + " / ".join(uc.search_queries))
            if uc.searched_at or uc.freshness_status != "unknown" or uc.sources_queried:
                src = ", ".join(uc.sources_queried) if uc.sources_queried else "none"
                ts = uc.searched_at or uc.search_date or "unknown time"
                lines.append(f"- **Literature Provenance:** `{uc.freshness_status}` · searched `{ts}` · sources: {src}")
            if uc.partial_failures:
                lines.append(f"- **Partial retrieval failures:** {'; '.join(uc.partial_failures)}")
            if uc.novelty_rationale:
                lines.append(f"- **Novelty note:** {uc.novelty_rationale}")
            if uc.closest_work:
                lines.append("- **Related studies returned by APIs:**")
                for p in uc.closest_work:
                    lines.append(f"  - {_format_paper_line(p)}")
            lines.append("")

    if result.rejected_gaps:
        lines.append(f"## Rejected Gaps ({len(result.rejected_gaps)})")
        lines.append("")
        for rg in result.rejected_gaps:
            lines.append(f"- **{rg.title}** ({rg.lens_name}) — rejected at `{rg.stage}`: {rg.reason}")
            for work in rg.closest_work:
                lines.append(f"  - {work.title} ({work.paper_id}) {work.url}")
        lines.append("")

    if result.warnings:
        lines.append("## Warnings")
        lines.append("")
        for w in result.warnings:
            lines.append(f"- {w}")
        lines.append("")

    status_counts: dict[str, int] = {}
    for gap in result.top_gaps:
        status_counts[gap.novelty_status] = status_counts.get(gap.novelty_status, 0) + 1
    if not result.top_gaps:
        closing_note = (
            "No surviving gaps were ranked, so no novelty labels were assigned. "
            "GapScholar never claims a gap is \"proven novel\"."
        )
    else:
        summary_parts = [f"{cnt} `{lbl}`" for lbl, cnt in status_counts.items()]
        closing_note = (
            f"Novelty labels in this report: {', '.join(summary_parts)} "
            "(checked against queried academic APIs: Semantic Scholar, OpenAlex, arXiv). "
            "GapScholar never claims a gap is \"proven novel\"."
        )
    lines.append(f"> Note: {closing_note}")
    return "\n".join(lines).strip() + "\n"


def build_baseline_markdown(result: BaselineResult) -> str:
    lines: list[str] = [
        f"# GapScholar Single-Prompt Baseline: {result.paper_title}",
        "",
        f"- **Run ID:** `{result.run_id}`",
        f"- **Pages:** {result.num_pages}",
        f"- **Model:** `{result.model}`",
        f"- **Total Tokens:** {result.total_tokens:,}",
        f"- **Excluded for missing or invalid evidence:** {result.excluded_count}",
        "- Quote matching only. Literature and novelty were not checked.",
        f"- **Verified Quotes:** {result.verified_quote_count}/{len(result.gaps)}",
        f"- **Elapsed Time:** {result.elapsed_ms / 1000:.2f}s",
    ]
    if result.truncated:
        lines.append(f"- **Input Status:** {result.truncation_note or 'TRUNCATED'}")
    lines.extend([
        "",
        "## Summary",
        "",
        result.summary or "_No summary available._",
        "",
        "## Gaps (Single-Prompt Baseline)",
        "",
    ])
    for i, g in enumerate(result.gaps, start=1):
        lines.append(f"### {i}. {g.title}")
        lines.append(f"- **Confidence:** `{g.confidence}`")
        lines.append(f"- **Problem:** {g.problem}")
        if g.evidence_quote:
            v = "✓ Verified" if g.quote_verified else "✗ Unverified"
            pg = f"p.{g.evidence_page}" if g.evidence_page else "p.?"
            lines.append(f'- **Quote ({pg}, {v}):** "{g.evidence_quote}"')
        if g.suggested_experiment:
            lines.append(f"- **Suggested Experiment:** {g.suggested_experiment}")
        lines.append("")
    return "\n".join(lines).strip() + "\n"
