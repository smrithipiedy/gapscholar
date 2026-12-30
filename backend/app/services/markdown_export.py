"""Markdown report generator for GapScholar multi-agent and baseline outputs."""

from __future__ import annotations

from app.schemas import AI_DISCLAIMER, BaselineResult, GapScholarResult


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
        f"- **Model:** `{result.model}`",
        f"- **Total Tokens:** {result.total_tokens:,}",
        f"- **Elapsed Time:** {result.elapsed_ms / 1000:.2f}s",
        "",
        "## Paper Summary",
        "",
        result.summary or "_No summary available._",
        "",
    ]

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
        lines.append("_No gaps survived checks._")
        lines.append("")
    else:
        for gap in result.top_gaps:
            lines.append(f"### {gap.rank}. {gap.title}")
            lines.append(
                f"- **Lens:** {gap.lens_name} | **Confidence:** `{gap.confidence}` | "
                f"**Novelty:** `{gap.novelty_status}`"
            )
            lines.append(
                f"- **Scores:** Evidence {gap.evidence_score}/5 · Novelty {gap.novelty_score}/5 · "
                f"Feasibility {gap.feasibility_score}/5 · Overall **{gap.overall_score:.2f}/5**"
            )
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
                lines.append(f"**Novelty Check (`{gap.novelty_status}`):** {gap.novelty_rationale}")
                lines.append("")
            if gap.closest_work:
                lines.append("**Closest Work (returned by APIs):**")
                for p in gap.closest_work:
                    year = f" ({p.year})" if p.year else ""
                    link = f" — {p.url}" if p.url else ""
                    lines.append(f"- {p.title}{year} [{p.source_api}]{link}")
                lines.append("")
            lines.append(f"**Suggested Experiment:** {gap.suggested_experiment}")
            if gap.ranking_note:
                lines.append(f"\n_Ranker note: {gap.ranking_note}_")
            lines.append("")

    if result.rejected_gaps:
        lines.append(f"## Rejected Gaps ({len(result.rejected_gaps)})")
        lines.append("")
        for rg in result.rejected_gaps:
            lines.append(f"- **{rg.title}** ({rg.lens_name}) — rejected at `{rg.stage}`: {rg.reason}")
        lines.append("")

    if result.warnings:
        lines.append("## Warnings")
        lines.append("")
        for w in result.warnings:
            lines.append(f"- {w}")
        lines.append("")

    lines.append(
        "> Note: Novelty labels report `no match found` against queried academic APIs "
        "(Semantic Scholar, OpenAlex, arXiv). GapScholar never claims a gap is \"proven novel\"."
    )
    return "\n".join(lines).strip() + "\n"


def build_baseline_markdown(result: BaselineResult) -> str:
    lines: list[str] = [
        f"# GapScholar Single-Prompt Baseline: {result.paper_title}",
        "",
        f"- **Run ID:** `{result.run_id}`",
        f"- **Pages:** {result.num_pages}",
        f"- **Model:** `{result.model}`",
        f"- **Total Tokens:** {result.total_tokens:,}",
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
