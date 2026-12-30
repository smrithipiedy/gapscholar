"""One orchestrator. Four reusable specialist nodes. No nested or per-lens agents."""
from __future__ import annotations

import operator
from typing import Annotated, Callable, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.types import Command

from app.schemas import (
    CandidateGap, CitationScoutOutput, DefendedGap, FinalGapCard, NoveltyCheckedGap,
    ParsedPaper, ReaderOutput, RejectedGap, ReviewLens, RoutingTraceEntry,
)
from app.services.ranker import run_ranker
from app.services.planner import review_assignment


class Investigation(TypedDict, total=False):
    run_id: str
    research_question: str
    paper: ParsedPaper
    reader_output: ReaderOutput
    lenses: list[ReviewLens]
    citation_scout: CitationScoutOutput
    candidate_gaps: list[CandidateGap]
    pending: list[CandidateGap]
    revisions: list[CandidateGap]
    defended_gaps: Annotated[list[DefendedGap], operator.add]
    rejected_gaps: Annotated[list[RejectedGap], operator.add]
    novelty_gaps: list[NoveltyCheckedGap]
    final_gaps: list[FinalGapCard]
    routing_trace: Annotated[list[RoutingTraceEntry], operator.add]
    warnings: Annotated[list[str], operator.add]


def build_gapscholar_graph(*, reader_fn: Callable, critic_fn: Callable,
                           defender_fn: Callable, novelty_checker_fn: Callable,
                           synthesize: Callable = run_ranker):
    def orchestrator(state: Investigation):
        update = {}
        if "reader_output" not in state:
            target, reason = "reader", "Extract claims, scope and evidence from the paper."
        elif "candidate_gaps" not in state:
            target, reason = "critic", "Investigate flaws and improvements supported by the paper."
            update["lenses"] = [review_assignment(state["reader_output"])]
        elif state.get("revisions"):
            target = "critic"
            reason = f"Repair evidence or narrow {len(state['revisions'])} challenged proposal(s) once."
        elif state.get("pending"):
            target, reason = "defender", "Check only new proposals against the paper and counterevidence."
        elif state.get("defended_gaps") and "novelty_gaps" not in state:
            target, reason = "novelty_checker", "Check surviving proposals against related literature."
        else:
            target = "finish"
            reason = "No surviving proposals to rank."
            if state.get("novelty_gaps"):
                update.update(synthesize(state))
                reason = "Prioritise grounded findings and preserve unresolved questions."
        entry = RoutingTraceEntry(supervisor="orchestrator", step=len(state.get("routing_trace", [])) + 1,
                                  next_agent=target, reason=reason)
        return Command(goto=END if target == "finish" else target,
                       update={**update, "routing_trace": [entry]})

    def critic(state: Investigation):
        # A single critic owns discovery and all corrections. Never resubmit a stale draft.
        accepted, rejected, repairs = [], [], []
        for old in state.get("revisions") or [None]:
            result = critic_fn({**state, "lens": state["lenses"][0], "revision_gap": old,
                                "enable_quote_retry": old is None, "citation_scout": CitationScoutOutput()})
            accepted.extend(result.get("candidate_gaps", []))
            rejected.extend(result.get("rejected_gaps", []))
            repairs.extend(result.get("quote_retry_gaps", []))
            if old and not result.get("candidate_gaps") and not result.get("rejected_gaps"):
                rejected.append(RejectedGap(
                    gap_id=old.gap_id, title=old.title, lens_name=old.lens_name, evidence=old.evidence,
                    stage="quote_verification" if not all(e.verified for e in old.evidence) else "defender",
                    reason=f"No supported revision returned. {old.defender_feedback}",
                ))
        latest = {g.gap_id: g for g in state.get("candidate_gaps", []) + accepted}
        return {"candidate_gaps": list(latest.values()), "pending": state.get("pending", []) + accepted,
                "revisions": repairs, "rejected_gaps": rejected}

    def defender(state: Investigation):
        result = defender_fn({**state, "candidate_gaps": state["pending"]})
        revisions = result.pop("gaps_to_revise", [])
        if any(g.revision_count for g in revisions):
            raise RuntimeError("Incomplete review: revision limit exceeded.")
        return {**result, "pending": [], "revisions": revisions}

    graph = StateGraph(Investigation)
    graph.add_node("orchestrator", orchestrator)
    graph.add_edge(START, "orchestrator")
    for role, worker in (("reader", reader_fn), ("critic", critic), ("defender", defender),
                         ("novelty_checker", novelty_checker_fn)):
        graph.add_node(role, worker)
        graph.add_edge(role, "orchestrator")
    return graph.compile()


def build_live_graph():
    from app.agents.reader import run_reader
    from app.agents.critic import run_critic
    from app.agents.defender import run_defender
    from app.agents.novelty_checker import run_novelty_checker
    from app.services.citation_scout import run_citation_scout

    def literature(state: Investigation):
        # Citation lookup is an on-demand search tool, only after paper review.
        try:
            search = run_citation_scout(state)
        except Exception as exc:
            search = {"citation_scout": CitationScoutOutput(), "warnings": [f"Citation lookup failed: {exc}"]}
        result = run_novelty_checker({**state, "citation_scout": search["citation_scout"]})
        warnings = search["warnings"] + result.get("warnings", [])
        novelty_gaps = list(result.get("novelty_gaps", []))

        # Generic literature-first discovery when the user supplied a research question.
        rq = (state.get("research_question") or "").strip()
        if rq:
            from app.services.literature_discovery import discover_followup_opportunities

            base_pool = search["citation_scout"].related_papers + search["citation_scout"].citing_papers
            src_titles = tuple(x.title for x in (state.get("paper"), state.get("reader_output")) if x)
            try:
                fu_gaps, fu_warns, _ = discover_followup_opportunities(
                    rq, source_titles=src_titles, existing_pool=base_pool
                )
                novelty_gaps.extend(fu_gaps)
                warnings.extend(fu_warns)
            except Exception as exc:
                warnings.append(f"Literature-first discovery failed: {str(exc)[:120]}")

        return {
            **result,
            "novelty_gaps": novelty_gaps,
            "citation_scout": search["citation_scout"],
            "warnings": warnings,
        }

    return build_gapscholar_graph(reader_fn=run_reader, critic_fn=run_critic,
                                  defender_fn=run_defender, novelty_checker_fn=literature)


def build_stub_graph():
    from app.agents import stubs

    def literature(state: Investigation):
        return stubs.stub_novelty_checker({**state, "citation_scout": CitationScoutOutput()})

    return build_gapscholar_graph(reader_fn=stubs.stub_reader, critic_fn=stubs.stub_critic,
                                  defender_fn=stubs.stub_defender, novelty_checker_fn=literature,
                                  synthesize=stubs.stub_ranker)
