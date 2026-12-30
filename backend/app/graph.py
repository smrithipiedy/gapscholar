"""GapScholar hierarchical multi-agent LangGraph orchestration.

Architecture (two parent supervisors, each compiled as a LangGraph subgraph):

    START
      -> analysis_supervisor (subgraph)
           analysis_router  --Command(goto=...)-->  reader          -> analysis_router
           analysis_router  --Command(goto=...)-->  planner         -> analysis_router
           analysis_router  --Command(goto=[Send])--> critic (x3)   -> analysis_router
           analysis_router  --Command(goto=END)-->  (hands candidate_gaps downstream)
      -> verification_supervisor (subgraph)
           verification_router --Command(goto=...)--> citation_scout  -> verification_router
           verification_router --Command(goto=...)--> defender        -> verification_router
           verification_router --Command(goto=[Send])--> revise_critic -> verification_router (max 1 rev/gap)
           verification_router --Command(goto=...)--> novelty_checker -> verification_router
           verification_router --Command(goto=...)--> ranker          -> verification_router
           verification_router --Command(goto=END)--> (final report)
    END

All existing agents, prompts, APIs, and model settings are reused verbatim.
Routing rules:
- Supervisors return `Command(goto=...)` and log a structured `RoutingDecision(next_agent, reason)`.
- Code enforces prerequisites and valid choices; invalid/failed LLM decisions fall back to a rule default.
- The LLM router is ONLY called when there is a real branching choice (e.g. fetch more related work,
  revise weak gaps once, or proceed). Mandatory sequential steps use code rules to save free quota.
- Hard limit on total steps per supervisor and at most 1 revision per gap.
- Any agent failure is caught, logged as a warning, and marked "not checked" — never passed or crashing.
"""

from __future__ import annotations

import operator
from typing import Annotated, Callable, Literal, Optional, TypedDict

from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send

from app.schemas import (
    CandidateGap,
    CitationScoutOutput,
    DefendedGap,
    FinalGapCard,
    NoveltyCheckedGap,
    ParsedPaper,
    ReaderOutput,
    RejectedGap,
    ReviewLens,
    RoutingDecision,
    RoutingTraceEntry,
)
from app.services.llm import invoke_structured
from app.services.logger import get_logger

MAX_SUPERVISOR_STEPS = 12


def merge_gaps_by_id(
    existing: list[CandidateGap],
    incoming: list[CandidateGap],
) -> list[CandidateGap]:
    """Merge parallel Critic outputs by `gap_id`, keeping highest `revision_count`."""
    merged: dict[str, CandidateGap] = {}
    for g in existing or []:
        merged[g.gap_id] = g
    for g in incoming or []:
        prev = merged.get(g.gap_id)
        if prev is None or g.revision_count >= prev.revision_count:
            merged[g.gap_id] = g
    return list(merged.values())


def merge_routing_trace(
    existing: list[RoutingTraceEntry],
    incoming: list[RoutingTraceEntry],
) -> list[RoutingTraceEntry]:
    """Deduplicate routing trace entries across subgraph state handoffs."""
    merged: dict[tuple[str, int, str], RoutingTraceEntry] = {}
    for entry in existing or []:
        merged[(entry.supervisor, entry.step, entry.next_agent)] = entry
    for entry in incoming or []:
        merged[(entry.supervisor, entry.step, entry.next_agent)] = entry
    return list(merged.values())


# ---------------------------------------------------------------------------
# 1. Shared Graph State (used by parent graph and both supervisor subgraphs)
# ---------------------------------------------------------------------------

class GapScholarState(TypedDict, total=False):
    run_id: str
    paper: ParsedPaper

    # Linear / agent outputs
    reader_output: ReaderOutput
    lenses: list[ReviewLens]
    citation_scout: CitationScoutOutput

    # Fan-out / merged outputs
    candidate_gaps: Annotated[list[CandidateGap], merge_gaps_by_id]
    defended_gaps: Annotated[list[DefendedGap], operator.add]
    rejected_gaps: Annotated[list[RejectedGap], operator.add]
    gaps_to_revise: list[CandidateGap]
    novelty_gaps: list[NoveltyCheckedGap]
    final_gaps: list[FinalGapCard]

    # Hierarchical routing & failure tracking
    routing_trace: Annotated[list[RoutingTraceEntry], merge_routing_trace]
    warnings: Annotated[list[str], operator.add]

    # Internal progress flags (so failed agents still advance and never loop)
    analysis_steps: int
    verification_steps: int
    reader_done: bool
    planner_done: bool
    critics_done: bool
    scout_attempts: int
    defender_done: bool
    revisions_attempted: bool
    novelty_done: bool
    ranker_done: bool


# ---------------------------------------------------------------------------
# 2. Supervisor Routing Helper (LLM only on real branching choices)
# ---------------------------------------------------------------------------

_ROUTER_PROMPT = ChatPromptTemplate.from_messages([
    (
        "system",
        (
            "You are the {supervisor_name} router in GapScholar.\n"
            "Choose the single best `next_agent` strictly from the allowed list: {valid_choices}.\n"
            "Provide a brief, concrete `reason` (1 sentence)."
        ),
    ),
    (
        "human",
        "Current state summary:\n{state_summary}\n\nAllowed next steps: {valid_choices}",
    ),
])


def _decide_next_step(
    *,
    supervisor: Literal["analysis_supervisor", "verification_supervisor"],
    valid_choices: list[str],
    default_choice: str,
    default_reason: str,
    state_summary: str,
    step: int,
    use_llm: bool,
) -> tuple[str, RoutingTraceEntry]:
    """Return (chosen_next_agent, RoutingTraceEntry).

    Calls the LLM ONLY when `use_llm=True` and `len(valid_choices) > 1`.
    If the LLM call fails or returns an invalid agent name, falls back to `default_choice`.
    """
    if not use_llm or len(valid_choices) <= 1:
        entry = RoutingTraceEntry(
            supervisor=supervisor,
            next_agent=default_choice,
            reason=default_reason,
            decided_by="rule",
            step=step,
        )
        return default_choice, entry

    try:
        decision, _ = invoke_structured(
            prompt=_ROUTER_PROMPT,
            schema=RoutingDecision,
            variables={
                "supervisor_name": supervisor,
                "valid_choices": ", ".join(valid_choices),
                "state_summary": state_summary,
            },
            temperature=0.0,
        )
        chosen = (decision.next_agent or "").strip()
        if chosen in valid_choices:
            entry = RoutingTraceEntry(
                supervisor=supervisor,
                next_agent=chosen,
                reason=decision.reason.strip() or default_reason,
                decided_by="llm",
                step=step,
            )
            return chosen, entry

        # Invalid choice from LLM -> safe rule fallback
        entry = RoutingTraceEntry(
            supervisor=supervisor,
            next_agent=default_choice,
            reason=f"LLM picked invalid step '{chosen}'; fell back to '{default_choice}'.",
            decided_by="fallback",
            step=step,
        )
        return default_choice, entry
    except Exception as exc:
        entry = RoutingTraceEntry(
            supervisor=supervisor,
            next_agent=default_choice,
            reason=f"LLM router unavailable ({str(exc)[:80]}); fell back to '{default_choice}'.",
            decided_by="fallback",
            step=step,
        )
        return default_choice, entry


def _log_error(state: GapScholarState, agent: str, exc: Exception) -> str:
    msg = f"{agent} failed and was marked 'not checked': {str(exc)[:180]}"
    logger = get_logger(state.get("run_id", ""))
    if logger:
        logger.log_agent(agent, step="error", error=str(exc))
    return msg


# ---------------------------------------------------------------------------
# 3. Subgraph 1: Analysis Supervisor (Reader, Planner, parallel Critics)
# ---------------------------------------------------------------------------

def build_analysis_supervisor(
    *,
    reader_fn: Callable,
    planner_fn: Callable,
    critic_fn: Callable,
):
    """Compile the Analysis Supervisor subgraph."""

    def safe_reader(state: GapScholarState) -> dict:
        try:
            out = reader_fn(state)
            return {**out, "reader_done": True}
        except Exception as exc:
            paper = state["paper"]
            warn = _log_error(state, "reader", exc)
            return {
                "reader_output": ReaderOutput(title=paper.title, summary="not checked (reader failed)"),
                "reader_done": True,
                "warnings": [warn],
            }

    def safe_planner(state: GapScholarState) -> dict:
        try:
            out = planner_fn(state)
            return {**out, "planner_done": True}
        except Exception as exc:
            warn = _log_error(state, "planner", exc)
            fallback_lenses = [
                ReviewLens(
                    id="eval_validity",
                    name="Evaluation Validity",
                    description="Check benchmarks, baselines, and metrics.",
                    rationale="Fallback lens after Planner error.",
                    questions=["Are key evaluation dimensions missing?"],
                )
            ]
            return {"lenses": fallback_lenses, "planner_done": True, "warnings": [warn]}

    def safe_critic(state: dict) -> dict:
        try:
            return critic_fn(state)
        except Exception as exc:
            warn = _log_error(state, "critic", exc)
            return {"candidate_gaps": [], "rejected_gaps": [], "warnings": [warn]}

    def mark_critics_done(state: GapScholarState) -> dict:
        return {"critics_done": True}

    def analysis_router(state: GapScholarState) -> Command:
        step = int(state.get("analysis_steps", 0)) + 1
        if step > MAX_SUPERVISOR_STEPS:
            entry = RoutingTraceEntry(
                supervisor="analysis_supervisor",
                next_agent="finish",
                reason=f"Reached max supervisor step limit ({MAX_SUPERVISOR_STEPS}).",
                decided_by="rule",
                step=step,
            )
            return Command(goto=END, update={"analysis_steps": step, "routing_trace": [entry]})

        if not state.get("reader_done"):
            chosen, entry = _decide_next_step(
                supervisor="analysis_supervisor",
                valid_choices=["reader"],
                default_choice="reader",
                default_reason="Paper must be extracted before planning lenses.",
                state_summary="reader_done=False",
                step=step,
                use_llm=False,
            )
            return Command(goto=chosen, update={"analysis_steps": step, "routing_trace": [entry]})

        if not state.get("planner_done"):
            chosen, entry = _decide_next_step(
                supervisor="analysis_supervisor",
                valid_choices=["planner"],
                default_choice="planner",
                default_reason="Reader finished; select review lenses tailored to the paper.",
                state_summary="reader_done=True, planner_done=False",
                step=step,
                use_llm=False,
            )
            return Command(goto=chosen, update={"analysis_steps": step, "routing_trace": [entry]})

        if not state.get("critics_done"):
            lenses = state.get("lenses", [])
            if not lenses:
                entry = RoutingTraceEntry(
                    supervisor="analysis_supervisor",
                    next_agent="finish",
                    reason="No review lenses available to run Critics.",
                    decided_by="rule",
                    step=step,
                )
                return Command(
                    goto=END,
                    update={"analysis_steps": step, "critics_done": True, "routing_trace": [entry]},
                )

            entry = RoutingTraceEntry(
                supervisor="analysis_supervisor",
                next_agent="critics",
                reason=f"Fanning out {len(lenses)} parallel Critic worker(s) via Send.",
                decided_by="rule",
                step=step,
            )
            scout = state.get("citation_scout") or CitationScoutOutput()
            sends = [
                Send(
                    "critic",
                    {
                        "run_id": state["run_id"],
                        "paper": state["paper"],
                        "reader_output": state.get("reader_output"),
                        "citation_scout": scout,
                        "lens": lens,
                        "revision_gap": None,
                    },
                )
                for lens in lenses
            ]
            return Command(goto=sends, update={"analysis_steps": step, "routing_trace": [entry]})

        entry = RoutingTraceEntry(
            supervisor="analysis_supervisor",
            next_agent="finish",
            reason=f"Analysis complete; handing {len(state.get('candidate_gaps', []))} candidate gap(s) to Verification Supervisor.",
            decided_by="rule",
            step=step,
        )
        return Command(goto=END, update={"analysis_steps": step, "routing_trace": [entry]})

    sub = StateGraph(GapScholarState)
    sub.add_node("analysis_router", analysis_router)
    sub.add_node("reader", safe_reader)
    sub.add_node("planner", safe_planner)
    sub.add_node("critic", safe_critic)
    sub.add_node("critics_done_node", mark_critics_done)

    sub.add_edge(START, "analysis_router")
    sub.add_edge("reader", "analysis_router")
    sub.add_edge("planner", "analysis_router")
    # Wait for ALL parallel Critics to finish, mark critics_done, then return to supervisor.
    sub.add_edge("critic", "critics_done_node")
    sub.add_edge("critics_done_node", "analysis_router")

    return sub.compile()


# ---------------------------------------------------------------------------
# 4. Subgraph 2: Verification Supervisor (Citation Scout, Defender,
#    optional 1-time Critic revision, Novelty Checker, Ranker)
# ---------------------------------------------------------------------------

def build_verification_supervisor(
    *,
    citation_scout_fn: Callable,
    critic_fn: Callable,
    defender_fn: Callable,
    novelty_checker_fn: Callable,
    ranker_fn: Callable,
    use_llm_routing: bool = True,
):
    """Compile the Verification Supervisor subgraph."""

    def safe_citation_scout(state: GapScholarState) -> dict:
        attempts = int(state.get("scout_attempts", 0)) + 1
        try:
            out = citation_scout_fn(state)
            return {**out, "scout_attempts": attempts}
        except Exception as exc:
            warn = _log_error(state, "citation_scout", exc)
            return {
                "citation_scout": state.get("citation_scout") or CitationScoutOutput(warnings=[warn]),
                "scout_attempts": attempts,
                "warnings": [warn],
            }

    def safe_defender(state: GapScholarState) -> dict:
        try:
            out = defender_fn(state)
            return {**out, "defender_done": True}
        except Exception as exc:
            warn = _log_error(state, "defender", exc)
            # Mark surviving candidates as "not checked" (never silently passed!)
            fallback_defended = [
                DefendedGap(
                    gap=g,
                    verdict="survives",
                    defender_action="not checked",
                    challenge="not checked (defender failed)",
                    classification="not_evaluated",
                )
                for g in state.get("candidate_gaps", [])
            ]
            return {
                "defended_gaps": fallback_defended,
                "gaps_to_revise": [],
                "defender_done": True,
                "warnings": [warn],
            }

    def safe_revise_critic(state: dict) -> dict:
        try:
            return critic_fn(state)
        except Exception as exc:
            warn = _log_error(state, "critic", exc)
            return {"candidate_gaps": [], "rejected_gaps": [], "warnings": [warn]}

    def mark_revision_done(state: GapScholarState) -> dict:
        # Force Defender to re-check the revised gaps on the next router tick.
        return {"revisions_attempted": True, "defender_done": False, "gaps_to_revise": []}

    def safe_novelty_checker(state: GapScholarState) -> dict:
        try:
            out = novelty_checker_fn(state)
            return {**out, "novelty_done": True}
        except Exception as exc:
            warn = _log_error(state, "novelty_checker", exc)
            # Failed novelty check is ALWAYS labeled "not checked", never passed!
            fallback_novelty = [
                NoveltyCheckedGap(
                    gap=d.gap,
                    defender_challenge=d.challenge,
                    defender_action=d.defender_action,
                    closest_experiment=d.closest_experiment,
                    citation_ref=d.citation_ref,
                    quote_supports_claim=d.quote_supports_claim,
                    support_check_note=d.support_check_note,
                    classification=d.classification,
                    partially_addresses=d.partially_addresses,
                    novelty_status="not checked",
                    novelty_rationale="not checked (novelty checker failed)",
                    retrieval_coverage="none",
                    literature_verified=False,
                )
                for d in state.get("defended_gaps", [])
            ]
            return {
                "novelty_gaps": fallback_novelty,
                "novelty_done": True,
                "warnings": [warn],
            }

    def safe_ranker(state: GapScholarState) -> dict:
        try:
            out = ranker_fn(state)
            return {**out, "ranker_done": True}
        except Exception as exc:
            warn = _log_error(state, "ranker", exc)
            return {"final_gaps": [], "ranker_done": True, "warnings": [warn]}

    def verification_router(state: GapScholarState) -> Command:
        step = int(state.get("verification_steps", 0)) + 1
        if step > MAX_SUPERVISOR_STEPS:
            entry = RoutingTraceEntry(
                supervisor="verification_supervisor",
                next_agent="finish",
                reason=f"Reached max supervisor step limit ({MAX_SUPERVISOR_STEPS}).",
                decided_by="rule",
                step=step,
            )
            return Command(goto=END, update={"verification_steps": step, "routing_trace": [entry]})

        scout_attempts = int(state.get("scout_attempts", 0))
        scout = state.get("citation_scout")
        scout_count = len(scout.related_papers) + len(scout.citing_papers) if scout else 0

        # 1. Prerequisite: run Citation Scout at least once
        if scout_attempts == 0:
            chosen, entry = _decide_next_step(
                supervisor="verification_supervisor",
                valid_choices=["citation_scout"],
                default_choice="citation_scout",
                default_reason="Fetch related and citing papers before verification checks.",
                state_summary="scout_attempts=0",
                step=step,
                use_llm=False,
            )
            return Command(goto=chosen, update={"verification_steps": step, "routing_trace": [entry]})

        # Real choice A: if Citation Scout returned very little (< 2 papers), should we try once more or proceed?
        if scout_attempts == 1 and scout_count < 2 and not state.get("defender_done"):
            chosen, entry = _decide_next_step(
                supervisor="verification_supervisor",
                valid_choices=["citation_scout", "defender"],
                default_choice="defender",
                default_reason=f"Citation Scout returned {scout_count} paper(s); proceed to Defender to save API quota.",
                state_summary=f"scout_attempts=1, papers_found={scout_count}, candidate_gaps={len(state.get('candidate_gaps', []))}",
                step=step,
                use_llm=use_llm_routing,
            )
            return Command(goto=chosen, update={"verification_steps": step, "routing_trace": [entry]})

        # 2. Prerequisite: run Defender on candidate gaps
        if not state.get("defender_done"):
            if not state.get("candidate_gaps"):
                entry = RoutingTraceEntry(
                    supervisor="verification_supervisor",
                    next_agent="finish",
                    reason="No candidate gaps to verify; finishing run.",
                    decided_by="rule",
                    step=step,
                )
                return Command(goto=END, update={"verification_steps": step, "routing_trace": [entry]})

            chosen, entry = _decide_next_step(
                supervisor="verification_supervisor",
                valid_choices=["defender"],
                default_choice="defender",
                default_reason="Cross-check candidate gaps against the full paper with Defender.",
                state_summary=f"candidate_gaps={len(state.get('candidate_gaps', []))}",
                step=step,
                use_llm=False,
            )
            return Command(goto=chosen, update={"verification_steps": step, "routing_trace": [entry]})

        # Real choice B: weak-but-promising gaps flagged for 1-time revision (strictly revision_count == 0)
        to_revise = [
            g for g in state.get("gaps_to_revise", []) if g.revision_count == 0
        ]
        if to_revise and not state.get("revisions_attempted"):
            chosen, entry = _decide_next_step(
                supervisor="verification_supervisor",
                valid_choices=["revise_critics", "novelty_checker"],
                default_choice="revise_critics",
                default_reason=f"Defender flagged {len(to_revise)} gap(s) for one revision pass.",
                state_summary=f"gaps_to_revise={len(to_revise)}, defended_gaps={len(state.get('defended_gaps', []))}",
                step=step,
                use_llm=use_llm_routing,
            )
            if chosen == "revise_critics":
                lens_by_id = {l.id: l for l in state.get("lenses", [])}
                sends = []
                for gap in to_revise:
                    lens = lens_by_id.get(gap.lens_id)
                    if lens is None:
                        continue
                    sends.append(
                        Send(
                            "revise_critic",
                            {
                                "run_id": state["run_id"],
                                "paper": state["paper"],
                                "reader_output": state.get("reader_output"),
                                "citation_scout": scout or CitationScoutOutput(),
                                "lens": lens,
                                "revision_gap": gap,
                            },
                        )
                    )
                if sends:
                    return Command(
                        goto=sends,
                        update={"verification_steps": step, "routing_trace": [entry]},
                    )
            return Command(
                goto="novelty_checker",
                update={"verification_steps": step, "revisions_attempted": True, "routing_trace": [entry]},
            )

        # 3. Prerequisite: Novelty Checker
        if not state.get("novelty_done"):
            chosen, entry = _decide_next_step(
                supervisor="verification_supervisor",
                valid_choices=["novelty_checker"],
                default_choice="novelty_checker",
                default_reason="Search external APIs for prior work on surviving gaps.",
                state_summary=f"defended_gaps={len(state.get('defended_gaps', []))}",
                step=step,
                use_llm=False,
            )
            return Command(goto=chosen, update={"verification_steps": step, "routing_trace": [entry]})

        # 4. Prerequisite: Ranker
        if not state.get("ranker_done"):
            chosen, entry = _decide_next_step(
                supervisor="verification_supervisor",
                valid_choices=["ranker"],
                default_choice="ranker",
                default_reason="Deduplicate, calibrate scores, and rank the top 5 gaps.",
                state_summary=f"novelty_gaps={len(state.get('novelty_gaps', []))}",
                step=step,
                use_llm=False,
            )
            return Command(goto=chosen, update={"verification_steps": step, "routing_trace": [entry]})

        # Real choice C: done -> finish
        entry = RoutingTraceEntry(
            supervisor="verification_supervisor",
            next_agent="finish",
            reason=f"Verification complete; produced {len(state.get('final_gaps', []))} ranked gap(s).",
            decided_by="rule",
            step=step,
        )
        return Command(goto=END, update={"verification_steps": step, "routing_trace": [entry]})

    sub = StateGraph(GapScholarState)
    sub.add_node("verification_router", verification_router)
    sub.add_node("citation_scout", safe_citation_scout)
    sub.add_node("defender", safe_defender)
    sub.add_node("revise_critic", safe_revise_critic)
    sub.add_node("revision_done_node", mark_revision_done)
    sub.add_node("novelty_checker", safe_novelty_checker)
    sub.add_node("ranker", safe_ranker)

    sub.add_edge(START, "verification_router")
    sub.add_edge("citation_scout", "verification_router")
    sub.add_edge("defender", "verification_router")
    sub.add_edge("revise_critic", "revision_done_node")
    sub.add_edge("revision_done_node", "verification_router")
    sub.add_edge("novelty_checker", "verification_router")
    sub.add_edge("ranker", "verification_router")

    return sub.compile()


# ---------------------------------------------------------------------------
# 5. Parent Graph Builder (wires both Supervisor Subgraphs)
# ---------------------------------------------------------------------------

def build_gapscholar_graph(
    *,
    reader_fn: Callable,
    planner_fn: Callable,
    citation_scout_fn: Callable,
    critic_fn: Callable,
    defender_fn: Callable,
    novelty_checker_fn: Callable,
    ranker_fn: Callable,
    use_llm_routing: bool = False,
):
    """Compile the hierarchical GapScholar StateGraph with two supervisor subgraphs."""
    analysis_sub = build_analysis_supervisor(
        reader_fn=reader_fn,
        planner_fn=planner_fn,
        critic_fn=critic_fn,
    )
    verification_sub = build_verification_supervisor(
        citation_scout_fn=citation_scout_fn,
        critic_fn=critic_fn,
        defender_fn=defender_fn,
        novelty_checker_fn=novelty_checker_fn,
        ranker_fn=ranker_fn,
        use_llm_routing=use_llm_routing,
    )

    parent = StateGraph(GapScholarState)
    parent.add_node("analysis_supervisor", analysis_sub)
    parent.add_node("verification_supervisor", verification_sub)

    parent.add_edge(START, "analysis_supervisor")
    parent.add_edge("analysis_supervisor", "verification_supervisor")
    parent.add_edge("verification_supervisor", END)

    return parent.compile()


def build_stub_graph():
    """Hierarchical graph wired with stub agents (rule-based routing, zero API calls)."""
    from app.agents.stubs import (
        stub_citation_scout,
        stub_critic,
        stub_defender,
        stub_novelty_checker,
        stub_planner,
        stub_ranker,
        stub_reader,
    )

    return build_gapscholar_graph(
        reader_fn=stub_reader,
        planner_fn=stub_planner,
        citation_scout_fn=stub_citation_scout,
        critic_fn=stub_critic,
        defender_fn=stub_defender,
        novelty_checker_fn=stub_novelty_checker,
        ranker_fn=stub_ranker,
        use_llm_routing=False,
    )


def build_live_graph():
    """Hierarchical graph wired with real agents and LLM routing on real branching choices."""
    from app.agents.citation_scout import run_citation_scout
    from app.agents.critic import run_critic
    from app.agents.defender import run_defender
    from app.agents.novelty_checker import run_novelty_checker
    from app.agents.planner import run_planner
    from app.agents.ranker import run_ranker
    from app.agents.reader import run_reader

    return build_gapscholar_graph(
        reader_fn=run_reader,
        planner_fn=run_planner,
        citation_scout_fn=run_citation_scout,
        critic_fn=run_critic,
        defender_fn=run_defender,
        novelty_checker_fn=run_novelty_checker,
        ranker_fn=run_ranker,
        use_llm_routing=True,
    )
