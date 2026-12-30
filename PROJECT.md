# GapScholar

## Project Overview

GapScholar is an AI-powered research intelligence system that helps researchers, students and academics identify meaningful research gaps, unexplored directions, methodological limitations and improvement opportunities within existing scientific literature.

Given a research paper, GapScholar critically examines its contributions, methodology, assumptions, experiments, findings and limitations. It investigates relevant existing literature to determine whether potential research opportunities remain unexplored, have been partially investigated or have already been addressed.

GapScholar is fundamentally a **multi-agent orchestration system applied to scientific research discovery**. Its intelligence must emerge from coordinated, specialised agents that investigate, challenge, verify and refine findings rather than from a single LLM generating suggestions.

## Problem Statement

Identifying a meaningful research problem requires researchers to:

- Understand existing research thoroughly.
- Critically evaluate methodologies and experimental evidence.
- Identify overlooked assumptions, limitations and unanswered questions.
- Investigate related literature.
- Determine whether proposed research directions have already been explored.
- Assess their scientific significance and practical feasibility.

This process is time-consuming, cognitively demanding and particularly difficult for inexperienced researchers.

Conventional AI assistants can summarise papers and generate research ideas, but frequently produce superficial suggestions, overlook existing experiments, fabricate citations or incorrectly present established research as unexplored.

GapScholar aims to address these shortcomings through systematic, evidence-grounded research investigation.

## Core Objectives

1. Reduce the effort required to identify worthwhile research opportunities.
2. Critically analyse research rather than merely summarising it.
3. Discover meaningful gaps beyond explicitly stated limitations and future work.
4. Investigate potential gaps against existing scientific literature.
5. Prevent unsupported claims, fabricated evidence and false novelty assertions.
6. Translate validated research opportunities into actionable research directions.
7. Demonstrate genuine multi-agent reasoning, collaboration, investigation and verification.

## Input Requirements

The user should be able to provide a research paper through:

- PDF upload.
- Publicly accessible research paper URL.

The system must consider the complete accessible paper, including its methodology, experiments, results, tables, figures, limitations, appendices and references.

## Research Capabilities

GapScholar should investigate, where applicable:

- Unsupported or insufficiently validated claims.
- Methodological limitations.
- Experimental design weaknesses.
- Missing or inadequate comparative evaluations.
- Unexplored variables and configurations.
- Unvalidated theoretical assumptions.
- Generalisation and scalability limitations.
- Reliability, robustness and efficiency concerns.
- Contradictions and inconsistencies.
- Unanswered research questions.
- Opportunities to extend, improve or combine existing approaches.

These are investigation categories, not mandatory findings. The system must adapt its analysis to the nature and scope of each paper.

It must support experimental, theoretical, conceptual, architectural, methodological and survey papers without imposing inappropriate evaluation criteria.

## Literature Investigation

Every meaningful candidate research gap should be investigated against relevant scientific literature.

The investigation must establish:

- Whether the original paper already addresses the proposed gap.
- Whether subsequent or related research addresses it.
- Whether existing solutions address it completely or partially.
- What meaningful research opportunity, if any, remains.
- Whether sufficient evidence exists to reach a conclusion.

Failure to discover relevant literature must not be interpreted as proof of novelty.

## Expected Output

GapScholar should produce a structured research intelligence report containing:

### Paper Assessment

A concise critical assessment of the paper, its contributions, strengths and limitations.

### Research Opportunities

Each research opportunity should include:

- Clear research gap or opportunity title.
- Explanation of the underlying problem.
- Supporting evidence from the original paper.
- Relevant page, section, table or figure references.
- Findings from related literature.
- Current research status.
- Scientific significance.
- Confidence and associated uncertainty.
- Proposed research direction.
- Suggested experiments or investigation methods.
- Expected resources and implementation difficulty.
- Potential risks and limitations.

### Research Status

Each investigated opportunity should be classified appropriately:

- Open within the searched literature.
- Partially addressed.
- Already addressed.
- Insufficient evidence to determine status.
- Unsupported or outside the paper's relevant scope.

### Research Recommendations

Prioritise the most worthwhile opportunities based on evidence, significance, feasibility and potential contribution.

Explain which opportunities are worth pursuing, why they matter and how a researcher could begin investigating them.

### Investigation Transparency

Expose the evidence, literature sources, search queries, rejected candidates, unresolved questions and limitations of the investigation.

## Research Integrity Requirements

- Never fabricate citations, quotations, experimental results or evidence.
- Never claim guaranteed research novelty.
- Never confuse an author's claim with an empirically demonstrated result.
- Never present an already-addressed limitation as an unexplored gap.
- Never treat unsuccessful literature retrieval as evidence of absence.
- Distinguish verified facts, reasonable inferences and speculative hypotheses.
- Distinguish scientific research gaps from engineering improvement opportunities.
- Preserve uncertainty throughout the investigation.
- Do not manufacture findings to satisfy an expected output count.
- Do not discard potentially useful research directions solely because their novelty cannot be established.
- Clearly communicate incomplete investigations and processing failures.

## Multi-Agent System Identity

GapScholar must remain a genuine multi-agent orchestration system.

Research investigation should involve specialised agents with distinct responsibilities, independent reasoning contexts, meaningful collaboration, evidence exchange, critical evaluation and verification.

Agents should not merely execute a predetermined sequence of generic prompts. They should contribute independently to the investigation, challenge conclusions, resolve disagreements, refine candidates and respond appropriately to insufficient evidence or failed investigations.

The multi-agent approach must provide measurable value over a conventional single-prompt research assistant.

## Product Experience

The system should provide a professional, intuitive research workspace where users can:

- Submit research papers.
- Observe investigation progress.
- Understand how conclusions were reached.
- Explore supporting evidence and literature.
- Compare research opportunities.
- Review rejected and unresolved candidates.
- Identify practical next steps for their research.

The experience should prioritise scientific credibility, transparency and usefulness over decorative complexity.

## Success Criteria

GapScholar is successful when it consistently:

- Understands the actual content and scope of research papers.
- Identifies meaningful, evidence-supported research opportunities.
- Avoids proposing gaps already addressed within the original paper.
- Accurately investigates relevant existing literature.
- Produces verifiable citations and traceable conclusions.
- Handles different research domains and paper types.
- Provides actionable and realistically scoped research directions.
- Communicates uncertainty and investigation failures honestly.
- Demonstrates measurable benefits from multi-agent orchestration.

A report containing no credible research gaps is acceptable when justified by a complete investigation. An empty report caused by processing failures, premature rejection or incomplete investigation is not.

## Non-Goals

GapScholar is not:

- A research paper summariser.
- A generic PDF chatbot.
- A citation generator.
- A research paper writing service.
- A random research idea generator.
- A system that guarantees scientific novelty.
- A thin LLM wrapper disguised as a multi-agent application.

## Product Vision

GapScholar should function as a collaborative AI research investigation team that helps researchers move from reading existing literature to identifying defensible, meaningful and actionable research problems.

Its primary value is not the number of research gaps it generates, but the quality, credibility and usefulness of the research opportunities it discovers.