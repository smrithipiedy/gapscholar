# GapScholar: accuracy and verification prompt

For Antigravity, 29 December 2026

## Goal

Rebuild how GapScholar finds and verifies research gaps. A wrong gap is worse than no gap. A research scholar must be able to check every claim in minutes. Accuracy comes before speed and before filling five cards.

Read the existing code first. Keep the multi-agent LangGraph design and change what is needed. Add no paper-specific wording to prompts or code.

## Failures to fix

- Real quotes attached to claims they do not support
- “Not tested” claims about things the paper did test
- Gaps rejected as addressed when only a related experiment exists
- Facts invented, such as the dataset language
- Overlap claimed from unrelated papers
- Irrelevant related papers, while the compared baselines are missing
- “Verified” shown when only the quote’s existence was checked

## Step 1: Build an evidence index (before any critic)

- Extract every page, section, table, figure caption and appendix
- Extract tables as tables; flag any that could not be parsed
- Build a ledger of every experiment: question tested, datasets, baselines, metrics, result, page
- List every claim the authors make in the abstract, introduction and conclusion, and link each to its experiments
- Store unknown facts as `not stated`; never guess

## Step 2: Propose candidate gaps

Critics propose candidates from the ledger, looking for:

- Claims with no matching experiment, or a weaker one than claimed
- Missing baselines, including trivial ones such as majority class. Compute these in code from reported dataset statistics
- Conditions not tested, and limitations the results reveal

Every candidate is split into single claims. Each claim has one type:

- `paper_fact`: needs a supporting quote or table cell
- `absence`: says something was not done
- `inference`: the system’s reasoning, shown as such

## Step 3: Verify every claim

1. **Existence (code):** the quote or table value is on the stated page.
2. **Support:** a verifier, without seeing the critic’s reasoning, answers whether this evidence supports this exact claim: yes, partly or no. Use a different model from the critic if one is available.
3. **Absence:** search the whole paper with several phrasings, plus the ledger. Show the closest experiment found and say exactly what it does not cover. If the passages cannot settle it, mark `needs human check`.
4. **Numbers:** recompute in code. State any assumption.

## Step 4: Challenge

Defender may reject a gap only by citing an experiment that tests that exact condition. A related experiment narrows the gap and does not reject it. The narrowed gap is verified again from Step 3.

## Step 5: Check prior work

- Always include the paper’s references and compared baselines
- Run targeted searches for every surviving gap
- Judge relevance from the abstract, not shared keywords. Drop unrelated papers
- An overlap label requires a sentence from the related paper’s abstract showing what it covers
- Labels: `already solved`, `partly covered`, `none found in searched sources`, `not checked`
- A failed or empty search is `not checked`
- Abstract-only checks must be labelled as such

## Step 6: Decide in code

- **Verified in paper:** all paper facts supported and absence checks passed
- **Needs human check:** anything partial or unresolved
- **Rejected:** contradicted or unsupported, with the evidence shown

Paper verification and novelty are separate statuses. Never combine them into one “verified” tick. Return any number of gaps, including zero. Do not revive rejected gaps to fill the list.

Rank only verified gaps. A model’s own score never changes a status.

## Each gap card

- One-sentence gap, narrow and testable
- What the paper did test, with page
- What it did not test
- Evidence for each claim, with links to the page
- Inferences, clearly marked
- Prior work searched: queries, closest papers, status
- Experiment: hypothesis, baseline, data, metric
- Whether the needed data and code are public, or `not stated`
- What the scholar should check manually

## Failure behaviour

If a model or API call fails, never treat the check as passed. Mark it `not checked` and show that the run is partial.

## Speed

Run independent checks in parallel and batch where it does not mix up evidence. Log time and tokens per step. Offer a `quick` mode that shows unverified candidates, clearly labelled, and a `verified` mode that runs every step. Do not skip verification to meet a time limit.

## Prove it works

Build `eval/` with human-written expected results, kept out of all runtime prompts.

For arXiv 2602.11607, check against the PDF:

- SVD clustering time is reported, so “SVD cost was never evaluated” must be rejected
- The intent experiment removes labels, while the introduction also claims robustness to incorrect intents
- On IID-10K, predicting all non-memorable scores higher than SAMD’s reported accuracy
- Dataset language is not stated
- Flipped labels and irrelevant rules do not test malicious inputs

Add two other papers from different areas, labelled by a person before running, and do not tune on them. Report:

- Share of output claims a person confirms
- False “not tested” claims (target: zero)
- Good gaps wrongly rejected
- Irrelevant related papers shown
- Variation across 3 runs

## Done when

Tests pass, three real runs are saved, and you report every wrong claim you found by checking them against the PDFs. Do not report success from unit tests alone.
