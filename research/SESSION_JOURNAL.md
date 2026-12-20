# Construct Collapse Session Journal

This journal preserves decisions, progress, and open questions across research sessions. Add a dated entry for each substantive session. Do not erase earlier entries; correct the record with a dated note.

## 2026-12-20 — Research continuity and baseline establishment

### Objective
Reopen the Construct Collapse research project and establish a durable record so work can continue across sessions without depending on chat history.

### Decisions
- The GitHub repository is the durable working record for the research.
- Research artifacts, session notes, and methodological decisions should be committed as they are developed.
- The first deliverable is a research baseline, not yet a publication manuscript.
- The baseline distinguishes reported simulation results from validated findings and states limits of inference.
- The relationship among earlier code observations, AIRA, Construct Collapse, and a possible later UI/end-user study is a sequence of research questions, not a proven causal chain.
- The later UI/end-user study remains outside the scope of the Construct Collapse paper.

### Research state captured
- Existing README and RESULTS describe a synthetic selective-answering simulation with scalar, CRS-style constrained, and oracle regimes.
- The primary reported result shows similar aggregate scalar reward but different selective-risk outcomes between scalar and CRS-style policies.
- A gradual erosion followed by a sharp transition is reported in the weight sweep, with a Bayes-optimal threshold near 0.5714 for the specified reward model.
- The non-convex-frontier explanation is a promising theoretical contribution but needs formal treatment of policy classes and randomized policies.
- Six of twelve epistemic reward cells are extrapolated (FILL). Reward-table sensitivity is the highest-priority validation blocker.
- Clean-checkout reproduction, canonical script identification, tests, and manuscript-ready figure generation remain to be established.

### Files created
- research/CONSTRUCT_COLLAPSE_RESEARCH_BASELINE.md — research question, working mechanism, model, current reported results, evidence ledger, limitations, paper scope, and acceptance gates.
- research/SESSION_JOURNAL.md — this durable session record.

### Open questions
1. Where is the original source experiment design document that defines the six DOC reward cells?
2. What is the provenance and rationale for each FILL cell?
3. Does the exact Bayes threshold derivation match the current reward table and tie-breaking assumptions?
4. What is the correct mathematical characterization of the attainable frontier when randomized policies are allowed?
5. Which category-constraint script generated the committed result files?
6. Can all reported results be reproduced from a clean checkout with documented dependencies and commands?

### Next session
Begin repository audit and source-document recovery. Then prioritize reward-table sensitivity analysis and mathematical verification before manuscript drafting.

### Integrity note
No prior findings were independently rerun during this session. Numerical results in the baseline are transcribed from the repository's existing README/RESULTS descriptions and are marked as reported rather than independently verified.

## 2026-12-20 — README housekeeping

### Objective
Bring the repository landing page into alignment with the current research state and the new continuity records.

### Changes
- Replaced the stale publication-plan and deadline language with an accurate active-research status.
- Updated the README to describe the experiments currently represented in the repository.
- Added direct links to the research baseline and session journal.
- Documented the main validation caveats: extrapolated reward cells, synthetic scope, frontier assumptions, distribution shift, and outstanding reproducibility work.
- Clarified that experiment commands are current entry points, not proof of a completed clean-environment reproduction.
- Added explicit near-term research priorities and separated the later UI/end-user question from this paper's scope.

### Verification
The updated README was committed to the default branch. The repository landing page and research records should be treated as the current orientation point for future sessions.
