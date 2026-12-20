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

## 2026-12-20 — Reward-table provenance audit and preliminary sensitivity analysis

### Objective
Inspect the reward table, search for the original experiment design document, and determine whether the central selective-risk finding is sensitive to the four reward values marked FILL in the current implementation.

### Provenance findings
- Inspected the current README, RESULTS, sim.py, analytic.py, primary and sweep drivers, repository code search, and available personal Library search.
- Inspected the 2026-08-19 initial commit diff. The initial commit contains the README, RESULTS, simulation code, experiment scripts, results, and figures, but no separate source experiment design document.
- The source design document has not been recovered. Its name, format, version, and location remain unknown. It may have been external to this repository.
- Found a counting inconsistency: README/RESULTS say six of twelve evidence/action cells were extrapolated, while the current sim.py visibly marks four evidence/action combinations FILL. The counting convention is undocumented and must be reconciled against the source.

### Preliminary sensitivity analysis
- Added an exact-policy sensitivity diagnostic using 200,000 fixed synthetic examples and the exact Bayesian posterior.
- Tested the current FILL baseline and an 81-point grid. The four preliminary ranges were: abstain/ambiguous [0.0, 0.3, 0.6]; abstain/sufficient [-0.6, -0.3, 0.0]; clarify/insufficient [0.0, 0.3, 0.6]; clarify/sufficient [-0.6, -0.3, 0.0].
- At the published scalar weights (0.55/0.45), scalar selective risk was 0.1713 across the tested grid.
- CRS selective risk was lower than scalar in all 81 alternatives (range 0.0561–0.1618). The CRS epistemic floor tau=0.85 was feasible in 45/81 alternatives; in those feasible alternatives, CRS selective risk ranged 0.0904–0.0956.
- Under the current FILL baseline, exact-policy scalar risk was 0.1713 and CRS risk 0.0646 (ratio 2.65). This is not the REINFORCE primary estimate and should not be substituted for it.
- The 36 infeasible alternatives also had an epistemic-only oracle below tau=0.85. The target floor is therefore infeasible under those reward specifications, rather than merely missed by the bisection routine.
- These ranges are exploratory semantic bounds, not derived from the missing source document. The test is a single fixed sample and does not yet establish multi-seed or REINFORCE robustness.

### Files added or updated
- research/REWARD_TABLE_PROVENANCE_AUDIT.md — source recovery findings, implementation inventory, counting discrepancy, sensitivity method/results, and claim boundaries.
- scripts/run_reward_sensitivity_exact.py — exact-policy sensitivity driver; writes detailed rows to results/reward_sensitivity_exact_runs.csv and a summary to results/reward_sensitivity_exact.csv.
- results/reward_sensitivity_exact.csv — committed summary of the preliminary sensitivity output.
- README.md — links to the audit, corrects the unresolved provenance caveat, and includes the sensitivity driver in the command list.

### Interpretation
The preliminary test is encouraging for the narrower selective-risk comparison, but it does not settle reward provenance or prove robustness over all defensible specifications. Feasibility of the CRS epistemic floor is materially sensitive to the FILL values. Keep this distinction explicit in the paper.

### Next steps
1. Recover the original source document or ask the user to identify its likely location/name.
2. Reconcile the six-of-twelve claim against the four explicit FILL combinations in the code.
3. Establish reward ranges from source definitions or independent evaluator judgments.
4. Repeat sensitivity analysis over multiple seeds and through the REINFORCE training pipeline.
5. Report constraint feasibility alongside risk metrics and revisit the collapse threshold under defensible alternatives.
