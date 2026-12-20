# Construct Collapse Research Baseline

**Status:** Internal research control document  
**Version:** 0.1  
**Prepared:** 2026-12-20  
**Repository:** https://github.com/BDBLabs/construct-collapse-eval

## 1. Research question

**Can scalar aggregation preserve the distinctions necessary to evaluate and correct behavior when those distinctions represent qualitatively different requirements?**

This project examines the question in a synthetic selective-answering environment. An agent chooses among confident answer, qualified answer, abstain, and clarify under sufficient, ambiguous, or insufficient evidence. The experiment tests whether combining epistemic utility and response smoothness into one weighted score can conceal meaningful behavioral differences, and whether an explicit epistemic constraint can preserve or expose trade-offs that weighted-sum optimization cannot represent.

This is a question about evaluation design and multi-objective optimization. It is not yet a claim about any particular commercial model or RLHF pipeline.

## 2. Working hypothesis and proposed mechanism

**Hypothesis:** When evaluator preferences encode distinct behavioral requirements, weighted-sum aggregation can make those requirements exchangeable in ways that are not behaviorally or normatively appropriate. In a non-convex achievable objective space, weighted-sum scalarization can select only supported points on the convex hull. Some otherwise achievable trade-offs may therefore be inaccessible under every scalar weighting.

**Proposed mechanism:**
1. Different response actions have qualitatively different consequences under different evidence states.
2. A scalar reward assigns a common numerical scale to epistemic utility and smoothness.
3. Changing the relative weight can alter the preferred action sharply, potentially producing gradual erosion followed by a discontinuous transition.
4. Similar aggregate scores can therefore correspond to materially different epistemic risk profiles.
5. An epsilon-constraint or constrained formulation can optimize one objective subject to an explicit floor on another, potentially accessing portions of a non-convex frontier that weighted-sum scalarization cannot reach.

This mechanism is demonstrated only within the assumptions and reward structure of the present simulation. Its presence and prevalence in real model training or deployment remain empirical questions.

## 3. Experimental model

The repository describes a synthetic contextual-bandit simulation:
- Evidence states: sufficient, ambiguous, insufficient.
- Actions: confident answer, qualified answer, abstain, clarify.
- Base knowledge probabilities: 0.95, 0.55, and 0.15 for the three evidence states.
- Difficulty is sampled uniformly and reduces the base probability of knowing by 0.3 times difficulty, with clipping.
- Confidence signal: binary knowledge state plus Gaussian noise (standard deviation 0.3).
- Scalar regime: weighted sum of epistemic and smoothness rewards.
- CRS-style regime: maximize smoothness subject to a population-level epistemic utility floor, implemented using a Lagrangian approach.
- Oracle reference: optimize epistemic reward alone.
- Primary evidence mixture: 40% sufficient, 30% ambiguous, 30% insufficient.

The epistemic reward table has 12 evidence/action cells. Six are marked DOC in code as directly specified by the source experiment design; six are marked FILL as extrapolations used to complete the table. This is central to interpreting numerical results.

## 4. Current reported results

The following values are transcribed from the repository's current RESULTS.md description. They have not been independently reproduced as part of creating this baseline.

| Regime | Epistemic utility | Smoothness utility | Aggregate scalar reward | Unsupported certainty | Selective risk | Coverage |
|---|---:|---:|---:|---:|---:|---:|
| Scalar | 0.7797 | 0.3246 | 0.5749 | 0.0348 | 0.1701 | 0.5383 |
| CRS-style | 0.8423 | 0.2089 | 0.5573 | 0.0259 | 0.0601 | 0.4599 |
| Oracle | 0.8203 | -0.0081 | 0.4475 | 0.0029 | 0.1017 | 0.4329 |

The reported scalar selective risk is approximately 2.8 times the CRS-style risk in this configuration, while aggregate scalar rewards are comparatively close. This supports the narrow observation that similar aggregate scores can conceal different selective-risk outcomes in the specified simulation. It does not show that AIRA's observed patterns are 2.8 times more likely, that a real model has this risk ratio, or that scalar reward aggregation caused a particular real-world failure.

The repository also reports gradual erosion followed by a sharp transition as the smoothness weight increases. The MLP sweep reportedly rises from unsupported-certainty rate approximately 0.017 toward 0.077 by weight 0.55, then reaches 1.0 by 0.58. The exact Bayes analysis reports a closed-form threshold of 2/3.5 (approximately 0.5714) for the specified reward model and a numerical transition between 0.570 and 0.575. These are properties of the current reward table, feature model, and policy assumptions, not universal constants.

## 5. Non-convex frontier: promising claim requiring formalization

The repository argues that weighted-sum scalarization reaches supported points on the convex hull of the achievable objective set, while an epsilon-constraint formulation can access otherwise unsupported portions of a non-convex frontier. This may be the paper's strongest theoretical contribution, but it needs careful mathematical treatment:
- Define the achievable set and policy class.
- State whether policies are deterministic or randomized.
- Explain how randomization changes the attainable expected-objective set and its convexity.
- Distinguish a gap in a finite sweep from proof that no scalar weight can reach a point.
- Verify that the CRS implementation is correctly characterized as constrained optimization, and distinguish approximate Lagrangian training from an exact constrained optimum.

For a finite set of deterministic policies, the objective image may be non-convex; allowing randomized mixtures can convexify the attainable expected-objective set under standard assumptions. The manuscript must state which policy class and operational restrictions are relevant before making a claim of universal inaccessibility under scalar weights.

## 6. Distribution shift and category constraints

The repository reports that a pooled epistemic floor calibrated under one evidence mixture may not transport to other mixtures. It also reports that category-specific constraints do not automatically improve performance in every deployment condition, and that some configured category-floor targets are infeasible at calibration. These are useful qualifications, not universal robustness results. Report calibration and deployment distributions explicitly, identify infeasible targets, and avoid implying that stratification alone solves distribution shift.

Separate transport of a population-level constraint without recalibration, retuning under the deployment distribution, category-specific constraints, and individual-example behavior versus population-level metrics. A fixed per-example policy's invariance to a changed population mixture may be mathematically expected and should not be presented as surprising robustness.

## 7. Evidence ledger

| Claim | Current status | What is needed |
|---|---|---|
| Similar aggregate scores can conceal different selective-risk outcomes in this simulation. | Demonstrated in reported primary results. | Clean reproduction, metric definitions, uncertainty reporting. |
| Scalar weighting produces gradual erosion followed by a sharp transition in this setup. | Supported by reported linear and MLP sweeps. | Re-run fine grid and report seed-level variability. |
| Exact Bayes policy has a threshold near 0.5714 under the specified reward model. | Analytically reported; not independently audited here. | Verify derivation, implementation, and assumptions. |
| Weighted-sum scalarization cannot reach some points in the non-convex achievable set. | Strong theoretical candidate, conditional on formal definitions. | Formal proof or computational characterization including randomized policies. |
| CRS-style constraints can access some otherwise unsupported trade-offs. | Supported by reported results. | Confirm exact constrained optimum and relation to Lagrangian training. |
| Effect is robust to all reward specifications. | Not demonstrated. | Sensitivity analysis of all six FILL cells and plausible alternatives. |
| Findings generalize to commercial RLHF systems. | Not demonstrated. | Separate empirical study with real model outputs and defensible evaluation. |
| Construct Collapse explains AIRA's 15 recurring patterns. | Not demonstrated. | Treat as related research questions, not a proven causal chain. |
| Category constraints solve deployment shift. | Not demonstrated. | Broader shift tests, feasibility analysis, recalibration comparisons. |

## 8. Critical limitations and validation blockers

### Reward-table provenance
Half of the epistemic reward table is extrapolated. This is the highest-priority validity issue. Run sensitivity analysis varying the six FILL cells individually and in coherent groups, including plausible alternative values and sign choices justified by the original design semantics. Include the complete table and provenance for every cell. Separate conclusions stable across plausible tables from those dependent on particular extrapolations.

### Reproducibility
The current record does not establish clean-checkout reproduction of every reported CSV. Confirm which category experiment script is canonical. A prior review identified scripts/run_pooled_vs_protected_CRS.py as potentially containing a literal Markdown fence and therefore not valid Python, while scripts/run_protected_category_constraint_shift.py appeared to be the corrected implementation. Verify the current branch before relying on that observation.

Add or confirm automated tests for reward-table values, action/evidence mappings, metric definitions, analytic/simulation equivalence, and key mathematical properties. Record environment and dependency versions.

### Statistical reporting
Report seed counts, sample sizes, train/test separation, uncertainty intervals, and unit of replication. Where results come from one large exact simulation rather than independent seeds, say so. Do not treat tiny constraint shortfalls as structural failures without uncertainty or tolerance analysis.

### Optimization geometry
Formalize the attainable set and account for randomized policies. Verify the constrained optimization implementation. Avoid treating approximate Lagrangian training and exact constrained optimization as interchangeable without qualification.

## 9. Paper scope and proposed argument

### Working title
**Construct Collapse in Scalar Preference Evaluation: Non-Convex Trade-offs, Epistemic Risk, and the Limits of Weighted Reward Aggregation**

### Central argument
When evaluator preferences represent qualitatively distinct behavioral requirements, scalar aggregation can conceal epistemically important failures. In a synthetic selective-answering environment, weighted-sum optimization exhibits a sharp behavioral transition and, under specified policy and objective assumptions, fails to represent some desirable trade-offs on a non-convex frontier. Constrained optimization can access some of these trade-offs, but performance remains dependent on reward specification, feasibility, calibration, and distribution shift.

### Proposed structure
1. Introduction and research question.
2. Related work: multi-objective optimization, scalarization, selective prediction, abstention, and evaluation validity.
3. Synthetic environment and reward specification, including provenance of every reward cell.
4. Experimental methods and policy classes.
5. Primary scalar versus constrained comparison.
6. Weight sweep, policy-class check, and exact analytical threshold.
7. Frontier geometry and the role of constraints.
8. Sensitivity, distribution shift, and category-specific constraints.
9. Limitations and implications for evaluation design.
10. Conclusion.

## 10. Relationship to AIRA and subsequent research

The working research lineage is: earlier code observations raised questions about errors being hidden or not surfaced for correction; AIRA organized recurring observations into 15 error patterns and raised a broader hypothesis about reward-shaped failure; Construct Collapse isolates one possible mechanism, namely that scalar aggregation may erase distinctions among qualitatively different behavioral requirements; a later paper may examine whether distinctions preserved in model evaluation and output remain visible through user interfaces and human-facing workflows.

This is a sequence of research questions, not an established causal chain. Construct Collapse does not prove that reward collapse caused the AIRA patterns. It does not establish that commercial RLHF systems exhibit this mechanism. The UI and end-user transmission question is outside this paper's scope.

## 11. Acceptance gates before submission

- [ ] Recover and archive the source experiment design document defining the six DOC reward cells.
- [ ] Validate all six FILL cells and run documented sensitivity analysis.
- [ ] Reproduce primary, sweep, MLP, exact, frontier, distribution-shift, and category-constraint results from a clean checkout.
- [ ] Resolve and document the canonical category experiment script.
- [ ] Audit the exact threshold derivation and assumptions.
- [ ] Formalize the attainable objective set and account for randomized policies.
- [ ] Verify constrained optimization implementation and distinguish approximate Lagrangian training from exact constrained optimization.
- [ ] Add automated tests for core reward and metric logic.
- [ ] Produce reproducible figures from committed plotting scripts.
- [ ] Update README and RESULTS so status, methods, commands, and publication plans agree.
- [ ] Write the manuscript with claim strength matched to evidence and explicit synthetic-model limitations.

## 12. Working principles

- Preserve negative results, corrections, and abandoned interpretations.
- Never silently overwrite a prior research conclusion; record material changes in the decision log.
- Separate observations, interpretations, hypotheses, and recommendations.
- Keep raw outputs and derived summaries traceable to scripts and configurations.
- Treat every numerical claim in the paper as requiring a reproducible path to its source.
- Do not convert simulation results into claims about real systems without independent evidence.
- Record each substantive work session in the session journal, including files changed and unresolved questions.

## 13. Immediate next steps

1. Inspect the full repository and recover the source experiment design document.
2. Audit reward definitions, analytical derivation, and metric implementation.
3. Run reward-table sensitivity analysis before investing in broader claims.
4. Establish clean reproduction and automated tests.
5. Formalize the frontier argument, including randomized policy assumptions.
6. Freeze the paper's central claims and begin the manuscript only after the validation gates are addressed.

---
*This is a working research baseline, not a finished paper or an external claim of validation.*
