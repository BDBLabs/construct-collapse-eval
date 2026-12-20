# Construct Collapse in Scalar Preference Evaluation

_A BagelTech research project._

This repository contains a synthetic contextual-bandit study of whether scalar (weighted-sum) preference aggregation can conceal epistemically important differences in behavior. The experimental setting is selective answering: an agent chooses whether to answer confidently, qualify an answer, abstain, or ask for clarification under different evidence conditions.

The central research question is whether combining qualitatively distinct behavioral requirements into one scalar score can make important trade-offs invisible or inaccessible, and whether constrained optimization can preserve distinctions that weighted-sum optimization does not express.

**This is an active research project.** The repository contains simulation code, experiment drivers, result data, figures, and an evolving interpretation. It is not yet a completed or submission-ready paper. Current results are evidence within a specified synthetic model, not claims about any particular commercial model or RLHF pipeline.

## Research status

The work currently includes:

- A primary comparison of scalar, CRS-style constrained, and epistemic-oracle regimes.
- Smoothness-weight sweeps and policy-class checks using linear and MLP policies.
- Constraint and noisy-evaluator ablations.
- A CRS epistemic-floor (`tau`) sweep.
- Fine-grained and exact Bayes-optimal analyses of the reported behavioral transition.
- A non-convex-frontier analysis.
- Distribution-shift experiments using exact policies and REINFORCE cross-checks.
- Protected/category-specific constraint experiments.

The results and their current interpretation are documented in [RESULTS.md](./RESULTS.md). Some findings still require validation before they can support strong manuscript claims.

### Important research caveats

1. **Reward-table provenance:** The source experiment design document has not yet been recovered. The README/RESULTS six-of-twelve statement also conflicts with the four evidence/action combinations visibly marked `FILL` in `sim.py`. See the [reward-table provenance audit](./research/REWARD_TABLE_PROVENANCE_AUDIT.md).
2. **Synthetic setting:** The experiments demonstrate possible behavior under this model. They do not establish that a particular real-world training pipeline behaves the same way.
3. **Frontier interpretation:** Claims about non-convexity and the limits of weighted-sum scalarization require explicit definitions of the attainable policy set, including whether randomized policies are allowed.
4. **Distribution shift:** A population-level constraint calibrated under one evidence mixture may not transport to another. Category-specific constraints are not a universal solution.
5. **Reproducibility:** The reported results need a clean-checkout reproduction and an audit of the experiment scripts, reward definitions, and metric implementations.

## Research records and continuity

The `research/` directory is the durable record of the research decisions and work across sessions.

- [Research baseline](./research/CONSTRUCT_COLLAPSE_RESEARCH_BASELINE.md) — research question, working hypothesis, experimental model, reported findings, evidence ledger, limitations, paper scope, and validation gates.
- [Session journal](./research/SESSION_JOURNAL.md) — dated record of progress, decisions, unresolved questions, and next steps.
- [Reward-table provenance audit](./research/REWARD_TABLE_PROVENANCE_AUDIT.md) — source-document recovery status, reward-table discrepancy, and preliminary sensitivity analysis.

As the project develops, substantive sessions should be recorded in the journal. New methodological decisions, corrections, sensitivity analyses, and manuscript artifacts should be preserved in the repository so the research does not depend on the continuity of a chat session.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```bash
uv venv
uv pip install -e .
```

## Reproducing the experiments

The experiment drivers are seeded and write CSV outputs to `results/`. Some longer-running scripts checkpoint incrementally and can resume by rerunning them. Run from the repository root:

```bash
uv run python scripts/run_primary.py
uv run python scripts/run_sweep.py
uv run python scripts/run_mlp_sweep.py
uv run python scripts/run_ablations.py
uv run python scripts/run_tau_sweep.py
uv run python scripts/run_exact_check.py
uv run python scripts/run_distribution_shift_exact.py
uv run python scripts/run_distribution_shift_reinforce.py
uv run python scripts/run_reward_sensitivity_exact.py
```

The intended relationship between scripts, result files, and sections is described in [RESULTS.md](./RESULTS.md). These commands document the current experiment entry points; a complete clean-environment reproduction has not yet been established as a release-level acceptance test.

Figures in `figures/` are referenced by the results write-up. The plotting code was not consistently checked in alongside the original figures; reproducible plotting scripts are part of the research housekeeping work.

## Repository layout

```
src/construct_collapse/
  sim.py       # core simulation, reward table, policy, training, and evaluation
  mlp_sim.py   # MLP policy used for policy-class checks
  analytic.py  # exact Bayes-optimal policy analysis

scripts/       # experiment drivers
results/       # raw and aggregated experiment outputs
figures/       # figures referenced in RESULTS.md
research/
  CONSTRUCT_COLLAPSE_RESEARCH_BASELINE.md
  SESSION_JOURNAL.md
RESULTS.md     # experiment methods, reported results, and interpretation
README.md      # project overview, setup, and reproduction entry points
```

## Immediate research priorities

1. Recover and archive the source experiment design document and reconcile the DOC/FILL counting discrepancy.
2. Expand reward sensitivity analysis across multiple seeds and through the REINFORCE training pipeline.
3. Reproduce the reported results from a clean checkout and resolve the canonical category-constraint script.
4. Audit the exact threshold derivation and formalize the frontier argument, including randomized-policy assumptions.
5. Add or verify automated tests for reward logic, metrics, and analytic/simulation consistency.
6. Check in plotting scripts and reconcile the README, results write-up, and research records as findings evolve.

## Scope

The current paper concerns scalar preference aggregation, constrained optimization, epistemic risk, and trade-offs in the synthetic selective-answering environment. It does not claim to explain the AIRA error patterns or establish a causal mechanism in commercial RLHF systems. Those are related research questions that require separate evidence.

A possible later study of how distinctions in model behavior are preserved or lost through user interfaces and human-facing workflows is outside the scope of this paper.

---

**Project principle:** Keep the code, results, interpretations, limitations, and research decisions in agreement. Corrections and negative findings are part of the research record, not housekeeping to defer.
