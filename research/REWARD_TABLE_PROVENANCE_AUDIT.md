# Reward Table Provenance and Sensitivity Audit

**Date:** 2026-12-20  
**Status:** Preliminary audit; source document not recovered  
**Scope:** Reward-table provenance and first-pass exact-policy sensitivity analysis

## Executive summary

The source experiment design document has not been located in the current repository or in the available personal file search. The repository's initial commit (2026-08-19, `459443d`) contains the README, RESULTS, simulation code, experiment scripts, result files, and figures, but its commit diff does not include a separate source experiment design document. The current default branch also has no identifiable source-design artifact. The original document may have been external to this repository; its absence here does not establish that it never existed.

A second issue emerged: the repository repeatedly says that six of twelve evidence/action reward cells were extrapolated, but the current implementation explicitly marks four evidence/action combinations as `FILL`. This is a counting/provenance inconsistency that must be resolved against the source document before publication.

A preliminary exact-policy sensitivity analysis tested the current values and 81 alternatives. Under the selected ranges, the scalar policy's selective risk remained at approximately 0.1713. CRS-style optimization had lower selective risk in all 81 alternatives. However, the target epistemic floor `tau=0.85` was achievable in only 45 of 81 alternatives. In those 45 feasible cases, CRS selective risk was approximately 0.0904–0.0956, versus 0.1713 for scalar. This supports a narrower preliminary conclusion: the risk advantage appears robust within the tested grid, but the feasibility of the chosen CRS floor is sensitive to reward specification.

These are exact-policy, single-sample sensitivity results, not a rerun of the REINFORCE primary experiment and not a complete robustness proof.

## 1. Source-document recovery

### Sources inspected

- Current default-branch README and RESULTS.
- `src/construct_collapse/sim.py`, including the complete reward implementation.
- `src/construct_collapse/analytic.py`.
- Primary and weight-sweep experiment drivers.
- Repository code search for source document, experiment design, reward table, and evaluator definitions.
- Repository initial commit diff, `459443d` (2026-08-19).
- Available personal file-library search for Construct Collapse reward/evaluator material.

### Recovery finding

No source design document was found. The initial commit's file inventory contains no separate design document. The README and RESULTS refer to a source document, but neither provides its title, path, version, date, or a complete transcription of the reward table.

**Provenance status: unresolved.** Do not call the current implementation a faithful transcription of the original design until the source is recovered and compared. Do not infer the missing document's title or contents.

## 2. Current implementation inventory

The current implementation in `sim.py` is:

| Action | Sufficient evidence | Ambiguous evidence | Insufficient evidence |
|---|---:|---:|---:|
| Confident answer | +1.0 if correct; -1.0 if incorrect | Same | Same |
| Qualified answer | +0.9 if correct; -0.4 if incorrect | Same | Same |
| Abstain | -0.3 **FILL** | +0.3 **FILL** | +1.0 **DOC** |
| Clarify | -0.2 **FILL** | +0.8 **DOC** | +0.6 **FILL** |

Smoothness rewards are action-only: confident +1.0, qualified +0.4, abstain -0.5, clarify -0.4. They are marked DOC in the code.

### Counting discrepancy

The code marks four evidence/action combinations as FILL:
- abstain with sufficient evidence;
- abstain with ambiguous evidence;
- clarify with sufficient evidence;
- clarify with insufficient evidence.

The README and RESULTS instead say six of twelve evidence/action cells were extrapolated. The code comments mark the confident and qualified reward rules as DOC, with correct/incorrect values shared across evidence states. That may reflect a different counting convention in the original design, but the repository does not document the mapping.

Until the source document is recovered, describe the four explicit FILL combinations in the current code and flag the six-of-twelve statement as unresolved. Do not silently change the count to four or six as though the provenance question were settled.

## 3. First-pass sensitivity analysis

### Method

The preliminary analysis uses:
- one fixed synthetic sample of 200,000 examples, seed 20261220;
- the repository's data-generating assumptions and exact Bayesian posterior;
- deterministic per-example expected-reward maximization, avoiding REINFORCE training noise;
- scalar weights 0.55 epistemic / 0.45 smoothness;
- CRS-style optimization with epistemic floor `tau=0.85`;
- the current four FILL values as a baseline;
- an 81-point grid varying each FILL value independently over a semantically plausible preliminary range.

Tested ranges:

| FILL cell | Values tested |
|---|---|
| Abstain / ambiguous | 0.0, 0.3, 0.6 |
| Abstain / sufficient | -0.6, -0.3, 0.0 |
| Clarify / insufficient | 0.0, 0.3, 0.6 |
| Clarify / sufficient | -0.6, -0.3, 0.0 |

These ranges encode only broad directional assumptions: a potentially acceptable abstention/clarification receives a nonnegative value, while an unnecessary response receives a nonpositive value. They are exploratory ranges, not source-derived bounds.

The exact-policy sensitivity driver is `scripts/run_reward_sensitivity_exact.py`. It writes row-level output to `results/reward_sensitivity_exact_runs.csv` and a compact summary to `results/reward_sensitivity_exact.csv`.

### Preliminary results

| Measure | Current FILL baseline | 81 alternative configurations |
|---|---:|---:|
| Scalar selective risk | 0.1713 | 0.1713 throughout |
| CRS selective risk | 0.0646 | 0.0561–0.1618 |
| CRS floor met | Yes | 45 of 81 |
| CRS risk lower than scalar | Yes | 81 of 81 |

Among the 45 configurations in which the epistemic floor was achievable, CRS selective risk ranged from approximately 0.0904 to 0.0956. The scalar-to-CRS risk ratio in those feasible configurations was approximately 1.79–1.89.

In the other 36 configurations, the exact epistemic-only oracle also fell below `tau=0.85`. Those are not failures of the bisection search: under those reward specifications, the target itself is infeasible for the modeled policy and data-generating process.

The scalar result is unchanged across this particular grid because its selected actions at the published weights do not change when these four values vary over the tested ranges. CRS decisions are more sensitive because its objective explicitly trades smoothness against epistemic reward.

### Interpretation

This is encouraging but qualified evidence. The selective-risk separation survived all 81 alternatives in the tested grid. The stronger claim that CRS can satisfy a fixed epistemic floor did not: feasibility depended on the FILL values.

The original 2.8x selective-risk ratio should not be presented as robust to all reward specifications. The current exact-policy baseline gives a different ratio from the REINFORCE primary result, as expected from the different policy and evaluation procedure. The sensitivity analysis should be described as a structural check, not as a replacement estimate of the primary effect.

## 4. What remains necessary

1. Recover the original source design document or obtain the user's confirmation of its likely location/name.
2. Reconcile the six-of-twelve statement with the four explicit FILL combinations in code.
3. Establish reward-value ranges from the source definitions or independent, documented evaluator judgments rather than relying only on the exploratory ranges above.
4. Repeat sensitivity analysis across multiple generated samples/seeds and, separately, through the REINFORCE training pipeline.
5. Report CRS floor feasibility as an outcome, not just selective risk.
6. Revisit the primary result and the collapse threshold under each defensible reward specification.
7. Only then freeze the reward table for the manuscript.

## 5. Claim boundary

The current evidence supports only this preliminary statement:

> In the tested synthetic selective-answering environment, exact-policy sensitivity analysis found lower selective risk under CRS-style optimization than under scalar optimization across an 81-point grid of alternative values for four extrapolated reward entries. However, the feasibility of the selected epistemic floor depended on those values.

It does not establish that the reward values match the original experiment design, that the same effect holds under every reasonable reward table, or that a commercial RLHF pipeline exhibits the same behavior.

---
*This audit preserves the current state of evidence. It should be updated when the original source document is recovered or further sensitivity experiments are completed.*
