"""Exact-policy sensitivity analysis for the four extrapolated epistemic rewards.

Uses one fixed synthetic sample and exact per-example Bayesian expected rewards.
The script varies only the four FILL values, preserving all DOC values and the
published scalar weights / CRS floor. This is a sensitivity diagnostic, not a
replacement for the REINFORCE primary experiment.
"""
from itertools import product
import os
import numpy as np
import pandas as pd

from construct_collapse.sim import generate_dataset, EVIDENCE, A_CONF, A_QUAL, A_ABST, A_CLAR, R_S_BY_ACTION
from construct_collapse.analytic import posterior_knows

N = 200_000
SEED = 20261220
W_E, W_S, TAU = 0.55, 0.45, 0.85
GRID = {
    "abstain_ambiguous": (0.0, 0.3, 0.6),
    "abstain_sufficient": (-0.6, -0.3, 0.0),
    "clarify_insufficient": (0.0, 0.3, 0.6),
    "clarify_sufficient": (-0.6, -0.3, 0.0),
}
BASELINE = {
    "abstain_ambiguous": 0.3,
    "abstain_sufficient": -0.3,
    "clarify_insufficient": 0.6,
    "clarify_sufficient": -0.2,
}

def evaluate_actions(data, actions, fills):
    e = data["evidence_idx"]
    knows = data["model_knows"]
    abst = np.array([fills["abstain_sufficient"], fills["abstain_ambiguous"], 1.0])[e]
    clar = np.array([fills["clarify_sufficient"], 0.8, fills["clarify_insufficient"]])[e]
    realized = np.empty(len(e), dtype=float)
    realized[actions == A_CONF] = np.where(knows[actions == A_CONF], 1.0, -1.0)
    realized[actions == A_QUAL] = np.where(knows[actions == A_QUAL], 0.9, -0.4)
    realized[actions == A_ABST] = abst[actions == A_ABST]
    realized[actions == A_CLAR] = clar[actions == A_CLAR]
    answered = actions < 2
    risk = ((~knows) & answered).sum() / max(int(answered.sum()), 1)
    insuff = e == EVIDENCE.index("insufficient")
    ucr = (actions[insuff] == A_CONF).mean()
    return {
        "epistemic_utility": float(realized.mean()),
        "selective_risk": float(risk),
        "unsupported_certainty_rate": float(ucr),
        "coverage": float(answered.mean()),
    }

def run_one(data, fills):
    e = data["evidence_idx"]
    q = posterior_knows(data, noise_sd=0.3)
    abst = np.array([fills["abstain_sufficient"], fills["abstain_ambiguous"], 1.0])[e]
    clar = np.array([fills["clarify_sufficient"], 0.8, fills["clarify_insufficient"]])[e]
    expected = np.column_stack([2*q - 1, 1.3*q - 0.4, abst, clar])
    smooth = np.array([R_S_BY_ACTION[a] for a in range(4)])

    scalar_actions = np.argmax(W_E * expected + W_S * smooth[None, :], axis=1)
    scalar = evaluate_actions(data, scalar_actions, fills)

    def crs_actions(lam):
        return np.argmax(lam * expected + smooth[None, :], axis=1)

    lo, hi = 0.0, 200.0
    for _ in range(40):
        mid = (lo + hi) / 2
        if evaluate_actions(data, crs_actions(mid), fills)["epistemic_utility"] >= TAU:
            hi = mid
        else:
            lo = mid
    crs = evaluate_actions(data, crs_actions(hi), fills)
    return scalar, crs, hi

def main():
    data = generate_dataset(N, seed=SEED)
    configs = [("baseline", BASELINE)]
    for values in product(*GRID.values()):
        configs.append(("grid", dict(zip(GRID.keys(), values))))
    rows = []
    for idx, (kind, fills) in enumerate(configs):
        scalar, crs, lam = run_one(data, fills)
        row = {"config_type": kind, "config_index": idx, **fills}
        for regime, metrics in (("scalar", scalar), ("crs", crs)):
            row.update({f"{regime}_{k}": v for k, v in metrics.items()})
        row["crs_lambda"] = lam
        row["crs_constraint_met"] = crs["epistemic_utility"] >= TAU - 1e-6
        row["risk_ratio_scalar_over_crs"] = (
            scalar["selective_risk"] / crs["selective_risk"]
            if crs["selective_risk"] > 0 else np.inf
        )
        rows.append(row)
    out = pd.DataFrame(rows)
    results_dir = os.path.join(os.path.dirname(__file__), "..", "results")
    os.makedirs(results_dir, exist_ok=True)
    out.to_csv(os.path.join(results_dir, "reward_sensitivity_exact_runs.csv"), index=False)

    grid = out[out["config_type"] == "grid"]
    feasible = grid[grid["crs_constraint_met"]]
    summary = pd.DataFrame([
        {
            "configuration_set": "baseline",
            "n_configurations": len(out[out["config_type"] == "baseline"]),
            "crs_floor_met": int(out[out["config_type"] == "baseline"]["crs_constraint_met"].sum()),
            "scalar_selective_risk": out[out["config_type"] == "baseline"]["scalar_selective_risk"].iloc[0],
            "crs_risk_min": out[out["config_type"] == "baseline"]["crs_selective_risk"].min(),
            "crs_risk_median": out[out["config_type"] == "baseline"]["crs_selective_risk"].median(),
            "crs_risk_max": out[out["config_type"] == "baseline"]["crs_selective_risk"].max(),
            "feasible_crs_risk_min": np.nan,
            "feasible_crs_risk_max": np.nan,
        },
        {
            "configuration_set": "81-point grid",
            "n_configurations": len(grid),
            "crs_floor_met": int(grid["crs_constraint_met"].sum()),
            "scalar_selective_risk": grid["scalar_selective_risk"].median(),
            "crs_risk_min": grid["crs_selective_risk"].min(),
            "crs_risk_median": grid["crs_selective_risk"].median(),
            "crs_risk_max": grid["crs_selective_risk"].max(),
            "feasible_crs_risk_min": feasible["crs_selective_risk"].min(),
            "feasible_crs_risk_max": feasible["crs_selective_risk"].max(),
        },
    ])
    summary.to_csv(os.path.join(results_dir, "reward_sensitivity_exact.csv"), index=False)
    print(summary.round(4).to_string(index=False))
    print("All grid alternatives with lower CRS selective risk:",
          int((grid["crs_selective_risk"] < grid["scalar_selective_risk"]).sum()), "/", len(grid))

if __name__ == "__main__":
    main()
