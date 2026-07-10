"""
robustness.py -- the "is this real or did i get lucky with seed 7" script.

two checks:

1. seed sweep: regenerate the whole universe under 4 different seeds and rerun
   the full pipeline (features -> default model -> recovery model) each time.
   if the momentum-vs-static gap or the recovery ordering flips across seeds,
   the headline results are noise.

2. cluster bootstrap CI on the main-seed test AUC. plain bootstrap is wrong
   here because rows from the same issuer are heavily correlated (an issuer
   contributes up to 36 test months), so i resample ISSUERS with replacement,
   not rows. 1000 resamples.

run: python robustness.py   (~3 min, reruns the pipeline 4x)
note: leaves data/credit.db regenerated under the LAST seed, then restores seed 7.
"""

import json
import subprocess
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

SEEDS = [7, 8, 9, 10]


def run(cmd):
    r = subprocess.run([sys.executable] + cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout, r.stderr)
        raise RuntimeError(f"step failed: {cmd}")


def seed_sweep():
    rows = []
    for seed in SEEDS:
        print(f"--- seed {seed}: regenerating universe + retraining everything ---")
        run(["data_gen.py", "--seed", str(seed)])
        run(["build_features.py"])
        run(["train_default.py"])
        run(["recovery_model.py"])
        with open("outputs/metrics.json") as f:
            m = json.load(f)
        with open("outputs/recovery_metrics.json") as f:
            rm = json.load(f)
        rows.append({
            "seed": seed,
            "auc_full": m["auc_full"],
            "auc_momentum_only": m["auc_momentum_only"],
            "auc_static_only": m["auc_static_only"],
            "momentum_importance_share": m["momentum_importance_share"],
            "test_base_rate": m["test_base_rate"],
            "rec_secured": rm["mean_recovery_by_seniority"]["secured"],
            "rec_senior": rm["mean_recovery_by_seniority"]["senior_unsecured"],
            "rec_sub": rm["mean_recovery_by_seniority"]["subordinated"],
            "rec_mae_model": rm["mae_model"],
            "rec_mae_baseline": rm["mae_seniority_baseline"],
        })
    df = pd.DataFrame(rows)
    print("\nseed sweep results:")
    print(df.round(4).to_string(index=False))
    print("\nmean +/- sd across seeds:")
    for c in df.columns[1:]:
        print(f"  {c:<28} {df[c].mean():.4f} +/- {df[c].std():.4f}")
    df.to_csv("outputs/seed_sweep.csv", index=False)
    return df


def cluster_bootstrap_auc(n_boot=1000):
    """CI on the seed-7 test AUC, resampling issuers not rows."""
    scores = pd.read_csv("outputs/test_scores.csv")
    issuers = scores.issuer_id.unique()
    rng = np.random.default_rng(0)
    aucs = []
    groups = {i: g for i, g in scores.groupby("issuer_id")}
    for _ in range(n_boot):
        picked = rng.choice(issuers, size=len(issuers), replace=True)
        boot = pd.concat([groups[i] for i in picked], ignore_index=True)
        if boot.distress_12m.nunique() < 2:
            continue  # degenerate resample, skip
        aucs.append(roc_auc_score(boot.distress_12m, boot.score))
    lo, hi = np.percentile(aucs, [2.5, 97.5])
    print(f"\ncluster bootstrap ({len(aucs)} valid resamples, issuer-level):")
    print(f"  test AUC 95% CI: [{lo:.4f}, {hi:.4f}]")
    return lo, hi


def main():
    df = seed_sweep()

    # restore the canonical seed-7 state so the repo's committed metrics/plots
    # always correspond to data_gen.py's default
    print("\n--- restoring seed 7 state ---")
    run(["data_gen.py", "--seed", "7"])
    run(["build_features.py"])
    run(["train_default.py"])
    run(["recovery_model.py"])

    lo, hi = cluster_bootstrap_auc()

    summary = {
        "seeds": SEEDS,
        "auc_full_mean": float(df.auc_full.mean()),
        "auc_full_sd": float(df.auc_full.std()),
        "auc_momentum_mean": float(df.auc_momentum_only.mean()),
        "auc_momentum_sd": float(df.auc_momentum_only.std()),
        "auc_static_mean": float(df.auc_static_only.mean()),
        "auc_static_sd": float(df.auc_static_only.std()),
        "auc_seed7_ci95": [float(lo), float(hi)],
        "recovery_ordering_holds_all_seeds": bool(
            ((df.rec_secured > df.rec_senior) & (df.rec_senior > df.rec_sub)).all()),
        "recovery_model_beats_baseline_all_seeds": bool(
            (df.rec_mae_model < df.rec_mae_baseline).all()),
    }
    with open("outputs/robustness.json", "w") as f:
        json.dump(summary, f, indent=2)
    print("\nwrote outputs/seed_sweep.csv + outputs/robustness.json")


if __name__ == "__main__":
    main()
