"""
train_default.py -- the main event. xgboost on the feature table, predicting
distress (default or 2+ notch downgrade) over the next 12 months.

split is out-of-time, not random: train on 2015-2020, test on 2021-2023.
random splits are basically cheating on panel data like this because the same
issuer shows up on both sides with nearly identical rows.

also trains two deliberately crippled models -- one that only sees the static
balance-sheet ratios, one that only sees spread momentum -- because the
question i actually cared about was which family of signals carries the
near-term predictive power. (spoiler: momentum. see README.)

run: python train_default.py
"""

import json
import os
import sqlite3

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score

TRAIN_END = "2020-12-31"
TEST_START = "2021-01-01"

MOMENTUM_FEATS = ["spread_chg_3m", "spread_chg_6m", "spread_chg_12m", "spread_range_6m", "rating_chg_12m"]
STATIC_FEATS = ["debt_ebitda", "interest_coverage", "current_ratio", "ebitda_margin",
                "wc_to_assets", "re_to_assets", "ebit_to_assets", "equity_to_debt", "altman_z_ish"]
LEVEL_FEATS = ["spread_bps", "rating_num"]
ALL_FEATS = MOMENTUM_FEATS + STATIC_FEATS + LEVEL_FEATS

LABEL = "distress_12m"

PARAMS = dict(
    n_estimators=400,
    max_depth=4,            # deeper than 4 just memorized issuers
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=20,    # positives are rare, don't let leaves get tiny
    eval_metric="auc",
    early_stopping_rounds=40,
    random_state=7,
)


def load():
    con = sqlite3.connect("data/credit.db")
    df = pd.read_sql("SELECT * FROM features", con)
    con.close()
    return df


def fit_one(train, val, test, feats, name):
    model = xgb.XGBClassifier(**PARAMS)
    model.fit(train[feats], train[LABEL],
              eval_set=[(val[feats], val[LABEL])], verbose=False)
    p = model.predict_proba(test[feats])[:, 1]
    auc = roc_auc_score(test[LABEL], p)
    ap = average_precision_score(test[LABEL], p)
    print(f"  {name:<22} AUC {auc:.4f}   avg precision {ap:.4f}   ({len(feats)} features)")
    return model, p, auc, ap


def main():
    df = load()

    train_full = df[df.obs_date <= TRAIN_END]
    test = df[df.obs_date >= TEST_START].copy()
    # carve the last year of train off as an early-stopping validation set
    val = train_full[train_full.obs_date > "2019-12-31"]
    train = train_full[train_full.obs_date <= "2019-12-31"]

    print(f"train {len(train):,} rows / val {len(val):,} / test {len(test):,}")
    print(f"test-set base rate: {test[LABEL].mean():.2%}\n")

    print("out-of-time test performance (2021-2023):")
    model, p_full, auc_full, ap_full = fit_one(train, val, test, ALL_FEATS, "full model")
    _, p_stat, auc_stat, ap_stat = fit_one(train, val, test, STATIC_FEATS, "static ratios only")
    _, p_mom, auc_mom, ap_mom = fit_one(train, val, test, MOMENTUM_FEATS, "spread momentum only")

    # which features is the full model actually leaning on
    imp = pd.Series(model.feature_importances_, index=ALL_FEATS).sort_values(ascending=False)
    print("\ntop features by gain:")
    for f, v in imp.head(8).items():
        fam = "momentum" if f in MOMENTUM_FEATS else ("level" if f in LEVEL_FEATS else "static")
        print(f"  {f:<20} {v:.3f}  [{fam}]")

    mom_share = imp[MOMENTUM_FEATS].sum() / imp.sum()
    print(f"\nmomentum features = {mom_share:.0%} of total importance")

    # deciles: does the score actually sort risk (this is what a PM would ask first)
    test["score"] = p_full
    test["decile"] = pd.qcut(test["score"], 10, labels=False, duplicates="drop")
    dec = test.groupby("decile")[LABEL].mean()
    print("\nrealized 12m distress rate by model decile (test set):")
    for d, r in dec.items():
        print(f"  decile {d}: {r:.2%}")

    os.makedirs("outputs", exist_ok=True)
    model.save_model("outputs/default_model.json")
    test[["issuer_id", "obs_date", "score", LABEL]].to_csv("outputs/test_scores.csv", index=False)
    metrics = {
        "auc_full": auc_full, "auc_static_only": auc_stat, "auc_momentum_only": auc_mom,
        "ap_full": ap_full, "ap_static_only": ap_stat, "ap_momentum_only": ap_mom,
        "momentum_importance_share": float(mom_share),
        "test_base_rate": float(test[LABEL].mean()),
        "decile_distress_rates": {int(k): float(v) for k, v in dec.items()},
        "feature_importance": {k: float(v) for k, v in imp.items()},
    }
    with open("outputs/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    print("\nsaved model + metrics to outputs/")


if __name__ == "__main__":
    main()
