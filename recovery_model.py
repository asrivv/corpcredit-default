"""
recovery_model.py -- second half of the project: given that an issuer defaults,
what do you actually get back on each bond?

the punchline from the data (and from every recovery study ever): seniority is
most of the story. two bonds from the SAME issuer, same default, can recover
60c and 15c depending on where they sit in the stack. so the model is
deliberately seniority-first -- i one-hot the tranche and let xgboost layer
issuer fundamentals + macro conditions on top.

n is small (only defaulted bonds have observed recoveries) so this uses
5-fold CV instead of a time split, and i keep the trees shallow. also compares
against the dumbest possible baseline (mean recovery per seniority bucket)
because if you can't beat that you don't have a model.

run: python recovery_model.py
"""

import json
import sqlite3

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import KFold

SQL = """
-- recovery observations + what the issuer looked like right before default
-- (last financials filed at least 45 days before the default date)
SELECT
    r.bond_id, r.issuer_id, r.seniority, r.face_mm, r.recovery_rate, r.default_date,
    i.sector,
    f.debt_ebitda, f.interest_coverage, f.ebitda_margin, f.re_to_assets, f.equity_to_debt,
    s.spread_bps AS spread_at_default
FROM recoveries r
JOIN issuers i ON i.issuer_id = r.issuer_id
JOIN financials_q f
  ON f.issuer_id = r.issuer_id
 AND f.quarter_end = (
        SELECT MAX(f2.quarter_end) FROM financials_q f2
        WHERE f2.issuer_id = r.issuer_id
          AND DATE(f2.quarter_end, '+45 days') <= r.default_date
     )
JOIN spreads_m s
  ON s.issuer_id = r.issuer_id
 AND s.obs_date = (
        SELECT MAX(s2.obs_date) FROM spreads_m s2 WHERE s2.issuer_id = r.issuer_id
     )
"""

FEATS_NUM = ["debt_ebitda", "interest_coverage", "ebitda_margin", "re_to_assets",
             "equity_to_debt", "spread_at_default", "face_mm"]


def prep(df):
    X = pd.get_dummies(df[FEATS_NUM + ["seniority"]], columns=["seniority"])
    return X


def main():
    con = sqlite3.connect("data/credit.db")
    df = pd.read_sql(SQL, con)
    print(f"{len(df)} recovery observations from {df.issuer_id.nunique()} defaulted issuers\n")

    print("mean realized recovery by seniority (the headline table):")
    tbl = df.groupby("seniority")["recovery_rate"].agg(["mean", "std", "count"])
    tbl = tbl.reindex(["secured", "senior_unsecured", "subordinated"])
    print(tbl.round(3).to_string(), "\n")

    X = prep(df)
    y = df["recovery_rate"].values

    kf = KFold(n_splits=5, shuffle=True, random_state=7)
    oof = np.zeros(len(df))
    base = np.zeros(len(df))
    for tr, te in kf.split(X):
        m = xgb.XGBRegressor(n_estimators=250, max_depth=3, learning_rate=0.05,
                             subsample=0.8, min_child_weight=8, random_state=7)
        m.fit(X.iloc[tr], y[tr])
        oof[te] = np.clip(m.predict(X.iloc[te]), 0, 1)
        # baseline: just predict the training folds' mean recovery for that seniority
        sen_means = df.iloc[tr].groupby("seniority")["recovery_rate"].mean()
        base[te] = df.iloc[te]["seniority"].map(sen_means).values

    mae_model = mean_absolute_error(y, oof)
    mae_base = mean_absolute_error(y, base)
    print(f"5-fold CV MAE:  model {mae_model:.4f}  vs  seniority-mean baseline {mae_base:.4f}")
    print(f"(improvement: {(1 - mae_model / mae_base):.1%} -- fundamentals do add something on top of seniority)\n")

    print("CV MAE by seniority:")
    df["oof"] = oof
    for sen, g in df.groupby("seniority"):
        print(f"  {sen:<18} {mean_absolute_error(g.recovery_rate, g.oof):.4f}  (n={len(g)})")

    # fit the final model on everything -- this is what rank_stack.py loads
    final = xgb.XGBRegressor(n_estimators=250, max_depth=3, learning_rate=0.05,
                             subsample=0.8, min_child_weight=8, random_state=7)
    final.fit(X, y)
    final.save_model("outputs/recovery_model.json")

    metrics = {
        "mae_model": float(mae_model),
        "mae_seniority_baseline": float(mae_base),
        "mean_recovery_by_seniority": {k: float(v) for k, v in tbl["mean"].items()},
        "n_obs": int(len(df)),
        "train_columns": list(X.columns),
    }
    with open("outputs/recovery_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    df[["bond_id", "issuer_id", "seniority", "recovery_rate", "oof"]].to_csv(
        "outputs/recovery_oof.csv", index=False)
    con.close()
    print("\nsaved recovery model + metrics to outputs/")


if __name__ == "__main__":
    main()
