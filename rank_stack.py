"""
rank_stack.py -- glue the two models together and rank every live bond by
loss-adjusted expected value.

the idea: spread is what you get PAID, PD x (1 - recovery) is what you EXPECT
TO LOSE. subtract them and you have a crude expected-value carry number per
bond. the interesting output isn't the absolute number (it's synthetic data,
who cares) -- it's the RANKING, especially within a single issuer's stack:
sometimes the secured bond of a shaky issuer scores better than the sub bond
of a healthier one, which is exactly the kind of thing a screen like this is
supposed to surface.

run: python rank_stack.py   (needs both models trained first)
"""

import sqlite3

import pandas as pd
import xgboost as xgb

from train_default import ALL_FEATS
import json


def main():
    con = sqlite3.connect("data/credit.db")

    # latest observation per live issuer
    feats = pd.read_sql("""
        SELECT f.* FROM features f
        JOIN (SELECT issuer_id, MAX(obs_date) AS mx FROM features GROUP BY issuer_id) last
          ON last.issuer_id = f.issuer_id AND last.mx = f.obs_date
        WHERE f.obs_date >= '2023-12-01'      -- still alive at the end of the sample
    """, con)
    bonds = pd.read_sql("SELECT * FROM bonds", con)
    # features already carries sector, only need the name here
    issuers = pd.read_sql("SELECT issuer_id, name FROM issuers", con)
    print(f"{len(feats)} live issuers at end of sample")

    # 12m PD from the default model
    pd_model = xgb.XGBClassifier()
    pd_model.load_model("outputs/default_model.json")
    feats["pd_12m"] = pd_model.predict_proba(feats[ALL_FEATS])[:, 1]

    # expected recovery per bond from the recovery model. current spread stands
    # in for spread_at_default -- not perfect but it's the best live proxy
    df = bonds.merge(feats, on="issuer_id").merge(issuers, on="issuer_id")
    df["spread_at_default"] = df["spread_bps"]
    with open("outputs/recovery_metrics.json") as f:
        train_cols = json.load(f)["train_columns"]
    Xr = pd.get_dummies(
        df[["debt_ebitda", "interest_coverage", "ebitda_margin", "re_to_assets",
            "equity_to_debt", "spread_at_default", "face_mm", "seniority"]],
        columns=["seniority"]).reindex(columns=train_cols, fill_value=0)
    rec_model = xgb.XGBRegressor()
    rec_model.load_model("outputs/recovery_model.json")
    df["exp_recovery"] = rec_model.predict(Xr).clip(0, 1)

    # the actual math. everything in fraction-of-face per year
    df["exp_loss"] = df["pd_12m"] * (1 - df["exp_recovery"])
    df["carry"] = df["spread_bps"] / 10000.0
    df["laev"] = df["carry"] - df["exp_loss"]   # loss-adjusted expected value

    cols = ["name", "sector", "seniority", "spread_bps", "pd_12m", "exp_recovery", "exp_loss", "laev"]
    out = df[cols].sort_values("laev", ascending=False)

    print("\ntop 10 bonds by loss-adjusted EV:")
    print(out.head(10).round(4).to_string(index=False))
    print("\nbottom 10 (looks cheap on spread, is actually a trap):")
    print(out.tail(10).round(4).to_string(index=False))

    # the within-issuer view -- pick a risky issuer with a full stack and show
    # how the score splits its own bonds apart
    risky = df[df.pd_12m > df.pd_12m.quantile(0.9)]
    multi = risky.groupby("issuer_id").filter(lambda g: g.seniority.nunique() >= 2)
    if len(multi):
        example = multi[multi.issuer_id == multi.iloc[0].issuer_id]
        print(f"\nsame issuer, different bonds ({example.iloc[0]['name']}, pd={example.iloc[0].pd_12m:.1%}):")
        print(example[cols].sort_values("laev", ascending=False).round(4).to_string(index=False))

    out_full = df[["bond_id", "issuer_id"] + cols].sort_values("laev", ascending=False)
    out_full.to_csv("outputs/bond_ranking.csv", index=False)
    con.close()
    print(f"\nfull ranking ({len(out_full)} bonds) -> outputs/bond_ranking.csv")


if __name__ == "__main__":
    main()
