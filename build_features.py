"""
build_features.py -- turns the raw sqlite tables into one flat modeling table.

all the actual feature engineering happens in SQL (window functions), pandas
just ferries the result around. partly because that's how it'd work against a
real warehouse, partly because i wanted the practice.

grain: one row per issuer per month.
label: does this issuer default OR get cut 2+ notches within the next 12 months.

the one thing i was really careful about here is leakage:
- financials only become "visible" 45 days after quarter end (filing lag)
- the label window starts the month AFTER the observation
i got burned by an accidental 0.99 AUC early on before adding the filing lag.

run: python build_features.py   (needs data/credit.db from data_gen.py)
"""

import sqlite3

import pandas as pd

FEATURE_SQL = """
WITH sp AS (
    SELECT
        issuer_id,
        obs_date,
        spread_bps,
        rating_num,
        -- momentum: how much have spreads moved, in log terms so a 100->200
        -- move counts the same as 400->800
        LN(spread_bps) - LN(LAG(spread_bps, 3)  OVER w) AS spread_chg_3m,
        LN(spread_bps) - LN(LAG(spread_bps, 6)  OVER w) AS spread_chg_6m,
        LN(spread_bps) - LN(LAG(spread_bps, 12) OVER w) AS spread_chg_12m,
        -- how choppy has the spread been lately
        (MAX(spread_bps) OVER w6) * 1.0 / (MIN(spread_bps) OVER w6) - 1.0 AS spread_range_6m,
        -- rating momentum (downgrades in the last year)
        rating_num - LAG(rating_num, 12) OVER w AS rating_chg_12m
    FROM spreads_m
    WINDOW
        w  AS (PARTITION BY issuer_id ORDER BY obs_date),
        w6 AS (PARTITION BY issuer_id ORDER BY obs_date ROWS BETWEEN 5 PRECEDING AND CURRENT ROW)
),
-- latest financials that were actually PUBLIC as of obs_date (45 day filing lag)
fin_asof AS (
    SELECT
        sp.issuer_id,
        sp.obs_date,
        f.debt_ebitda, f.interest_coverage, f.current_ratio, f.ebitda_margin,
        f.wc_to_assets, f.re_to_assets, f.ebit_to_assets, f.equity_to_debt
    FROM sp
    JOIN financials_q f
      ON f.issuer_id = sp.issuer_id
     AND f.quarter_end = (
            SELECT MAX(f2.quarter_end) FROM financials_q f2
            WHERE f2.issuer_id = sp.issuer_id
              AND DATE(f2.quarter_end, '+45 days') <= sp.obs_date
         )
)
SELECT
    sp.issuer_id,
    sp.obs_date,
    i.sector,
    sp.spread_bps,
    sp.spread_chg_3m,
    sp.spread_chg_6m,
    sp.spread_chg_12m,
    sp.spread_range_6m,
    sp.rating_num,
    sp.rating_chg_12m,
    fa.debt_ebitda,
    fa.interest_coverage,
    fa.current_ratio,
    fa.ebitda_margin,
    fa.wc_to_assets,
    fa.re_to_assets,
    fa.ebit_to_assets,
    fa.equity_to_debt,
    -- classic altman Z (the 1968 coefficients, close enough for a feature)
    1.2 * fa.wc_to_assets + 1.4 * fa.re_to_assets + 3.3 * fa.ebit_to_assets
        + 0.6 * fa.equity_to_debt + 0.999 * fa.ebitda_margin AS altman_z_ish,
    -- label: default within (obs_date, obs_date + 12 months]
    CASE WHEN d.default_date IS NOT NULL
              AND d.default_date >  sp.obs_date
              AND d.default_date <= DATE(sp.obs_date, '+12 months')
         THEN 1 ELSE 0 END AS default_12m
FROM sp
JOIN issuers i        ON i.issuer_id = sp.issuer_id
JOIN fin_asof fa      ON fa.issuer_id = sp.issuer_id AND fa.obs_date = sp.obs_date
LEFT JOIN defaults d  ON d.issuer_id = sp.issuer_id
WHERE sp.spread_chg_12m IS NOT NULL   -- need a year of history for momentum
"""

# the "2+ notch downgrade within 12m" half of the label. done as a separate
# self-join on the spreads table (which carries the rating series)
DOWNGRADE_SQL = """
SELECT a.issuer_id, a.obs_date,
       MAX(CASE WHEN b.rating_num - a.rating_num >= 2 THEN 1 ELSE 0 END) AS downgrade_12m
FROM spreads_m a
JOIN spreads_m b
  ON b.issuer_id = a.issuer_id
 AND b.obs_date >  a.obs_date
 AND b.obs_date <= DATE(a.obs_date, '+12 months')
GROUP BY a.issuer_id, a.obs_date
"""


def main():
    con = sqlite3.connect("data/credit.db")
    print("running the big feature query (window functions + as-of join)...")
    df = pd.read_sql(FEATURE_SQL, con)
    print(f"  {len(df):,} rows back")

    print("running the downgrade label query...")
    dg = pd.read_sql(DOWNGRADE_SQL, con)
    df = df.merge(dg, on=["issuer_id", "obs_date"], how="left")
    df["downgrade_12m"] = df["downgrade_12m"].fillna(0).astype(int)

    # combined label: bad thing happens in the next year
    df["distress_12m"] = ((df["default_12m"] == 1) | (df["downgrade_12m"] == 1)).astype(int)

    print(f"  base rates: default {df['default_12m'].mean():.2%}, "
          f"downgrade {df['downgrade_12m'].mean():.2%}, "
          f"either {df['distress_12m'].mean():.2%}")

    df.to_sql("features", con, if_exists="replace", index=False)
    df.to_csv("data/features.csv", index=False)
    con.close()
    print("wrote features table + data/features.csv")


if __name__ == "__main__":
    main()
