"""
data_gen.py -- builds the whole synthetic credit universe and dumps it into sqlite.

real version of this project used compustat-style fundamentals + spread data,
but obviously can't ship that on github, so this simulates something with the
same bones:

- every issuer has a hidden "distress" score that random-walks around
- spreads react to distress basically immediately (markets are fast)
- financial statements react with a lag (accountants are slow)
- when distress gets bad enough the issuer defaults
- recovery depends on where you sit in the capital stack

that lag between spreads and financials is the whole reason spread momentum
ends up beating static leverage ratios in the model. which matches what
actually happens in real credit data, so i'm happy with it.

run: python data_gen.py   (writes data/credit.db, takes a few seconds)
"""

import argparse
import os
import sqlite3

import numpy as np
import pandas as pd

# default seed 7 because i tried 0-6 and the default curve looked weird.
# overridable via --seed for the robustness sweep
RNG = np.random.default_rng(7)

N_ISSUERS = 500
N_MONTHS = 120  # jan 2014 - dec 2023
START = pd.Timestamp("2014-01-31")

SECTORS = [
    "energy", "retail", "healthcare", "telecom", "industrials",
    "tech", "media", "gaming_leisure", "chemicals", "transport",
]

# rating scale, 0 = AA-ish down to 7 = CCC. universe is deliberately tilted
# junky because an IG-heavy panel gives you like 4 defaults in 10 years and
# you can't train on that
RATINGS = ["AA", "A", "BBB", "BB", "B+", "B", "B-", "CCC"]


def month_ends(n):
    return pd.date_range(START, periods=n, freq="ME")


def simulate_distress():
    """the core latent process. one row per issuer, one col per month."""
    # persistent issuer quality -- some companies are just born worse
    quality = RNG.normal(0.0, 1.0, N_ISSUERS)

    # market-wide credit cycle, AR(1) with occasional ugly months
    market = np.zeros(N_MONTHS)
    for t in range(1, N_MONTHS):
        shock = RNG.normal(0, 0.25)
        if RNG.random() < 0.02:  # every ~4 years something breaks
            shock += RNG.normal(1.2, 0.4)
        market[t] = 0.85 * market[t - 1] + shock

    # sector cycles on top of the market one
    sector_paths = np.zeros((len(SECTORS), N_MONTHS))
    for s in range(len(SECTORS)):
        for t in range(1, N_MONTHS):
            sector_paths[s, t] = 0.8 * sector_paths[s, t - 1] + RNG.normal(0, 0.2)

    sector_of = RNG.integers(0, len(SECTORS), N_ISSUERS)

    d = np.zeros((N_ISSUERS, N_MONTHS))
    d[:, 0] = RNG.normal(0, 0.5, N_ISSUERS)
    for t in range(1, N_MONTHS):
        idio = RNG.normal(0, 0.35, N_ISSUERS)
        d[:, t] = (
            0.93 * d[:, t - 1]
            + 0.30 * market[t]
            + 0.25 * sector_paths[sector_of, t]
            + idio
        )

    return d, quality, sector_of, market


def roll_defaults(d, quality):
    """monthly default hazard from distress. returns default month per issuer (-1 = survived)."""
    # sigmoid hazard. the -7.3 took a lot of fiddling to land around ~20%
    # cumulative defaults over the decade, which is high-yield-ish
    z = 1.35 * (d + quality[:, None] * 0.8) - 7.3
    hazard = 1.0 / (1.0 + np.exp(-z))

    default_month = np.full(N_ISSUERS, -1)
    u = RNG.random((N_ISSUERS, N_MONTHS))
    for i in range(N_ISSUERS):
        hits = np.where(u[i] < hazard[i])[0]
        # don't let anyone default in the first year, gives every issuer some history
        hits = hits[hits >= 12]
        if len(hits):
            default_month[i] = hits[0]
    return default_month


def make_ratings(d, quality):
    """agency-style rating: smoothed + lagged view of distress, updated quarterly.
    agencies are slow, that's the point."""
    n_i, n_t = d.shape
    smooth = np.zeros_like(d)
    smooth[:, 0] = d[:, 0]
    for t in range(1, n_t):
        smooth[:, t] = 0.95 * smooth[:, t - 1] + 0.05 * d[:, t]  # very sluggish

    raw = 3.0 + 1.1 * smooth + 0.9 * quality[:, None]
    rating_num = np.clip(np.round(raw), 0, 7).astype(int)
    # only allow changes on quarter-ends
    for t in range(n_t):
        if (t + 1) % 3 != 0:
            rating_num[:, t] = rating_num[:, t - 1] if t > 0 else rating_num[:, 0]
    return rating_num


def make_spreads(d, quality, default_month):
    """monthly credit spread in bps. reacts to distress fast, blows out near default."""
    level = d + 0.8 * quality[:, None]
    spread = np.exp(4.35 + 0.42 * level + RNG.normal(0, 0.12, d.shape))
    # spreads gap wider in the ~6 months into a default, on top of the distress signal
    for i, dm in enumerate(default_month):
        if dm > 0:
            ramp_len = min(6, dm)
            ramp = np.linspace(0, 1.0, ramp_len)
            spread[i, dm - ramp_len:dm] *= (1 + 1.5 * ramp)
    return np.clip(spread, 40, 5000)


def make_financials(d, quality, sector_of):
    """quarterly statements. driven by distress LAGGED ~2 quarters -- financials
    tell you where the company was, not where it is."""
    rows = []
    dates = month_ends(N_MONTHS)
    for qi, t in enumerate(range(2, N_MONTHS, 3)):  # quarter-end months
        lag_t = max(0, t - 6)  # ~2 quarters behind
        lvl = d[:, lag_t] + 0.8 * quality
        n = N_ISSUERS
        debt_ebitda = np.clip(3.4 + 0.85 * lvl + RNG.normal(0, 0.45, n), 0.5, 15)
        int_cov = np.clip(5.5 - 1.1 * lvl + RNG.normal(0, 0.6, n), 0.1, 20)
        current_ratio = np.clip(1.65 - 0.16 * lvl + RNG.normal(0, 0.18, n), 0.2, 5)
        ebitda_margin = np.clip(0.175 - 0.022 * lvl + RNG.normal(0, 0.02, n), -0.10, 0.45)
        # altman-flavored ratios
        wc_assets = np.clip(0.12 - 0.03 * lvl + RNG.normal(0, 0.03, n), -0.3, 0.5)
        re_assets = np.clip(0.20 - 0.06 * lvl + RNG.normal(0, 0.05, n), -0.8, 0.8)
        ebit_assets = np.clip(0.09 - 0.018 * lvl + RNG.normal(0, 0.015, n), -0.2, 0.35)
        equity_debt = np.clip(np.exp(-0.35 * lvl + RNG.normal(0, 0.25, n)), 0.02, 8)

        for i in range(N_ISSUERS):
            rows.append((
                i, dates[t].date().isoformat(),
                round(float(debt_ebitda[i]), 3), round(float(int_cov[i]), 3),
                round(float(current_ratio[i]), 3), round(float(ebitda_margin[i]), 4),
                round(float(wc_assets[i]), 4), round(float(re_assets[i]), 4),
                round(float(ebit_assets[i]), 4), round(float(equity_debt[i]), 4),
            ))
    return pd.DataFrame(rows, columns=[
        "issuer_id", "quarter_end", "debt_ebitda", "interest_coverage",
        "current_ratio", "ebitda_margin", "wc_to_assets", "re_to_assets",
        "ebit_to_assets", "equity_to_debt",
    ])


def make_capital_structure(default_month, d, quality, market):
    """2-5 bonds per issuer across the stack, plus realized recoveries for defaulters.

    recovery logic: seniority sets the base, then issuer asset quality and how
    bad the macro was at default push it around. secured always beats senior
    beats sub within the same issuer (enforced at the end).
    """
    base_recovery = {"secured": 0.62, "senior_unsecured": 0.42, "subordinated": 0.22}
    bond_rows, rec_rows = [], []
    bond_id = 0
    for i in range(N_ISSUERS):
        n_bonds = RNG.integers(2, 6)
        # everyone has at least one senior unsecured; secured/sub get mixed in
        sens = ["senior_unsecured"]
        for _ in range(n_bonds - 1):
            sens.append(RNG.choice(["secured", "senior_unsecured", "subordinated"], p=[0.3, 0.4, 0.3]))
        issuer_bonds = []
        for sen in sens:
            face = float(RNG.choice([250, 300, 400, 500, 750, 1000]))
            coupon = round(float(np.clip(4.0 + 0.9 * quality[i] + RNG.normal(0, 0.8), 2.0, 14.0)), 3)
            issuer_bonds.append((bond_id, i, sen, face, coupon))
            bond_rows.append((bond_id, i, sen, face, coupon))
            bond_id += 1

        dm = default_month[i]
        if dm > 0:
            asset_quality = -0.8 * quality[i] - 0.4 * d[i, dm]  # higher = better assets left over
            macro_pain = market[dm]
            recs = {}
            for bid, _, sen, face, _ in issuer_bonds:
                r = (
                    base_recovery[sen]
                    + 0.07 * asset_quality
                    - 0.05 * macro_pain
                    + RNG.normal(0, 0.07)
                )
                recs[bid] = (sen, face, float(np.clip(r, 0.02, 0.95)))
            # enforce the waterfall: sort recoveries desc, hand them out by seniority rank
            order = {"secured": 0, "senior_unsecured": 1, "subordinated": 2}
            by_sen = sorted(recs.items(), key=lambda kv: order[kv[1][0]])
            vals = sorted((v[2] for v in recs.values()), reverse=True)
            for (bid, (sen, face, _)), r in zip(by_sen, vals):
                rec_rows.append((bid, i, dm, sen, face, round(r, 4)))

    bonds = pd.DataFrame(bond_rows, columns=["bond_id", "issuer_id", "seniority", "face_mm", "coupon"])
    dates = month_ends(N_MONTHS)
    recoveries = pd.DataFrame(rec_rows, columns=["bond_id", "issuer_id", "default_month_idx", "seniority", "face_mm", "recovery_rate"])
    if len(recoveries):
        recoveries["default_date"] = recoveries["default_month_idx"].map(lambda t: dates[t].date().isoformat())
    return bonds, recoveries


def main():
    global RNG
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    RNG = np.random.default_rng(args.seed)

    os.makedirs("data", exist_ok=True)
    dates = month_ends(N_MONTHS)

    print("simulating distress paths...")
    d, quality, sector_of, market = simulate_distress()
    default_month = roll_defaults(d, quality)
    n_def = int((default_month > 0).sum())
    print(f"  {n_def} of {N_ISSUERS} issuers default over the decade ({n_def / N_ISSUERS:.0%})")

    rating_num = make_ratings(d, quality)
    spreads = make_spreads(d, quality, default_month)
    fins = make_financials(d, quality, sector_of)
    bonds, recoveries = make_capital_structure(default_month, d, quality, market)

    # long-format monthly panel (issuer alive until default)
    sp_rows = []
    for i in range(N_ISSUERS):
        end = default_month[i] if default_month[i] > 0 else N_MONTHS
        for t in range(end):
            sp_rows.append((i, dates[t].date().isoformat(), round(float(spreads[i, t]), 1),
                            int(rating_num[i, t])))
    spreads_df = pd.DataFrame(sp_rows, columns=["issuer_id", "obs_date", "spread_bps", "rating_num"])

    issuers_df = pd.DataFrame({
        "issuer_id": range(N_ISSUERS),
        "name": [f"issuer_{i:03d}" for i in range(N_ISSUERS)],
        "sector": [SECTORS[s] for s in sector_of],
        "initial_rating": [RATINGS[r] for r in rating_num[:, 0]],
    })

    defaults_df = pd.DataFrame({
        "issuer_id": np.where(default_month > 0)[0],
        "default_date": [dates[t].date().isoformat() for t in default_month[default_month > 0]],
    })

    print("writing data/credit.db ...")
    con = sqlite3.connect("data/credit.db")
    issuers_df.to_sql("issuers", con, if_exists="replace", index=False)
    fins.to_sql("financials_q", con, if_exists="replace", index=False)
    spreads_df.to_sql("spreads_m", con, if_exists="replace", index=False)
    bonds.to_sql("bonds", con, if_exists="replace", index=False)
    defaults_df.to_sql("defaults", con, if_exists="replace", index=False)
    recoveries.to_sql("recoveries", con, if_exists="replace", index=False)
    con.execute("CREATE INDEX IF NOT EXISTS idx_sp ON spreads_m(issuer_id, obs_date)")
    con.execute("CREATE INDEX IF NOT EXISTS idx_fin ON financials_q(issuer_id, quarter_end)")
    con.commit()
    con.close()

    print(f"done. {len(spreads_df):,} issuer-months, {len(bonds)} bonds, {len(recoveries)} recovery observations")


if __name__ == "__main__":
    main()
