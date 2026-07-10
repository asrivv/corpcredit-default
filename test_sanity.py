"""
a few sanity tests on the generated data + feature table. these exist because
i kept breaking the leakage guarantees while refactoring and wanted something
to yell at me. run with: pytest test_sanity.py -v
(needs data/credit.db + the features table to exist already)
"""

import sqlite3

import pandas as pd
import pytest


@pytest.fixture(scope="module")
def con():
    c = sqlite3.connect("data/credit.db")
    yield c
    c.close()


def test_no_observations_after_default(con):
    # a defaulted issuer should have zero spread rows on/after its default date
    bad = pd.read_sql("""
        SELECT COUNT(*) AS n FROM spreads_m s
        JOIN defaults d ON d.issuer_id = s.issuer_id
        WHERE s.obs_date >= d.default_date
    """, con)
    assert bad.n.iloc[0] == 0


def test_financials_respect_filing_lag(con):
    # every row in features should only use financials that were public
    # (quarter_end + 45 days <= obs_date). re-check it straight from sql.
    f = pd.read_sql("SELECT issuer_id, obs_date, debt_ebitda FROM features LIMIT 500", con)
    fin = pd.read_sql("SELECT * FROM financials_q", con)
    for _, row in f.sample(50, random_state=1).iterrows():
        avail = fin[(fin.issuer_id == row.issuer_id)
                    & (pd.to_datetime(fin.quarter_end) + pd.Timedelta(days=45)
                       <= pd.to_datetime(row.obs_date))]
        assert len(avail) > 0
        latest = avail.sort_values("quarter_end").iloc[-1]
        assert abs(latest.debt_ebitda - row.debt_ebitda) < 1e-6


def test_recovery_waterfall_holds_within_issuer(con):
    # within one issuer's default, secured >= senior unsecured >= subordinated
    rec = pd.read_sql("SELECT issuer_id, seniority, recovery_rate FROM recoveries", con)
    order = {"secured": 0, "senior_unsecured": 1, "subordinated": 2}
    for _, g in rec.groupby("issuer_id"):
        g = g.copy()
        g["rank"] = g.seniority.map(order)
        g = g.sort_values(["rank", "recovery_rate"], ascending=[True, False])
        assert (g.recovery_rate.diff().dropna() <= 1e-9).all()


def test_recovery_gap_by_seniority_is_big(con):
    # the whole thesis: seniority matters a lot. secured should beat sub by
    # a wide margin on average
    rec = pd.read_sql("SELECT seniority, AVG(recovery_rate) r FROM recoveries GROUP BY seniority", con)
    m = dict(zip(rec.seniority, rec.r))
    assert m["secured"] - m["subordinated"] > 0.20


def test_label_windows_look_forward_only(con):
    # spot check: if distress_12m = 1 from a default, the default date must be
    # strictly after obs_date and within 12 months
    rows = pd.read_sql("""
        SELECT f.obs_date, d.default_date FROM features f
        JOIN defaults d ON d.issuer_id = f.issuer_id
        WHERE f.default_12m = 1
    """, con)
    obs = pd.to_datetime(rows.obs_date)
    dd = pd.to_datetime(rows.default_date)
    assert (dd > obs).all()
    assert (dd <= obs + pd.DateOffset(months=12)).all()


def test_base_rate_is_sane(con):
    # if the label base rate drifts way out of the high-yield-ish range
    # something upstream changed
    r = pd.read_sql("SELECT AVG(distress_12m) r FROM features", con).r.iloc[0]
    assert 0.02 < r < 0.30
