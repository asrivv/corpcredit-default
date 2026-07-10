# Corporate Credit Default & Recovery Geometry

## Hypothesis

Near-term corporate distress information lives in market-implied signals (credit
spread momentum), not in the static balance-sheet ratios that classical
Altman-style models are built on — because spreads reprice continuously while
financial statements arrive with a reporting lag and are then smoothed again by
rating agencies. Conditional on default, loss outcomes are determined primarily
by capital-structure seniority, with issuer fundamentals a second-order
adjustment.

The three measurable claims, in order:

1. **Momentum dominance**: spread-momentum features alone should approach the
   full model's out-of-sample discrimination for 12-month distress, and static
   ratios alone should degrade toward chance.
2. **Importance concentration**: in a combined model, gain-based feature
   importance should concentrate in the spread block (level + momentum), not the
   fundamental block.
3. **Seniority stratification**: realized recoveries should separate sharply by
   tranche within the same issuer's default, and a recovery model should be
   seniority-first — fundamentals layered on top should beat the
   seniority-bucket-mean baseline, but not by a lot.

## Method

### Data

Real inputs for this problem (Compustat fundamentals, TRACE spreads, Moody's
recovery database) are paywalled, so the repo generates a synthetic universe
(`data_gen.py`): 500 high-yield-tilted issuers, monthly observations 2014–2023,
~49K issuer-months after the momentum-history filter. Every issuer carries a
latent distress process (AR(1) with market and sector factors); everything
observable is derived from it with realistic timing:

- **Spreads** respond to distress contemporaneously, with an additional widening
  ramp in the ~6 months before default
- **Financial statements** respond with a ~2 quarter lag and only become visible
  45 days after quarter-end (filing lag)
- **Ratings** are a heavily smoothed (EWMA, α=0.05) view of distress, updated
  quarterly — agencies are slow by construction
- **Defaults** fire from a sigmoid hazard on distress (118/500 issuers over the
  decade, 24%); issuers stop producing observations at default
- **Recoveries** follow a strict within-issuer waterfall (secured ≥ senior
  unsecured ≥ subordinated), with issuer asset quality and macro conditions at
  default shifting the whole stack

The spreads-lead-financials timing is imposed *because* it is the empirically
documented structure of real credit markets (distance-to-default literature,
agency-lag studies). Consequence for interpretation: claim 1 is *recovered* by
the model here, not *discovered* — what transfers to real data is the pipeline
and the leakage protocol, not the exact AUC. See Limitations (a).

### Feature engineering

All feature construction is SQL against SQLite (`build_features.py`): window
functions for log spread changes over 3/6/12m, 6m spread range, 12m rating
momentum; a correlated-subquery as-of join for fundamentals that enforces the
45-day filing lag. Grain is issuer-month. Label is
`distress_12m` = default OR ≥2-notch downgrade within (t, t+12m].

Leakage protocol, since this is where credit models usually cheat:
fundamentals visible only after filing lag; labels strictly forward-looking;
no observations on/after default; test split by time, never by row. Each of
these has a dedicated test in `test_sanity.py`. An early version of this
pipeline scored 0.99 AUC because the model could read financials before they
were filed — that failure mode is exactly why the tests exist.

### Models

**Default model**: XGBoost classifier (400 trees, depth 4, min_child_weight 20,
early stopping on 2020 as validation), trained on 2015–2019, tested strictly
out-of-time on 2021–2023 (14,631 rows, base rate 4.7%). Three variants trained
on identical rows: full (16 features), spread-momentum-only (5), static-ratios-
only (9, the Altman block).

**Recovery model**: XGBoost regressor (250 trees, depth 3) on defaulted bonds
only (417 observations, 118 issuers), one-hot seniority + issuer fundamentals
at default + spread at default. 5-fold CV because n is small; compared against
the seniority-bucket-mean baseline. If the model can't beat that baseline, it
has no content beyond claim 3's stratification.

**Capital-stack ranking** (`rank_stack.py`): for every live bond,
`expected loss = PD₁₂ₘ × (1 − E[recovery])`, subtracted from spread carry →
loss-adjusted expected value, ranked across and within issuers.

## Results

All numbers are from actual runs (CPU, seconds-to-minutes scale). Seed 7 is the
committed default; cross-seed variation is reported in Regime 3.

### Regime 1: out-of-time discrimination, feature-family ablation (seed 7)

| model | AUC | avg precision |
|---|---|---|
| full (16 features) | **0.868** | 0.479 |
| spread momentum only (5) | 0.829 | 0.337 |
| static ratios only (9) | 0.584 | 0.066 |

Issuer-clustered bootstrap on the full-model AUC (1000 resamples, resampling
issuers rather than rows because issuer-months are serially correlated):
**95% CI [0.837, 0.898]**. The static-only model's 0.584 sits far outside it.

Claim 1 holds: five momentum features recover ~95% of the full model's AUC;
the entire Altman block is barely distinguishable from chance out-of-time.
Average precision makes the gap starker (0.337 vs 0.066 at a 4.7% base rate).

![roc curves](outputs/roc.png)

### Regime 2: importance concentration and risk sorting (seed 7)

Top of the gain-importance table: `spread_bps` (0.198), `spread_chg_12m`
(0.169), `spread_chg_6m` (0.157), `spread_chg_3m` (0.073), `spread_range_6m`
(0.069). Momentum features alone carry 50% of total importance; the momentum +
spread-level block carries 74%. The highest-ranked fundamental is interest
coverage at 0.038. Claim 2 holds.

Realized 12m distress rate by model-score decile on the test set is
monotone-ish from 0.07% (decile 0) to 28.2% (decile 9) — a ~400× spread between
tails, with one local inversion at deciles 6–7 (3.6% vs 2.9%):

![deciles](outputs/deciles.png)

### Regime 3: seed robustness (4 full universe regenerations, seeds 7–10)

The entire pipeline (simulate → features → both models) rerun end-to-end per
seed:

| seed | AUC full | AUC momentum | AUC static | momentum importance share |
|---|---|---|---|---|
| 7 | 0.868 | 0.829 | 0.585 | 0.50 |
| 8 | 0.822 | 0.797 | 0.447 | 0.54 |
| 9 | 0.810 | 0.847 | 0.551 | 0.32 |
| 10 | 0.810 | 0.775 | 0.584 | 0.46 |
| **mean ± SD** | **0.828 ± 0.028** | **0.812 ± 0.032** | **0.542 ± 0.065** | **0.45 ± 0.10** |

The ordering momentum ≫ static holds in every seed with no overlap
(momentum-static gap ranges 0.19–0.35 AUC). The absolute AUC moves ±3 points
across universes — it is a property of the simulator's noise settings, not a
universal constant. Note seed 9: the momentum-only model *beats* the full model
(0.847 vs 0.810) — the static block can be net noise, not just dead weight.

### Regime 4: recovery stratification (seed 7; cross-seed in parentheses)

| seniority | mean recovery | SD | n |
|---|---|---|---|
| secured | 0.541 (0.498 ± 0.046 across seeds) | 0.088 | 84 |
| senior unsecured | 0.328 (0.298 ± 0.044) | 0.091 | 240 |
| subordinated | 0.113 (0.104 ± 0.025) | 0.091 | 93 |

The strict ordering secured > senior > subordinated holds in all 4 seeds. The
within-issuer gap between secured and subordinated tranches of the *same
default* averages 40+ cents on the dollar.

Recovery model, 5-fold CV MAE: **0.064 vs 0.073** for the seniority-mean
baseline — a 12.6% improvement (model beats baseline in all 4 seeds; improvement
range 11–18%). Consistent with claim 3: seniority is most of the signal,
fundamentals are a real but modest second-order adjustment.

![recovery by seniority](outputs/recovery_by_seniority.png)

### Capital-stack ranking

Gluing the two models together over the 1,345 live bonds at end-of-sample
produces the intended within-issuer separations — e.g. a chemicals issuer at
2.8% PD whose secured tranche scores at breakeven loss-adjusted EV while its
senior unsecured notes, at the identical spread, score negative. The
bottom-decile bonds by LAEV are mostly not the widest-spread bonds; they are
mid-spread subordinated paper where PD × (1 − recovery) quietly exceeds carry.

## What doesn't hold at this scale

**A stable absolute AUC.** 0.868 is a seed-7 number; the cross-seed band is
0.81–0.87. Anyone quoting a single AUC from a simulated universe without a
seed sweep is quoting noise. The stable object is the ablation gap.

**Full model ≥ momentum-only, always.** Seed 9 inverts it. With ~690 positive
training examples, 9 near-chance static features can cost more in variance than
they add in signal.

**A large recovery-model edge.** 12.6% MAE improvement over the bucket-mean
baseline is real but modest, and per-seniority MAE (0.060–0.065) is close to
the within-bucket SD (~0.09). Most of the recovery problem *is* the seniority
lookup; the regressor earns its keep only on the residual.

**Monotone deciles.** One inversion (deciles 6–7) in the test-set risk sorting.

## Running the pipeline

```bash
pip install -r requirements.txt   # macOS: brew install libomp first (xgboost)

python data_gen.py                # simulate universe -> data/credit.db (~10s)
python build_features.py          # SQL feature engineering -> features table
python train_default.py           # PD model + 3-way ablation
python recovery_model.py          # seniority-stratified recovery, 5-fold CV
python rank_stack.py              # PD x LGD -> loss-adjusted EV per bond
python make_plots.py              # regenerate the figures above

python robustness.py              # 4-seed sweep + clustered bootstrap (~3 min)
pytest test_sanity.py -v          # 6 leakage/waterfall tests
```

Scale knobs (`N_ISSUERS`, `N_MONTHS`, hazard intercept) sit at the top of
`data_gen.py`; `--seed` regenerates a fresh universe.

## Code structure

```
data_gen.py        latent-distress simulator -> spreads/financials/ratings/defaults/recoveries (sqlite)
build_features.py  SQL feature engineering: window functions, as-of joins, filing lag, labels
train_default.py   PD model, out-of-time eval, momentum-vs-static ablation
recovery_model.py  recovery given default, seniority-first, baseline comparison
rank_stack.py      PD x LGD -> loss-adjusted expected value across the capital stack
robustness.py      4-seed universe sweep + issuer-clustered bootstrap CI
make_plots.py      figures (headless, writes to outputs/)
test_sanity.py     leakage + waterfall invariants (pytest)
```

## Limitations

**(a) The headline finding is partly built into the simulator.** Spreads lead
financials by construction, because that is the documented structure of real
credit markets — but it means Regime 1 validates that the pipeline *recovers* a
known lead-lag structure without leaking, not that the structure exists. The
transferable artifacts are the leakage protocol, the ablation design, and the
clustered inference; the AUCs are simulator properties. Swapping in real data
(SEC EDGAR fundamentals are free; TRACE is downloadable with effort) is the
obvious next step and would convert claim 1 from recovered to tested.

**(b) Recovery inference runs on n=417.** Only defaulted bonds have observed
recoveries, so the recovery model uses 5-fold CV rather than a time split, and
the 12.6% baseline improvement carries wide uncertainty (11–18% across seeds).
The seniority *ordering* is robust everywhere; the size of the fundamentals
adjustment is not precisely pinned down.

**(c) Remaining known gaps.** PDs are used for ranking but are not calibrated —
the tail probabilities run hot, and isotonic/Platt calibration is needed before
`rank_stack.py`'s expected-loss arithmetic can be taken literally rather than
ordinally. The fixed 12-month window discards horizon information a survival
model (Cox or gradient-boosted hazards) would keep. The LAEV ranking ignores
transaction costs and liquidity — the "cheap" bonds it surfaces are cheap
partly because the quoted spread is not attainable in size. Downgrade events
use a 2-notch threshold on a synthetic rating scale; real agency behavior
(watchlists, outlooks, multi-notch jumps) is lumpier.
