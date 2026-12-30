# Chasm methodology

This document describes exactly what Chasm computes. Every constant here is taken from the code
(`backend/app/services/*`), and the UI and PDF show the same methodology text.

## 1. Preparing the data

* **Column kinds** are inferred per column. *Numerical* and *categorical* columns are analysed.
  *Datetime* columns are analysed as numbers (days since 1970-01-01). *Identifier* (almost all values unique),
  *constant* and *empty* columns are excluded and reported. You can override any kind when configuring an analysis.
* **Schema mapping** pairs each real column with a synthetic one: exact name, then normalised name
  (case, spaces, punctuation), then fuzzy similarity. Columns without a mapping are listed in the results.
* **Normalising categories** (optional) case-folds and trims labels, so `Male` and `male` become one category.
  Integral floats are normalised (`1.0` → `1`) so that CSV round-trips do not create spurious categories.
* **Non-finite and extreme numbers.** In numerical columns, unparseable tokens, `±inf` and values with magnitude
  ≥ 10¹⁵⁰ are treated as missing. No metric is defined on infinity, and squaring larger values overflows 64-bit
  floats, which would corrupt every variance-based result. The dataset profile states how many values were affected
  in each column.
* **Target and subgroup.** If the chosen target or subgroup column does not exist, the analysis fails with that
  message. If it exists but cannot be analysed (constant, empty, an identifier, excluded or unmapped), only the
  modules that need it are skipped, with the specific reason, and the other modules still run.
* **Exact-match detection** compares numerical values rounded to 6 decimals (with `-0` equal to `0`) and
  categorical labels as text.

## 2. Statistical comparison

| Measure | Numerical | Categorical |
|---|---|---|
| Distribution test | Two-sample Kolmogorov–Smirnov (statistic + p-value) | Chi-square on the contingency table, **only when Cochran's rule holds** (otherwise the p-value is withheld) |
| Distance | Wasserstein-1, raw and divided by the real IQR (fallback: std, then range) | Total variation distance (TVD) |
| Divergence | Jensen–Shannon divergence (base 2) on shared bins | Jensen–Shannon divergence (base 2) on category frequencies |
| Moments | Mean, std, their differences, standardised mean difference, std ratio | — |
| Coverage | Share of synthetic values outside the real range | Category coverage (plain and frequency-weighted), missing and new categories |

* **Binning**: Freedman–Diaconis edges computed from the real data and clamped to 10–50 bins. Underflow and overflow bins catch synthetic values
  outside the real range. JSD needs no smoothing (it is finite with zero-probability bins).
* **Severity is judged by effect size**: the KS statistic (numerical) or TVD (categorical).
  Negligible < 0.05 ≤ low < 0.10 ≤ medium < 0.20 ≤ high. p-values only say whether a difference is *detectable*; with
  thousands of rows tiny differences are significant, so they never set the severity.
* **Relationships**: Pearson correlation matrices (≤ 30 numerical columns) and bias-corrected Cramér's V (≤ 15 categorical
  columns with 2–50 levels), compared as real − synthetic difference matrices.
* **Missingness**: per-column missing-rate differences and the TVD between missing-value co-occurrence patterns.
* **Fidelity score** = 100 × (0.7 × mean feature similarity + 0.3 × relationship similarity), where
  feature similarity = 1 − KS or 1 − TVD. Relationship similarity = 1 − mean absolute matrix difference over pairs with |r| ≥ 0.1
  in either dataset, so near-zero pairs do not dilute one broken relationship.

## 3. Coverage

* **Support rule**: a segment is evaluated only with ≥ 5 real rows **and** ≥ 0.5% of the real data.
* **Representation ratio** = synthetic share ÷ real share. Below 0.8 means under-represented, 0 means missing, above 1.5 means over-represented.
* **Severity**:
  * *high*: a missing segment with ≥ 1% real share, or ratio < 0.5 with ≥ 5% real share;
  * *medium*: ratio < 0.5, or a smaller missing segment;
  * *low*: ratio 0.5–0.8, or over-representation.
* **Checks**:
  * category levels;
  * numerical deciles plus the 5% tails;
  * the minority class of the target;
  * every pair of up to 12 features (categoricals with ≤ 20 levels, numericals binned into real quartiles);
  * k-means clusters on standardised real data (k = 2–8 chosen by silhouette on a sample of at most 5,000 rows, then refitted on all rows), with synthetic rows assigned to the nearest centroid;
  * DBSCAN on a real sample (eps = 90th percentile of k-NN distances), where small clusters are candidate rare patterns;
  * Isolation Forest and LOF fitted on 80% of real rows, whose other 20% gives the expected outlier rate (exploratory).
* **Coverage score** = 100 × mean overlap, Σ min(real share, synthetic share), across the category, numerical-segment,
  combination and cluster components.

## 4. ML utility

1. The real data is split into train and test (stratified for classification; default 25% test) **before anything is
   fitted**. If you supply a real holdout, it becomes the test set instead.
2. Three experiments per model, all scored on the same real test rows:
   * **TRTR**: train on real train, test on real.
   * **TSTR**: train on synthetic, test on real.
   * **Combined**: train on real train + synthetic, test on real.
3. Each experiment builds a fresh scikit-learn `Pipeline` (imputation; scaling + one-hot for linear models,
   ordinal encoding for trees). The target encoder is also fitted per experiment, so no statistic of the test rows reaches
   training. A unit test spies on `Pipeline.fit` to prove it.
4. Models use fixed, documented hyperparameters, so differences come from the training data, not from tuning:
   * Logistic regression (max_iter 2000) or Ridge regression (α = 1);
   * Random Forest (150 trees, min_samples_leaf 2; each tree sees a bootstrap of at most 40,000 rows, so training sets up to
     that size are unaffected while larger ones keep bounded time and memory);
   * XGBoost (300 rounds, depth 6, learning rate 0.1);
   * LightGBM (300 rounds, learning rate 0.05, 31 leaves).
5. Metrics:
   * classification: accuracy, balanced accuracy, macro and weighted F1, precision, recall and ROC AUC, with the positive class
     (the minority class by default) for binary metrics, a confusion matrix and the ROC curve;
   * regression: MAE, RMSE and R².
   The training score is shown only as an overfitting diagnostic.
6. **Utility score** = 100 × mean over models of min(1, TSTR ÷ TRTR) on macro-F1. For regression it uses TRTR RMSE ÷ TSTR RMSE.
7. Native feature importance plus SHAP (TreeExplainer on the first tree model, 200 test rows), compared between
   models trained on real and on synthetic data.

## 5. Privacy indicators

Distances use a mixed encoding: numericals min-max scaled on the real data; categoricals one-hot, weighted 1/√2, so a
category mismatch counts as one unit of distance.

* **Exact copies**: hashes of normalised rows. Duplicates within the synthetic data are counted separately.
* **DCR**: each synthetic record's distance to its closest real record, compared with a **baseline**: the same distance
  for real records the reference set did not contain (the holdout, or an internal 80/20 split of the real data).
  If the generator does not memorise, about 5% of synthetic records should fall below the baseline's 5th percentile.
* **NNDR**: closest ÷ second-closest distance. Values near 0 mean a record sits on top of one specific real record.
* **Membership inference** (needs a holdout): a distance-based attack scoring how much closer training members are to the
  synthetic data than non-members are. Reported as AUC and advantage = 2·AUC − 1.
* **Risk rules**:
  * *high*: ≥ 1% exact copies, ≥ 15% of records below the baseline 5th-percentile DCR, or MIA AUC ≥ 0.7;
  * *medium*: any exact copy, ≥ 8% below that threshold, median DCR < 0.8 × baseline, or MIA AUC ≥ 0.6;
  * otherwise *low*.
* These are **empirical indicators**. Chasm does not implement differential privacy and makes no formal guarantee.

## 6. Fairness diagnostics

Run only for a subgroup column **you choose**. Numerical subgroups are binned into quartiles, with at most 20 groups.

* **Representation**: real vs synthetic share per group. Below 0.8× or above 1.25× is flagged.
* **Target by group**: positive rate (binary) or mean target in real vs synthetic data, with the per-group TVD.
* **Fidelity by group**: mean feature similarity within each group, plus the least similar feature.
* **Performance by group**: the primary model's metrics on the real test rows per group, for each experiment, and the max − min
  disparity across reliable groups. A finding is raised when synthetic training widens a gap by > 0.05. When a gap only
  narrows because the metric got worse for every group, it is reported as such.
* Groups with fewer than 30 real rows are marked unreliable and excluded from disparities. The results are diagnostic, not a
  compliance assessment.

## 7. Explanations

1. A **fact sheet** is built from the results: scores, top gaps, metrics and recommendations. It holds aggregates only, never rows.
2. With a Gemini key, the facts and strict instructions go to `generateContent` with a JSON response schema.
   One retry is made on 429/5xx.
3. **Validation**: every number in the answer must match a number in the facts, within the precision it is written to
   (fractions are also accepted in their ×100 percentage form; the small integers 0–10 and 100 are always allowed).
   Sentences with unverifiable numbers are removed. If more than 30% of sentences are removed, the answer is rejected.
4. On a missing key, timeout, network/HTTP error, malformed output or rejection, Chasm returns a **deterministic summary**
   generated from the same facts, together with the reason.

## 8. Recommendations

Rules map evidence to actions. For example: a missing segment → condition or oversample it in the generator; a broken
correlation → use a copula or GAN generator, or more epochs; exact copies → deduplicate and check for overfitting; low
TSTR → inspect feature importance shifts. Each recommendation cites the metric that triggered it.

## 9. Generation workflow

The real dataset is split once per lineage into train and holdout (stratified on the target when given). Generators
train only on the train split. Each version is evaluated against the holdout with membership inference enabled. Later
versions reuse the same split, so their comparison is like for like. A metric counts as *improved* only when it moves past a
threshold; suggested parameter changes are hypotheses until a new version confirms them.

## 10. Fitness for purpose (readiness verdicts)

Scores alone do not answer the question users actually have: *can I use this data for my task?* Chasm turns the
measured results into a verdict for four common uses. The verdicts are a deterministic reading of metrics the analysis
already computed (`backend/app/services/readiness.py`); nothing is re-measured or estimated. They are available at
`GET /api/analyses/{id}/readiness`, on the Readiness page, in the PDF report and as the `readiness` CSV.

**Check status.** Each check compares one metric with two published thresholds: *pass* at or beyond the first, *caution*
at or beyond the second, *fail* otherwise. A check whose metric was not measured is *not tested*.

**Verdict per use.**

| Verdict | Rule |
|---|---|
| Not assessed | A module the use depends on did not complete; the reason is shown. |
| Not ready | At least one check failed. |
| Use with caution | No failure, but at least one caution or untested check. |
| Ready | Every check passed. |

Every check that is evaluated counts. Checks that need an optional module (for example fidelity inside "Train ML
models") are added only when that module ran, but once added a failure blocks the verdict like any other.

**Checks and thresholds.**

| Use (depends on) | Check | Pass | Caution |
|---|---|---|---|
| Train ML models (ML utility) | Model performance retained, TSTR vs TRTR | ≥ 90 % | ≥ 75 % |
| | Statistical fidelity (if statistics ran) | ≥ 85 | ≥ 70 |
| | High-severity coverage gaps (if coverage ran) | 0 | ≤ 2 |
| | Minority class kept: rarest target class share, synthetic ÷ real (classification) | ≥ 0.8 | ≥ 0.5 |
| | Subgroup representation (if fairness ran) | every group within 0.8–1.25 × its real share | any group outside → caution |
| Analytics & reporting (statistics) | Statistical fidelity | ≥ 90 | ≥ 80 |
| | Relationships preserved (correlation / Cramér's V similarity) | ≥ 0.90 | ≥ 0.80 |
| | Features with a high distribution gap (KS or TVD ≥ 0.20) | 0 | ≤ 1 |
| | Missing-value patterns preserved (TVD) | ≤ 0.05 | ≤ 0.15 |
| | Every real category present (if coverage ran) | 100 % | ≥ 90 % |
| Software testing & QA (coverage) | Overall coverage score | ≥ 85 | ≥ 70 |
| | Real category values present | 100 % | ≥ 90 % |
| | Real values inside the synthetic range, weakest numeric column | ≥ 99 % | ≥ 95 % |
| | Privacy risk indicator (if privacy ran) | low | medium → caution, high → fail |
| Share externally (privacy) | Privacy risk indicator | low | medium → caution, high → fail |
| | Exact copies of real records | 0 | any copy → fail |
| | Membership-inference AUC (needs a real holdout) | ≤ 0.60 | ≤ 0.70 |
| | Statistical fidelity (if statistics ran) | ≥ 70 | ≥ 50 |

**Fix first.** Failed and caution checks are merged across uses (one entry per check) and ranked with failures first,
then by how many uses they block. Each entry carries the concrete action from the check.

**What the verdicts are not.** They summarise evidence against fixed, documented thresholds. They are not guarantees of
model accuracy, statistical validity for every query, or privacy. The privacy checks are empirical indicators; Chasm
implements no differential privacy. When no real holdout is given, membership inference is *not tested*, so "Share
externally" can never be *Ready* without one. The thresholds are conservative defaults chosen for general tabular data;
organisations with their own acceptance criteria should treat the per-check values, not the verdict, as the record.
