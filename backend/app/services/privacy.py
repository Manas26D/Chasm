"""Empirical privacy-risk indicators for synthetic data.

These are **heuristic similarity checks, not formal privacy guarantees**. Chasm does not
implement differential privacy and makes no DP claims. Results only describe how close
synthetic records are to real records under one particular distance function.

Approach
--------
* Records are encoded with a range-normalised mixed encoder fitted on the real reference set
  (numerical in [0, 1], categorical one-hot weighted so a mismatch counts like a full-range
  numerical difference).
* Distance to closest record (DCR): for every synthetic record, Euclidean distance to its
  nearest real reference record. The baseline is the same quantity for genuinely *unseen* real
  records (a real holdout) against the same reference set. If synthetic records sit much closer
  to real records than unseen real records do, the generator may be memorising.
* Nearest-neighbour distance ratio (NNDR): nearest ÷ second-nearest distance. Values near 0 mean
  a synthetic record is close to one specific real record rather than to a dense region.
* Membership inference (optional, needs a holdout that was not used to train the generator):
  a distance-based attacker scores records by closeness to the synthetic data and tries to tell
  training members from non-members. AUC ≈ 0.5 means no measurable advantage.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.neighbors import NearestNeighbors

from app.utils.columns import analysis_kind
from app.utils.encoding import MixedEncoder
from app.utils.serialization import clean_float

BASELINE_QUANTILE = 0.05
STRICT_QUANTILE = 0.01
MIA_MAX_ROWS = 2000

LIMITATIONS = [
    "These are empirical similarity indicators, not formal privacy guarantees.",
    "No differential-privacy mechanism is implemented or claimed.",
    "Results depend on the chosen distance function and column encoding; a low score does not rule out "
    "attribute inference, linkage with external data, or attacks on rare records.",
    "Without a holdout that was excluded from generator training, the membership-inference test cannot be run "
    "and the DCR baseline uses a split of the same real data the generator may have seen.",
    "Exact-match detection compares the analysed columns only; columns excluded from analysis are not checked.",
]


def _row_hashes(frame: pd.DataFrame, kinds: dict[str, str]) -> pd.Series:
    normalised = pd.DataFrame(index=frame.index)
    for column, kind in kinds.items():
        if analysis_kind(kind) == "numerical":
            # Rounded floats compare exactly, so hash them as floats (no string conversion). Adding 0.0
            # maps -0.0 to 0.0; NaN is canonical after np.round, so missing values match each other.
            normalised[column] = frame[column].astype(float).round(6) + 0.0
        else:
            normalised[column] = frame[column].astype(str)
    return pd.util.hash_pandas_object(normalised, index=False)


def _summary(values: np.ndarray) -> dict[str, float | None]:
    if len(values) == 0:
        return {}
    q = np.percentile(values, [1, 5, 25, 50, 75, 95])
    return {
        "p1": clean_float(q[0]),
        "p5": clean_float(q[1]),
        "p25": clean_float(q[2]),
        "median": clean_float(q[3]),
        "p75": clean_float(q[4]),
        "p95": clean_float(q[5]),
        "mean": clean_float(values.mean()),
    }


def _histogram(synth: np.ndarray, baseline: np.ndarray, bins: int = 30) -> list[dict[str, Any]]:
    upper = float(np.percentile(np.concatenate([synth, baseline]), 99)) or 1.0
    edges = np.linspace(0, upper, bins + 1)
    s_counts, _ = np.histogram(np.clip(synth, 0, upper), bins=edges)
    b_counts, _ = np.histogram(np.clip(baseline, 0, upper), bins=edges)
    return [
        {
            "start": clean_float(edges[i], 5),
            "end": clean_float(edges[i + 1], 5),
            "synthetic": clean_float(s_counts[i] / max(len(synth), 1), 5),
            "baseline": clean_float(b_counts[i] / max(len(baseline), 1), 5),
        }
        for i in range(bins)
    ]


def run_privacy(
    real: pd.DataFrame,
    synth: pd.DataFrame,
    kinds: dict[str, str],
    *,
    holdout: pd.DataFrame | None = None,
    run_membership_inference: bool = False,
    seed: int = 42,
    max_rows: int = 20_000,
) -> dict[str, Any]:
    warnings: list[str] = []
    columns = list(kinds)
    real = real[columns]
    synth = synth[columns]

    # --- Exact copies (all real rows, all synthetic rows) ---------------------------
    real_hashes = set(_row_hashes(real, kinds).to_numpy().tolist())
    synth_hashes = _row_hashes(synth, kinds)
    exact_mask = synth_hashes.isin(real_hashes).to_numpy()
    n_exact = int(exact_mask.sum())
    n_internal_dupes = int(synth_hashes.duplicated().sum())

    # --- Reference / baseline split ------------------------------------------------
    if holdout is not None and len(holdout) >= 10:
        reference, query = real, holdout[columns]
        baseline_source = "supplied holdout (not used for generation)"
    else:
        if holdout is not None:
            warnings.append("Holdout too small; using an internal split for the DCR baseline.")
        shuffled = real.sample(frac=1.0, random_state=seed)
        cut = int(len(shuffled) * 0.8)
        reference, query = shuffled.iloc[:cut], shuffled.iloc[cut:]
        baseline_source = "internal 80/20 split of the real data"
    if len(reference) > max_rows:
        reference = reference.sample(n=max_rows, random_state=seed)
        warnings.append(f"Real reference set sampled down to {max_rows:,} rows.")
    synth_sample = synth.sample(n=min(max_rows, len(synth)), random_state=seed) if len(synth) > max_rows else synth
    query = query.sample(n=min(max_rows // 2, len(query)), random_state=seed) if len(query) > max_rows // 2 else query
    if len(reference) < 20 or len(query) < 5 or len(synth_sample) < 5:
        return {
            "status": "skipped",
            "reason": "Too few rows for distance-based privacy analysis.",
            "exact_matches": n_exact,
            "exact_match_rate": clean_float(n_exact / max(len(synth), 1)),
            "limitations": LIMITATIONS,
            "warnings": warnings,
        }

    encoder = MixedEncoder(kinds, scaling="minmax").fit(reference)
    x_ref = encoder.transform(reference)
    x_synth = encoder.transform(synth_sample)
    x_query = encoder.transform(query)
    nn = NearestNeighbors(n_neighbors=2).fit(x_ref)
    s_dist, s_idx = nn.kneighbors(x_synth)
    q_dist, _ = nn.kneighbors(x_query)
    dcr_synth, dcr_base = s_dist[:, 0], q_dist[:, 0]

    def nndr(d: np.ndarray) -> np.ndarray:
        return np.where(d[:, 1] > 0, d[:, 0] / np.where(d[:, 1] > 0, d[:, 1], 1), 0.0)

    nndr_synth, nndr_base = nndr(s_dist), nndr(q_dist)
    threshold = float(np.quantile(dcr_base, BASELINE_QUANTILE))
    strict = float(np.quantile(dcr_base, STRICT_QUANTILE))
    below_threshold = float((dcr_synth <= threshold).mean())
    suspicious_mask = (dcr_synth <= strict) | (dcr_synth == 0)
    median_base = float(np.median(dcr_base))
    dcr_ratio = float(np.median(dcr_synth) / median_base) if median_base > 0 else None
    exact_rate = n_exact / max(len(synth), 1)

    reasons: list[str] = []
    if exact_rate >= 0.01:
        reasons.append(f"{100 * exact_rate:.2f}% of synthetic records exactly copy a real record.")
    elif n_exact:
        reasons.append(f"{n_exact} synthetic record(s) exactly copy a real record.")
    if below_threshold >= 3 * BASELINE_QUANTILE:
        reasons.append(
            f"{100 * below_threshold:.1f}% of synthetic records are closer to a real record than 95% "
            f"of unseen real records are (expected ≈ {100 * BASELINE_QUANTILE:.0f}%)."
        )
    elif below_threshold >= 1.6 * BASELINE_QUANTILE:
        reasons.append(
            f"{100 * below_threshold:.1f}% of synthetic records fall below the 5th-percentile baseline "
            f"distance (expected ≈ {100 * BASELINE_QUANTILE:.0f}%)."
        )
    if dcr_ratio is not None and dcr_ratio < 0.8:
        reasons.append(f"Median synthetic distance to the closest real record is {dcr_ratio:.2f}× the baseline.")

    if exact_rate >= 0.01 or below_threshold >= 3 * BASELINE_QUANTILE:
        risk = "high"
    elif n_exact or below_threshold >= 1.6 * BASELINE_QUANTILE or (dcr_ratio is not None and dcr_ratio < 0.8):
        risk = "medium"
    else:
        risk = "low"
    if not reasons:
        reasons.append(
            "Synthetic records are no closer to real records than unseen real records are, and no exact "
            "copies were found."
        )

    membership: dict[str, Any]
    if not run_membership_inference:
        membership = {"status": "not_requested"}
    elif holdout is None or len(holdout) < 20:
        membership = {
            "status": "skipped",
            "reason": "Membership inference needs a real holdout dataset that was not "
            "used to train the generator (≥ 20 rows). Use the generation workflow or supply a holdout.",
        }
    else:
        n = min(MIA_MAX_ROWS, len(real), len(holdout))
        members = real.sample(n=n, random_state=seed)
        non_members = holdout[columns].sample(n=n, random_state=seed)
        synth_nn = NearestNeighbors(n_neighbors=1).fit(encoder.transform(synth_sample))
        m_dist = synth_nn.kneighbors(encoder.transform(members))[0][:, 0]
        n_dist = synth_nn.kneighbors(encoder.transform(non_members))[0][:, 0]
        labels = np.concatenate([np.ones(n), np.zeros(n)])
        auc = float(roc_auc_score(labels, -np.concatenate([m_dist, n_dist])))
        level = "high" if auc >= 0.7 else "medium" if auc >= 0.6 else "low"
        membership = {
            "status": "completed",
            "attack": "distance to closest synthetic record",
            "n_members": n,
            "n_non_members": n,
            "auc": clean_float(auc, 4),
            "advantage": clean_float(max(0.0, 2 * (auc - 0.5)), 4),
            "risk_level": level,
            "interpretation": "AUC ≈ 0.5: the attacker cannot distinguish training records from unseen records. "
            "Higher AUC means synthetic data reveals which records were used for training.",
        }
        if level == "high" and risk != "high":
            risk = "high"
            reasons.append(f"Membership-inference AUC is {auc:.2f}.")
        elif level == "medium" and risk == "low":
            risk = "medium"
            reasons.append(f"Membership-inference AUC is {auc:.2f}.")

    # Original synthetic row numbers (0-based, excluding the header) of the closest records.
    suspicious_rows = sorted(int(i) for i in synth_sample.index[suspicious_mask])
    return {
        "status": "completed",
        "risk_level": risk,
        "risk_reasons": reasons,
        "exact_matches": n_exact,
        "exact_match_rate": clean_float(exact_rate, 6),
        "synthetic_internal_duplicates": n_internal_dupes,
        "n_synthetic_evaluated": len(synth_sample),
        "n_reference": len(reference),
        "n_baseline": len(query),
        "baseline_source": baseline_source,
        "dcr": {
            "synthetic": _summary(dcr_synth),
            "baseline": _summary(dcr_base),
            "median_ratio": clean_float(dcr_ratio, 4),
            "threshold_p5": clean_float(threshold),
            "threshold_p1": clean_float(strict),
            "share_below_p5_pct": clean_float(100 * below_threshold, 3),
            "expected_share_below_p5_pct": 100 * BASELINE_QUANTILE,
            "histogram": _histogram(dcr_synth, dcr_base),
        },
        "nndr": {"synthetic": _summary(nndr_synth), "baseline": _summary(nndr_base)},
        "suspicious_records": int(suspicious_mask.sum()),
        "suspicious_rate_pct": clean_float(100 * float(suspicious_mask.mean()), 3),
        # Row numbers only (first 50); record contents are never returned.
        "suspicious_row_numbers": suspicious_rows[:50],
        "membership_inference": membership,
        "risk_rules": {
            "high": "≥ 1% exact copies, ≥ 15% of records below the baseline 5th-percentile DCR, or MIA AUC ≥ 0.7",
            "medium": "any exact copy, ≥ 8% below the 5th-percentile DCR, median DCR < 0.8× baseline, or MIA AUC ≥ 0.6",
            "low": "none of the above",
        },
        "distance": "Euclidean on range-normalised numerics and weighted one-hot categoricals (Gower-like).",
        "limitations": LIMITATIONS,
        "warnings": warnings,
    }
