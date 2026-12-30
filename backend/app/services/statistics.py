"""Statistical gap detection: per-feature marginal comparisons and relationship comparisons.

Methodology (also returned with every result under ``methodology``):

* Severity is driven by **effect sizes**, not p-values. With thousands of rows almost any
  difference is statistically significant; the KS statistic and total variation distance
  (both in [0, 1]) measure how *large* the difference is.
* Numerical binning: bin edges come from the real data using the Freedman–Diaconis rule,
  clamped to 10–50 bins. Synthetic values outside the real range fall in explicit
  underflow/overflow bins, so no probability mass is dropped.
* Jensen–Shannon divergence uses base 2 (range [0, 1]). JSD is finite when a bin has zero
  probability in one dataset (the mixture distribution is non-zero), so no smoothing is
  applied; KL divergence, which would need smoothing, is not used.
* The chi-square test is reported only when Cochran's rule holds (no expected count < 1 and
  at most 20% of expected counts < 5); otherwise its p-value is withheld with a warning.
* Wasserstein distance is reported raw and normalised by the real interquartile range
  (falling back to the standard deviation, then the range).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial.distance import jensenshannon

from app.utils.columns import analysis_kind
from app.utils.serialization import clean_float, display_value

# Effect-size thresholds (KS statistic for numerical, TVD for categorical).
SEVERITY_THRESHOLDS = {"low": 0.05, "medium": 0.10, "high": 0.20}
SMALL_SAMPLE = 30
MAX_ROWS = 200_000
MAX_CHART_CATEGORIES = 25
MAX_CORRELATION_COLUMNS = 30
MAX_ASSOCIATION_COLUMNS = 15
MAX_ASSOCIATION_CARDINALITY = 50
MISSING_RATE_WARNING = 0.05  # absolute difference in missing-value rate
# Correlation pairs where |r| >= this in either dataset drive the relationship score; near-zero
# pairs would otherwise dilute a single broken relationship.
MEANINGFUL_CORRELATION = 0.1

METHODOLOGY = {
    "severity_metric": "KS statistic (numerical) / total variation distance (categorical)",
    "severity_thresholds": {
        "none": "< 0.05",
        "low": "0.05 – 0.10",
        "medium": "0.10 – 0.20",
        "high": "≥ 0.20",
    },
    "binning": "Freedman–Diaconis bin edges from the real data, clamped to 10–50 bins, "
    "with underflow/overflow bins for synthetic values outside the real range.",
    "divergence": "Jensen–Shannon divergence, base 2, no smoothing (finite with zero-probability bins).",
    "chi_square": "Reported only when Cochran's expected-frequency rule holds.",
    "wasserstein_normalisation": "Divided by the real interquartile range (fallback: std, then range).",
    "fidelity_score": "100 × (0.7 × mean feature similarity + 0.3 × relationship similarity); "
    "feature similarity = 1 − KS (numerical) or 1 − TVD (categorical); relationship similarity = "
    "1 − mean absolute difference of correlation / Cramér's V matrices, over pairs with |r| ≥ 0.1 "
    "in either dataset (all pairs if none qualify).",
    "significance_note": "p-values indicate whether a difference is detectable, not whether it matters. "
    "Large datasets make tiny differences significant; judge practical importance by effect size.",
}


def severity_for(effect: float | None) -> str:
    if effect is None:
        return "unknown"
    if effect >= SEVERITY_THRESHOLDS["high"]:
        return "high"
    if effect >= SEVERITY_THRESHOLDS["medium"]:
        return "medium"
    if effect >= SEVERITY_THRESHOLDS["low"]:
        return "low"
    return "none"


def _sample(df: pd.DataFrame, limit: int, seed: int) -> pd.DataFrame:
    return df.sample(n=limit, random_state=seed) if len(df) > limit else df


def _fmt(value: float | None, digits: int = 3) -> str:
    if value is None:
        return "n/a"
    if abs(value) >= 1000:
        return f"{value:,.0f}"
    return f"{value:.{digits}g}"


# --- Numerical ---------------------------------------------------------------------


def _bin_edges(real: np.ndarray) -> np.ndarray:
    edges = np.histogram_bin_edges(real, bins="fd")
    if len(edges) - 1 < 10 or len(edges) - 1 > 50 or not np.all(np.isfinite(edges)):
        edges = np.histogram_bin_edges(real, bins=int(np.clip(len(edges) - 1, 10, 50)))
    return np.unique(edges)


def _box(values: np.ndarray) -> dict[str, float | None]:
    q1, median, q3 = np.percentile(values, [25, 50, 75])
    iqr = q3 - q1
    low_whisker = values[values >= q1 - 1.5 * iqr].min()
    high_whisker = values[values <= q3 + 1.5 * iqr].max()
    return {
        "min": clean_float(values.min()),
        "q1": clean_float(q1),
        "median": clean_float(median),
        "q3": clean_float(q3),
        "max": clean_float(values.max()),
        "whisker_low": clean_float(low_whisker),
        "whisker_high": clean_float(high_whisker),
    }


def compare_numeric(real: pd.Series, synthetic: pd.Series) -> dict[str, Any]:
    r = real.dropna().to_numpy(dtype=float)
    s = synthetic.dropna().to_numpy(dtype=float)
    warnings: list[str] = []
    result: dict[str, Any] = {"kind": "numerical", "metrics": {}, "distribution": None, "box": None}

    if len(r) < 2 or len(s) < 2:
        warnings.append("Too few non-missing values to compare distributions.")
        result.update(severity="unknown", similarity=None, warnings=warnings, effect_size=None)
        return result
    if len(r) < SMALL_SAMPLE or len(s) < SMALL_SAMPLE:
        warnings.append(f"Fewer than {SMALL_SAMPLE} values in one dataset: metrics are unreliable.")

    r_std, s_std = float(np.std(r, ddof=1)), float(np.std(s, ddof=1))
    if r_std == 0 and s_std == 0:
        same = bool(np.isclose(r[0], s[0]))
        warnings.append("Constant in both datasets; distribution tests are undefined.")
        result.update(
            severity="none" if same else "high",
            similarity=1.0 if same else 0.0,
            effect_size=0.0 if same else 1.0,
            warnings=warnings,
            metrics={"mean_real": clean_float(r[0]), "mean_synthetic": clean_float(s[0])},
        )
        return result
    if r_std == 0 or s_std == 0:
        warnings.append(f"Constant in the {'real' if r_std == 0 else 'synthetic'} data only.")

    ks = stats.ks_2samp(r, s)
    wd = float(stats.wasserstein_distance(r, s))
    q1, q3 = np.percentile(r, [25, 75])
    scale = (q3 - q1) or r_std or (r.max() - r.min()) or 1.0
    edges = _bin_edges(r)
    real_counts, _ = np.histogram(r, bins=edges)
    synth_counts, _ = np.histogram(s, bins=edges)
    synth_under = int((s < edges[0]).sum())
    synth_over = int((s > edges[-1]).sum())
    p = np.concatenate([[0], real_counts, [0]]) / len(r)
    q = np.concatenate([[synth_under], synth_counts, [synth_over]]) / len(s)
    jsd = float(jensenshannon(p, q, base=2) ** 2)

    mean_r, mean_s = float(np.mean(r)), float(np.mean(s))
    standardised_mean_diff = (mean_s - mean_r) / r_std if r_std else None
    ks_stat = float(ks.statistic)

    result["metrics"] = {
        "ks_statistic": clean_float(ks_stat),
        "ks_pvalue": clean_float(ks.pvalue, 8),
        "wasserstein": clean_float(wd),
        "wasserstein_normalized": clean_float(wd / scale),
        "jsd": clean_float(jsd),
        "mean_real": clean_float(mean_r),
        "mean_synthetic": clean_float(mean_s),
        "mean_difference": clean_float(mean_s - mean_r),
        "standardized_mean_difference": clean_float(standardised_mean_diff),
        "std_real": clean_float(r_std),
        "std_synthetic": clean_float(s_std),
        "std_difference": clean_float(s_std - r_std),
        "std_ratio": clean_float(s_std / r_std) if r_std else None,
        "median_real": clean_float(np.median(r)),
        "median_synthetic": clean_float(np.median(s)),
        "min_real": clean_float(r.min()),
        "min_synthetic": clean_float(s.min()),
        "max_real": clean_float(r.max()),
        "max_synthetic": clean_float(s.max()),
        "synthetic_out_of_range_pct": clean_float(100 * (synth_under + synth_over) / len(s), 4),
    }
    bins = [
        {
            "start": clean_float(edges[i]),
            "end": clean_float(edges[i + 1]),
            "real": clean_float(real_counts[i] / len(r)),
            "synthetic": clean_float(synth_counts[i] / len(s)),
        }
        for i in range(len(real_counts))
    ]
    if synth_under:
        bins.insert(
            0,
            {
                "start": clean_float(s.min()),
                "end": clean_float(edges[0]),
                "real": 0.0,
                "synthetic": clean_float(synth_under / len(s)),
                "out_of_range": True,
            },
        )
    if synth_over:
        bins.append(
            {
                "start": clean_float(edges[-1]),
                "end": clean_float(s.max()),
                "real": 0.0,
                "synthetic": clean_float(synth_over / len(s)),
                "out_of_range": True,
            }
        )
    result["distribution"] = {"type": "histogram", "bins": bins}
    result["box"] = {"real": _box(r), "synthetic": _box(s)}

    # Plain-language explanation built from the computed numbers.
    notes: list[str] = []
    if standardised_mean_diff is not None and abs(standardised_mean_diff) >= 0.1:
        direction = "higher" if standardised_mean_diff > 0 else "lower"
        notes.append(
            f"Synthetic values are shifted {direction} (mean {_fmt(mean_s)} vs {_fmt(mean_r)}, "
            f"{standardised_mean_diff:+.2f} real SD)."
        )
    if r_std and s_std / r_std < 0.8:
        notes.append(f"Synthetic spread is narrower (SD {_fmt(s_std)} vs {_fmt(r_std)}).")
    elif r_std and s_std / r_std > 1.25:
        notes.append(f"Synthetic spread is wider (SD {_fmt(s_std)} vs {_fmt(r_std)}).")
    real_p99, synth_max = float(np.percentile(r, 99)), float(s.max())
    real_p1, synth_min = float(np.percentile(r, 1)), float(s.min())
    if synth_max < real_p99:
        notes.append(
            f"Synthetic data never reaches the real upper tail (synthetic max {_fmt(synth_max)} "
            f"< real 99th percentile {_fmt(real_p99)})."
        )
    if synth_min > real_p1:
        notes.append(
            f"Synthetic data never reaches the real lower tail (synthetic min {_fmt(synth_min)} "
            f"> real 1st percentile {_fmt(real_p1)})."
        )
    if (synth_under + synth_over) / len(s) >= 0.001:
        notes.append(
            f"{100 * (synth_under + synth_over) / len(s):.1f}% of synthetic values fall outside "
            "the observed real range."
        )
    result.update(
        severity=severity_for(ks_stat),
        similarity=clean_float(1 - ks_stat),
        effect_size=clean_float(ks_stat),
        warnings=warnings,
        notes=notes,
    )
    return result


# --- Categorical ------------------------------------------------------------------


def _cochran_ok(expected: np.ndarray) -> bool:
    return bool(expected.min() >= 1 and (expected < 5).mean() <= 0.2)


def compare_categorical(real: pd.Series, synthetic: pd.Series) -> dict[str, Any]:
    r_counts = real.dropna().value_counts()
    s_counts = synthetic.dropna().value_counts()
    warnings: list[str] = []
    result: dict[str, Any] = {"kind": "categorical", "metrics": {}, "distribution": None, "box": None}
    n_r, n_s = int(r_counts.sum()), int(s_counts.sum())
    if n_r == 0 or n_s == 0:
        warnings.append("No non-missing values in one dataset.")
        result.update(severity="unknown", similarity=None, effect_size=None, warnings=warnings)
        return result
    if n_r < SMALL_SAMPLE or n_s < SMALL_SAMPLE:
        warnings.append(f"Fewer than {SMALL_SAMPLE} values in one dataset: metrics are unreliable.")

    categories = list(r_counts.index) + [c for c in s_counts.index if c not in r_counts.index]
    real_vec = np.array([r_counts.get(c, 0) for c in categories], dtype=float)
    synth_vec = np.array([s_counts.get(c, 0) for c in categories], dtype=float)
    p, q = real_vec / n_r, synth_vec / n_s
    tvd = float(0.5 * np.abs(p - q).sum())
    jsd = float(jensenshannon(p, q, base=2) ** 2)

    chi2_stat = chi2_p = None
    if len(categories) >= 2:
        table = np.vstack([real_vec, synth_vec])
        table = table[:, table.sum(axis=0) > 0]
        chi = stats.chi2_contingency(table, correction=False)
        if _cochran_ok(chi.expected_freq):
            chi2_stat, chi2_p = float(chi.statistic), float(chi.pvalue)
        else:
            warnings.append("Chi-square assumptions not met (small expected counts); p-value withheld.")

    real_categories = set(r_counts.index)
    present = [c for c in r_counts.index if s_counts.get(c, 0) > 0]
    missing = [c for c in r_counts.index if s_counts.get(c, 0) == 0]
    new = [c for c in s_counts.index if c not in real_categories]
    weighted_coverage = float(sum(r_counts[c] for c in present) / n_r)

    result["metrics"] = {
        "tvd": clean_float(tvd),
        "jsd": clean_float(jsd),
        "chi2_statistic": clean_float(chi2_stat),
        "chi2_pvalue": clean_float(chi2_p, 8),
        "n_categories_real": len(real_categories),
        "n_categories_synthetic": int(len(s_counts)),
        "category_coverage": clean_float(len(present) / len(real_categories)),
        "weighted_category_coverage": clean_float(weighted_coverage),
        "missing_categories": [
            {"category": display_value(c), "real_pct": clean_float(100 * r_counts[c] / n_r, 4)} for c in missing[:25]
        ],
        "n_missing_categories": len(missing),
        "new_categories": [
            {"category": display_value(c), "synthetic_pct": clean_float(100 * s_counts[c] / n_s, 4)} for c in new[:25]
        ],
        "n_new_categories": len(new),
    }

    chart_rows = [
        {"category": display_value(c), "real": clean_float(p[i]), "synthetic": clean_float(q[i])}
        for i, c in enumerate(categories[:MAX_CHART_CATEGORIES])
    ]
    if len(categories) > MAX_CHART_CATEGORIES:
        chart_rows.append(
            {
                "category": "(other)",
                "real": clean_float(p[MAX_CHART_CATEGORIES:].sum()),
                "synthetic": clean_float(q[MAX_CHART_CATEGORIES:].sum()),
            }
        )
    result["distribution"] = {"type": "categorical", "categories": chart_rows}

    notes: list[str] = []
    diffs = sorted(((q[i] - p[i], c) for i, c in enumerate(categories)), key=lambda t: abs(t[0]), reverse=True)
    for diff, category in diffs[:2]:
        if abs(diff) >= 0.02:
            idx = categories.index(category)
            word = "over" if diff > 0 else "under"
            notes.append(
                f"'{display_value(category)}' is {word}-represented ({100 * q[idx]:.1f}% synthetic vs "
                f"{100 * p[idx]:.1f}% real)."
            )
    if missing:
        notes.append(
            f"{len(missing)} real categor{'y is' if len(missing) == 1 else 'ies are'} absent from the "
            f"synthetic data, covering {100 * (1 - weighted_coverage):.1f}% of real rows."
        )
    if new:
        notes.append(
            f"{len(new)} synthetic categor{'y does' if len(new) == 1 else 'ies do'} not occur in the real data."
        )
    if len(categories) > 100:
        warnings.append("High cardinality: divergence metrics are sensitive to sampling noise.")
    result.update(
        severity=severity_for(tvd),
        similarity=clean_float(1 - tvd),
        effect_size=clean_float(tvd),
        warnings=warnings,
        notes=notes,
    )
    return result


# --- Relationships ----------------------------------------------------------------


def _matrix(frame: pd.DataFrame) -> list[list[float | None]]:
    return [[clean_float(v, 4) for v in row] for row in frame.to_numpy()]


def compare_correlations(real: pd.DataFrame, synthetic: pd.DataFrame, columns: list[str]) -> dict[str, Any] | None:
    usable = [c for c in columns if real[c].nunique(dropna=True) > 1]
    if len(usable) < 2:
        return None
    warnings: list[str] = []
    if len(usable) > MAX_CORRELATION_COLUMNS:
        warnings.append(f"Correlation comparison limited to the first {MAX_CORRELATION_COLUMNS} numerical columns.")
        usable = usable[:MAX_CORRELATION_COLUMNS]
    real_corr = real[usable].corr(method="pearson")
    synth_corr = synthetic[usable].corr(method="pearson")
    if synth_corr.isna().to_numpy().any():
        warnings.append("Some synthetic correlations are undefined (constant synthetic columns).")
    diff = synth_corr - real_corr
    upper = np.triu(np.ones(diff.shape, dtype=bool), k=1)
    abs_diff = np.abs(diff.to_numpy())[upper]
    valid = abs_diff[~np.isnan(abs_diff)]
    pairs = []
    for i, a in enumerate(usable):
        for j in range(i + 1, len(usable)):
            b = usable[j]
            rv, sv = real_corr.iloc[i, j], synth_corr.iloc[i, j]
            pairs.append(
                {
                    "a": a,
                    "b": b,
                    "real": clean_float(rv, 4),
                    "synthetic": clean_float(sv, 4),
                    "difference": clean_float(sv - rv, 4) if pd.notna(sv) and pd.notna(rv) else None,
                }
            )
    pairs.sort(key=lambda d: abs(d["difference"]) if d["difference"] is not None else 2.0, reverse=True)
    real_abs = np.abs(real_corr.to_numpy())[upper]
    synth_abs = np.abs(synth_corr.to_numpy())[upper]
    meaningful = (np.nan_to_num(real_abs) >= MEANINGFUL_CORRELATION) | (
        np.nan_to_num(synth_abs) >= MEANINGFUL_CORRELATION
    )
    meaningful_diff = abs_diff[meaningful & ~np.isnan(abs_diff)]
    return {
        "method": "pearson",
        "n_meaningful_pairs": int(meaningful.sum()),
        "mean_abs_difference_meaningful": clean_float(meaningful_diff.mean()) if len(meaningful_diff) else None,
        "columns": usable,
        "real": _matrix(real_corr),
        "synthetic": _matrix(synth_corr),
        "difference": _matrix(diff),
        "mean_abs_difference": clean_float(valid.mean()) if len(valid) else None,
        "max_abs_difference": clean_float(valid.max()) if len(valid) else None,
        "top_pairs": pairs[:15],
        "n_strong_breaks": int((valid >= 0.2).sum()),
        "warnings": warnings,
    }


def _contingency(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Contingency table of two factorised columns (code -1 = missing), as pd.crosstab builds it:
    rows with a missing value are dropped, and so are categories with no remaining rows."""
    keep = (a >= 0) & (b >= 0)
    a, b = a[keep], b[keep]
    if not len(a):
        return np.zeros((0, 0), dtype=np.int64)
    width = int(b.max()) + 1
    table = np.bincount(a * width + b, minlength=(int(a.max()) + 1) * width).reshape(-1, width)
    return table[table.sum(axis=1) > 0][:, table.sum(axis=0) > 0]


def _cramers_v(a: np.ndarray, b: np.ndarray) -> float | None:
    """Bias-corrected Cramér's V (Bergsma 2013) of two factorised columns."""
    table = _contingency(a, b)
    if table.shape[0] < 2 or table.shape[1] < 2:
        return None
    chi2 = stats.chi2_contingency(table, correction=False).statistic
    n = table.sum()
    r, k = table.shape
    phi2 = chi2 / n
    phi2_corr = max(0.0, phi2 - (k - 1) * (r - 1) / (n - 1))
    r_corr = r - (r - 1) ** 2 / (n - 1)
    k_corr = k - (k - 1) ** 2 / (n - 1)
    denom = min(k_corr - 1, r_corr - 1)
    return float(np.sqrt(phi2_corr / denom)) if denom > 0 else None


def compare_associations(real: pd.DataFrame, synthetic: pd.DataFrame, columns: list[str]) -> dict[str, Any] | None:
    usable = [c for c in columns if 2 <= real[c].nunique(dropna=True) <= MAX_ASSOCIATION_CARDINALITY]
    if len(usable) < 2:
        return None
    warnings: list[str] = []
    if len(usable) > MAX_ASSOCIATION_COLUMNS:
        warnings.append(f"Association comparison limited to {MAX_ASSOCIATION_COLUMNS} categorical columns.")
        usable = usable[:MAX_ASSOCIATION_COLUMNS]
    size = len(usable)
    real_m = np.full((size, size), np.nan)
    synth_m = np.full((size, size), np.nan)
    real_codes = {c: pd.factorize(real[c])[0] for c in usable}
    synth_codes = {c: pd.factorize(synthetic[c])[0] for c in usable}
    for i in range(size):
        real_m[i, i] = synth_m[i, i] = 1.0
        for j in range(i + 1, size):
            a, b = usable[i], usable[j]
            rv = _cramers_v(real_codes[a], real_codes[b])
            sv = _cramers_v(synth_codes[a], synth_codes[b])
            real_m[i, j] = real_m[j, i] = np.nan if rv is None else rv
            synth_m[i, j] = synth_m[j, i] = np.nan if sv is None else sv
    diff = synth_m - real_m
    upper = np.triu(np.ones((size, size), dtype=bool), k=1)
    valid = np.abs(diff[upper])
    valid = valid[~np.isnan(valid)]
    pairs = [
        {
            "a": usable[i],
            "b": usable[j],
            "real": clean_float(real_m[i, j], 4),
            "synthetic": clean_float(synth_m[i, j], 4),
            "difference": clean_float(diff[i, j], 4),
        }
        for i in range(size)
        for j in range(i + 1, size)
    ]
    pairs.sort(key=lambda d: abs(d["difference"]) if d["difference"] is not None else 2.0, reverse=True)
    to_list = lambda m: [[clean_float(v, 4) for v in row] for row in m]  # noqa: E731
    return {
        "method": "cramers_v_bias_corrected",
        "columns": usable,
        "real": to_list(real_m),
        "synthetic": to_list(synth_m),
        "difference": to_list(diff),
        "mean_abs_difference": clean_float(valid.mean()) if len(valid) else None,
        "max_abs_difference": clean_float(valid.max()) if len(valid) else None,
        "top_pairs": pairs[:15],
        "warnings": warnings,
    }


def compare_missingness(real: pd.DataFrame, synthetic: pd.DataFrame, columns: list[str]) -> dict[str, Any]:
    per_column = []
    for column in columns:
        r_rate, s_rate = float(real[column].isna().mean()), float(synthetic[column].isna().mean())
        per_column.append(
            {
                "column": column,
                "real_rate": clean_float(r_rate),
                "synthetic_rate": clean_float(s_rate),
                "difference": clean_float(s_rate - r_rate),
            }
        )

    def patterns(frame: pd.DataFrame) -> pd.Series:
        mask = frame[columns].isna().to_numpy()
        unique_rows, counts = np.unique(mask, axis=0, return_counts=True)
        keys = ["|".join(c for c, m in zip(columns, row) if m) or "(complete)" for row in unique_rows]
        return pd.Series(counts / len(frame), index=keys).sort_values(ascending=False)

    has_missing = bool(real[columns].isna().any().any() or synthetic[columns].isna().any().any())
    pattern_rows: list[dict[str, Any]] = []
    tvd = 0.0
    if has_missing:
        rp, sp = patterns(real), patterns(synthetic)
        keys = list(dict.fromkeys(list(rp.index[:10]) + list(sp.index[:5])))
        for key in keys:
            pattern_rows.append(
                {
                    "pattern": key,
                    "real_rate": clean_float(rp.get(key, 0.0)),
                    "synthetic_rate": clean_float(sp.get(key, 0.0)),
                }
            )
        all_keys = set(rp.index) | set(sp.index)
        tvd = 0.5 * sum(abs(rp.get(k, 0.0) - sp.get(k, 0.0)) for k in all_keys)
    return {
        "per_column": per_column,
        "patterns": pattern_rows,
        "pattern_tvd": clean_float(tvd),
        "has_missing_values": has_missing,
    }


# --- Orchestration ----------------------------------------------------------------


def run_statistics(
    real: pd.DataFrame, synthetic: pd.DataFrame, kinds: dict[str, str], seed: int = 42
) -> dict[str, Any]:
    """Compare aligned, prepared frames (same column names, coerced per ``kinds``)."""
    real = _sample(real, MAX_ROWS, seed)
    synthetic = _sample(synthetic, MAX_ROWS, seed)
    columns = list(kinds)
    features: list[dict[str, Any]] = []
    for column in columns:
        kind = analysis_kind(kinds[column])
        comparison = (
            compare_numeric(real[column], synthetic[column])
            if kind == "numerical"
            else compare_categorical(real[column], synthetic[column])
        )
        r_missing, s_missing = float(real[column].isna().mean()), float(synthetic[column].isna().mean())
        notes = comparison.pop("notes", [])
        if abs(s_missing - r_missing) >= MISSING_RATE_WARNING:
            notes.append(
                f"Missing-value rate differs: {100 * s_missing:.1f}% synthetic vs {100 * r_missing:.1f}% real."
            )
        severity = comparison["severity"]
        if severity in ("none", "low") and not notes:
            explanation = "Distributions are closely aligned."
        else:
            explanation = " ".join(notes) if notes else "Distributions differ moderately; see metrics."
        p_value = comparison["metrics"].get("ks_pvalue", comparison["metrics"].get("chi2_pvalue"))
        if p_value is not None and p_value < 0.05 and severity in ("none", "low"):
            explanation += (
                " The difference is statistically detectable (p < 0.05) but its effect size is small, "
                "so it is unlikely to matter in practice."
            )
        features.append(
            {
                "column": column,
                "kind": kinds[column],
                "missing_rate_real": clean_float(r_missing),
                "missing_rate_synthetic": clean_float(s_missing),
                "explanation": explanation,
                **comparison,
            }
        )

    numeric_cols = [c for c in columns if analysis_kind(kinds[c]) == "numerical"]
    categorical_cols = [c for c in columns if kinds[c] == "categorical"]
    correlation = compare_correlations(real, synthetic, numeric_cols)
    association = compare_associations(real, synthetic, categorical_cols)
    missingness = compare_missingness(real, synthetic, columns)

    similarities = [f["similarity"] for f in features if f["similarity"] is not None]
    marginal = float(np.mean(similarities)) if similarities else None
    relation_parts = []
    for matrix in (correlation, association):
        if not matrix:
            continue
        value = matrix.get("mean_abs_difference_meaningful", matrix["mean_abs_difference"])
        if value is None:
            value = matrix["mean_abs_difference"]
        if value is not None:
            relation_parts.append(1 - value)
    relationship = float(np.clip(np.mean(relation_parts), 0, 1)) if relation_parts else None
    if marginal is None:
        fidelity = None
    elif relationship is None:
        fidelity = 100 * marginal
    else:
        fidelity = 100 * (0.7 * marginal + 0.3 * relationship)

    severity_counts = {level: 0 for level in ("none", "low", "medium", "high", "unknown")}
    for feature in features:
        severity_counts[feature["severity"]] += 1

    warnings = []
    if len(real) < SMALL_SAMPLE or len(synthetic) < SMALL_SAMPLE:
        warnings.append("Very small datasets: all statistical metrics have low reliability.")
    return {
        "features": features,
        "correlation": correlation,
        "association": association,
        "missingness": missingness,
        "marginal_similarity": clean_float(marginal),
        "relationship_similarity": clean_float(relationship),
        "fidelity_score": clean_float(fidelity, 2),
        "severity_counts": severity_counts,
        "n_gaps": severity_counts["medium"] + severity_counts["high"],
        "methodology": METHODOLOGY,
        "warnings": warnings,
    }
