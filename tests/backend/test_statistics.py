"""Statistical gap engine: metric correctness and edge cases."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats as sps

from app.services.statistics import (
    compare_categorical,
    compare_correlations,
    compare_missingness,
    compare_numeric,
    run_statistics,
    severity_for,
)

rng = np.random.default_rng(42)


def test_identical_distributions_have_no_gap():
    values = pd.Series(rng.normal(0, 1, 2000))
    result = compare_numeric(values, values.copy())
    assert result["metrics"]["ks_statistic"] == 0
    assert result["metrics"]["jsd"] == 0
    assert result["severity"] == "none" and result["similarity"] == 1


def test_shifted_distribution_is_high_severity_and_explained():
    real = pd.Series(rng.normal(50, 10, 3000))
    synth = pd.Series(rng.normal(60, 5, 3000))
    result = compare_numeric(real, synth)
    expected_ks = sps.ks_2samp(real, synth).statistic
    assert math.isclose(result["metrics"]["ks_statistic"], expected_ks, rel_tol=1e-6)
    assert math.isclose(result["metrics"]["wasserstein"], sps.wasserstein_distance(real, synth), rel_tol=1e-5)
    assert result["severity"] == "high"
    assert any("shifted higher" in note for note in result["notes"])
    assert any("narrower" in note for note in result["notes"])


def test_jsd_is_finite_with_zero_probability_bins():
    real = pd.Series(rng.uniform(0, 1, 1000))
    synth = pd.Series(rng.uniform(5, 6, 1000))  # entirely outside the real range
    result = compare_numeric(real, synth)
    assert result["metrics"]["jsd"] is not None and 0.99 <= result["metrics"]["jsd"] <= 1.0
    assert result["metrics"]["synthetic_out_of_range_pct"] == 100
    assert any(b.get("out_of_range") for b in result["distribution"]["bins"])


def test_constant_columns_are_handled():
    same = compare_numeric(pd.Series([3.0] * 50), pd.Series([3.0] * 50))
    assert same["severity"] == "none" and same["warnings"]
    different = compare_numeric(pd.Series([3.0] * 50), pd.Series([4.0] * 50))
    assert different["severity"] == "high"


def test_small_and_missing_samples_warn():
    tiny = compare_numeric(pd.Series([1.0, 2.0, 3.0, np.nan]), pd.Series([1.0, 2.5, 3.0]))
    assert any("unreliable" in w for w in tiny["warnings"])
    none = compare_numeric(pd.Series([np.nan, np.nan]), pd.Series([1.0, 2.0]))
    assert none["severity"] == "unknown" and none["similarity"] is None


def test_categorical_metrics_and_coverage():
    real = pd.Series(["a"] * 500 + ["b"] * 300 + ["c"] * 200)
    synth = pd.Series(["a"] * 700 + ["b"] * 300 + ["z"] * 10)
    result = compare_categorical(real, synth)
    m = result["metrics"]
    p = np.array([0.5, 0.3, 0.2, 0.0])
    q = np.array([700, 300, 0, 10]) / 1010
    assert math.isclose(m["tvd"], 0.5 * np.abs(p - q).sum(), rel_tol=1e-5)
    assert m["category_coverage"] == round(2 / 3, 6)
    assert m["missing_categories"][0]["category"] == "c"
    assert m["new_categories"][0]["category"] == "z"
    assert m["chi2_pvalue"] is not None and m["chi2_pvalue"] < 0.001


def test_chi_square_withheld_when_assumptions_fail():
    result = compare_categorical(pd.Series(list("aaab")), pd.Series(list("abbb")))
    assert result["metrics"]["chi2_pvalue"] is None
    assert any("Chi-square assumptions" in w for w in result["warnings"])


def test_significance_without_practical_importance_is_explained():
    real = pd.DataFrame({"x": rng.normal(0, 1, 100_000)})
    synth = pd.DataFrame({"x": rng.normal(0.03, 1, 100_000)})
    result = run_statistics(real, synth, {"x": "numerical"})
    feature = result["features"][0]
    assert feature["severity"] == "none"
    assert feature["metrics"]["ks_pvalue"] < 0.05
    assert "unlikely to matter in practice" in feature["explanation"]


def test_correlation_break_is_detected():
    a = rng.normal(0, 1, 2000)
    real = pd.DataFrame({"a": a, "b": a * 0.9 + rng.normal(0, 0.3, 2000), "c": rng.normal(0, 1, 2000)})
    synth = real.copy()
    synth["b"] = rng.permutation(synth["b"].to_numpy())
    corr = compare_correlations(real, synth, ["a", "b", "c"])
    assert corr["top_pairs"][0]["a"] == "a" and corr["top_pairs"][0]["b"] == "b"
    assert corr["max_abs_difference"] > 0.8
    result = run_statistics(real, synth, {"a": "numerical", "b": "numerical", "c": "numerical"})
    assert result["relationship_similarity"] < 0.7  # driven by the meaningful pair, not diluted by noise pairs
    assert result["features"][1]["severity"] == "none"  # marginals unchanged by the permutation


def test_missingness_comparison():
    real = pd.DataFrame({"a": [1, np.nan, 3, 4] * 25, "b": [1, 2, np.nan, 4] * 25})
    synth = pd.DataFrame({"a": [1, 2, 3, 4] * 25, "b": [1, 2, np.nan, 4] * 25})
    result = compare_missingness(real, synth, ["a", "b"])
    a = next(c for c in result["per_column"] if c["column"] == "a")
    assert a["real_rate"] == 0.25 and a["synthetic_rate"] == 0
    assert result["pattern_tvd"] > 0.2


def test_severity_thresholds():
    assert [severity_for(v) for v in (0.01, 0.07, 0.15, 0.3, None)] == ["none", "low", "medium", "high", "unknown"]
