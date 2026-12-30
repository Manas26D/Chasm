"""Output-integrity checks applied to every analysis result the error-matrix and fuzz tests produce.

The checks are deliberately structural: they hold for any input, so a violation means the output is
corrupt (a bug), not that the data was unusual.
"""

from __future__ import annotations

import json
import math
from typing import Any

# Metric families and their valid ranges, matched on the final key of a JSON path.
UNIT_INTERVAL = {
    "accuracy",
    "balanced_accuracy",
    "f1",
    "f1_macro",
    "f1_weighted",
    "precision",
    "precision_macro",
    "recall",
    "recall_macro",
    "roc_auc",
    "fpr",
    "tpr",
    "ks_statistic",
    "ks_pvalue",
    "chi2_pvalue",
    "tvd",
    "jsd",
    "similarity",
    "marginal_similarity",
    "relationship_similarity",
    "overlap",
    "segment_overlap",
    "mean_pairwise_overlap",
    "category_coverage",
    "weighted_category_coverage",
    "categories",
    "numerical_segments",
    "combinations",
    "clusters",
    "missing_rate_real",
    "missing_rate_synthetic",
    "real_rate",
    "synthetic_rate",
    "selection_rate",
    "base_rate",
    "share",
    "exact_match_rate",
    "pattern_tvd",
    "real_positive_rate",
    "synthetic_positive_rate",
    "target_tvd",
}
PERCENT = {
    "fidelity_score",
    "coverage_score",
    "utility_score",
    "fidelity",
    "coverage",
    "utility",
    "real_pct",
    "synthetic_pct",
    "coverage_pct",
    "weighted_coverage_pct",
    "range_coverage_pct",
    "combination_coverage_pct",
    "real_within_synthetic_range_pct",
    "synthetic_out_of_range_pct",
    "synthetic_outside_density_pct",
    "rare_real_uncovered_pct",
    "share_below_p5_pct",
    "suspicious_rate_pct",
    "synthetic_rate_pct",
    "real_holdout_rate_pct",
    "real_noise_pct",
}
NON_NEGATIVE = {
    "n",
    "n_real",
    "n_synthetic",
    "n_train",
    "n_test",
    "size",
    "real_count",
    "synthetic_count",
    "exact_matches",
    "suspicious_records",
    "synthetic_internal_duplicates",
    "wasserstein",
    "wasserstein_normalized",
    "std_real",
    "std_synthetic",
    "mean_abs_shap",
    "duration_seconds",
    "effect_size",
    "mean_abs_difference",
    "max_abs_difference",
}
CORRELATION = {"real", "synthetic"}  # inside correlation / association matrices
SEVERITIES = {"none", "low", "medium", "high", "unknown"}
RECOMMENDATION_LEVELS = {"high", "medium", "low", "info"}
MODULE_STATES = {"completed", "skipped", "failed"}


def _reject_constant(value: str) -> None:
    raise AssertionError(f"Non-finite number {value!r} in JSON output")


def strict_json(text: str) -> Any:
    """Parse JSON and fail on NaN / Infinity, which some encoders emit but JSON does not allow."""
    return json.loads(text, parse_constant=_reject_constant)


def _walk(value: Any, path: tuple[str, ...], problems: list[str]) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            _walk(child, (*path, str(key)), problems)
        return
    if isinstance(value, list):
        for child in value:
            _walk(child, (*path, "[]"), problems)
        return
    key = next((p for p in reversed(path) if p != "[]"), "")
    where = ".".join(path)
    if key == "severity" and isinstance(value, str) and "methodology" not in path:
        allowed = RECOMMENDATION_LEVELS if path[0] == "recommendations" else SEVERITIES
        if value not in allowed:
            problems.append(f"{where}: unknown severity {value!r}")
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return
    if not math.isfinite(value):
        problems.append(f"{where}: non-finite {value}")
        return
    eps = 1e-6
    if key in UNIT_INTERVAL and not (-eps <= value <= 1 + eps):
        problems.append(f"{where} = {value} outside [0, 1]")
    elif key in PERCENT and not (-eps <= value <= 100 + eps):
        problems.append(f"{where} = {value} outside [0, 100]")
    elif key in NON_NEGATIVE and value < -eps:
        problems.append(f"{where} = {value} is negative")
    elif (
        key in CORRELATION and ("correlation" in path or "associations" in path) and not (-1 - eps <= value <= 1 + eps)
    ):
        problems.append(f"{where} = {value} outside [-1, 1]")


def check_results(detail: dict[str, Any], *, allow_failed_modules: bool = False) -> dict[str, Any]:
    """Assert the integrity invariants of a completed analysis; return its results."""
    assert detail["status"] == "completed", detail.get("error")
    results = detail["results"]
    problems: list[str] = []
    _walk(results, (), problems)
    for name, state in results["module_status"].items():
        assert state["status"] in MODULE_STATES, (name, state)
        if state["status"] == "failed":
            # An "Internal error" is an unhandled exception: always a bug, whatever the input.
            assert "Internal error" not in state["error"], (name, state)
            assert allow_failed_modules, (name, state)
        if state["status"] == "completed":
            assert results.get(name) is not None, f"{name} completed without results"
    for field in ("fidelity_score", "coverage_score", "utility_score"):
        value = detail.get(field)
        assert value is None or 0 <= value <= 100, (field, value)
    assert detail.get("privacy_risk") in (None, "low", "medium", "high"), detail.get("privacy_risk")
    assert not problems, "\n".join(problems[:40])
    return results
