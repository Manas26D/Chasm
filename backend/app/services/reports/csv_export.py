"""CSV exports of computed metrics (aggregates only)."""

from __future__ import annotations

import csv
import io
from typing import Any

from app.core.errors import ValidationFailedError
from app.services.readiness import assess_readiness

CSV_KINDS = ("summary", "readiness", "features", "coverage", "ml", "privacy", "fairness")


def _safe_cell(value: Any) -> Any:
    """Neutralise spreadsheet formula injection in user-derived strings (column/category names)."""
    if value is None:
        return ""
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    return value


def _write(rows: list[dict[str, Any]], columns: list[str] | None = None) -> str:
    buffer = io.StringIO()
    if not rows:
        buffer.write("no_data\n")
        return buffer.getvalue()
    columns = columns or list(dict.fromkeys(key for row in rows for key in row))
    writer = csv.DictWriter(buffer, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: _safe_cell(row.get(k)) for k in columns})
    return buffer.getvalue()


def summary_rows(analysis_name: str, results: dict[str, Any]) -> list[dict[str, Any]]:
    scores = results.get("scores") or {}
    overview = results.get("overview") or {}
    rows = [
        {"metric": "analysis", "value": analysis_name},
        {"metric": "real_dataset", "value": (overview.get("datasets") or {}).get("real")},
        {"metric": "synthetic_dataset", "value": (overview.get("datasets") or {}).get("synthetic")},
        {"metric": "real_rows", "value": overview.get("real_rows")},
        {"metric": "synthetic_rows", "value": overview.get("synthetic_rows")},
        {"metric": "columns_analysed", "value": overview.get("n_columns_analysed")},
        {"metric": "fidelity_score", "value": scores.get("fidelity")},
        {"metric": "coverage_score", "value": scores.get("coverage")},
        {"metric": "utility_score", "value": scores.get("utility")},
        {"metric": "privacy_risk", "value": scores.get("privacy_risk")},
        {"metric": "statistical_gaps", "value": scores.get("statistical_gaps")},
        {"metric": "coverage_gaps", "value": scores.get("coverage_gaps")},
    ]
    for module, status in (results.get("module_status") or {}).items():
        rows.append({"metric": f"module_{module}", "value": status.get("status")})
    return rows


def readiness_rows(results: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for case in assess_readiness(results)["use_cases"]:
        base = {"use_case": case["title"], "verdict": case["verdict_label"]}
        if not case["criteria"]:
            rows.append({**base, "check": "", "status": "not_assessed", "value": "", "threshold": "", "detail": case["summary"]})
        for c in case["criteria"]:
            rows.append(
                {
                    **base,
                    "check": c["label"],
                    "status": c["status"],
                    "value": c["display"],
                    "threshold": c["threshold"],
                    "detail": c["action"] or c["evidence"],
                }
            )
    return rows


def feature_rows(results: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for f in (results.get("statistics") or {}).get("features", []):
        m = f.get("metrics") or {}
        rows.append(
            {
                "column": f["column"],
                "kind": f["kind"],
                "severity": f["severity"],
                "effect_size": f.get("effect_size"),
                "similarity": f.get("similarity"),
                "ks_statistic": m.get("ks_statistic"),
                "ks_pvalue": m.get("ks_pvalue"),
                "wasserstein": m.get("wasserstein"),
                "wasserstein_normalized": m.get("wasserstein_normalized"),
                "jsd": m.get("jsd"),
                "tvd": m.get("tvd"),
                "chi2_statistic": m.get("chi2_statistic"),
                "chi2_pvalue": m.get("chi2_pvalue"),
                "mean_real": m.get("mean_real"),
                "mean_synthetic": m.get("mean_synthetic"),
                "std_real": m.get("std_real"),
                "std_synthetic": m.get("std_synthetic"),
                "category_coverage": m.get("category_coverage"),
                "missing_rate_real": f.get("missing_rate_real"),
                "missing_rate_synthetic": f.get("missing_rate_synthetic"),
                "explanation": f.get("explanation"),
                "warnings": "; ".join(f.get("warnings") or []),
            }
        )
    return rows


def coverage_rows(results: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "id": g.get("id"),
            "type": g["type"],
            "direction": g["direction"],
            "severity": g["severity"],
            "features": " × ".join(g.get("features") or []),
            "description": g["description"],
            "real_count": g.get("real_count"),
            "real_pct": g.get("real_pct"),
            "synthetic_pct": g.get("synthetic_pct"),
            "ratio": g.get("ratio"),
            "impact": g.get("impact"),
        }
        for g in (results.get("coverage") or {}).get("gaps", [])
    ]


def ml_rows(results: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    ml = results.get("ml_utility") or {}
    for model in ml.get("models", []):
        for experiment, outcome in model["experiments"].items():
            metrics = outcome.get("metrics") or {}
            row = {
                "model": model["name"],
                "experiment": experiment,
                "label": outcome.get("label"),
                "status": outcome.get("status"),
                "n_train": outcome.get("n_train"),
                "n_test": outcome.get("n_test"),
                "train_score": (outcome.get("train_score") or {}).get("value"),
            }
            for key, value in metrics.items():
                if isinstance(value, (int, float, str)) or value is None:
                    row[key] = value
            rows.append(row)
    return rows


def privacy_rows(results: dict[str, Any]) -> list[dict[str, Any]]:
    p = results.get("privacy") or {}
    if not p:
        return []
    dcr = p.get("dcr") or {}
    rows = [
        {"metric": "risk_level", "value": p.get("risk_level")},
        {"metric": "exact_matches", "value": p.get("exact_matches")},
        {"metric": "exact_match_rate", "value": p.get("exact_match_rate")},
        {"metric": "synthetic_internal_duplicates", "value": p.get("synthetic_internal_duplicates")},
        {"metric": "suspicious_records", "value": p.get("suspicious_records")},
        {"metric": "dcr_share_below_baseline_p5_pct", "value": dcr.get("share_below_p5_pct")},
        {"metric": "dcr_median_ratio", "value": dcr.get("median_ratio")},
        {"metric": "baseline_source", "value": p.get("baseline_source")},
        {"metric": "membership_inference_auc", "value": (p.get("membership_inference") or {}).get("auc")},
    ]
    for side in ("synthetic", "baseline"):
        for key, value in (dcr.get(side) or {}).items():
            rows.append({"metric": f"dcr_{side}_{key}", "value": value})
    rows.append({"metric": "limitations", "value": " | ".join(p.get("limitations") or [])})
    return rows


def fairness_rows(results: dict[str, Any]) -> list[dict[str, Any]]:
    f = results.get("fairness") or {}
    rows = [{"section": "representation", **r} for r in f.get("representation", [])]
    perf = f.get("performance") or {}
    for experiment, data in (perf.get("experiments") or {}).items():
        rows += [{"section": f"performance_{experiment}", **g} for g in data.get("groups", [])]
    return rows


def export_csv(kind: str, analysis_name: str, results: dict[str, Any]) -> str:
    if kind == "summary":
        return _write(summary_rows(analysis_name, results), ["metric", "value"])
    if kind == "readiness":
        return _write(readiness_rows(results))
    if kind == "features":
        return _write(feature_rows(results))
    if kind == "coverage":
        return _write(coverage_rows(results))
    if kind == "ml":
        return _write(ml_rows(results))
    if kind == "privacy":
        return _write(privacy_rows(results), ["metric", "value"])
    if kind == "fairness":
        return _write(fairness_rows(results))
    raise ValidationFailedError(
        f"Unknown CSV export '{kind}'. Choose one of: {', '.join(CSV_KINDS)}.", code="unknown_export"
    )


def profile_csv(profile: dict[str, Any]) -> str:
    rows = []
    for c in profile.get("columns", []):
        numeric = c.get("numeric") or {}
        categorical = c.get("categorical") or {}
        rows.append(
            {
                "column": c["name"],
                "kind": c["kind"],
                "dtype": c["dtype"],
                "n_missing": c["n_missing"],
                "missing_pct": c["missing_pct"],
                "n_unique": c["n_unique"],
                "mean": numeric.get("mean"),
                "median": numeric.get("median"),
                "std": numeric.get("std"),
                "min": numeric.get("min"),
                "max": numeric.get("max"),
                "n_outliers": numeric.get("n_outliers"),
                "n_categories": categorical.get("n_categories"),
                "top_category": (categorical.get("top_categories") or [{}])[0].get("value") if categorical else None,
                "warnings": "; ".join(c.get("warnings") or []),
            }
        )
    return _write(rows)
