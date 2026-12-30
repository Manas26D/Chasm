"""Build the compact, aggregate-only fact sheet that explanations are generated from.

The fact sheet is the *only* input to the LLM. It contains computed metrics and labels, never
raw dataset records, so uploaded data is not sent to a third-party API.
"""

from __future__ import annotations

from typing import Any


def build_facts(results: dict[str, Any]) -> dict[str, Any]:
    overview = results.get("overview") or {}
    stats = results.get("statistics") or {}
    coverage = results.get("coverage") or {}
    ml = results.get("ml_utility") or {}
    privacy = results.get("privacy") or {}
    fairness = results.get("fairness") or {}
    module_status = results.get("module_status") or {}

    facts: dict[str, Any] = {
        "datasets": {
            "real_rows": overview.get("real_rows"),
            "synthetic_rows": overview.get("synthetic_rows"),
            "columns_analysed": overview.get("n_columns_analysed"),
            "target": overview.get("target"),
            "subgroup": overview.get("subgroup"),
        },
        "scores": results.get("scores") or {},
        "module_status": {k: v.get("status") for k, v in module_status.items()},
    }
    if stats:
        ranked = sorted(
            (f for f in stats.get("features", []) if f.get("effect_size") is not None),
            key=lambda f: f["effect_size"],
            reverse=True,
        )
        corr = stats.get("correlation") or {}
        facts["statistics"] = {
            "fidelity_score": stats.get("fidelity_score"),
            "features_with_material_gaps": stats.get("n_gaps"),
            "severity_counts": stats.get("severity_counts"),
            "largest_gaps": [
                {
                    "column": f["column"],
                    "kind": f["kind"],
                    "severity": f["severity"],
                    "effect_size": f["effect_size"],
                    "explanation": f["explanation"],
                }
                for f in ranked[:5]
            ],
            "correlation_mean_abs_difference": corr.get("mean_abs_difference"),
            "most_changed_correlation": corr.get("top_pairs", [None])[0] if corr.get("top_pairs") else None,
        }
    if coverage:
        facts["coverage"] = {
            "coverage_score": coverage.get("coverage_score"),
            "material_gaps": coverage.get("n_gaps"),
            "top_gaps": [
                {
                    "description": g["description"],
                    "real_pct": g["real_pct"],
                    "synthetic_pct": g["synthetic_pct"],
                    "severity": g["severity"],
                    "type": g["type"],
                }
                for g in coverage.get("gaps", [])
                if g.get("direction") == "under"
            ][:6],
            "minority_class": coverage.get("minority_class"),
            "anomaly_interpretation": (coverage.get("anomalies") or {}).get("interpretation"),
        }
    if ml:
        facts["ml_utility"] = {
            "status": ml.get("status"),
            "reason": ml.get("reason"),
            "task_type": ml.get("task_type"),
            "target": ml.get("target"),
            "utility_score": ml.get("utility_score"),
            "primary_metric": (ml.get("models") or [{}])[0].get("primary_metric") if ml.get("models") else None,
            "models": [
                {
                    "name": m["name"],
                    "trtr": m["primary_values"].get("trtr"),
                    "tstr": m["primary_values"].get("tstr"),
                    "combined": m["primary_values"].get("combined"),
                    "tstr_relative": m.get("tstr_relative"),
                }
                for m in ml.get("models", [])
            ],
        }
    if privacy:
        facts["privacy"] = {
            "status": privacy.get("status"),
            "risk_level": privacy.get("risk_level"),
            "reasons": privacy.get("risk_reasons"),
            "exact_matches": privacy.get("exact_matches"),
            "share_below_baseline_p5_pct": (privacy.get("dcr") or {}).get("share_below_p5_pct"),
            "median_dcr_ratio": (privacy.get("dcr") or {}).get("median_ratio"),
            "membership_inference_auc": (privacy.get("membership_inference") or {}).get("auc"),
            "note": "Heuristic similarity checks only; no formal privacy guarantee.",
        }
    if fairness:
        facts["fairness"] = {
            "subgroup": fairness.get("subgroup_column"),
            "findings": (fairness.get("findings") or [])[:6],
            "representation": [
                {
                    "group": r["group"],
                    "real_pct": r["real_pct"],
                    "synthetic_pct": r["synthetic_pct"],
                    "status": r["status"],
                }
                for r in (fairness.get("representation") or [])[:10]
            ],
            "note": "Diagnostic only; not a compliance assessment.",
        }
    facts["recommendations"] = [
        {"title": r["title"], "severity": r["severity"], "evidence": r["evidence"], "action": r["action"]}
        for r in (results.get("recommendations") or [])[:8]
    ]
    return facts
