"""Dashboard aggregates, computed from stored analysis results only (no demo numbers)."""

from __future__ import annotations

from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models.orm import Analysis, Dataset, GenerationJob
from app.services.readiness import assess_readiness
from app.utils.serialization import clean_float


def _summary(analysis: Analysis, names: dict[str, str]) -> dict[str, Any]:
    return {
        "id": analysis.id,
        "name": analysis.name,
        "status": analysis.status,
        "progress": analysis.progress,
        "real_dataset": names.get(analysis.real_dataset_id),
        "synthetic_dataset": names.get(analysis.synthetic_dataset_id),
        "fidelity_score": analysis.fidelity_score,
        "coverage_score": analysis.coverage_score,
        "utility_score": analysis.utility_score,
        "privacy_risk": analysis.privacy_risk,
        "gap_count": analysis.gap_count,
        "created_at": analysis.created_at.isoformat(),
        "completed_at": analysis.completed_at.isoformat() if analysis.completed_at else None,
    }


def _readiness_brief(results: dict[str, Any]) -> dict[str, Any]:
    assessment = assess_readiness(results)
    return {
        "headline": assessment["headline"],
        "use_cases": [
            {"id": u["id"], "title": u["title"], "verdict": u["verdict"], "verdict_label": u["verdict_label"]}
            for u in assessment["use_cases"]
        ],
    }


def dashboard_summary(session: Session) -> dict[str, Any]:
    datasets = list(session.scalars(select(Dataset)))
    names = {d.id: d.name for d in datasets}
    analyses = list(session.scalars(select(Analysis).order_by(Analysis.created_at.desc())))
    completed = [a for a in analyses if a.status == "completed"]

    def mean(values: list[float | None]) -> float | None:
        present = [v for v in values if v is not None]
        return clean_float(sum(present) / len(present), 2) if present else None

    risk_counts = {"low": 0, "medium": 0, "high": 0}
    for analysis in completed:
        if analysis.privacy_risk in risk_counts:
            risk_counts[analysis.privacy_risk] += 1

    latest = completed[0] if completed else None
    feature_quality: list[dict[str, Any]] = []
    if latest and latest.results:
        for feature in (latest.results.get("statistics") or {}).get("features", []):
            feature_quality.append(
                {
                    "column": feature["column"],
                    "kind": feature["kind"],
                    "similarity": feature.get("similarity"),
                    "severity": feature["severity"],
                }
            )

    recommendations: list[dict[str, Any]] = []
    for analysis in completed[:3]:
        for rec in ((analysis.results or {}).get("recommendations") or [])[:3]:
            recommendations.append({**rec, "analysis_id": analysis.id, "analysis_name": analysis.name})

    n_generation = session.scalar(select(func.count()).select_from(GenerationJob)) or 0
    return {
        "totals": {
            "datasets": len(datasets),
            "real_datasets": sum(1 for d in datasets if d.role == "real"),
            "synthetic_datasets": sum(1 for d in datasets if d.role == "synthetic"),
            "analyses": len(analyses),
            "completed_analyses": len(completed),
            "running_analyses": sum(1 for a in analyses if a.status in ("pending", "running")),
            "failed_analyses": sum(1 for a in analyses if a.status == "failed"),
            "generation_jobs": int(n_generation),
        },
        "averages": {
            "fidelity": mean([a.fidelity_score for a in completed]),
            "coverage": mean([a.coverage_score for a in completed]),
            "utility": mean([a.utility_score for a in completed]),
        },
        "coverage_gaps": {
            "latest": latest.gap_count if latest else None,
            "total": sum(a.gap_count or 0 for a in completed),
        },
        "privacy": {"latest": latest.privacy_risk if latest else None, "counts": risk_counts},
        "latest_analysis": _summary(latest, names) if latest else None,
        "latest_readiness": _readiness_brief(latest.results) if latest and latest.results else None,
        "recent_analyses": [_summary(a, names) for a in analyses[:8]],
        "comparison": [_summary(a, names) for a in completed[:10]],
        "feature_quality": feature_quality,
        "recent_recommendations": recommendations[:6],
        "uses_sample_data": any(d.source == "sample" for d in datasets),
    }
