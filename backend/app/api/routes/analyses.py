"""Analysis endpoints: create/run, status, results, insights, reports, delete."""

from __future__ import annotations

import re
from typing import Annotated, Any, Literal

from fastapi import APIRouter, Depends, Query, status
from fastapi.responses import Response
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.errors import ConflictError, NotFoundError
from app.schemas.analyses import AnalysisCreate, AnalysisDetail, AnalysisSummary
from app.services import analysis_runner
from app.services.explanations.service import generate_insights
from app.services.readiness import assess_readiness
from app.services.reports.csv_export import CSV_KINDS, export_csv
from app.services.reports.pdf import build_pdf

router = APIRouter(prefix="/api/analyses", tags=["analyses"])
DB = Annotated[Session, Depends(get_db)]


class InsightsRequest(BaseModel):
    use_llm: bool = True


@router.post(
    "",
    response_model=AnalysisSummary,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Create an analysis and start it in the background",
)
def create_analysis(db: DB, request: AnalysisCreate) -> AnalysisSummary:
    analysis = analysis_runner.create_analysis(db, request)
    db.commit()  # the worker thread must see the row
    analysis_id = analysis.id
    analysis_runner.enqueue(analysis_id)
    db.expire_all()  # re-read: the job may have progressed, or been deleted with its dataset
    return AnalysisSummary.model_validate(analysis_runner.get_analysis(db, analysis_id))


@router.get("", response_model=list[AnalysisSummary], summary="List analyses (newest first)")
def list_analyses(
    db: DB,
    status_filter: Annotated[str | None, Query(alias="status")] = None,
    limit: Annotated[int, Query(ge=1, le=500)] = 100,
) -> list[AnalysisSummary]:
    return [AnalysisSummary.model_validate(a) for a in analysis_runner.list_analyses(db, status_filter, limit)]


@router.get("/{analysis_id}", response_model=AnalysisDetail, summary="Analysis status, configuration and results")
def get_analysis(db: DB, analysis_id: str) -> AnalysisDetail:
    return AnalysisDetail.model_validate(analysis_runner.get_analysis(db, analysis_id))


@router.get("/{analysis_id}/status", response_model=AnalysisSummary, summary="Lightweight status for polling")
def get_status(db: DB, analysis_id: str) -> AnalysisSummary:
    return AnalysisSummary.model_validate(analysis_runner.get_analysis(db, analysis_id))


@router.post("/{analysis_id}/insights", summary="Generate AI (or deterministic fallback) explanations")
def create_insights(db: DB, analysis_id: str, request: InsightsRequest | None = None) -> dict[str, Any]:
    analysis = analysis_runner.get_analysis(db, analysis_id)
    results = analysis_runner.results_or_error(analysis)
    insights = generate_insights(results, use_llm=(request or InsightsRequest()).use_llm)
    analysis.insights = insights
    db.commit()
    return insights


@router.get("/{analysis_id}/insights", summary="Stored explanations")
def get_insights(db: DB, analysis_id: str) -> dict[str, Any]:
    analysis = analysis_runner.get_analysis(db, analysis_id)
    if not analysis.insights:
        raise NotFoundError("No explanations have been generated for this analysis yet.", code="insights_not_found")
    return analysis.insights


@router.get("/{analysis_id}/readiness", summary="Fitness-for-purpose verdicts derived from the computed metrics")
def get_readiness(db: DB, analysis_id: str) -> dict[str, Any]:
    analysis = analysis_runner.get_analysis(db, analysis_id)
    return assess_readiness(analysis_runner.results_or_error(analysis))


@router.get("/{analysis_id}/report", summary="Download the PDF report or a CSV metric export")
def get_report(
    db: DB,
    analysis_id: str,
    format: Literal["pdf", "csv"] = "pdf",
    kind: Annotated[str, Query(description=f"CSV export: {', '.join(CSV_KINDS)}")] = "summary",
) -> Response:
    analysis = analysis_runner.get_analysis(db, analysis_id)
    results = analysis_runner.results_or_error(analysis)
    base = re.sub(r"[^A-Za-z0-9]+", "_", analysis.name).strip("_")[:80] or "analysis"
    if format == "pdf":
        content = build_pdf({"name": analysis.name, "id": analysis.id}, results, analysis.insights)
        return Response(
            content,
            media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="chasm_report_{base}.pdf"'},
        )
    csv_text = export_csv(kind, analysis.name, results)
    return Response(
        csv_text,
        media_type="text/csv",
        headers={"Content-Disposition": f'attachment; filename="chasm_{kind}_{base}.csv"'},
    )


@router.delete("/{analysis_id}", status_code=status.HTTP_204_NO_CONTENT, summary="Delete an analysis")
def delete_analysis(db: DB, analysis_id: str) -> Response:
    analysis = analysis_runner.get_analysis(db, analysis_id)
    if analysis.status in ("pending", "running"):
        raise ConflictError(
            "The analysis is still running; wait for it to finish before deleting it.", code="analysis_running"
        )
    db.delete(analysis)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)
