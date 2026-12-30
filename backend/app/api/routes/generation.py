"""Synthetic generation endpoints (SDV) and the iterative improvement workflow."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, status
from pydantic import BaseModel, ConfigDict
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.database import get_db
from app.core.errors import ValidationFailedError
from app.services import generation as gen

router = APIRouter(prefix="/api/generation", tags=["generation"])
DB = Annotated[Session, Depends(get_db)]


class GenerationJobOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    real_dataset_id: str
    generator: str
    params: dict[str, Any]
    parent_job_id: str | None
    lineage_id: str
    version: int
    status: str
    progress: float
    stage: str
    error: str | None
    train_dataset_id: str | None
    holdout_dataset_id: str | None
    output_dataset_id: str | None
    analysis_id: str | None
    duration_seconds: float | None
    created_at: datetime
    completed_at: datetime | None


@router.get("/generators", summary="Available generators, their parameters and resource limits")
def list_generators() -> dict[str, Any]:
    settings = get_settings()
    return {
        "available": gen.sdv_available(),
        "sdv_version": gen.sdv_version(),
        "install_hint": None if gen.sdv_available() else "pip install -r backend/requirements-generation.txt",
        "limits": {"max_rows": settings.generation_max_rows, "max_epochs": settings.generation_max_epochs},
        "generators": [{"key": key, **spec} for key, spec in gen.GENERATORS.items()],
    }


@router.post(
    "/jobs",
    response_model=GenerationJobOut,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Start a generation job (optionally a new version of an earlier job)",
)
def create_job(db: DB, request: gen.GenerationRequest) -> GenerationJobOut:
    job = gen.create_job(db, request)
    db.commit()
    job_id = job.id
    gen.enqueue(job_id)
    db.expire_all()  # re-read: the job may have progressed, or been deleted with its dataset
    return GenerationJobOut.model_validate(gen.get_job(db, job_id))


@router.get("/jobs", response_model=list[GenerationJobOut], summary="List generation jobs")
def list_jobs(db: DB, real_dataset_id: str | None = None) -> list[GenerationJobOut]:
    return [GenerationJobOut.model_validate(j) for j in gen.list_jobs(db, real_dataset_id)]


@router.get("/jobs/{job_id}", response_model=GenerationJobOut, summary="Generation job status")
def get_job(db: DB, job_id: str) -> GenerationJobOut:
    return GenerationJobOut.model_validate(gen.get_job(db, job_id))


@router.get("/jobs/{job_id}/suggestions", summary="Suggested next generator / parameter experiments")
def suggestions(db: DB, job_id: str) -> dict[str, Any]:
    job = gen.get_job(db, job_id)
    if job.status != "completed":
        raise ValidationFailedError(
            "Suggestions are available once the job and its evaluation have completed.", code="job_not_completed"
        )
    return {
        "job_id": job.id,
        "suggestions": gen.suggest_adjustments(db, job),
        "note": "Suggestions are hypotheses. Generate a new version and compare to confirm any improvement.",
    }


@router.get("/jobs/{job_id}/compare", summary="Compare a version with another (default: its parent)")
def compare(db: DB, job_id: str, other_job_id: str | None = None) -> dict[str, Any]:
    job = gen.get_job(db, job_id)
    other_id = other_job_id or job.parent_job_id
    if not other_id:
        raise ValidationFailedError("This is the first version; pass other_job_id to compare.", code="no_parent")
    return gen.compare_jobs(db, job, gen.get_job(db, other_id))
