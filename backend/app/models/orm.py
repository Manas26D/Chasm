"""ORM models for application state: datasets, analyses and generation jobs.

Dataset *contents* live on disk (normalised CSV files); the database stores metadata,
cached profiles and computed analysis results (aggregates only, never raw records).
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import JSON, DateTime, Float, ForeignKey, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base


def new_id() -> str:
    return uuid.uuid4().hex


def utcnow() -> datetime:
    return datetime.now(UTC)


class Dataset(Base):
    __tablename__ = "datasets"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    name: Mapped[str] = mapped_column(String(255))
    original_filename: Mapped[str] = mapped_column(String(255))
    # "real" or "synthetic"
    role: Mapped[str] = mapped_column(String(16), index=True)
    # "upload", "sample", "generated", "split"
    source: Mapped[str] = mapped_column(String(16), default="upload")
    file_path: Mapped[str] = mapped_column(String(1024))
    n_rows: Mapped[int] = mapped_column(Integer)
    n_columns: Mapped[int] = mapped_column(Integer)
    size_bytes: Mapped[int] = mapped_column(Integer)
    delimiter: Mapped[str] = mapped_column(String(4), default=",")
    encoding: Mapped[str] = mapped_column(String(32), default="utf-8")
    # Free-form notes, e.g. "train split of <dataset>" or the sample-data licence.
    description: Mapped[str] = mapped_column(Text, default="")
    parent_dataset_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    profile: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Analysis(Base):
    __tablename__ = "analyses"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    name: Mapped[str] = mapped_column(String(255))
    real_dataset_id: Mapped[str] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"), index=True)
    synthetic_dataset_id: Mapped[str] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"), index=True)
    holdout_dataset_id: Mapped[str | None] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"), nullable=True)
    config: Mapped[dict[str, Any]] = mapped_column(JSON)
    # pending | running | completed | failed
    status: Mapped[str] = mapped_column(String(16), default="pending", index=True)
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    stage: Mapped[str] = mapped_column(String(255), default="Queued")
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    results: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    insights: Mapped[dict[str, Any] | None] = mapped_column(JSON, nullable=True)
    # Denormalised headline scores for the dashboard.
    fidelity_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    coverage_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    utility_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    privacy_risk: Mapped[str | None] = mapped_column(String(16), nullable=True)
    gap_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class GenerationJob(Base):
    __tablename__ = "generation_jobs"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=new_id)
    real_dataset_id: Mapped[str] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"), index=True)
    generator: Mapped[str] = mapped_column(String(32))
    params: Mapped[dict[str, Any]] = mapped_column(JSON)
    # Iterative workflow: a job can be a new version of a previous job.
    parent_job_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    lineage_id: Mapped[str] = mapped_column(String(32), index=True)
    version: Mapped[int] = mapped_column(Integer, default=1)
    status: Mapped[str] = mapped_column(String(16), default="pending", index=True)
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    stage: Mapped[str] = mapped_column(String(255), default="Queued")
    error: Mapped[str | None] = mapped_column(Text, nullable=True)
    train_dataset_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    holdout_dataset_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    output_dataset_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    analysis_id: Mapped[str | None] = mapped_column(String(32), nullable=True)
    duration_seconds: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, index=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
