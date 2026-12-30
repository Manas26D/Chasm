"""Request/response schemas for datasets."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

DatasetRole = Literal["real", "synthetic"]


class DatasetOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    original_filename: str
    role: DatasetRole
    source: str
    n_rows: int
    n_columns: int
    size_bytes: int
    description: str
    parent_dataset_id: str | None
    created_at: datetime


class UploadResponse(BaseModel):
    dataset: DatasetOut
    warnings: list[str]


class DatasetProfileOut(BaseModel):
    dataset: DatasetOut
    profile: dict[str, Any]


class DatasetPreview(BaseModel):
    columns: list[str]
    rows: list[list[Any]]
    total_rows: int


class SchemaMatchRequest(BaseModel):
    real_dataset_id: str = Field(min_length=1, max_length=32)
    synthetic_dataset_id: str = Field(min_length=1, max_length=32)


class DeleteResponse(BaseModel):
    deleted_dataset_ids: list[str]
    deleted_analysis_ids: list[str]
    deleted_generation_job_ids: list[str]
