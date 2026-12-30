"""Request/response schemas for analyses."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

ModelKey = Literal["linear", "random_forest", "xgboost", "lightgbm"]
AnalysisStatus = Literal["pending", "running", "completed", "failed"]


class ModuleToggles(BaseModel):
    statistics: bool = True
    coverage: bool = True
    ml_utility: bool = True
    privacy: bool = True
    fairness: bool = True


class AnalysisCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str | None = Field(default=None, max_length=120)
    real_dataset_id: str = Field(min_length=1, max_length=32)
    synthetic_dataset_id: str = Field(min_length=1, max_length=32)
    holdout_dataset_id: str | None = Field(
        default=None,
        max_length=32,
        description="Optional real rows never seen by the generator; used as the ML test set and privacy baseline.",
    )
    column_mapping: dict[str, str] | None = Field(
        default=None, description="real column → synthetic column. Omit to use the suggested mapping."
    )
    excluded_columns: list[str] = Field(default_factory=list)
    column_types: dict[str, Literal["numerical", "categorical"]] = Field(
        default_factory=dict, description="Override the inferred kind of real columns."
    )
    normalize_categories: bool = Field(default=False, description="Case-fold and trim category labels.")
    target_column: str | None = None
    task_type: Literal["auto", "classification", "regression"] = "auto"
    positive_class: str | None = None
    models: list[ModelKey] = Field(default_factory=lambda: ["linear", "random_forest", "xgboost"], min_length=1)
    test_size: float = Field(default=0.25, ge=0.1, le=0.5)
    random_state: int = Field(default=42, ge=0, le=2**31 - 1)
    subgroup_column: str | None = None
    modules: ModuleToggles = Field(default_factory=ModuleToggles)
    run_membership_inference: bool = False
    compute_shap: bool = True

    @model_validator(mode="after")
    def _check(self) -> AnalysisCreate:
        if self.real_dataset_id == self.synthetic_dataset_id:
            raise ValueError("The real and synthetic datasets must be different.")
        if self.subgroup_column and self.subgroup_column == self.target_column:
            raise ValueError("The subgroup column must differ from the target column.")
        self.models = list(dict.fromkeys(self.models))
        return self


class AnalysisSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: str
    name: str
    real_dataset_id: str
    synthetic_dataset_id: str
    holdout_dataset_id: str | None
    status: AnalysisStatus
    progress: float
    stage: str
    error: str | None
    fidelity_score: float | None
    coverage_score: float | None
    utility_score: float | None
    privacy_risk: str | None
    gap_count: int | None
    created_at: datetime
    started_at: datetime | None
    completed_at: datetime | None


class AnalysisDetail(AnalysisSummary):
    config: dict[str, Any]
    results: dict[str, Any] | None
    insights: dict[str, Any] | None
