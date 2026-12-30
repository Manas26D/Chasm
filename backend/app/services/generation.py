"""Synthetic data generation with SDV and the iterative generate → evaluate → adjust workflow.

Isolation: the real dataset is split into a *train* portion (used to fit the generator) and a
*holdout* portion that the generator never sees. Generated data is then evaluated with the
holdout as the ML test set, privacy baseline and membership-inference non-member set.
A new version in the same lineage reuses its parent's split so versions are comparable.

SDV is optional: if it is not installed, the API reports generation as unavailable.
"""

from __future__ import annotations

import importlib.util
import logging
import time
import warnings
from datetime import UTC, datetime
from typing import Any, Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sklearn.model_selection import train_test_split
from sqlalchemy import select
from sqlalchemy.orm import Session
from sqlalchemy.orm.exc import StaleDataError

from app.core.config import get_settings
from app.core.database import session_scope
from app.core.errors import ChasmError, DependencyUnavailableError, NotFoundError, ValidationFailedError
from app.models.orm import Analysis, Dataset, GenerationJob, new_id
from app.schemas.analyses import AnalysisCreate, ModelKey
from app.services import analysis_runner, jobs
from app.services.datasets import get_dataset, load_dataset_frame, register_frame

logger = logging.getLogger("chasm.generation")

GeneratorKey = Literal["gaussian_copula", "ctgan", "tvae", "copulagan"]
DISTRIBUTIONS = ("norm", "beta", "truncnorm", "uniform", "gamma", "gaussian_kde")

GENERATORS: dict[str, dict[str, Any]] = {
    "gaussian_copula": {
        "label": "Gaussian Copula",
        "kind": "statistical",
        "description": "Fast. Models each column's marginal distribution and their correlations via a Gaussian copula.",
        "params": {
            "default_distribution": {"type": "choice", "choices": list(DISTRIBUTIONS), "default": "beta"},
            "enforce_min_max_values": {"type": "bool", "default": True},
        },
    },
    "ctgan": {
        "label": "CTGAN",
        "kind": "deep learning",
        "description": "Conditional GAN for tabular data. Handles multi-modal and imbalanced columns; slower to train.",
        "params": {
            "epochs": {"type": "int", "min": 1, "default": 100},
            "batch_size": {"type": "int", "min": 20, "max": 5000, "default": 500, "multiple_of": 10},
            "generator_lr": {"type": "float", "min": 1e-5, "max": 1e-2, "default": 2e-4},
            "discriminator_lr": {"type": "float", "min": 1e-5, "max": 1e-2, "default": 2e-4},
            "embedding_dim": {"type": "int", "min": 8, "max": 512, "default": 128},
            "enforce_min_max_values": {"type": "bool", "default": True},
        },
    },
    "tvae": {
        "label": "TVAE",
        "kind": "deep learning",
        "description": "Variational autoencoder for tabular data. Often strong on continuous columns.",
        "params": {
            "epochs": {"type": "int", "min": 1, "default": 100},
            "batch_size": {"type": "int", "min": 20, "max": 5000, "default": 500, "multiple_of": 10},
            "embedding_dim": {"type": "int", "min": 8, "max": 512, "default": 128},
            "l2scale": {"type": "float", "min": 0.0, "max": 1e-2, "default": 1e-5},
            "enforce_min_max_values": {"type": "bool", "default": True},
        },
    },
    "copulagan": {
        "label": "CopulaGAN",
        "kind": "hybrid",
        "description": "CTGAN variant that first transforms columns with Gaussian-copula marginals.",
        "params": {
            "epochs": {"type": "int", "min": 1, "default": 100},
            "batch_size": {"type": "int", "min": 20, "max": 5000, "default": 500, "multiple_of": 10},
            "default_distribution": {"type": "choice", "choices": list(DISTRIBUTIONS), "default": "beta"},
            "enforce_min_max_values": {"type": "bool", "default": True},
        },
    },
}


class GenerationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    real_dataset_id: str = Field(min_length=1, max_length=32)
    generator: GeneratorKey
    params: dict[str, Any] = Field(default_factory=dict)
    num_rows: int | None = Field(default=None, ge=10)
    holdout_fraction: float = Field(default=0.2, ge=0.1, le=0.5)
    target_column: str | None = None
    subgroup_column: str | None = None
    models: list[ModelKey] = Field(default_factory=lambda: ["linear", "random_forest"], min_length=1)
    random_state: int = Field(default=42, ge=0, le=2**31 - 1)
    parent_job_id: str | None = Field(default=None, max_length=32)
    auto_evaluate: bool = True

    @model_validator(mode="after")
    def _validate_params(self) -> GenerationRequest:
        self.params = validate_params(self.generator, self.params)
        return self


def validate_params(generator: str, params: dict[str, Any]) -> dict[str, Any]:
    spec = GENERATORS[generator]["params"]
    unknown = sorted(set(params) - set(spec))
    if unknown:
        raise ValueError(f"Unsupported parameter(s) for {generator}: {', '.join(unknown)}")
    settings = get_settings()
    cleaned: dict[str, Any] = {}
    for name, rule in spec.items():
        value = params.get(name, rule["default"])
        if rule["type"] == "bool":
            if not isinstance(value, bool):
                raise ValueError(f"{name} must be true or false")
        elif rule["type"] == "choice":
            if value not in rule["choices"]:
                raise ValueError(f"{name} must be one of {', '.join(rule['choices'])}")
        else:
            caster = int if rule["type"] == "int" else float
            try:
                value = caster(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"{name} must be a number") from exc
            maximum = settings.generation_max_epochs if name == "epochs" else rule.get("max")
            if value < rule["min"] or (maximum is not None and value > maximum):
                raise ValueError(f"{name} must be between {rule['min']} and {maximum}")
            if rule.get("multiple_of") and value % rule["multiple_of"]:
                raise ValueError(f"{name} must be a multiple of {rule['multiple_of']}")
        cleaned[name] = value
    # CTGAN/CopulaGAN require batch_size divisible by pac (10); enforced via multiple_of above.
    return cleaned


def sdv_available() -> bool:
    return importlib.util.find_spec("sdv") is not None


def sdv_version() -> str | None:
    if not sdv_available():
        return None
    from importlib.metadata import version

    return version("sdv")


# --- SDV adapter (handles the SDV 1.x DataFrame API and the 2.x dict API) -------------------

_TABLE = "data"


def _build_synthesizer(generator: str, params: dict[str, Any], frame: pd.DataFrame) -> Any:
    from sdv import single_table
    from sdv.metadata import Metadata

    metadata = Metadata.detect_from_dataframes({_TABLE: frame})
    classes = {
        "gaussian_copula": single_table.GaussianCopulaSynthesizer,
        "ctgan": single_table.CTGANSynthesizer,
        "tvae": single_table.TVAESynthesizer,
        "copulagan": single_table.CopulaGANSynthesizer,
    }
    kwargs = dict(params)
    if generator in ("ctgan", "tvae", "copulagan"):
        kwargs["enable_gpu"] = False
    return classes[generator](metadata, **kwargs)


def _fit(synthesizer: Any, frame: pd.DataFrame) -> None:
    from sdv.errors import InvalidDataTypeError

    try:
        synthesizer.fit({_TABLE: frame})
    except InvalidDataTypeError:
        synthesizer.fit(frame)


def _sample(synthesizer: Any, n_rows: int) -> pd.DataFrame:
    output = synthesizer.sample(num_rows=n_rows)
    if isinstance(output, dict):
        output = output.get(_TABLE, next(iter(output.values())))
    return output


# --- Job lifecycle ----------------------------------------------------------------------------


def get_job(session: Session, job_id: str) -> GenerationJob:
    job = session.get(GenerationJob, job_id)
    if job is None:
        raise NotFoundError(f"Generation job '{job_id}' was not found.", code="generation_job_not_found")
    return job


def list_jobs(session: Session, real_dataset_id: str | None = None) -> list[GenerationJob]:
    query = select(GenerationJob).order_by(GenerationJob.created_at.desc()).limit(200)
    if real_dataset_id:
        query = query.where(GenerationJob.real_dataset_id == real_dataset_id)
    return list(session.scalars(query))


def create_job(session: Session, request: GenerationRequest) -> GenerationJob:
    if not sdv_available():
        raise DependencyUnavailableError(
            "Synthetic generation requires SDV. Install backend/requirements-generation.txt to enable it.",
            code="sdv_not_installed",
        )
    real = get_dataset(session, request.real_dataset_id)
    if real.role != "real":
        raise ValidationFailedError("Generation must start from a real dataset.", code="wrong_role")
    if real.source == "split":
        raise ValidationFailedError("Choose the original real dataset, not a train/holdout split.", code="wrong_role")
    settings = get_settings()
    if request.num_rows and request.num_rows > settings.generation_max_rows:
        raise ValidationFailedError(
            f"num_rows exceeds the configured limit of {settings.generation_max_rows:,}.", code="too_many_rows"
        )
    columns = {c["name"] for c in (real.profile or {}).get("columns", [])}
    for label, column in (("target", request.target_column), ("subgroup", request.subgroup_column)):
        if column and column not in columns:
            raise ValidationFailedError(f"The {label} column '{column}' does not exist.", code=f"invalid_{label}")

    lineage_id, version, parent = new_id(), 1, None
    if request.parent_job_id:
        parent = get_job(session, request.parent_job_id)
        if parent.real_dataset_id != real.id:
            raise ValidationFailedError("The parent job belongs to a different real dataset.", code="invalid_parent")
        lineage_id = parent.lineage_id
        version = 1 + max(
            j.version for j in session.scalars(select(GenerationJob).where(GenerationJob.lineage_id == lineage_id))
        )
    job = GenerationJob(
        real_dataset_id=real.id,
        generator=request.generator,
        params=request.model_dump(mode="json"),
        parent_job_id=parent.id if parent else None,
        lineage_id=lineage_id,
        version=version,
        status="pending",
        stage="Queued",
        train_dataset_id=parent.train_dataset_id if parent else None,
        holdout_dataset_id=parent.holdout_dataset_id if parent else None,
    )
    session.add(job)
    session.flush()
    return job


def enqueue(job_id: str) -> None:
    jobs.submit(execute_job, job_id)


def _update(job_id: str, **values: Any) -> None:
    """Write job fields. A row deleted meanwhile (its dataset was deleted) discards the write."""
    try:
        with session_scope() as session:
            job = session.get(GenerationJob, job_id)
            if job is not None:
                for key, value in values.items():
                    setattr(job, key, value)
    except StaleDataError:
        logger.info("Discarded an update for deleted job %s", job_id)


def _make_split(session: Session, real: Dataset, frame: pd.DataFrame, request: GenerationRequest) -> tuple[str, str]:
    stratify = None
    if request.target_column:
        counts = frame[request.target_column].value_counts(dropna=False)
        if 2 <= len(counts) <= 50 and counts.min() >= 2:
            stratify = frame[request.target_column].astype(str)
    train, holdout = train_test_split(
        frame, test_size=request.holdout_fraction, random_state=request.random_state, stratify=stratify
    )
    note = f"Split of '{real.name}' (seed {request.random_state}, holdout {request.holdout_fraction:.0%})."
    train_ds = register_frame(
        session,
        train.reset_index(drop=True),
        name=f"{real.name} · train",
        role="real",
        source="split",
        parent_dataset_id=real.id,
        description=note + " Used to fit generators.",
    )
    holdout_ds = register_frame(
        session,
        holdout.reset_index(drop=True),
        name=f"{real.name} · holdout",
        role="real",
        source="split",
        parent_dataset_id=real.id,
        description=note + " Never shown to generators; used for evaluation only.",
    )
    return train_ds.id, holdout_ds.id


def execute_job(job_id: str) -> None:
    started = time.perf_counter()
    _update(job_id, status="running", stage="Preparing training split", progress=2.0)
    try:
        with session_scope() as session:
            job = get_job(session, job_id)
            request = GenerationRequest.model_validate(job.params)
            real = get_dataset(session, job.real_dataset_id)
            if job.train_dataset_id and job.holdout_dataset_id:
                train_ds = get_dataset(session, job.train_dataset_id)
            else:
                frame = load_dataset_frame(real)
                train_id, holdout_id = _make_split(session, real, frame, request)
                job.train_dataset_id, job.holdout_dataset_id = train_id, holdout_id
                train_ds = get_dataset(session, train_id)
            train_frame = load_dataset_frame(train_ds)
            real_name, real_id, holdout_id = real.name, real.id, job.holdout_dataset_id
            train_id, version, generator = train_ds.id, job.version, job.generator

        settings = get_settings()
        n_rows = min(request.num_rows or len(train_frame), settings.generation_max_rows)
        label = GENERATORS[generator]["label"]
        _update(job_id, stage=f"Training {label} on {len(train_frame):,} rows", progress=10.0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            np.random.seed(request.random_state)
            try:
                import torch

                torch.manual_seed(request.random_state)
            except ImportError:  # pragma: no cover - only GaussianCopula without torch
                pass
            synthesizer = _build_synthesizer(generator, request.params, train_frame)
            _fit(synthesizer, train_frame)
            _update(job_id, stage=f"Sampling {n_rows:,} rows", progress=60.0)
            synthetic = _sample(synthesizer, n_rows)
        synthetic = synthetic[[c for c in train_frame.columns if c in synthetic.columns]]

        with session_scope() as session:
            # The source dataset (and with it this job) may have been deleted while the model trained:
            # then stop here rather than register an orphaned output dataset.
            get_job(session, job_id)
            get_dataset(session, real_id)
            output = register_frame(
                session,
                synthetic,
                name=f"{real_name} · {label} v{version}",
                role="synthetic",
                source="generated",
                parent_dataset_id=real_id,
                description=f"Generated by {label} (SDV {sdv_version()}) from the train split, params "
                f"{request.params}.",
            )
            output_id = output.id
        _update(
            job_id,
            output_dataset_id=output_id,
            progress=70.0,
            stage="Evaluating generated data" if request.auto_evaluate else "Completed",
        )

        analysis_id = None
        if request.auto_evaluate:
            with session_scope() as session:
                analysis = analysis_runner.create_analysis(
                    session,
                    AnalysisCreate(
                        name=f"{label} v{version} evaluation",
                        real_dataset_id=train_id,
                        synthetic_dataset_id=output_id,
                        holdout_dataset_id=holdout_id,
                        target_column=request.target_column,
                        subgroup_column=request.subgroup_column,
                        models=request.models,
                        random_state=request.random_state,
                        run_membership_inference=True,
                        compute_shap=False,
                    ),
                )
                analysis_id = analysis.id
            _update(job_id, analysis_id=analysis_id)
            analysis_runner.execute_analysis(analysis_id)  # runs inside this worker thread

        _update(
            job_id,
            status="completed",
            stage="Completed",
            progress=100.0,
            completed_at=datetime.now(UTC),
            duration_seconds=round(time.perf_counter() - started, 2),
        )
        logger.info("Generation job %s completed in %.1fs", job_id, time.perf_counter() - started)
    except ChasmError as exc:
        _update(job_id, status="failed", stage="Failed", error=exc.message, completed_at=datetime.now(UTC))
    except Exception as exc:  # noqa: BLE001 - persisted as failed + logged with traceback
        logger.exception("Generation job %s crashed", job_id)
        _update(
            job_id,
            status="failed",
            stage="Failed",
            completed_at=datetime.now(UTC),
            error=f"Generation failed ({type(exc).__name__}: {str(exc)[:200]}).",
        )


# --- Iterative workflow: suggestions and version comparison -------------------------------------


def _analysis_results(session: Session, job: GenerationJob) -> dict[str, Any] | None:
    if not job.analysis_id:
        return None
    analysis = session.get(Analysis, job.analysis_id)
    return analysis.results if analysis and analysis.status == "completed" else None


def suggest_adjustments(session: Session, job: GenerationJob) -> list[dict[str, Any]]:
    """Next experiments to try, derived from the job's evaluation. Improvements are hypotheses until re-evaluated."""
    results = _analysis_results(session, job)
    if results is None:
        return []
    params = dict(job.params.get("params", {}))
    scores = results.get("scores") or {}
    stats = results.get("statistics") or {}
    coverage = results.get("coverage") or {}
    privacy = results.get("privacy") or {}
    suggestions: list[dict[str, Any]] = []
    epochs = params.get("epochs")
    max_epochs = get_settings().generation_max_epochs

    def add(generator: str, new_params: dict[str, Any], rationale: str) -> None:
        merged = validate_params(
            generator, {k: v for k, v in new_params.items() if k in GENERATORS[generator]["params"]}
        )
        suggestions.append(
            {"generator": generator, "params": merged, "rationale": rationale, "label": GENERATORS[generator]["label"]}
        )

    high_numeric = [
        f["column"]
        for f in stats.get("features", [])
        if f["severity"] in ("high", "medium") and f["kind"] != "categorical"
    ]
    corr_gap = (stats.get("correlation") or {}).get("mean_abs_difference") or 0
    combo_cov = (coverage.get("combinations") or {}).get("combination_coverage_pct")

    if job.generator == "gaussian_copula":
        current = params.get("default_distribution", "beta")
        if high_numeric:
            alt = "gaussian_kde" if current != "gaussian_kde" else "truncnorm"
            add(
                "gaussian_copula",
                {**params, "default_distribution": alt},
                f"Numerical gaps in {', '.join(high_numeric[:3])}: a more flexible marginal ('{alt}') may fit them.",
            )
        if combo_cov is not None and combo_cov < 90:
            add(
                "ctgan",
                {"epochs": min(300, max_epochs)},
                f"Only {combo_cov:.0f}% of supported feature combinations are covered; CTGAN models "
                "conditional/multi-modal structure that a copula may miss.",
            )
    else:
        if (
            (scores.get("fidelity") or 100) < 90
            and epochs
            and epochs < max_epochs
            and privacy.get("risk_level") != "high"
        ):
            add(
                job.generator,
                {**params, "epochs": min(epochs * 2, max_epochs)},
                f"Fidelity is {scores.get('fidelity'):.1f}/100; doubling training epochs to "
                f"{min(epochs * 2, max_epochs)} may improve the fit.",
            )
        if privacy.get("risk_level") == "high" and epochs:
            add(
                job.generator,
                {**params, "epochs": max(1, epochs // 2)},
                "Privacy risk is high, which can indicate over-fitting; fewer epochs reduce memorisation.",
            )
        if corr_gap >= 0.1:
            add(
                "gaussian_copula",
                {"default_distribution": "beta"},
                f"Mean correlation difference is {corr_gap:.2f}; Gaussian Copula preserves pairwise correlations "
                "explicitly and is a fast baseline to compare against.",
            )
        if job.generator != "tvae":
            add(
                "tvae",
                {"epochs": min(epochs or 100, max_epochs)},
                "TVAE is a useful alternative when GAN training is unstable.",
            )
    if not suggestions:
        add(
            "ctgan" if job.generator == "gaussian_copula" else "gaussian_copula",
            {} if job.generator != "gaussian_copula" else {"epochs": min(100, max_epochs)},
            "No dominant issue detected; compare against a different model family to confirm the result.",
        )
    return suggestions[:4]


def _score_delta(
    name: str, before: float | None, after: float | None, higher_is_better: bool = True, threshold: float = 1.0
) -> dict[str, Any]:
    if before is None or after is None:
        return {"metric": name, "before": before, "after": after, "delta": None, "verdict": "not comparable"}
    delta = after - before
    better = delta > threshold if higher_is_better else delta < -threshold
    worse = delta < -threshold if higher_is_better else delta > threshold
    return {
        "metric": name,
        "before": before,
        "after": after,
        "delta": round(delta, 4),
        "verdict": "improved" if better else "regressed" if worse else "unchanged",
    }


def compare_jobs(session: Session, job: GenerationJob, other: GenerationJob) -> dict[str, Any]:
    new, old = _analysis_results(session, job), _analysis_results(session, other)
    if new is None or old is None:
        raise ValidationFailedError(
            "Both versions need a completed evaluation to be compared.", code="evaluation_missing"
        )
    risk_rank = {"low": 0, "medium": 1, "high": 2}
    s_new, s_old = new.get("scores") or {}, old.get("scores") or {}
    metrics = [
        _score_delta("fidelity", s_old.get("fidelity"), s_new.get("fidelity")),
        _score_delta("coverage", s_old.get("coverage"), s_new.get("coverage")),
        _score_delta("utility", s_old.get("utility"), s_new.get("utility")),
        _score_delta(
            "coverage_gaps",
            s_old.get("coverage_gaps"),
            s_new.get("coverage_gaps"),
            higher_is_better=False,
            threshold=0.5,
        ),
        _score_delta(
            "privacy_risk",
            risk_rank.get(s_old.get("privacy_risk") or "", None),
            risk_rank.get(s_new.get("privacy_risk") or "", None),
            higher_is_better=False,
            threshold=0.5,
        ),
    ]
    old_features = {f["column"]: f for f in (old.get("statistics") or {}).get("features", [])}
    features = []
    for f in (new.get("statistics") or {}).get("features", []):
        prev = old_features.get(f["column"])
        if prev and f.get("similarity") is not None and prev.get("similarity") is not None:
            features.append(
                {
                    **_score_delta(f["column"], prev["similarity"], f["similarity"], threshold=0.02),
                    "severity_before": prev["severity"],
                    "severity_after": f["severity"],
                }
            )
    improved = [m["metric"] for m in metrics if m["verdict"] == "improved"]
    regressed = [m["metric"] for m in metrics if m["verdict"] == "regressed"]
    return {
        "job_id": job.id,
        "other_job_id": other.id,
        "version": job.version,
        "other_version": other.version,
        "metrics": metrics,
        "features": features,
        "confirmed_improvements": improved,
        "regressions": regressed,
        "note": "Verdicts compare measured evaluations on the same holdout split; single runs vary with the random "
        "seed, so treat small differences with caution.",
    }
