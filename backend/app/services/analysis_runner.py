"""Analysis orchestration: create analyses, run all modules in the background, persist results."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any

import pandas as pd
from sqlalchemy import select
from sqlalchemy.orm import Session
from sqlalchemy.orm.exc import StaleDataError

from app.core.config import get_settings
from app.core.database import session_scope
from app.core.errors import ChasmError, NotFoundError, ValidationFailedError
from app.models.orm import Analysis, Dataset
from app.schemas.analyses import AnalysisCreate
from app.services import jobs
from app.services.coverage import run_coverage
from app.services.datasets import get_dataset, load_dataset_frame
from app.services.fairness import run_fairness
from app.services.ml_utility import run_ml_utility
from app.services.privacy import run_privacy
from app.services.recommendations import build_recommendations
from app.services.schema_matching import resolve_mapping
from app.services.statistics import run_statistics
from app.utils.columns import infer_kind, prepare_frame
from app.utils.serialization import to_jsonable

logger = logging.getLogger("chasm.analysis")

# (start, end) progress fraction for each stage.
STAGES = {
    "prepare": (0.0, 0.05),
    "statistics": (0.05, 0.22),
    "coverage": (0.22, 0.42),
    "ml_utility": (0.42, 0.78),
    "privacy": (0.78, 0.9),
    "fairness": (0.9, 0.97),
    "finalise": (0.97, 1.0),
}


def create_analysis(session: Session, request: AnalysisCreate) -> Analysis:
    real = get_dataset(session, request.real_dataset_id)
    synth = get_dataset(session, request.synthetic_dataset_id)
    if real.role != "real":
        raise ValidationFailedError("The selected real dataset is not marked as real data.", code="wrong_role")
    if synth.role != "synthetic":
        raise ValidationFailedError(
            "The selected synthetic dataset is not marked as synthetic data.", code="wrong_role"
        )
    if request.holdout_dataset_id:
        holdout = get_dataset(session, request.holdout_dataset_id)
        if holdout.role != "real" or holdout.id == real.id:
            raise ValidationFailedError("The holdout must be a different real dataset.", code="wrong_role")
    name = request.name or f"{real.name} vs {synth.name}"
    analysis = Analysis(
        name=name[:255],
        real_dataset_id=real.id,
        synthetic_dataset_id=synth.id,
        holdout_dataset_id=request.holdout_dataset_id,
        config=request.model_dump(mode="json"),
        status="pending",
        progress=0.0,
        stage="Queued",
    )
    session.add(analysis)
    session.flush()
    return analysis


def enqueue(analysis_id: str) -> None:
    jobs.submit(execute_analysis, analysis_id)


def get_analysis(session: Session, analysis_id: str) -> Analysis:
    analysis = session.get(Analysis, analysis_id)
    if analysis is None:
        raise NotFoundError(f"Analysis '{analysis_id}' was not found.", code="analysis_not_found")
    return analysis


def list_analyses(session: Session, status: str | None = None, limit: int = 100) -> list[Analysis]:
    query = select(Analysis).order_by(Analysis.created_at.desc()).limit(limit)
    if status:
        query = query.where(Analysis.status == status)
    return list(session.scalars(query))


def _update(analysis_id: str, **values: Any) -> None:
    """Write job fields. A row deleted meanwhile (its dataset was deleted) discards the write."""
    try:
        with session_scope() as session:
            analysis = session.get(Analysis, analysis_id)
            if analysis is None:
                return
            for key, value in values.items():
                setattr(analysis, key, value)
    except StaleDataError:
        logger.info("Discarded an update for deleted analysis %s", analysis_id)


def _progress_callback(analysis_id: str, stage: str, label: str) -> Callable[[float, str | None], None]:
    start, end = STAGES[stage]

    def report(fraction: float, message: str | None = None) -> None:
        _update(
            analysis_id,
            progress=round(100 * (start + (end - start) * min(max(fraction, 0), 1)), 1),
            stage=message or label,
        )

    return report


def _run_module(name: str, results: dict[str, Any], module_status: dict[str, Any], fn: Callable[[], Any]) -> Any:
    """Run one module. Failures are recorded per module (and shown in the UI) rather than aborting everything."""
    started = time.perf_counter()
    try:
        output = fn()
    except ChasmError as exc:
        module_status[name] = {"status": "failed", "error": exc.message}
        return None
    except Exception as exc:  # noqa: BLE001 - recorded, logged with traceback and surfaced; never masked
        logger.exception("Module %s failed", name)
        module_status[name] = {"status": "failed", "error": f"Internal error ({type(exc).__name__}). See server logs."}
        return None
    module_status[name] = {"status": "completed", "duration_seconds": round(time.perf_counter() - started, 2)}
    return output


def _skip(module_status: dict[str, Any], name: str, reason: str) -> None:
    module_status[name] = {"status": "skipped", "reason": reason}


_KIND_REASONS = {
    "constant": "has a single distinct value in the real data",
    "empty": "has no non-missing values in the real data",
    "identifier": "looks like an identifier (nearly every value is unique)",
}


def _usable_column(
    column: str | None,
    role: str,
    real_raw: pd.DataFrame,
    kinds: dict[str, str],
    config: AnalysisCreate,
) -> tuple[str | None, str | None]:
    """Return (column, None) when it can be analysed, else (None, reason). Missing columns raise."""
    if not column:
        return None, None
    if column in kinds:
        return column, None
    code = f"invalid_{role.lower()}"
    if column not in real_raw.columns:
        raise ValidationFailedError(f"{role} column '{column}' does not exist in the real dataset.", code=code)
    if column in config.excluded_columns:
        return None, f"{role} column '{column}' was excluded from the analysis."
    kind = config.column_types.get(column) or infer_kind(real_raw[column])
    if kind in _KIND_REASONS:
        return None, f"{role} column '{column}' {_KIND_REASONS[kind]}."
    return None, f"{role} column '{column}' is not mapped to a synthetic column."


def execute_analysis(analysis_id: str) -> None:
    settings = get_settings()
    started = time.perf_counter()
    _update(analysis_id, status="running", started_at=datetime.now(UTC), stage="Loading datasets", progress=1.0)
    try:
        with session_scope() as session:
            analysis = get_analysis(session, analysis_id)
            config = AnalysisCreate.model_validate(analysis.config)
            real_ds: Dataset = get_dataset(session, analysis.real_dataset_id)
            synth_ds: Dataset = get_dataset(session, analysis.synthetic_dataset_id)
            holdout_ds = get_dataset(session, analysis.holdout_dataset_id) if analysis.holdout_dataset_id else None
            names = {
                "real": real_ds.name,
                "synthetic": synth_ds.name,
                "holdout": holdout_ds.name if holdout_ds else None,
            }
            real_raw = load_dataset_frame(real_ds)
            synth_raw = load_dataset_frame(synth_ds)
            holdout_raw = load_dataset_frame(holdout_ds) if holdout_ds else None

        mapping = resolve_mapping(
            real_raw, synth_raw, config.column_mapping, config.excluded_columns, config.column_types
        )
        pairs, kinds = mapping["pairs"], mapping["kinds"]
        real = prepare_frame(real_raw[list(pairs)], kinds, normalize_categories=config.normalize_categories)
        synth_aligned = synth_raw[list(pairs.values())].copy()
        synth_aligned.columns = list(pairs)
        synth = prepare_frame(synth_aligned, kinds, normalize_categories=config.normalize_categories)
        holdout = None
        if holdout_raw is not None:
            missing = [c for c in pairs if c not in holdout_raw.columns]
            if missing:
                raise ValidationFailedError(
                    "The holdout dataset is missing analysed real columns.",
                    code="invalid_holdout",
                    details={"missing_columns": missing[:20]},
                )
            holdout = prepare_frame(holdout_raw[list(pairs)], kinds, normalize_categories=config.normalize_categories)

        # A target / subgroup that does not exist is a configuration error. One that exists but cannot
        # be analysed (constant, empty, identifier, unmapped, excluded) skips only the modules that
        # need it, with the specific reason, so the remaining results are still produced.
        target, target_problem = _usable_column(config.target_column, "Target", real_raw, kinds, config)
        subgroup, subgroup_problem = _usable_column(config.subgroup_column, "Subgroup", real_raw, kinds, config)

        seed = config.random_state
        results: dict[str, Any] = {
            "overview": {
                "datasets": names,
                "real_rows": len(real),
                "synthetic_rows": len(synth),
                "holdout_rows": len(holdout) if holdout is not None else None,
                "n_columns_analysed": len(kinds),
                "kinds": kinds,
                "column_mapping": pairs,
                "target": target,
                "subgroup": subgroup,
            },
            "schema": {
                "warnings": mapping["warnings"] + [p for p in (target_problem, subgroup_problem) if p],
                "unmapped_real_columns": mapping["unmapped"],
            },
        }
        module_status: dict[str, Any] = {}
        modules = config.modules

        if modules.statistics:
            _update(analysis_id, stage="Comparing distributions", progress=100 * STAGES["statistics"][0])
            results["statistics"] = _run_module(
                "statistics", results, module_status, lambda: run_statistics(real, synth, kinds, seed)
            )
        else:
            _skip(module_status, "statistics", "Disabled in configuration.")

        if modules.coverage:
            _update(analysis_id, stage="Detecting coverage gaps", progress=100 * STAGES["coverage"][0])
            results["coverage"] = _run_module(
                "coverage",
                results,
                module_status,
                lambda: run_coverage(real, synth, kinds, target=target, seed=seed, max_rows=settings.coverage_max_rows),
            )
        else:
            _skip(module_status, "coverage", "Disabled in configuration.")

        artefacts: dict[str, Any] = {}
        if modules.ml_utility and target:
            _update(analysis_id, stage="Training models", progress=100 * STAGES["ml_utility"][0])
            callback = _progress_callback(analysis_id, "ml_utility", "Training models")

            def _ml() -> dict[str, Any]:
                output, extra = run_ml_utility(
                    real,
                    synth,
                    kinds,
                    target=target,
                    task_type=None if config.task_type == "auto" else config.task_type,
                    models=list(config.models),
                    test_size=config.test_size,
                    seed=seed,
                    holdout=holdout,
                    max_rows=settings.ml_max_rows,
                    positive_class=config.positive_class,
                    compute_shap=config.compute_shap,
                    progress=callback,
                )
                artefacts.update(extra)
                return output

            results["ml_utility"] = _run_module("ml_utility", results, module_status, _ml)
        elif modules.ml_utility:
            _skip(module_status, "ml_utility", target_problem or "No target column selected.")
        else:
            _skip(module_status, "ml_utility", "Disabled in configuration.")

        if modules.privacy:
            _update(analysis_id, stage="Assessing privacy risk", progress=100 * STAGES["privacy"][0])
            results["privacy"] = _run_module(
                "privacy",
                results,
                module_status,
                lambda: run_privacy(
                    real,
                    synth,
                    kinds,
                    holdout=holdout,
                    run_membership_inference=config.run_membership_inference,
                    seed=seed,
                    max_rows=settings.privacy_max_rows,
                ),
            )
        else:
            _skip(module_status, "privacy", "Disabled in configuration.")

        if modules.fairness and subgroup:
            _update(analysis_id, stage="Evaluating subgroups", progress=100 * STAGES["fairness"][0])
            results["fairness"] = _run_module(
                "fairness",
                results,
                module_status,
                lambda: run_fairness(
                    real, synth, kinds, subgroup=subgroup, target=target, ml_artefacts=artefacts or None
                ),
            )
        elif modules.fairness:
            _skip(module_status, "fairness", subgroup_problem or "No subgroup column selected.")
        else:
            _skip(module_status, "fairness", "Disabled in configuration.")

        _update(analysis_id, stage="Writing recommendations", progress=100 * STAGES["finalise"][0])
        results["module_status"] = module_status
        results["recommendations"] = build_recommendations(results)
        stats, cov = results.get("statistics") or {}, results.get("coverage") or {}
        ml, priv = results.get("ml_utility") or {}, results.get("privacy") or {}
        results["scores"] = {
            "fidelity": stats.get("fidelity_score"),
            "coverage": cov.get("coverage_score"),
            "utility": ml.get("utility_score"),
            "privacy_risk": priv.get("risk_level"),
            "statistical_gaps": stats.get("n_gaps"),
            "coverage_gaps": cov.get("n_gaps"),
        }
        results["duration_seconds"] = round(time.perf_counter() - started, 2)
        payload = to_jsonable(results)
        _update(
            analysis_id,
            status="completed",
            progress=100.0,
            stage="Completed",
            results=payload,
            fidelity_score=results["scores"]["fidelity"],
            coverage_score=results["scores"]["coverage"],
            utility_score=results["scores"]["utility"],
            privacy_risk=results["scores"]["privacy_risk"],
            gap_count=cov.get("n_gaps"),
            completed_at=datetime.now(UTC),
            error=None,
        )
        logger.info("Analysis %s completed in %.1fs", analysis_id, results["duration_seconds"])
    except ChasmError as exc:
        _update(analysis_id, status="failed", stage="Failed", error=exc.message, completed_at=datetime.now(UTC))
        logger.info("Analysis %s failed: %s", analysis_id, exc.code)
    except Exception as exc:  # noqa: BLE001 - persisted as a failed status and logged with traceback
        logger.exception("Analysis %s crashed", analysis_id)
        _update(
            analysis_id,
            status="failed",
            stage="Failed",
            completed_at=datetime.now(UTC),
            error=f"Unexpected error ({type(exc).__name__}). See server logs for details.",
        )


def results_or_error(analysis: Analysis) -> dict[str, Any]:
    if analysis.status != "completed" or not analysis.results:
        raise ValidationFailedError(
            f"Analysis is {analysis.status}; results are not available yet.", code="analysis_not_completed"
        )
    return analysis.results
