"""Downstream machine-learning utility evaluation (TRTR / TSTR / combined).

Experiment A  (trtr):     train on real-train,               test on real-test
Experiment B  (tstr):     train on synthetic,                test on the same real-test
Experiment C  (combined): train on real-train + synthetic,   test on the same real-test

Leakage controls
----------------
* The real data is split **before** any preprocessing is fitted. When an explicit holdout
  dataset is supplied (e.g. by the generation workflow) it is used as the test set as-is.
* Each experiment builds a fresh scikit-learn ``Pipeline``; imputers, scalers and encoders are
  fitted on that experiment's training rows only.
* Models use fixed, documented hyperparameters. Nothing is tuned on the real test set.
* Target labels are encoded per experiment from the training labels only.
* Training-set scores are reported for diagnosing over-fitting, never as evidence of success.
"""

from __future__ import annotations

import logging
import os
import time
import warnings
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, OrdinalEncoder, StandardScaler

from app.core.config import get_settings
from app.core.errors import ValidationFailedError
from app.utils.columns import analysis_kind
from app.utils.serialization import clean_float

logger = logging.getLogger("chasm.ml")

MODEL_KEYS = ("linear", "random_forest", "xgboost", "lightgbm")
EXPERIMENTS = ("trtr", "tstr", "combined")
EXPERIMENT_LABELS = {
    "trtr": "Train real → test real",
    "tstr": "Train synthetic → test real",
    "combined": "Train real + synthetic → test real",
}
MIN_TRAIN_ROWS = 20
MIN_TEST_ROWS = 10
MAX_CONFUSION_CLASSES = 20
MAX_CLASSES = 50
SHAP_ROWS = 200
MISSING = "__missing__"


def model_display_name(key: str, task: str) -> str:
    names = {
        "linear": "Logistic Regression" if task == "classification" else "Ridge Regression",
        "random_forest": "Random Forest",
        "xgboost": "XGBoost",
        "lightgbm": "LightGBM",
    }
    return names[key]


# Each forest tree is fitted on a bootstrap sample of at most this many rows. Training sets up to
# this size are unaffected; above it, fit time and model memory stop growing with the data
# (measured: 1.7x faster, 40% smaller at 87k rows, with macro-F1 unchanged within noise).
RF_MAX_SAMPLES_PER_TREE = 40_000


def model_threads() -> int:
    """Threads per model fit: CHASM_ML_THREADS, else the CPUs this process may use."""
    configured = get_settings().ml_threads
    if configured:
        return configured
    try:
        return max(1, len(os.sched_getaffinity(0)))  # respects container cpusets (Linux)
    except AttributeError:
        return max(1, os.cpu_count() or 1)


def _make_estimator(key: str, task: str, seed: int, n_classes: int, n_train: int) -> Any:
    threads = model_threads()
    if key == "linear":
        return LogisticRegression(max_iter=2000) if task == "classification" else Ridge(alpha=1.0)
    if key == "random_forest":
        cls = RandomForestClassifier if task == "classification" else RandomForestRegressor
        max_samples = RF_MAX_SAMPLES_PER_TREE if n_train > RF_MAX_SAMPLES_PER_TREE else None
        return cls(n_estimators=150, min_samples_leaf=2, max_samples=max_samples, n_jobs=threads, random_state=seed)
    if key == "xgboost":
        from xgboost import XGBClassifier, XGBRegressor

        common = dict(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.9,
            colsample_bytree=0.9,
            tree_method="hist",
            random_state=seed,
            n_jobs=threads,
            verbosity=0,
        )
        if task == "classification":
            return XGBClassifier(**common, eval_metric="logloss" if n_classes == 2 else "mlogloss")
        return XGBRegressor(**common)
    if key == "lightgbm":
        from lightgbm import LGBMClassifier, LGBMRegressor

        cls = LGBMClassifier if task == "classification" else LGBMRegressor
        return cls(n_estimators=300, learning_rate=0.05, num_leaves=31, random_state=seed, verbose=-1, n_jobs=threads)
    raise ValidationFailedError(f"Unknown model '{key}'.", code="unknown_model")


MODEL_HYPERPARAMETERS = {
    "linear": "LogisticRegression(max_iter=2000) / Ridge(alpha=1.0); standardised numerics, one-hot categoricals",
    "random_forest": "150 trees, min_samples_leaf=2, bootstrap of at most 40,000 rows per tree",
    "xgboost": "300 rounds, max_depth=6, learning_rate=0.1, subsample=0.9, hist",
    "lightgbm": "300 rounds, learning_rate=0.05, num_leaves=31",
}


def _build_pipeline(
    key: str, task: str, numeric: list[str], categorical: list[str], seed: int, n_classes: int, n_train: int
) -> Pipeline:
    linear = key == "linear"
    numeric_steps: list[tuple[str, Any]] = [("impute", SimpleImputer(strategy="median", keep_empty_features=True))]
    if linear:
        numeric_steps.append(("scale", StandardScaler()))
    categorical_steps: list[tuple[str, Any]] = [
        ("impute", SimpleImputer(strategy="constant", fill_value=MISSING, keep_empty_features=True))
    ]
    if linear:
        categorical_steps.append(("encode", OneHotEncoder(handle_unknown="ignore")))
    else:
        categorical_steps.append(("encode", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)))
    transformers = []
    if numeric:
        transformers.append(("num", Pipeline(numeric_steps), numeric))
    if categorical:
        transformers.append(("cat", Pipeline(categorical_steps), categorical))
    preprocessor = ColumnTransformer(transformers, remainder="drop", sparse_threshold=0.3 if linear else 0.0)
    return Pipeline([("prep", preprocessor), ("model", _make_estimator(key, task, seed, n_classes, n_train))])


def _feature_importance(pipeline: Pipeline, numeric: list[str], categorical: list[str]) -> list[dict[str, Any]]:
    """Native importances mapped back to original input columns."""
    model = pipeline.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        raw = np.asarray(model.feature_importances_, dtype=float)
        per_feature = dict(zip(numeric + categorical, raw))
    elif hasattr(model, "coef_"):
        coef = np.abs(np.atleast_2d(model.coef_)).mean(axis=0)
        per_feature = {c: float(coef[i]) for i, c in enumerate(numeric)}
        if categorical:
            encoder = pipeline.named_steps["prep"].named_transformers_["cat"].named_steps["encode"]
            offset = len(numeric)
            for column, cats in zip(categorical, encoder.categories_):
                per_feature[column] = float(coef[offset : offset + len(cats)].sum())
                offset += len(cats)
    else:
        return []
    total = sum(per_feature.values()) or 1.0
    ranked = sorted(per_feature.items(), key=lambda kv: kv[1], reverse=True)
    return [{"feature": f, "importance": clean_float(v / total, 5)} for f, v in ranked]


def _shap_importance(pipeline: Pipeline, x_test: pd.DataFrame, features: list[str], seed: int) -> list[dict[str, Any]]:
    import shap

    sample = x_test.sample(n=min(SHAP_ROWS, len(x_test)), random_state=seed)
    transformed = pipeline.named_steps["prep"].transform(sample)
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    explainer = shap.TreeExplainer(pipeline.named_steps["model"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        values = explainer.shap_values(transformed, check_additivity=False)
    arr = np.abs(np.asarray(values, dtype=float))
    if arr.ndim == 3:
        # (n_samples, n_features, n_classes) in recent SHAP; (n_classes, n_samples, n_features) in older.
        arr = arr.mean(axis=2) if arr.shape[0] == len(sample) else arr.mean(axis=0)
    mean_abs = arr.mean(axis=0)
    total = float(mean_abs.sum()) or 1.0
    ranked = sorted(zip(features, mean_abs), key=lambda kv: kv[1], reverse=True)
    return [{"feature": f, "mean_abs_shap": clean_float(v, 6), "share": clean_float(v / total, 5)} for f, v in ranked]


@dataclass
class Split:
    x_train: pd.DataFrame
    y_train: pd.Series
    x_test: pd.DataFrame
    y_test: pd.Series
    x_synth: pd.DataFrame
    y_synth: pd.Series
    test_index: pd.Index
    notes: list[str] = field(default_factory=list)


def detect_task(real: pd.DataFrame, target: str, kinds: dict[str, str], requested: str | None) -> str:
    if requested in ("classification", "regression"):
        return requested
    return "classification" if analysis_kind(kinds[target]) == "categorical" else "regression"


def _prepare_target(series: pd.Series, task: str) -> pd.Series:
    if task == "classification":
        return series.map(
            lambda v: (
                v
                if isinstance(v, str)
                else (str(int(v)) if float(v).is_integer() else str(v))
                if pd.notna(v)
                else np.nan
            )
        )
    return pd.to_numeric(series, errors="coerce")


def make_split(
    real: pd.DataFrame,
    synth: pd.DataFrame,
    target: str,
    task: str,
    *,
    test_size: float,
    seed: int,
    holdout: pd.DataFrame | None,
    max_rows: int,
) -> Split:
    notes: list[str] = []
    real = real.copy()
    synth = synth.copy()
    real[target] = _prepare_target(real[target], task)
    synth[target] = _prepare_target(synth[target], task)
    for name, frame in (("real", real), ("synthetic", synth)):
        dropped = int(frame[target].isna().sum())
        if dropped:
            notes.append(f"Dropped {dropped} {name} row(s) with a missing target value.")
    real = real[real[target].notna()]
    synth = synth[synth[target].notna()]

    if holdout is not None:
        holdout = holdout.copy()
        holdout[target] = _prepare_target(holdout[target], task)
        holdout = holdout[holdout[target].notna()]
        train, test = real, holdout
        notes.append("Using the supplied real holdout dataset as the test set (it was not used for generation).")
    else:
        stratify = None
        if task == "classification":
            counts = real[target].value_counts()
            n_test = int(np.ceil(len(real) * test_size))
            if counts.min() >= 2 and n_test >= len(counts):
                stratify = real[target]
            else:
                notes.append("Stratified splitting not possible (a class has fewer than 2 rows); used a random split.")
        train, test = train_test_split(real, test_size=test_size, random_state=seed, stratify=stratify)
        notes.append(f"Real data split {1 - test_size:.0%}/{test_size:.0%} into train/test before any fitting.")
        notes.append(
            "If the synthetic data was generated from the full real dataset, the generator saw the test rows; "
            "supply a separate holdout for a strictly isolated evaluation."
        )

    if len(train) > max_rows:
        train = train.sample(n=max_rows, random_state=seed)
        notes.append(f"Real training rows sampled down to {max_rows:,}.")
    if len(synth) > max_rows:
        synth = synth.sample(n=max_rows, random_state=seed)
        notes.append(f"Synthetic training rows sampled down to {max_rows:,}.")
    features = [c for c in real.columns if c != target]
    return Split(
        train[features], train[target], test[features], test[target], synth[features], synth[target], test.index, notes
    )


def _classification_metrics(
    y_true: pd.Series, y_pred: np.ndarray, proba: np.ndarray | None, model_classes: list[str], positive: str | None
) -> tuple[dict[str, Any], list[str]]:
    warnings_out: list[str] = []
    labels = sorted(set(y_true) | set(y_pred))
    metrics: dict[str, Any] = {
        "accuracy": clean_float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": clean_float(balanced_accuracy_score(y_true, y_pred)),
        "precision_macro": clean_float(
            precision_score(y_true, y_pred, average="macro", zero_division=0, labels=labels)
        ),
        "recall_macro": clean_float(recall_score(y_true, y_pred, average="macro", zero_division=0, labels=labels)),
        "f1_macro": clean_float(f1_score(y_true, y_pred, average="macro", zero_division=0, labels=labels)),
        "f1_weighted": clean_float(f1_score(y_true, y_pred, average="weighted", zero_division=0, labels=labels)),
        "roc_auc": None,
    }
    test_classes = sorted(set(y_true))
    roc = None
    if positive is not None:
        # Boolean masks keep this well-defined even if predictions contain an unexpected third label.
        truth_pos = np.asarray(y_true) == positive
        pred_pos = np.asarray(y_pred) == positive
        metrics["positive_class"] = positive
        metrics["precision"] = clean_float(precision_score(truth_pos, pred_pos, zero_division=0))
        metrics["recall"] = clean_float(recall_score(truth_pos, pred_pos, zero_division=0))
        metrics["f1"] = clean_float(f1_score(truth_pos, pred_pos, zero_division=0))
    if proba is not None and len(test_classes) >= 2:
        missing = [c for c in test_classes if c not in model_classes]
        if missing:
            warnings_out.append(
                f"ROC-AUC undefined: the model never saw class(es) {', '.join(missing[:5])} during training."
            )
        elif len(test_classes) == 2 and positive is not None:
            scores = proba[:, model_classes.index(positive)]
            truth = (y_true.to_numpy() == positive).astype(int)
            metrics["roc_auc"] = clean_float(roc_auc_score(truth, scores))
            fpr, tpr, _ = roc_curve(truth, scores)
            step = max(1, len(fpr) // 100)
            idx = sorted(set(list(range(0, len(fpr), step)) + [len(fpr) - 1]))
            roc = [{"fpr": clean_float(fpr[i], 4), "tpr": clean_float(tpr[i], 4)} for i in idx]
        else:
            columns = [model_classes.index(c) for c in test_classes]
            sub = proba[:, columns]
            sub = sub / np.clip(sub.sum(axis=1, keepdims=True), 1e-12, None)
            try:
                metrics["roc_auc"] = clean_float(
                    roc_auc_score(y_true, sub, multi_class="ovr", average="macro", labels=test_classes)
                )
            except ValueError as exc:
                warnings_out.append(f"ROC-AUC undefined: {exc}")
    elif len(test_classes) < 2:
        warnings_out.append("ROC-AUC undefined: the test set contains a single class.")

    cm_labels = labels[:MAX_CONFUSION_CLASSES]
    matrix = confusion_matrix(y_true, y_pred, labels=cm_labels)
    metrics_extra = {
        "confusion_matrix": {
            "labels": cm_labels,
            "matrix": matrix.tolist(),
            "truncated": len(labels) > MAX_CONFUSION_CLASSES,
        },
        "roc_curve": roc,
    }
    return {**metrics, **metrics_extra}, warnings_out


def _regression_metrics(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, Any]:
    truth = y_true.to_numpy(dtype=float)
    rng = np.random.default_rng(0)
    idx = rng.choice(len(truth), size=min(300, len(truth)), replace=False)
    return {
        "mae": clean_float(mean_absolute_error(truth, y_pred)),
        "rmse": clean_float(float(np.sqrt(mean_squared_error(truth, y_pred)))),
        "r2": clean_float(r2_score(truth, y_pred)) if len(truth) > 1 else None,
        "prediction_sample": [
            {"actual": clean_float(truth[i], 5), "predicted": clean_float(y_pred[i], 5)} for i in sorted(idx)
        ],
    }


def _run_experiment(
    key: str,
    task: str,
    x_train: pd.DataFrame,
    y_train: pd.Series,
    x_test: pd.DataFrame,
    y_test: pd.Series,
    numeric: list[str],
    categorical: list[str],
    seed: int,
    positive: str | None,
    want_shap: bool,
) -> tuple[dict[str, Any], np.ndarray | None]:
    started = time.perf_counter()
    result: dict[str, Any] = {"status": "completed", "n_train": len(x_train), "n_test": len(x_test), "warnings": []}
    if len(x_train) < MIN_TRAIN_ROWS:
        result.update(status="skipped", reason=f"Only {len(x_train)} training rows (minimum {MIN_TRAIN_ROWS}).")
        return result, None
    if task == "classification":
        encoder = LabelEncoder().fit(y_train)
        classes = [str(c) for c in encoder.classes_]
        if len(classes) < 2:
            result.update(
                status="skipped", reason="The training data contains a single class; a classifier cannot be trained."
            )
            return result, None
        unseen = sorted(set(y_test) - set(classes))
        if unseen:
            result["warnings"].append(
                f"Test classes absent from training data: {', '.join(unseen[:5])}. These rows are always misclassified."
            )
        pipeline = _build_pipeline(key, task, numeric, categorical, seed, len(classes), len(x_train))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipeline.fit(x_train, encoder.transform(y_train))
            predicted = encoder.inverse_transform(pipeline.predict(x_test).astype(int))
            proba = pipeline.predict_proba(x_test) if hasattr(pipeline, "predict_proba") else None
            train_pred = encoder.inverse_transform(pipeline.predict(x_train).astype(int))
        metrics, metric_warnings = _classification_metrics(y_test, predicted, proba, classes, positive)
        result["warnings"] += metric_warnings
        result["train_score"] = {"metric": "accuracy", "value": clean_float(accuracy_score(y_train, train_pred))}
        test_value = metrics["accuracy"]
    else:
        pipeline = _build_pipeline(key, task, numeric, categorical, seed, 0, len(x_train))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            pipeline.fit(x_train, y_train.to_numpy(dtype=float))
            predicted = pipeline.predict(x_test)
            train_pred = pipeline.predict(x_train)
        metrics = _regression_metrics(y_test, predicted)
        result["train_score"] = {"metric": "r2", "value": clean_float(r2_score(y_train, train_pred))}
        test_value = metrics["r2"]
    train_value = result["train_score"]["value"]
    if train_value is not None and test_value is not None and train_value - test_value > 0.15:
        result["warnings"].append(
            f"Training score ({train_value:.3f}) is much higher than the real-test score "
            f"({test_value:.3f}): the model over-fits its training data."
        )
    result["metrics"] = metrics
    result["feature_importance"] = _feature_importance(pipeline, numeric, categorical)
    if want_shap and key != "linear":
        try:
            result["shap_importance"] = _shap_importance(pipeline, x_test, numeric + categorical, seed)
        except Exception as exc:  # SHAP is an optional explanation layer; record why it is missing.
            logger.warning("SHAP computation failed for %s: %s", key, type(exc).__name__)
            result["warnings"].append(f"SHAP values unavailable: {type(exc).__name__}.")
    result["duration_seconds"] = round(time.perf_counter() - started, 3)
    return result, np.asarray(predicted)


def _relative(trtr: float | None, other: float | None, higher_is_better: bool) -> float | None:
    if trtr is None or other is None:
        return None
    if higher_is_better:
        return other / trtr if trtr > 0 else None
    return trtr / other if other > 0 else None


def run_ml_utility(
    real: pd.DataFrame,
    synth: pd.DataFrame,
    kinds: dict[str, str],
    *,
    target: str,
    task_type: str | None = None,
    models: list[str] | None = None,
    test_size: float = 0.25,
    seed: int = 42,
    holdout: pd.DataFrame | None = None,
    max_rows: int = 50_000,
    positive_class: str | None = None,
    compute_shap: bool = True,
    progress: Any = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Returns (serialisable result, in-memory artefacts for the fairness module)."""
    if target not in kinds:
        raise ValidationFailedError(
            f"Target column '{target}' is not among the analysed columns.", code="invalid_target"
        )
    task = detect_task(real, target, kinds, task_type)
    models = [m for m in (models or ["linear", "random_forest", "xgboost"]) if m in MODEL_KEYS] or ["random_forest"]
    split = make_split(real, synth, target, task, test_size=test_size, seed=seed, holdout=holdout, max_rows=max_rows)
    features = list(split.x_train.columns)
    numeric = [c for c in features if analysis_kind(kinds[c]) == "numerical"]
    categorical = [c for c in features if analysis_kind(kinds[c]) == "categorical"]
    warnings_out = list(split.notes)

    base = {
        "task_type": task,
        "target": target,
        "features": features,
        "models_requested": models,
        "n_real_train": len(split.x_train),
        "n_real_test": len(split.x_test),
        "n_synthetic_train": len(split.x_synth),
    }
    if not features:
        return {
            **base,
            "status": "skipped",
            "reason": "No feature columns besides the target.",
            "models": [],
            "warnings": warnings_out,
        }, {}
    if len(split.x_test) < MIN_TEST_ROWS:
        return {
            **base,
            "status": "skipped",
            "reason": f"The real test set has only {len(split.x_test)} rows (minimum {MIN_TEST_ROWS}).",
            "models": [],
            "warnings": warnings_out,
        }, {}

    positive = None
    if task == "classification":
        classes = split.y_train.value_counts()
        if len(classes) > MAX_CLASSES:
            raise ValidationFailedError(
                f"The target has {len(classes)} classes; at most {MAX_CLASSES} are supported for classification.",
                code="too_many_classes",
            )
        if len(classes) == 2:
            positive = positive_class if positive_class in classes.index else str(classes.index[-1])
            warnings_out.append(
                f"Binary metrics use '{positive}' as the positive class"
                f"{' (the minority class)' if positive_class is None else ''}."
            )
        if split.y_synth.nunique() < split.y_train.nunique():
            missing = sorted(set(split.y_train) - set(split.y_synth))
            warnings_out.append(f"Synthetic data lacks target class(es): {', '.join(missing[:5])}.")

    x_combined = pd.concat([split.x_train, split.x_synth], ignore_index=True)
    y_combined = pd.concat([split.y_train, split.y_synth], ignore_index=True)
    training_sets = {
        "trtr": (split.x_train, split.y_train),
        "tstr": (split.x_synth, split.y_synth),
        "combined": (x_combined, y_combined),
    }
    shap_model = next((m for m in ("xgboost", "lightgbm", "random_forest") if m in models), None)
    results: list[dict[str, Any]] = []
    predictions: dict[str, dict[str, np.ndarray]] = {}
    total = len(models) * len(EXPERIMENTS)
    done = 0
    for key in models:
        entry: dict[str, Any] = {
            "model": key,
            "name": model_display_name(key, task),
            "hyperparameters": MODEL_HYPERPARAMETERS[key],
            "experiments": {},
        }
        predictions[key] = {}
        for experiment in EXPERIMENTS:
            x_tr, y_tr = training_sets[experiment]
            outcome, predicted = _run_experiment(
                key,
                task,
                x_tr,
                y_tr,
                split.x_test,
                split.y_test,
                numeric,
                categorical,
                seed,
                positive,
                want_shap=(key == shap_model and experiment in ("trtr", "tstr") and compute_shap),
            )
            outcome["label"] = EXPERIMENT_LABELS[experiment]
            entry["experiments"][experiment] = outcome
            if predicted is not None:
                predictions[key][experiment] = predicted
            done += 1
            if progress:
                progress(done / total, f"Trained {model_display_name(key, task)} ({experiment.upper()})")
        primary = "f1_macro" if task == "classification" else "rmse"
        higher = task == "classification"
        values = {e: (entry["experiments"][e].get("metrics") or {}).get(primary) for e in EXPERIMENTS}
        entry["primary_metric"] = primary
        entry["primary_values"] = values
        entry["tstr_relative"] = clean_float(_relative(values["trtr"], values["tstr"], higher), 4)
        entry["combined_relative"] = clean_float(_relative(values["trtr"], values["combined"], higher), 4)
        results.append(entry)

    ratios = [min(r["tstr_relative"], 1.0) for r in results if r["tstr_relative"] is not None]
    utility = 100 * float(np.mean(ratios)) if ratios else None
    artefacts = {
        "y_test": split.y_test.reset_index(drop=True),
        "test_index": split.test_index,
        "x_test": split.x_test.reset_index(drop=True),
        "predictions": predictions,
        "task": task,
        "positive": positive,
        "primary_model": models[0],
    }
    return {
        **base,
        "status": "completed",
        "positive_class": positive,
        "models": results,
        "utility_score": clean_float(utility, 2),
        "utility_definition": (
            "Mean over models of min(1, TSTR ÷ TRTR) on macro-F1 (classification) or "
            "TRTR RMSE ÷ TSTR RMSE (regression), × 100."
        ),
        "methodology": {
            "split": "Real data is split before fitting; preprocessing is fitted per experiment on its training rows.",
            "tuning": "Fixed hyperparameters; the real test set is never used for model selection or tuning.",
            "metrics": "Classification: accuracy, balanced accuracy, macro precision/recall/F1, ROC-AUC (one-vs-rest "
            "for multiclass). Regression: MAE, RMSE, R².",
            "importance": "Native importances (impurity / gain for trees, |coefficients| for linear models) mapped "
            "to input columns; SHAP (TreeExplainer) for the first tree model.",
        },
        "warnings": warnings_out,
    }, artefacts
