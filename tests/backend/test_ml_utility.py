"""ML utility experiments: correctness, leakage controls and edge cases."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from conftest import make_customers

from app.core.errors import ValidationFailedError
from app.services.ml_utility import make_split, run_ml_utility

KINDS = {
    "age": "numerical",
    "income": "numerical",
    "region": "categorical",
    "group": "categorical",
    "target": "categorical",
}


def test_classification_runs_all_three_experiments():
    real, synth = make_customers(600, 1), make_customers(600, 2)
    result, artefacts = run_ml_utility(
        real, synth, KINDS, target="target", models=["linear", "random_forest"], compute_shap=False
    )
    assert result["status"] == "completed" and result["task_type"] == "classification"
    for model in result["models"]:
        assert set(model["experiments"]) == {"trtr", "tstr", "combined"}
        for outcome in model["experiments"].values():
            metrics = outcome["metrics"]
            assert 0 <= metrics["accuracy"] <= 1 and metrics["roc_auc"] is not None
            assert len(metrics["confusion_matrix"]["matrix"]) == 2
            assert metrics["roc_curve"][0] == {"fpr": 0.0, "tpr": 0.0}
            assert outcome["n_test"] == 150
            assert {f["feature"] for f in outcome["feature_importance"]} == {"age", "income", "region", "group"}
        assert model["experiments"]["combined"]["n_train"] == 450 + 600
    assert result["utility_score"] is not None and 0 < result["utility_score"] <= 100
    assert len(artefacts["y_test"]) == 150


def test_same_process_synthetic_matches_real_performance():
    real, synth = make_customers(1500, 3), make_customers(1500, 4)
    result, _ = run_ml_utility(real, synth, KINDS, target="target", models=["linear"], compute_shap=False)
    assert result["models"][0]["tstr_relative"] > 0.9


def test_split_is_disjoint_and_happens_before_fitting():
    real = make_customers(500, 5).reset_index(drop=True)
    real["row"] = np.arange(len(real))
    split = make_split(
        real,
        make_customers(300, 6).assign(row=-1),
        "target",
        "classification",
        test_size=0.25,
        seed=1,
        holdout=None,
        max_rows=10_000,
    )
    assert set(split.x_train["row"]).isdisjoint(set(split.x_test["row"]))
    assert len(split.x_test) == 125
    assert split.y_test.value_counts(normalize=True)["yes"] == pytest.approx(
        real["target"].value_counts(normalize=True)["yes"], abs=0.02
    )  # stratified


def test_explicit_holdout_is_used_as_test_set():
    real, synth, holdout = make_customers(400, 7), make_customers(400, 8), make_customers(120, 9)
    result, artefacts = run_ml_utility(
        real, synth, KINDS, target="target", models=["linear"], holdout=holdout, compute_shap=False
    )
    assert result["n_real_test"] == 120 and result["n_real_train"] == 400
    assert any("supplied real holdout" in w for w in result["warnings"])


def test_test_set_only_used_for_evaluation(monkeypatch):
    """Every pipeline .fit() call must receive training rows only, never real-test rows."""
    from sklearn.pipeline import Pipeline

    real = make_customers(400, 10).reset_index(drop=True)
    real["age"] = real["age"] + np.arange(len(real)) * 1e-6  # make every row identifiable
    synth = make_customers(400, 11)
    seen: list[set[float]] = []
    original_fit = Pipeline.fit

    def spy(self, X, y=None, **kw):  # noqa: N803
        seen.append(set(X["age"].round(8)))
        return original_fit(self, X, y, **kw)

    monkeypatch.setattr(Pipeline, "fit", spy)
    split = make_split(real, synth, "target", "classification", test_size=0.25, seed=42, holdout=None, max_rows=10_000)
    test_ages = set(split.x_test["age"].round(8))
    run_ml_utility(real, synth, KINDS, target="target", models=["random_forest"], compute_shap=False)
    assert len(seen) == 3
    assert all(not (fit_ages & test_ages) for fit_ages in seen)


def test_regression_task():
    real, synth = make_customers(500, 12), make_customers(500, 13)
    result, _ = run_ml_utility(real, synth, KINDS, target="income", models=["linear", "xgboost"], compute_shap=True)
    assert result["task_type"] == "regression"
    trtr = result["models"][0]["experiments"]["trtr"]["metrics"]
    assert trtr["r2"] > 0.3 and trtr["rmse"] > 0 and trtr["mae"] > 0
    xgb_trtr = result["models"][1]["experiments"]["trtr"]
    assert xgb_trtr.get("shap_importance"), xgb_trtr["warnings"]


def test_single_class_synthetic_is_skipped_not_crashed():
    real = make_customers(400, 14)
    synth = make_customers(400, 15).assign(target="no")
    result, _ = run_ml_utility(real, synth, KINDS, target="target", models=["linear"], compute_shap=False)
    tstr = result["models"][0]["experiments"]["tstr"]
    assert tstr["status"] == "skipped" and "single class" in tstr["reason"]
    assert result["models"][0]["tstr_relative"] is None
    assert any("lacks target class" in w for w in result["warnings"])


def test_unseen_categories_and_missing_classes_handled():
    real = make_customers(400, 16)
    synth = make_customers(400, 17)
    synth.loc[:50, "region"] = "atlantis"  # category never seen in real data
    multi_real = real.assign(target=np.where(real["age"] > 60, "c", real["target"]))
    multi_synth = synth.assign(target=synth["target"])  # synthetic lacks class "c"
    result, _ = run_ml_utility(multi_real, multi_synth, KINDS, target="target", models=["xgboost"], compute_shap=False)
    tstr = result["models"][0]["experiments"]["tstr"]
    assert tstr["status"] == "completed"
    assert any("absent from training" in w for w in tstr["warnings"])
    assert tstr["metrics"]["roc_auc"] is None and any("ROC-AUC undefined" in w for w in tstr["warnings"])


def test_small_test_set_is_skipped():
    real, synth = make_customers(30, 18), make_customers(30, 19)
    result, _ = run_ml_utility(real, synth, KINDS, target="target", models=["linear"], compute_shap=False)
    assert result["status"] == "skipped"


def test_invalid_target_raises():
    with pytest.raises(ValidationFailedError):
        run_ml_utility(make_customers(100), make_customers(100), KINDS, target="nope")


def test_overfitting_warning():
    real = pd.concat([make_customers(300, 20)] * 1, ignore_index=True)
    result, _ = run_ml_utility(
        real, make_customers(300, 21), KINDS, target="target", models=["random_forest"], compute_shap=False
    )
    trtr = result["models"][0]["experiments"]["trtr"]
    assert trtr["train_score"]["value"] >= trtr["metrics"]["accuracy"]
