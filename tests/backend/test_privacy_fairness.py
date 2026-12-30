"""Privacy indicators and fairness diagnostics."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import make_customers

from app.core.errors import ValidationFailedError
from app.services.fairness import run_fairness
from app.services.ml_utility import run_ml_utility
from app.services.privacy import run_privacy

KINDS = {
    "age": "numerical",
    "income": "numerical",
    "region": "categorical",
    "group": "categorical",
    "target": "categorical",
}


def test_independent_synthetic_is_low_risk():
    real, synth = make_customers(1500, 1), make_customers(1500, 2)
    result = run_privacy(real, synth, KINDS)
    assert result["status"] == "completed"
    assert result["exact_matches"] == 0
    assert result["risk_level"] == "low"
    assert 1 <= result["dcr"]["share_below_p5_pct"] <= 12
    assert any("not formal privacy guarantees" in item for item in result["limitations"])
    assert result["membership_inference"]["status"] == "not_requested"


def test_copied_records_are_high_risk_and_not_exposed():
    real = make_customers(1000, 3)
    synth = real.sample(600, random_state=0).reset_index(drop=True)
    result = run_privacy(real, synth, KINDS)
    assert result["exact_matches"] == 600 and result["risk_level"] == "high"
    assert result["suspicious_records"] > 0
    # Only counts, distances and row numbers are returned — never record values.
    flat = str(result)
    assert str(real["income"].iloc[0]) not in flat


def test_membership_inference_requires_holdout():
    real, synth = make_customers(500, 4), make_customers(500, 5)
    skipped = run_privacy(real, synth, KINDS, run_membership_inference=True)
    assert skipped["membership_inference"]["status"] == "skipped"
    holdout = make_customers(300, 6)
    done = run_privacy(real, synth, KINDS, holdout=holdout, run_membership_inference=True)
    mia = done["membership_inference"]
    assert mia["status"] == "completed" and 0.35 < mia["auc"] < 0.65
    assert done["baseline_source"].startswith("supplied holdout")


def test_membership_inference_detects_memorisation():
    real, holdout = make_customers(500, 7), make_customers(300, 8)
    synth = real.copy()  # perfectly memorised training data
    result = run_privacy(real, synth, KINDS, holdout=holdout, run_membership_inference=True)
    assert result["membership_inference"]["auc"] > 0.9 and result["risk_level"] == "high"


def test_fairness_representation_and_performance():
    real = make_customers(1200, 9)
    synth = make_customers(1200, 10)
    synth = synth[~((synth["group"] == "b") & (np.arange(len(synth)) % 3 != 0))]  # underrepresent group b
    _, artefacts = run_ml_utility(real, synth, KINDS, target="target", models=["linear"], compute_shap=False)
    result = run_fairness(real, synth, KINDS, subgroup="group", target="target", ml_artefacts=artefacts)
    rep = {r["group"]: r for r in result["representation"]}
    assert rep["b"]["status"] == "under"
    assert any("'b' is underrepresented" in f for f in result["findings"])
    experiments = result["performance"]["experiments"]
    assert set(experiments) == {"trtr", "tstr", "combined"}
    assert "recall" in experiments["trtr"]["disparities"]
    assert "does not establish legal" in result["disclaimer"]


def test_numeric_subgroup_is_binned_and_target_subgroup_rejected():
    real, synth = make_customers(800, 11), make_customers(800, 12)
    result = run_fairness(real, synth, KINDS, subgroup="age", target=None)
    assert len(result["representation"]) == 4
    assert any("quartiles" in w for w in result["warnings"])
    with pytest.raises(ValidationFailedError):
        run_fairness(real, synth, KINDS, subgroup="target", target="target")
