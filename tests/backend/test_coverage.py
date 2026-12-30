"""Coverage and rare-pattern detection."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.services.coverage import run_coverage

rng = np.random.default_rng(7)


def _frame(n: int, older_share: float, include_islands: bool, seed: int) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    older = r.random(n) < older_share
    age = np.where(older, r.integers(56, 85, n), r.integers(18, 55, n))
    regions = ["north", "south", "east", "islands"] if include_islands else ["north", "south", "east"]
    probs = [0.4, 0.3, 0.22, 0.08] if include_islands else [0.43, 0.33, 0.24]
    return pd.DataFrame(
        {
            "age": age.astype(float),
            "region": r.choice(regions, n, p=probs),
            "spend": r.gamma(2, 50, n),
            "segment": r.choice(["x", "y"], n),
        }
    )


KINDS = {"age": "numerical", "region": "categorical", "spend": "numerical", "segment": "categorical"}


def test_detects_underrepresented_age_tail_and_missing_category():
    real = _frame(3000, older_share=0.18, include_islands=True, seed=1)
    synth = _frame(3000, older_share=0.04, include_islands=False, seed=2)
    result = run_coverage(real, synth, KINDS, seed=0)
    gaps = result["gaps"]
    islands = next(g for g in gaps if g["type"] == "category" and g["values"] == ["islands"])
    assert islands["synthetic_pct"] == 0 and islands["severity"] == "high"
    assert "never sees this segment" in islands["impact"]
    age_gaps = [g for g in gaps if g["features"] == ["age"] and g["type"] in ("numeric_range", "tail")]
    assert age_gaps, "the older-customer underrepresentation should be reported"
    assert any(g["real_pct"] > 2 * g["synthetic_pct"] for g in age_gaps)
    assert result["n_gaps"] >= 2
    assert result["coverage_score"] < 95


def test_faithful_synthetic_has_few_material_gaps():
    real = _frame(3000, 0.18, True, seed=3)
    synth = _frame(3000, 0.18, True, seed=4)
    result = run_coverage(real, synth, KINDS, seed=0)
    high = [g for g in result["gaps"] if g["severity"] == "high" and g["direction"] == "under"]
    assert not high
    assert result["coverage_score"] > 95


def test_rare_segments_below_support_are_ignored():
    real = pd.DataFrame({"c": ["common"] * 2000 + ["tiny"] * 3, "x": rng.normal(0, 1, 2003)})
    synth = pd.DataFrame({"c": ["common"] * 2003, "x": rng.normal(0, 1, 2003)})
    result = run_coverage(real, synth, {"c": "categorical", "x": "numerical"}, seed=0)
    assert not any(g.get("values") == ["tiny"] for g in result["gaps"])


def test_combination_gap_is_found():
    n = 4000
    a = rng.choice(["p", "q"], n)
    b = rng.choice(["u", "v"], n)
    real = pd.DataFrame({"a": a, "b": b})
    synth = real[~((real["a"] == "p") & (real["b"] == "u"))].sample(n, replace=True, random_state=0)
    result = run_coverage(real, synth, {"a": "categorical", "b": "categorical"}, seed=0)
    combo = [g for g in result["gaps"] if g["type"] == "combination"]
    assert combo and combo[0]["values"] == ["p", "u"] and combo[0]["synthetic_pct"] == 0


def test_minority_class_and_anomaly_sections():
    real = _frame(2000, 0.18, True, seed=5)
    real["target"] = np.where(rng.random(2000) < 0.2, "yes", "no")
    synth = _frame(2000, 0.18, True, seed=6)
    synth["target"] = np.where(rng.random(2000) < 0.05, "yes", "no")
    kinds = {**KINDS, "target": "categorical"}
    result = run_coverage(real, synth, kinds, target="target", seed=0)
    assert result["minority_class"]["minority_class"] == "yes"
    assert result["minority_class"]["minority_ratio"] < 0.5
    assert result["anomalies"]["isolation_forest"]["expected_rate_pct"] == 5
    assert "not necessarily meaningful" in result["anomalies"]["note"]
    assert result["clusters"]["k"] >= 2
