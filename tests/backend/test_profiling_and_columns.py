"""Column-kind inference, coercion and profiling."""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.services.profiling import profile_dataframe
from app.utils.columns import coerce_column, infer_kind, prepare_frame


def test_infer_kinds_cover_edge_cases():
    n = 100
    frame = pd.DataFrame(
        {
            "customer_id": np.arange(1000, 1000 + n),
            "constant": ["x"] * n,
            "empty": [np.nan] * n,
            "flag": np.tile([0, 1], n // 2),
            "amount": np.linspace(0, 99, n) + 0.5,
            "numeric_text": [str(i) for i in range(n - 2)] + ["?", "n/a"],
            "joined": pd.date_range("2020-01-01", periods=n, freq="D").strftime("%Y-%m-%d"),
            "free_text": [f"comment number {i}" for i in range(n)],
            "colour": np.tile(["red", "blue", "green", "blue"], n // 4),
        }
    )
    kinds = {c: infer_kind(frame[c]) for c in frame.columns}
    assert kinds == {
        "customer_id": "identifier",
        "constant": "constant",
        "empty": "empty",
        "flag": "categorical",
        "amount": "numerical",
        "numeric_text": "numerical",
        "joined": "datetime",
        "free_text": "identifier",
        "colour": "categorical",
    }


def test_coerce_categorical_unifies_integral_floats():
    real = coerce_column(pd.Series([1, 2, np.nan]), "categorical")
    synth = coerce_column(pd.Series([1.0, 2.0, 2.0]), "categorical")
    assert set(real.dropna()) == set(synth) == {"1", "2"}
    assert real.isna().sum() == 1


def test_coerce_datetime_to_days():
    days = coerce_column(pd.Series(["1970-01-02", "1970-01-11", "bad"]), "datetime")
    assert days.iloc[0] == 1.0 and days.iloc[1] == 10.0 and np.isnan(days.iloc[2])


def test_prepare_frame_normalises_categories():
    frame = pd.DataFrame({"c": [" Yes", "yes", "NO"], "x": ["1", "2", "oops"]})
    prepared = prepare_frame(frame, {"c": "categorical", "x": "numerical"}, normalize_categories=True)
    assert list(prepared["c"]) == ["yes", "yes", "no"]
    assert prepared["x"].isna().sum() == 1


def test_profile_detects_duplicates_missing_outliers_and_imbalance():
    rng = np.random.default_rng(0)
    values = np.concatenate([rng.normal(50, 5, 195), [500, 600, -300, 400, 700]])
    frame = pd.DataFrame(
        {
            "value": values,
            "label": ["common"] * 190 + ["rare"] * 10,
            "maybe": [np.nan if i % 4 == 0 else i for i in range(200)],
        }
    )
    frame = pd.concat([frame, frame.iloc[:3]], ignore_index=True)
    profile = profile_dataframe(frame)
    assert profile["n_duplicate_rows"] == 3
    value = next(c for c in profile["columns"] if c["name"] == "value")
    assert value["numeric"]["n_outliers"] >= 5
    maybe = next(c for c in profile["columns"] if c["name"] == "maybe")
    assert maybe["n_missing"] == 51  # 50 plus one duplicated missing row
    balance = next(b for b in profile["class_balance"] if b["column"] == "label")
    assert balance["is_imbalanced"] and balance["minority_class"] == "rare"


def test_profile_small_dataset_warning():
    profile = profile_dataframe(pd.DataFrame({"a": [1, 2, 3], "b": ["x", "y", "x"]}))
    assert any("Only 3 rows" in w for w in profile["warnings"])
