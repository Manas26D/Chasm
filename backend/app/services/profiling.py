"""Dataset profiling: column kinds, summary statistics, missingness, duplicates, outliers, imbalance."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from app.utils.columns import coerce_column, infer_kinds
from app.utils.serialization import clean_float, display_value

TOP_CATEGORIES = 20
IMBALANCE_MAX_CLASSES = 20
# A class below this share (or a majority/minority ratio above IMBALANCE_RATIO) is flagged.
IMBALANCE_MINORITY_SHARE = 0.10
IMBALANCE_RATIO = 5.0


def _numeric_summary(values: pd.Series) -> dict[str, Any]:
    clean = values.dropna()
    if clean.empty:
        return {}
    q1, median, q3 = np.percentile(clean, [25, 50, 75])
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    n_outliers = int(((clean < lower) | (clean > upper)).sum()) if iqr > 0 else 0
    histogram_counts, edges = np.histogram(clean, bins=min(20, max(5, int(np.sqrt(clean.nunique())))))
    return {
        "mean": clean_float(clean.mean()),
        "median": clean_float(median),
        "std": clean_float(clean.std(ddof=1)) if len(clean) > 1 else None,
        "min": clean_float(clean.min()),
        "max": clean_float(clean.max()),
        "q1": clean_float(q1),
        "q3": clean_float(q3),
        "skewness": clean_float(clean.skew()) if len(clean) > 2 else None,
        "n_zeros": int((clean == 0).sum()),
        "n_outliers": n_outliers,
        "outlier_pct": clean_float(100 * n_outliers / len(clean), 3),
        "outlier_bounds": [clean_float(lower), clean_float(upper)],
        "histogram": [
            {"start": clean_float(edges[i]), "end": clean_float(edges[i + 1]), "count": int(histogram_counts[i])}
            for i in range(len(histogram_counts))
        ],
    }


def _categorical_summary(values: pd.Series) -> dict[str, Any]:
    counts = values.value_counts(dropna=True)
    total = int(counts.sum())
    top = [
        {"value": display_value(v), "count": int(c), "pct": clean_float(100 * c / total, 3) if total else 0.0}
        for v, c in counts.head(TOP_CATEGORIES).items()
    ]
    return {
        "n_categories": int(len(counts)),
        "top_categories": top,
        "other_count": int(counts.iloc[TOP_CATEGORIES:].sum()),
    }


def class_balance(values: pd.Series) -> dict[str, Any] | None:
    counts = values.dropna().astype(str).value_counts()
    if len(counts) < 2 or len(counts) > IMBALANCE_MAX_CLASSES:
        return None
    total = counts.sum()
    minority_share = counts.min() / total
    ratio = counts.max() / counts.min()
    return {
        "n_classes": int(len(counts)),
        "majority_class": str(counts.index[0]),
        "minority_class": str(counts.index[-1]),
        "minority_pct": clean_float(100 * minority_share, 3),
        "imbalance_ratio": clean_float(ratio, 3),
        "is_imbalanced": bool(minority_share < IMBALANCE_MINORITY_SHARE or ratio > IMBALANCE_RATIO),
        "classes": [
            {"value": str(k), "count": int(v), "pct": clean_float(100 * v / total, 3)} for k, v in counts.items()
        ],
    }


def profile_dataframe(df: pd.DataFrame) -> dict[str, Any]:
    kinds = infer_kinds(df)
    n_rows = len(df)
    columns: list[dict[str, Any]] = []
    imbalance: list[dict[str, Any]] = []

    for column in df.columns:
        raw = df[column]
        kind = kinds[column]
        n_missing = int(raw.isna().sum())
        warnings: list[str] = []
        entry: dict[str, Any] = {
            "name": column,
            "kind": kind,
            "dtype": str(raw.dtype),
            "n_missing": n_missing,
            "missing_pct": clean_float(100 * n_missing / n_rows, 3) if n_rows else 0.0,
            "n_unique": int(raw.nunique(dropna=True)),
            "numeric": None,
            "categorical": None,
            "warnings": warnings,
        }
        if kind in ("numerical", "datetime"):
            coerced = coerce_column(raw, kind)
            newly_missing = int(coerced.isna().sum()) - n_missing
            if newly_missing > 0:
                problem = (
                    "are not numbers, are infinite or exceed 1e150 in magnitude"
                    if kind == "numerical"
                    else "could not be parsed as dates"
                )
                warnings.append(f"{newly_missing} value(s) {problem} and are treated as missing.")
            entry["numeric"] = _numeric_summary(coerced)
            if kind == "datetime":
                warnings.append("Date values are analysed as days since 1970-01-01.")
        elif kind == "categorical":
            coerced = coerce_column(raw, kind)
            entry["categorical"] = _categorical_summary(coerced)
            balance = class_balance(coerced)
            if balance:
                imbalance.append({"column": column, **balance})
            if entry["n_unique"] > 100:
                warnings.append("High-cardinality categorical column; distribution metrics may be noisy.")
        elif kind == "identifier":
            warnings.append(
                "Looks like an identifier or free text (nearly all values unique); excluded from analysis by default."
            )
        elif kind == "constant":
            warnings.append("Constant column (a single distinct value); excluded from distribution comparisons.")
        elif kind == "empty":
            warnings.append("Every value is missing.")
        if entry["missing_pct"] and entry["missing_pct"] > 50:
            warnings.append("More than half of the values are missing.")
        columns.append(entry)

    n_duplicates = int(df.duplicated().sum())
    total_cells = n_rows * max(df.shape[1], 1)
    kind_counts: dict[str, int] = {}
    for kind in kinds.values():
        kind_counts[kind] = kind_counts.get(kind, 0) + 1

    dataset_warnings: list[str] = []
    if n_rows < 50:
        dataset_warnings.append(f"Only {n_rows} rows: statistical comparisons will have low reliability.")
    if n_duplicates:
        dataset_warnings.append(f"{n_duplicates} exact duplicate row(s) found.")

    return {
        "n_rows": n_rows,
        "n_columns": int(df.shape[1]),
        "n_duplicate_rows": n_duplicates,
        "duplicate_pct": clean_float(100 * n_duplicates / n_rows, 3) if n_rows else 0.0,
        "missing_cells": int(df.isna().sum().sum()),
        "missing_pct": clean_float(100 * df.isna().sum().sum() / total_cells, 3) if total_cells else 0.0,
        "memory_bytes": int(df.memory_usage(deep=True).sum()),
        "kind_counts": kind_counts,
        "columns": columns,
        "class_balance": imbalance,
        "warnings": dataset_warnings,
    }


def _preview_cell(value: Any) -> Any:
    if pd.isna(value):
        return None
    value = value.item() if hasattr(value, "item") else value
    if isinstance(value, float) and not np.isfinite(value):
        return str(value)  # JSON has no infinity; show it as text rather than corrupt the response
    return value


def preview_rows(df: pd.DataFrame, n_rows: int = 20) -> dict[str, Any]:
    head = df.head(n_rows)
    rows = [[_preview_cell(v) for v in row] for row in head.itertuples(index=False)]
    return {"columns": [str(c) for c in df.columns], "rows": rows, "total_rows": len(df)}
