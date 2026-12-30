"""Column-kind inference and dataframe preparation shared by all analysis modules.

Kinds
-----
numerical    continuous or many-valued numeric column
categorical  strings, booleans, and numeric columns with at most two distinct values
datetime     date-like strings; analysed as numeric "days since 1970-01-01"
identifier   near-unique keys / free text; excluded from analysis by default
constant     a single distinct value; excluded (no distribution to compare)
empty        all values missing; excluded
"""

from __future__ import annotations

import re
import warnings
from typing import Literal

import numpy as np
import pandas as pd

ColumnKind = Literal["numerical", "categorical", "datetime", "identifier", "constant", "empty"]
ANALYSABLE_KINDS: frozenset[str] = frozenset({"numerical", "categorical", "datetime"})

_ID_NAME = re.compile(r"(^|[_\s-])(id|uuid|guid|key|index|idx)$|^unnamed: ?\d+$", re.IGNORECASE)
_DATE_LIKE = re.compile(r"^\s*(\d{4}-\d{1,2}-\d{1,2}([ T]\d{1,2}:\d{2}(:\d{2})?)?|\d{1,2}/\d{1,2}/\d{2,4})\s*$")

# Numeric values at or beyond this magnitude are treated as missing (see coerce_column).
MAX_ABS_VALUE = 1e150

# Share of non-missing values that must parse for a string column to be numeric/datetime.
_PARSE_THRESHOLD = 0.95


# Text columns are first parse-tested on an evenly strided sample; the full column is parsed only when
# the sample comes close to the threshold. Striding follows the true rate even in sorted data.
_PARSE_SAMPLE = 2_000
_PARSE_SAMPLE_FLOOR = 0.8


def _numeric_parse_rate(values: pd.Series) -> float:
    if len(values) > 2 * _PARSE_SAMPLE:
        sample = values.iloc[:: len(values) // _PARSE_SAMPLE]
        if pd.to_numeric(sample, errors="coerce").notna().mean() < _PARSE_SAMPLE_FLOOR:
            return 0.0
    parsed = pd.to_numeric(values, errors="coerce")
    return float(parsed.notna().mean()) if len(values) else 0.0


def _datetime_parse_rate(values: pd.Series) -> float:
    sample = values.astype(str).head(500)
    if not sample.map(lambda v: bool(_DATE_LIKE.match(v))).mean() >= _PARSE_THRESHOLD:
        return 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(values, errors="coerce", format="mixed")
    return float(parsed.notna().mean())


def infer_kind(series: pd.Series) -> ColumnKind:
    non_null = series.dropna()
    if non_null.empty:
        return "empty"
    n_unique = int(non_null.nunique())
    if n_unique == 1:
        return "constant"
    if pd.api.types.is_bool_dtype(series):
        return "categorical"
    if pd.api.types.is_numeric_dtype(series):
        if n_unique <= 2:
            return "categorical"
        is_integer = bool(np.all(np.mod(non_null.to_numpy(dtype=float), 1) == 0))
        if is_integer and n_unique == len(non_null) and len(non_null) >= 20:
            # All-unique integers: keys if the name says so or they form a running sequence.
            ordered = np.sort(non_null.to_numpy(dtype=float))
            is_sequence = bool(np.all(np.diff(ordered) == 1))
            if _ID_NAME.search(str(series.name)) or is_sequence:
                return "identifier"
        return "numerical"
    # Object / string columns.
    as_text = non_null.astype(str)
    if _numeric_parse_rate(as_text) >= _PARSE_THRESHOLD:
        numeric = pd.to_numeric(as_text, errors="coerce")
        return "categorical" if numeric.nunique() <= 2 else "numerical"
    if _datetime_parse_rate(as_text) >= _PARSE_THRESHOLD:
        return "datetime"
    unique_ratio = n_unique / len(non_null)
    if len(non_null) >= 50 and unique_ratio > 0.9:
        return "identifier"
    if _ID_NAME.search(str(series.name)) and unique_ratio > 0.9:
        return "identifier"
    return "categorical"


def infer_kinds(df: pd.DataFrame) -> dict[str, ColumnKind]:
    return {str(column): infer_kind(df[column]) for column in df.columns}


def _label(value: object) -> object:
    if value is None or value is pd.NA or (isinstance(value, float) and np.isnan(value)):
        return np.nan
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    return str(value).strip()


def _categorical_labels(series: pd.Series) -> pd.Series:
    """Vectorised equivalent of ``series.map(_label)``.

    Pure-string columns (every text column read from CSV) use the string accessor; numeric and boolean
    dtypes hold one value type, so the label is computed once per distinct value. Mixed-type object
    columns keep the per-value path: a lookup table would merge True, 1 and 1.0, which hash equal.
    """
    missing = series.isna()
    if pd.api.types.is_object_dtype(series) or pd.api.types.is_string_dtype(series):
        if pd.api.types.infer_dtype(series, skipna=True) not in ("string", "empty"):
            return series.map(_label).astype(object)
        # Strip each distinct label once (safe: every value is a str, so no cross-type key collisions).
        codes, distinct = pd.factorize(series)
        stripped = np.array([str(v).strip() for v in distinct] + [np.nan], dtype=object)
        labels = pd.Series(stripped[codes], index=series.index)
    else:
        distinct = pd.unique(series[~missing])
        labels = series.map(dict(zip(distinct, (_label(v) for v in distinct), strict=True)))
    labels = labels.astype(object)
    if missing.any():
        labels[missing] = np.nan
    return labels


def coerce_column(series: pd.Series, kind: str) -> pd.Series:
    """Convert a raw column to the canonical representation for its kind.

    numerical  -> float64. Unparseable tokens, ±inf and magnitudes ≥ MAX_ABS_VALUE become NaN: no metric
                  is defined on infinity, and squaring larger values overflows float64.
    datetime   -> float64 days since epoch
    categorical-> object of strings, NaN preserved. Integral floats are rendered
                  without ".0" so "1" (real) and "1.0" (synthetic) are the same category.
    """
    if kind == "numerical":
        values = pd.to_numeric(series, errors="coerce").astype(float)
        return values.where(values.abs() < MAX_ABS_VALUE)  # NaN and ±inf fail the comparison too
    if kind == "datetime":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            parsed = pd.to_datetime(series, errors="coerce", format="mixed")
        try:
            parsed = parsed.dt.tz_localize(None)
        except (TypeError, AttributeError):
            pass
        epoch = pd.Timestamp("1970-01-01")
        return ((parsed - epoch) / pd.Timedelta(days=1)).astype(float)
    if kind == "categorical":
        return _categorical_labels(series)
    return series


def prepare_frame(df: pd.DataFrame, kinds: dict[str, str], *, normalize_categories: bool = False) -> pd.DataFrame:
    """Coerce every analysable column; drop columns whose kind is not analysable."""
    prepared: dict[str, pd.Series] = {}
    for column, kind in kinds.items():
        if kind not in ANALYSABLE_KINDS or column not in df.columns:
            continue
        series = coerce_column(df[column], kind)
        if kind == "categorical" and normalize_categories:
            series = series.str.casefold()  # labels are str or NaN; NaN passes through
        prepared[column] = series
    return pd.DataFrame(prepared, index=df.index)


def analysis_kind(kind: str) -> str:
    """Kind used by statistical tests: datetimes are compared as numbers."""
    return "numerical" if kind in ("numerical", "datetime") else kind
