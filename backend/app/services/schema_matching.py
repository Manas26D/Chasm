"""Schema matching between a real and a synthetic dataset.

Produces suggested column mappings and explicit reports of every mismatch: missing columns,
extra columns, incompatible kinds and differing category representations. Nothing is
ignored silently; the analysis records every unmapped column as a warning.
"""

from __future__ import annotations

import difflib
import re
from typing import Any

import pandas as pd

from app.core.errors import ValidationFailedError
from app.utils.columns import ANALYSABLE_KINDS, analysis_kind, coerce_column, infer_kinds

_NORMALISE = re.compile(r"[^a-z0-9]")
FUZZY_CUTOFF = 0.8
MAX_CATEGORY_EXAMPLES = 10


def _normalise_name(name: str) -> str:
    return _NORMALISE.sub("", name.casefold())


def suggest_mapping(real_columns: list[str], synthetic_columns: list[str]) -> dict[str, dict[str, Any]]:
    """Map each real column to a synthetic column: exact, then normalised, then fuzzy match."""
    available = list(synthetic_columns)
    mapping: dict[str, dict[str, Any]] = {}

    for column in real_columns:  # exact
        if column in available:
            mapping[column] = {"synthetic": column, "method": "exact", "confidence": 1.0}
            available.remove(column)

    normalised = {_normalise_name(c): c for c in available}
    for column in real_columns:  # case/punctuation-insensitive
        if column in mapping:
            continue
        match = normalised.get(_normalise_name(column))
        if match and match in available:
            mapping[column] = {"synthetic": match, "method": "normalized", "confidence": 0.95}
            available.remove(match)

    for column in real_columns:  # fuzzy
        if column in mapping or not available:
            continue
        candidates = {_normalise_name(c): c for c in available}
        close = difflib.get_close_matches(_normalise_name(column), list(candidates), n=1, cutoff=FUZZY_CUTOFF)
        if close:
            match = candidates[close[0]]
            ratio = difflib.SequenceMatcher(None, _normalise_name(column), close[0]).ratio()
            mapping[column] = {"synthetic": match, "method": "fuzzy", "confidence": round(ratio, 3)}
            available.remove(match)
    return mapping


def _category_differences(real: pd.Series, synthetic: pd.Series) -> dict[str, Any] | None:
    real_values = set(coerce_column(real, "categorical").dropna().unique())
    synth_values = set(coerce_column(synthetic, "categorical").dropna().unique())
    only_real = sorted(real_values - synth_values, key=str)
    only_synth = sorted(synth_values - real_values, key=str)
    if not only_real and not only_synth:
        return None
    # Representation differences: values that match after case-folding/trimming.
    folded_real = {str(v).casefold().strip(): v for v in only_real}
    case_only = [
        {"real": folded_real[str(v).casefold().strip()], "synthetic": v}
        for v in only_synth
        if str(v).casefold().strip() in folded_real
    ]
    return {
        "missing_in_synthetic": [str(v) for v in only_real[:MAX_CATEGORY_EXAMPLES]],
        "n_missing_in_synthetic": len(only_real),
        "unseen_in_synthetic": [str(v) for v in only_synth[:MAX_CATEGORY_EXAMPLES]],
        "n_unseen_in_synthetic": len(only_synth),
        "case_or_whitespace_variants": case_only[:MAX_CATEGORY_EXAMPLES],
    }


def match_schemas(real_df: pd.DataFrame, synthetic_df: pd.DataFrame) -> dict[str, Any]:
    real_kinds = infer_kinds(real_df)
    synth_kinds = infer_kinds(synthetic_df)
    real_columns = [str(c) for c in real_df.columns]
    synth_columns = [str(c) for c in synthetic_df.columns]
    mapping = suggest_mapping(real_columns, synth_columns)
    mapped_synth = {m["synthetic"] for m in mapping.values()}

    columns: list[dict[str, Any]] = []
    issues: list[dict[str, Any]] = []
    for column in real_columns:
        suggestion = mapping.get(column)
        real_kind = real_kinds[column]
        entry: dict[str, Any] = {
            "real_column": column,
            "real_kind": real_kind,
            "synthetic_column": suggestion["synthetic"] if suggestion else None,
            "synthetic_kind": synth_kinds[suggestion["synthetic"]] if suggestion else None,
            "match_method": suggestion["method"] if suggestion else None,
            "confidence": suggestion["confidence"] if suggestion else None,
            "compatible": False,
            "include_by_default": False,
            "category_differences": None,
            "notes": [],
        }
        if not suggestion:
            entry["notes"].append("No corresponding synthetic column found.")
            issues.append(
                {
                    "type": "missing_column",
                    "severity": "high",
                    "column": column,
                    "message": f"Real column '{column}' has no counterpart in the synthetic dataset.",
                }
            )
            columns.append(entry)
            continue

        synth_column = suggestion["synthetic"]
        synth_kind = synth_kinds[synth_column]
        if suggestion["method"] != "exact":
            entry["notes"].append(f"Matched by {suggestion['method']} name similarity; confirm the mapping.")
        real_k, synth_k = analysis_kind(real_kind), analysis_kind(synth_kind)
        analysable = real_kind in ANALYSABLE_KINDS
        if not analysable:
            entry["notes"].append(f"Real column is '{real_kind}' and is excluded from analysis by default.")
            entry["compatible"] = True
        elif synth_kind == "identifier":
            entry["notes"].append(
                "Synthetic column looks like an identifier (nearly all values unique); "
                "it is excluded by default. Include it manually if this is expected."
            )
            issues.append(
                {
                    "type": "type_mismatch",
                    "severity": "medium",
                    "column": column,
                    "message": f"'{column}' is {real_kind} in real data but looks like an identifier "
                    "in synthetic data.",
                }
            )
        elif synth_kind in ("constant", "empty"):
            entry["compatible"] = True
            entry["include_by_default"] = True
            entry["notes"].append(f"Synthetic column is {synth_kind}: it carries no variation.")
            issues.append(
                {
                    "type": "degenerate_column",
                    "severity": "high",
                    "column": column,
                    "message": f"Synthetic column '{synth_column}' is {synth_kind}.",
                }
            )
        elif real_k != synth_k and synth_kind in ANALYSABLE_KINDS:
            # Numeric in one, categorical in the other. Usable only if values coerce cleanly.
            numeric_rate = pd.to_numeric(synthetic_df[synth_column].dropna(), errors="coerce").notna().mean()
            entry["compatible"] = bool(real_k == "numerical" and numeric_rate >= 0.95) or real_k == "categorical"
            entry["include_by_default"] = entry["compatible"]
            entry["notes"].append(
                f"Kind differs: real is {real_kind}, synthetic is {synth_kind}. "
                f"Synthetic values will be read as {real_kind}."
            )
            issues.append(
                {
                    "type": "type_mismatch",
                    "severity": "medium" if entry["compatible"] else "high",
                    "column": column,
                    "message": f"'{column}' is {real_kind} in real data but {synth_kind} in synthetic data.",
                }
            )
        else:
            entry["compatible"] = True
            entry["include_by_default"] = True

        if real_k == "categorical" and analysable:
            diff = _category_differences(real_df[column], synthetic_df[synth_column])
            entry["category_differences"] = diff
            if diff and diff["case_or_whitespace_variants"]:
                issues.append(
                    {
                        "type": "category_representation",
                        "severity": "medium",
                        "column": column,
                        "message": f"'{column}' has categories that differ only by case or whitespace "
                        "(enable category normalisation to merge them).",
                    }
                )
            elif diff and diff["n_unseen_in_synthetic"]:
                issues.append(
                    {
                        "type": "unseen_categories",
                        "severity": "low",
                        "column": column,
                        "message": f"Synthetic '{synth_column}' contains {diff['n_unseen_in_synthetic']} "
                        "category value(s) that never occur in the real data.",
                    }
                )
        columns.append(entry)

    extra = [c for c in synth_columns if c not in mapped_synth]
    for column in extra:
        issues.append(
            {
                "type": "extra_column",
                "severity": "low",
                "column": column,
                "message": f"Synthetic column '{column}' has no counterpart in the real dataset and is ignored.",
            }
        )

    return {
        "columns": columns,
        "extra_synthetic_columns": [{"name": c, "kind": synth_kinds[c]} for c in extra],
        "issues": issues,
        "n_matched": sum(1 for c in columns if c["synthetic_column"]),
        "n_real_columns": len(real_columns),
        "n_synthetic_columns": len(synth_columns),
        "suggested_mapping": {
            c["real_column"]: c["synthetic_column"]
            for c in columns
            if c["synthetic_column"] and c["include_by_default"]
        },
    }


def resolve_mapping(
    real_df: pd.DataFrame,
    synthetic_df: pd.DataFrame,
    column_mapping: dict[str, str] | None,
    excluded: list[str] | None,
    kind_overrides: dict[str, str] | None,
) -> dict[str, Any]:
    """Validate a user-supplied mapping and produce aligned, kind-annotated column sets.

    Returns ``{"pairs": {real: synth}, "kinds": {real: kind}, "warnings": [...], "unmapped": [...]}``.
    """
    excluded_set = set(excluded or [])
    real_kinds = infer_kinds(real_df)
    if column_mapping is None:
        column_mapping = match_schemas(real_df, synthetic_df)["suggested_mapping"]

    unknown_real = [c for c in column_mapping if c not in real_df.columns]
    unknown_synth = [s for s in column_mapping.values() if s not in synthetic_df.columns]
    if unknown_real or unknown_synth:
        raise ValidationFailedError(
            "The column mapping refers to columns that do not exist.",
            code="invalid_mapping",
            details={"unknown_real_columns": unknown_real[:20], "unknown_synthetic_columns": unknown_synth[:20]},
        )
    targets = list(column_mapping.values())
    duplicated = sorted({t for t in targets if targets.count(t) > 1})
    if duplicated:
        raise ValidationFailedError(
            "Several real columns are mapped to the same synthetic column.",
            code="invalid_mapping",
            details={"synthetic_columns": duplicated},
        )

    warnings: list[str] = []
    pairs: dict[str, str] = {}
    kinds: dict[str, str] = {}
    for real_col, synth_col in column_mapping.items():
        if real_col in excluded_set:
            continue
        kind = (kind_overrides or {}).get(real_col, real_kinds[real_col])
        if kind not in ANALYSABLE_KINDS:
            warnings.append(f"Column '{real_col}' ({kind}) is not analysed.")
            continue
        pairs[real_col] = synth_col
        kinds[real_col] = kind

    unmapped = [
        c
        for c in real_df.columns
        if c not in column_mapping and c not in excluded_set and real_kinds[c] in ANALYSABLE_KINDS
    ]
    if unmapped:
        warnings.append(
            f"{len(unmapped)} real column(s) have no synthetic counterpart and are not compared: "
            + ", ".join(unmapped[:10])
            + ("…" if len(unmapped) > 10 else "")
        )
    if not pairs:
        raise ValidationFailedError(
            "No analysable columns are mapped between the two datasets.", code="no_mapped_columns"
        )
    return {"pairs": pairs, "kinds": kinds, "warnings": warnings, "unmapped": unmapped}
