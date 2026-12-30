"""Subgroup representation and performance diagnostics.

The user chooses the subgroup column; Chasm never assumes which attributes are sensitive.
The output is diagnostic: it can reveal disparities but does not establish legal compliance
or prove that a model is fair.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, precision_score, recall_score

from app.core.errors import ValidationFailedError
from app.services.statistics import compare_categorical, compare_numeric
from app.utils.columns import analysis_kind
from app.utils.serialization import clean_float, display_value

MIN_GROUP_ROWS = 30
MAX_GROUPS = 20
MAX_FIDELITY_FEATURES = 20
DISCLAIMER = (
    "This fairness analysis is diagnostic. It highlights representation and performance differences between "
    "subgroups but does not establish legal or regulatory compliance and does not prove that a model is fair. "
    "Fairness metrics encode specific assumptions and can conflict with one another; interpret them with domain "
    "and legal expertise."
)


def _group_labels(series: pd.Series, kind: str, edges: np.ndarray | None = None) -> pd.Series:
    if analysis_kind(kind) == "numerical":
        assert edges is not None
        inner = edges[1:-1]
        labels = (
            [f"< {inner[0]:.4g}"]
            + [f"[{inner[i]:.4g}, {inner[i + 1]:.4g})" for i in range(len(inner) - 1)]
            + [f"≥ {inner[-1]:.4g}"]
        )
        codes = np.searchsorted(inner, series.to_numpy(dtype=float), side="right")
        out = pd.Series([labels[c] for c in codes], index=series.index, dtype=object)
        return out.where(series.notna(), "(missing)")
    return series.map(display_value)


def _rate_table(real_groups: pd.Series, synth_groups: pd.Series) -> list[dict[str, Any]]:
    r = real_groups.value_counts(normalize=True)
    s = synth_groups.value_counts(normalize=True)
    rows = []
    for group in list(r.index[:MAX_GROUPS]):
        ratio = s.get(group, 0.0) / r[group] if r[group] else None
        flag = (
            "missing"
            if s.get(group, 0.0) == 0
            else "under"
            if ratio is not None and ratio < 0.8
            else "over"
            if ratio is not None and ratio > 1.25
            else "ok"
        )
        rows.append(
            {
                "group": group,
                "real_pct": clean_float(100 * r[group], 4),
                "synthetic_pct": clean_float(100 * s.get(group, 0.0), 4),
                "ratio": clean_float(ratio, 4),
                "real_count": int((real_groups == group).sum()),
                "status": flag,
            }
        )
    return rows


def _target_by_group(
    real: pd.DataFrame,
    synth: pd.DataFrame,
    real_groups: pd.Series,
    synth_groups: pd.Series,
    target: str,
    task: str,
    positive: str | None,
    groups: list[str],
) -> list[dict[str, Any]]:
    rows = []
    for group in groups:
        r_t = real.loc[real_groups == group, target].dropna()
        s_t = synth.loc[synth_groups == group, target].dropna()
        entry: dict[str, Any] = {"group": group, "n_real": len(r_t), "n_synthetic": len(s_t)}
        if task == "regression":
            entry["real_mean"] = clean_float(r_t.astype(float).mean()) if len(r_t) else None
            entry["synthetic_mean"] = clean_float(s_t.astype(float).mean()) if len(s_t) else None
        elif positive is not None:
            entry["real_positive_rate"] = clean_float((r_t.astype(str) == positive).mean()) if len(r_t) else None
            entry["synthetic_positive_rate"] = clean_float((s_t.astype(str) == positive).mean()) if len(s_t) else None
        else:
            if len(r_t) and len(s_t):
                entry["target_tvd"] = compare_categorical(r_t.astype(str), s_t.astype(str))["metrics"].get("tvd")
        entry["reliable"] = len(r_t) >= MIN_GROUP_ROWS and len(s_t) >= MIN_GROUP_ROWS
        rows.append(entry)
    return rows


def _fidelity_by_group(
    real: pd.DataFrame,
    synth: pd.DataFrame,
    real_groups: pd.Series,
    synth_groups: pd.Series,
    kinds: dict[str, str],
    subgroup: str,
    groups: list[str],
) -> list[dict[str, Any]]:
    features = [c for c in kinds if c != subgroup][:MAX_FIDELITY_FEATURES]
    rows = []
    for group in groups:
        r_part, s_part = real[real_groups == group], synth[synth_groups == group]
        if len(r_part) < MIN_GROUP_ROWS or len(s_part) < MIN_GROUP_ROWS:
            rows.append(
                {
                    "group": group,
                    "mean_similarity": None,
                    "reliable": False,
                    "reason": f"Fewer than {MIN_GROUP_ROWS} rows in one dataset.",
                }
            )
            continue
        sims = []
        worst: tuple[float, str] | None = None
        for column in features:
            cmp = (
                compare_numeric(r_part[column], s_part[column])
                if analysis_kind(kinds[column]) == "numerical"
                else compare_categorical(r_part[column], s_part[column])
            )
            if cmp["similarity"] is not None:
                sims.append(cmp["similarity"])
                if worst is None or cmp["similarity"] < worst[0]:
                    worst = (cmp["similarity"], column)
        rows.append(
            {
                "group": group,
                "mean_similarity": clean_float(np.mean(sims)) if sims else None,
                "least_similar_feature": worst[1] if worst else None,
                "least_similarity": clean_float(worst[0]) if worst else None,
                "reliable": True,
            }
        )
    return rows


def _performance_by_group(
    y_true: pd.Series, y_pred: np.ndarray, groups: pd.Series, task: str, positive: str | None, group_order: list[str]
) -> list[dict[str, Any]]:
    rows = []
    y_pred_s = pd.Series(y_pred, index=y_true.index)
    for group in group_order:
        mask = (groups == group).to_numpy()
        n = int(mask.sum())
        entry: dict[str, Any] = {"group": group, "n": n, "reliable": n >= MIN_GROUP_ROWS}
        if n == 0:
            rows.append(entry)
            continue
        t, p = y_true[mask], y_pred_s[mask]
        if task == "regression":
            entry["mae"] = clean_float(mean_absolute_error(t.astype(float), p.astype(float)))
            entry["rmse"] = clean_float(float(np.sqrt(np.mean((t.astype(float) - p.astype(float)) ** 2))))
        else:
            entry["accuracy"] = clean_float(accuracy_score(t, p))
            if positive is not None:
                tp, pp = (t == positive).to_numpy(), (p == positive).to_numpy()
                entry["precision"] = clean_float(precision_score(tp, pp, zero_division=0)) if pp.any() else None
                entry["recall"] = clean_float(recall_score(tp, pp, zero_division=0)) if tp.any() else None
                entry["f1"] = clean_float(f1_score(tp, pp, zero_division=0))
                entry["selection_rate"] = clean_float(pp.mean())
                entry["base_rate"] = clean_float(tp.mean())
            else:
                labels = sorted(set(t) | set(p))
                entry["precision"] = clean_float(precision_score(t, p, average="macro", zero_division=0, labels=labels))
                entry["recall"] = clean_float(recall_score(t, p, average="macro", zero_division=0, labels=labels))
                entry["f1"] = clean_float(f1_score(t, p, average="macro", zero_division=0, labels=labels))
        rows.append(entry)
    return rows


def _disparity(rows: list[dict[str, Any]], metric: str) -> dict[str, Any] | None:
    values = [(r[metric], r["group"]) for r in rows if r.get("reliable") and r.get(metric) is not None]
    if len(values) < 2:
        return None
    best, worst = max(values), min(values)
    return {
        "metric": metric,
        "difference": clean_float(best[0] - worst[0], 4),
        "ratio": clean_float(worst[0] / best[0], 4) if best[0] else None,
        "best_group": best[1],
        "worst_group": worst[1],
    }


def run_fairness(
    real: pd.DataFrame,
    synth: pd.DataFrame,
    kinds: dict[str, str],
    *,
    subgroup: str,
    target: str | None = None,
    ml_artefacts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if subgroup not in kinds:
        raise ValidationFailedError(
            f"Subgroup column '{subgroup}' is not among the analysed columns.", code="invalid_subgroup"
        )
    if subgroup == target:
        raise ValidationFailedError("The subgroup column must differ from the target column.", code="invalid_subgroup")
    warnings: list[str] = []
    kind = kinds[subgroup]
    edges = None
    if analysis_kind(kind) == "numerical":
        edges = np.unique(np.quantile(real[subgroup].dropna(), [0, 0.25, 0.5, 0.75, 1]))
        if len(edges) < 3:
            raise ValidationFailedError(
                "The numerical subgroup column has too few distinct values to form groups.", code="invalid_subgroup"
            )
        warnings.append(f"'{subgroup}' is numerical; groups are its real-data quartiles.")
    real_groups = _group_labels(real[subgroup], kind, edges)
    synth_groups = _group_labels(synth[subgroup], kind, edges)
    if real_groups.nunique() > MAX_GROUPS:
        warnings.append(f"Only the {MAX_GROUPS} most frequent groups are shown.")
    representation = _rate_table(real_groups, synth_groups)
    groups = [row["group"] for row in representation]
    small = [row["group"] for row in representation if row["real_count"] < MIN_GROUP_ROWS]
    if small:
        warnings.append(
            f"{len(small)} group(s) have fewer than {MIN_GROUP_ROWS} real rows; their metrics are unreliable."
        )

    task = ml_artefacts.get("task") if ml_artefacts else None
    positive = ml_artefacts.get("positive") if ml_artefacts else None
    if target and task is None:
        task = "classification" if analysis_kind(kinds[target]) == "categorical" else "regression"
    target_rows = (
        _target_by_group(real, synth, real_groups, synth_groups, target, task, positive, groups) if target else []
    )
    fidelity_rows = _fidelity_by_group(real, synth, real_groups, synth_groups, kinds, subgroup, groups)

    performance: dict[str, Any] | None = None
    findings: list[str] = []
    if ml_artefacts and ml_artefacts.get("predictions"):
        model = ml_artefacts["primary_model"]
        preds = ml_artefacts["predictions"].get(model, {})
        x_test, y_test = ml_artefacts["x_test"], ml_artefacts["y_test"]
        if subgroup in x_test.columns:
            test_groups = _group_labels(x_test[subgroup], kind, edges)
            by_experiment: dict[str, Any] = {}
            for experiment, predicted in preds.items():
                rows = _performance_by_group(y_test, predicted, test_groups, task, positive, groups)
                metrics = ["recall", "selection_rate", "accuracy", "f1"] if task == "classification" else ["mae"]
                disparities = {m: _disparity(rows, m) for m in metrics}
                by_experiment[experiment] = {"groups": rows, "disparities": {k: v for k, v in disparities.items() if v}}
            performance = {"model": model, "experiments": by_experiment, "task": task}
            trtr = by_experiment.get("trtr", {}).get("disparities", {})
            tstr = by_experiment.get("tstr", {}).get("disparities", {})
            for metric in ("recall", "accuracy", "mae"):
                if metric in trtr and metric in tstr:
                    delta = (tstr[metric]["difference"] or 0) - (trtr[metric]["difference"] or 0)
                    if delta > 0.05:
                        # _disparity labels the highest value "best"; for an error metric that group is worst.
                        worst = tstr[metric]["best_group" if metric == "mae" else "worst_group"]
                        findings.append(
                            f"Training on synthetic data widens the between-group {metric} gap from "
                            f"{trtr[metric]['difference']:.3f} to {tstr[metric]['difference']:.3f} "
                            f"(worst group: {worst})."
                        )
                    elif delta < -0.05:
                        lower_is_better = metric == "mae"
                        trtr_worst = trtr[metric]["best_group" if lower_is_better else "worst_group"]
                        rows_trtr = {r["group"]: r for r in by_experiment["trtr"]["groups"]}
                        rows_tstr = by_experiment["tstr"]["groups"]
                        worse_everywhere = all(
                            r.get(metric) is not None
                            and rows_trtr.get(r["group"], {}).get(metric) is not None
                            and (
                                (r[metric] > rows_trtr[r["group"]][metric])
                                if lower_is_better
                                else (r[metric] < rows_trtr[r["group"]][metric])
                            )
                            for r in rows_tstr
                            if r.get("reliable")
                        )
                        if worse_everywhere:
                            findings.append(
                                f"The between-group {metric} gap shrinks from "
                                f"{trtr[metric]['difference']:.3f} to {tstr[metric]['difference']:.3f} "
                                f"only because {metric} gets worse for every group when training on "
                                "synthetic data — not because the model became fairer."
                            )
                        else:
                            findings.append(
                                f"Training on synthetic data narrows the between-group {metric} gap "
                                f"from {trtr[metric]['difference']:.3f} to "
                                f"{tstr[metric]['difference']:.3f} (previously worst group: {trtr_worst})."
                            )
        else:
            warnings.append("Subgroup column is not a model feature; per-group model performance is unavailable.")
    elif target:
        warnings.append("ML utility results are unavailable, so per-group model performance was not computed.")

    for row in representation:
        if row["status"] == "missing":
            findings.append(
                f"Group '{row['group']}' ({row['real_pct']:.1f}% of real data) is absent from the synthetic data."
            )
        elif row["status"] == "under":
            findings.append(
                f"Group '{row['group']}' is underrepresented: {row['synthetic_pct']:.1f}% synthetic vs "
                f"{row['real_pct']:.1f}% real."
            )
    for row in target_rows:
        if (
            row.get("reliable")
            and row.get("real_positive_rate") is not None
            and row.get("synthetic_positive_rate") is not None
        ):
            gap = row["synthetic_positive_rate"] - row["real_positive_rate"]
            if abs(gap) >= 0.05:
                findings.append(
                    f"In group '{row['group']}', the positive-outcome rate is "
                    f"{100 * row['synthetic_positive_rate']:.1f}% in synthetic data vs "
                    f"{100 * row['real_positive_rate']:.1f}% in real data."
                )
    fairness_metrics_note = (
        "Demographic-parity (selection-rate) and equal-opportunity (recall) differences are computed for binary "
        "classification only, across groups with ≥ 30 test rows."
        if task == "classification" and positive
        else "Group-rate fairness indicators need a binary classification target; "
        "only per-group accuracy/error is shown."
    )
    return {
        "subgroup_column": subgroup,
        "subgroup_kind": kind,
        "target": target,
        "representation": representation,
        "target_by_group": target_rows,
        "fidelity_by_group": fidelity_rows,
        "performance": performance,
        "findings": findings,
        "fairness_metrics_note": fairness_metrics_note,
        "disclaimer": DISCLAIMER,
        "warnings": warnings,
    }
