"""Rare-pattern and coverage-gap detection.

Finds regions of the real data that are missing or underrepresented in the synthetic data:
category frequencies, numerical ranges and tails, minority classes, pairwise feature
combinations, k-means clusters, DBSCAN density pockets and anomaly-detector regions.

Only segments with enough real support (at least ``MIN_COUNT`` rows and ``MIN_SUPPORT`` of the
data) are evaluated, so that sampling noise in tiny segments is not reported as a gap.
Anomaly-based results are labelled exploratory: an outlier is not necessarily a meaningful
rare pattern, and may simply be noise or a data-entry error.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors

from app.utils.columns import analysis_kind
from app.utils.encoding import MixedEncoder
from app.utils.serialization import clean_float, display_value

MIN_SUPPORT = 0.005  # 0.5% of real rows
MIN_COUNT = 5
UNDER_RATIO = 0.8
OVER_RATIO = 1.5
MAX_COMBINATION_FEATURES = 12
MAX_COMBINATION_CARDINALITY = 20
MAX_GAPS_PER_TYPE = 30
KMEANS_RANGE = range(2, 9)
KMEANS_SELECTION_ROWS = 5_000
DBSCAN_MAX_ROWS = 3000
ANOMALY_QUANTILE = 0.05

METHODOLOGY = {
    "support_rule": f"Segments are evaluated only with ≥ {MIN_COUNT} real rows and ≥ {MIN_SUPPORT:.1%} of real data.",
    "representation_ratio": "synthetic share ÷ real share. < 0.8 underrepresented, 0 = missing entirely.",
    "severity": "high: missing segment with ≥ 1% real share, or ratio < 0.5 with ≥ 5% real share; "
    "medium: ratio < 0.5 or a missing smaller segment; low: ratio 0.5–0.8 or over-representation.",
    "numerical_segments": "Real-data deciles plus the lower 5% and upper 5% tails.",
    "combinations": "Pairs of features (categorical with ≤ 20 levels, numerical binned into real quartiles).",
    "clusters": "k-means on standardised real data (k chosen by silhouette, 2–8, on a sample of at most 5,000 "
    "rows, then refitted on all rows); synthetic rows are assigned to the nearest real centroid.",
    "density": "DBSCAN on a real sample (eps = 90th percentile of k-NN distances); small clusters are candidate "
    "rare patterns. Synthetic rows within eps of a core point inherit its cluster.",
    "anomaly": "Isolation Forest and Local Outlier Factor fitted on 80% of real rows; the other 20% gives the "
    "expected outlier rate. Exploratory only.",
    "coverage_score": "100 × mean overlap (Σ min(real share, synthetic share)) across category, numerical-segment, "
    "combination and cluster components.",
}


def _severity(real_share: float, ratio: float) -> str:
    if ratio == 0:
        return "high" if real_share >= 0.01 else "medium"
    if ratio < 0.5:
        return "high" if real_share >= 0.05 else "medium"
    if ratio < UNDER_RATIO:
        return "low"
    return "none"


def _impact(description: str, real_share: float, synth_share: float) -> str:
    if synth_share == 0:
        return (
            f"No synthetic records have {description}, although {100 * real_share:.1f}% of real records do. "
            "A model trained on this synthetic data never sees this segment and may perform poorly on it."
        )
    return (
        f"Only {100 * synth_share:.1f}% of synthetic records have {description}, versus "
        f"{100 * real_share:.1f}% of real records. Models trained on it see this segment "
        f"{real_share / synth_share:.1f}× less often and may be less reliable for it."
    )


def _gap(
    gap_type: str,
    features: list[str],
    description: str,
    real_count: int,
    real_share: float,
    synth_share: float,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    ratio = synth_share / real_share if real_share else math.inf
    if ratio > OVER_RATIO and synth_share - real_share >= 0.02:
        return {
            "type": gap_type,
            "direction": "over",
            "features": features,
            "description": description,
            "real_count": real_count,
            "real_pct": clean_float(100 * real_share, 4),
            "synthetic_pct": clean_float(100 * synth_share, 4),
            "ratio": clean_float(ratio, 4),
            "severity": "low",
            "impact": f"{description} is over-represented ({100 * synth_share:.1f}% synthetic vs "
            f"{100 * real_share:.1f}% real), which may bias models toward this segment.",
            **(extra or {}),
        }
    severity = _severity(real_share, ratio)
    if severity == "none":
        return None
    return {
        "type": gap_type,
        "direction": "under",
        "features": features,
        "description": description,
        "real_count": real_count,
        "real_pct": clean_float(100 * real_share, 4),
        "synthetic_pct": clean_float(100 * synth_share, 4),
        "ratio": clean_float(ratio, 4),
        "severity": severity,
        "impact": _impact(description, real_share, synth_share),
        **(extra or {}),
    }


def _supported(count: int, n_rows: int) -> bool:
    return count >= MIN_COUNT and count / n_rows >= MIN_SUPPORT


# --- Categories ------------------------------------------------------------------


def category_coverage(real: pd.DataFrame, synth: pd.DataFrame, columns: list[str]) -> tuple[list[dict], list[dict]]:
    gaps: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for column in columns:
        r = real[column].dropna().value_counts()
        s = synth[column].dropna().value_counts(normalize=True)
        n = int(r.sum())
        if n == 0:
            continue
        r_share = r / n
        overlap = float(sum(min(r_share.get(c, 0), s.get(c, 0)) for c in set(r_share.index) | set(s.index)))
        present = int(sum(1 for c in r.index if s.get(c, 0) > 0))
        summaries.append(
            {
                "column": column,
                "n_categories": int(len(r)),
                "n_covered": present,
                "coverage_pct": clean_float(100 * present / len(r), 3),
                "weighted_coverage_pct": clean_float(100 * sum(r_share[c] for c in r.index if s.get(c, 0) > 0), 3),
                "overlap": clean_float(overlap),
            }
        )
        for category, count in r.items():
            if not _supported(int(count), n):
                continue
            label = display_value(category)
            gap = _gap(
                "category",
                [column],
                f"{column} = '{label}'",
                int(count),
                float(r_share[category]),
                float(s.get(category, 0.0)),
                {"values": [label]},
            )
            if gap:
                gaps.append(gap)
    return gaps, summaries


# --- Numerical ranges ---------------------------------------------------------------


def numeric_coverage(real: pd.DataFrame, synth: pd.DataFrame, columns: list[str]) -> tuple[list[dict], list[dict]]:
    gaps: list[dict[str, Any]] = []
    summaries: list[dict[str, Any]] = []
    for column in columns:
        r = real[column].dropna().to_numpy(dtype=float)
        s = synth[column].dropna().to_numpy(dtype=float)
        if len(r) < MIN_COUNT * 2 or len(s) == 0 or np.unique(r).size < 3:
            continue
        r_min, r_max = float(r.min()), float(r.max())
        s_min, s_max = float(s.min()), float(s.max())
        overlap_len = max(0.0, min(r_max, s_max) - max(r_min, s_min))
        range_coverage = overlap_len / (r_max - r_min) if r_max > r_min else 1.0
        within = float(((r >= s_min) & (r <= s_max)).mean())

        edges = np.unique(np.quantile(r, np.linspace(0, 1, 11)))
        segment_overlap = 0.0
        if len(edges) >= 3:
            inner = edges[1:-1]
            r_bins = np.bincount(np.searchsorted(inner, r, side="right"), minlength=len(edges) - 1) / len(r)
            s_bins = np.bincount(np.searchsorted(inner, s, side="right"), minlength=len(edges) - 1) / len(s)
            segment_overlap = float(np.minimum(r_bins, s_bins).sum())
            for i in range(len(edges) - 1):
                count = int(round(r_bins[i] * len(r)))
                if not _supported(count, len(r)):
                    continue
                low, high = edges[i], edges[i + 1]
                if i == 0:
                    desc = f"{column} < {_num(high)}"
                elif i == len(edges) - 2:
                    desc = f"{column} ≥ {_num(low)}"
                else:
                    desc = f"{column} in [{_num(low)} – {_num(high)})"
                gap = _gap(
                    "numeric_range",
                    [column],
                    desc,
                    count,
                    float(r_bins[i]),
                    float(s_bins[i]),
                    {"range": [clean_float(low), clean_float(high)]},
                )
                if gap:
                    gaps.append(gap)

        # Tails: the most extreme 5% of real data on each side.
        for side, quantile in (("lower", 0.05), ("upper", 0.95)):
            threshold = float(np.quantile(r, quantile))
            r_tail = (r <= threshold) if side == "lower" else (r >= threshold)
            s_tail = (s <= threshold) if side == "lower" else (s >= threshold)
            if not _supported(int(r_tail.sum()), len(r)) or r_tail.mean() > 0.2:
                continue
            desc = f"{column} {'≤' if side == 'lower' else '≥'} {_num(threshold)} ({side} 5% tail of real data)"
            gap = _gap(
                "tail",
                [column],
                desc,
                int(r_tail.sum()),
                float(r_tail.mean()),
                float(s_tail.mean()),
                {"threshold": clean_float(threshold), "side": side},
            )
            if gap and gap["direction"] == "under":
                gaps.append(gap)

        summaries.append(
            {
                "column": column,
                "real_min": clean_float(r_min),
                "real_max": clean_float(r_max),
                "synthetic_min": clean_float(s_min),
                "synthetic_max": clean_float(s_max),
                "range_coverage_pct": clean_float(100 * range_coverage, 3),
                "real_within_synthetic_range_pct": clean_float(100 * within, 3),
                "segment_overlap": clean_float(segment_overlap),
            }
        )
    return gaps, summaries


# --- Minority classes ------------------------------------------------------------------


def minority_class_coverage(real: pd.DataFrame, synth: pd.DataFrame, target: str) -> dict[str, Any] | None:
    r = real[target].dropna().astype(str).value_counts(normalize=True)
    s = synth[target].dropna().astype(str).value_counts(normalize=True)
    if len(r) < 2 or len(r) > 50:
        return None
    classes = []
    for cls, share in r.items():
        ratio = s.get(cls, 0.0) / share
        classes.append(
            {
                "class": cls,
                "real_pct": clean_float(100 * share, 4),
                "synthetic_pct": clean_float(100 * s.get(cls, 0.0), 4),
                "ratio": clean_float(ratio, 4),
                "severity": _severity(float(share), float(ratio)),
            }
        )
    minority = r.index[-1]
    return {
        "target": target,
        "minority_class": minority,
        "classes": classes,
        "minority_ratio": clean_float(s.get(minority, 0.0) / r[minority], 4),
    }


# --- Combinations ----------------------------------------------------------------------


def _binned(real: pd.DataFrame, synth: pd.DataFrame, column: str, kind: str) -> tuple[pd.Series, pd.Series] | None:
    if kind == "categorical":
        if real[column].nunique() > MAX_COMBINATION_CARDINALITY:
            return None
        return real[column].map(display_value), synth[column].map(display_value)
    values = real[column].dropna()
    edges = np.unique(np.quantile(values, [0, 0.25, 0.5, 0.75, 1])) if len(values) else np.array([])
    if len(edges) < 3:
        return None
    inner = edges[1:-1]
    labels = (
        [f"< {_num(inner[0])}"]
        + [f"[{_num(inner[i])} – {_num(inner[i + 1])})" for i in range(len(inner) - 1)]
        + [f"≥ {_num(inner[-1])}"]
    )

    def to_bins(series: pd.Series) -> pd.Series:
        codes = np.searchsorted(inner, series.to_numpy(dtype=float), side="right")
        out = pd.Series([labels[c] for c in codes], index=series.index, dtype=object)
        return out.where(series.notna(), "(missing)")

    return to_bins(real[column]), to_bins(synth[column])


def _num(value: float) -> str:
    """Readable number for labels: 4 significant figures, thousands separators, no exponent above 1."""
    value = float(value)
    if value != 0 and abs(value) >= 1000:
        digits = int(np.floor(np.log10(abs(value))))
        return f"{round(value, 3 - digits):,.0f}"
    return f"{value:.4g}"


def _condition(column: str, label: str) -> str:
    """Readable condition for a binned value: 'age ≥ 55', 'income in [20,000 – 40,000)', "region = 'North'"."""
    if label.startswith(("< ", "≥ ")):
        return f"{column} {label}"
    if label.startswith("[") and label.endswith(")"):
        return f"{column} in {label}"
    return f"{column} = '{label}'"


def combination_coverage(
    real: pd.DataFrame, synth: pd.DataFrame, kinds: dict[str, str], target: str | None
) -> dict[str, Any]:
    columns = list(kinds)
    if target in columns:  # always include the target so class-conditional gaps surface
        columns = [target] + [c for c in columns if c != target]
    binned: dict[str, tuple[pd.Series, pd.Series]] = {}
    for column in columns:
        result = _binned(real, synth, column, analysis_kind(kinds[column]))
        if result is not None:
            binned[column] = result
        if len(binned) >= MAX_COMBINATION_FEATURES:
            break
    gaps: list[dict[str, Any]] = []
    n_supported = n_covered = 0
    overlap_values: list[float] = []
    n_real, n_synth = len(real), max(len(synth), 1)
    for a, b in itertools.combinations(binned, 2):
        ra, sa = binned[a]
        rb, sb = binned[b]
        r_counts = pd.Series(list(zip(ra, rb))).value_counts()
        s_counts = pd.Series(list(zip(sa, sb))).value_counts()
        overlap_values.append(
            float(
                sum(
                    min(r_counts.get(k, 0) / n_real, s_counts.get(k, 0) / n_synth)
                    for k in set(r_counts.index) | set(s_counts.index)
                )
            )
        )
        for (va, vb), count in r_counts.items():
            if "(missing)" in (va, vb) or not _supported(int(count), n_real):
                continue
            n_supported += 1
            real_share, synth_share = count / n_real, s_counts.get((va, vb), 0) / n_synth
            if real_share and synth_share / real_share >= 0.5:
                n_covered += 1
            gap = _gap(
                "combination",
                [a, b],
                f"{_condition(a, va)} and {_condition(b, vb)}",
                int(count),
                float(real_share),
                float(synth_share),
                {"values": [va, vb]},
            )
            if gap and gap["direction"] == "under" and gap["severity"] in ("medium", "high"):
                gaps.append(gap)
    gaps.sort(key=lambda g: (g["real_pct"] or 0) - (g["synthetic_pct"] or 0), reverse=True)
    return {
        "features_considered": list(binned),
        "n_supported_combinations": n_supported,
        "n_covered_combinations": n_covered,
        "combination_coverage_pct": clean_float(100 * n_covered / n_supported, 3) if n_supported else None,
        "mean_pairwise_overlap": clean_float(float(np.mean(overlap_values))) if overlap_values else None,
        "gaps": gaps[:MAX_GAPS_PER_TYPE],
        "n_gaps_total": len(gaps),
    }


# --- Clusters ----------------------------------------------------------------------------


def _describe_cluster(real: pd.DataFrame, mask: np.ndarray, kinds: dict[str, str]) -> str:
    parts: list[tuple[float, str]] = []
    for column, kind in kinds.items():
        if analysis_kind(kind) == "numerical":
            overall = real[column]
            std = overall.std()
            if not std or np.isnan(std):
                continue
            mean = real.loc[mask, column].mean()
            z = (mean - overall.mean()) / std
            if abs(z) >= 0.5:
                parts.append((abs(z), f"{'high' if z > 0 else 'low'} {column} (mean {_num(mean)})"))
        else:
            counts = real.loc[mask, column].value_counts(normalize=True)
            if len(counts) and counts.iloc[0] >= 0.6:
                base = real[column].value_counts(normalize=True).get(counts.index[0], 0)
                lift = counts.iloc[0] / base if base else 1.0
                if lift >= 1.2:
                    parts.append((lift - 1, f"{column} = {display_value(counts.index[0])}"))
    parts.sort(reverse=True)
    return ", ".join(text for _, text in parts[:3]) or "no single distinguishing feature"


def cluster_coverage(
    real: pd.DataFrame, synth: pd.DataFrame, kinds: dict[str, str], seed: int
) -> dict[str, Any] | None:
    if len(real) < 50 or len(synth) < 10:
        return None
    encoder = MixedEncoder(kinds, scaling="standard")
    x_real = encoder.fit_transform(real)
    x_synth = encoder.transform(synth)
    if x_real.shape[1] == 0:
        return None
    rng = np.random.default_rng(seed)
    sample_idx = rng.choice(len(x_real), size=min(2000, len(x_real)), replace=False)
    # k is chosen on at most KMEANS_SELECTION_ROWS rows (all of them for smaller data); only the
    # chosen k is then refitted on the full data, instead of every candidate.
    subsample = len(x_real) > KMEANS_SELECTION_ROWS
    x_select = x_real[rng.choice(len(x_real), size=KMEANS_SELECTION_ROWS, replace=False)] if subsample else x_real
    best_k, best_score, best_model = None, -1.0, None
    for k in KMEANS_RANGE:
        if k >= len(sample_idx):
            break
        model = KMeans(n_clusters=k, n_init=4, random_state=seed).fit(x_select)
        labels = model.predict(x_real[sample_idx]) if subsample else model.labels_[sample_idx]
        if len(np.unique(labels)) < 2:
            continue
        score = float(silhouette_score(x_real[sample_idx], labels))
        if score > best_score:
            best_k, best_score, best_model = k, score, model
    if best_model is None:
        return None
    if subsample:
        best_model = KMeans(n_clusters=best_k, n_init=4, random_state=seed).fit(x_real)
        labels = best_model.labels_[sample_idx]
        if len(np.unique(labels)) >= 2:
            best_score = float(silhouette_score(x_real[sample_idx], labels))
    real_labels = best_model.labels_
    synth_labels = best_model.predict(x_synth)
    clusters, gaps = [], []
    overlap = 0.0
    for k in range(best_k):
        real_share = float((real_labels == k).mean())
        synth_share = float((synth_labels == k).mean())
        overlap += min(real_share, synth_share)
        description = _describe_cluster(real, real_labels == k, kinds)
        clusters.append(
            {
                "cluster": k,
                "real_pct": clean_float(100 * real_share, 4),
                "synthetic_pct": clean_float(100 * synth_share, 4),
                "ratio": clean_float(synth_share / real_share, 4) if real_share else None,
                "size": int((real_labels == k).sum()),
                "description": description,
            }
        )
        gap = _gap(
            "cluster",
            [],
            f"records in cluster {k} ({description})",
            int((real_labels == k).sum()),
            real_share,
            synth_share,
            {"cluster": k},
        )
        if gap and gap["direction"] == "under":
            gaps.append(gap)
    return {
        "method": "kmeans",
        "k": best_k,
        "silhouette": clean_float(best_score, 4),
        "clusters": clusters,
        "overlap": clean_float(overlap),
        "gaps": gaps,
    }


def density_pockets(real: pd.DataFrame, synth: pd.DataFrame, kinds: dict[str, str], seed: int) -> dict[str, Any] | None:
    numeric = {c: k for c, k in kinds.items() if analysis_kind(k) == "numerical"}
    if len(numeric) < 2 or len(real) < 100 or len(synth) < 10:
        return None
    encoder = MixedEncoder(numeric, scaling="standard")
    sample = real.sample(n=min(DBSCAN_MAX_ROWS, len(real)), random_state=seed)
    x_real = encoder.fit_transform(sample)
    x_synth = encoder.transform(synth.sample(n=min(DBSCAN_MAX_ROWS * 2, len(synth)), random_state=seed))
    min_samples = max(5, int(np.log(len(x_real))))
    kth = NearestNeighbors(n_neighbors=min_samples).fit(x_real).kneighbors(x_real)[0][:, -1]
    eps = float(np.quantile(kth, 0.9))
    if eps <= 0:
        return None
    model = DBSCAN(eps=eps, min_samples=min_samples).fit(x_real)
    labels = model.labels_
    core = model.core_sample_indices_
    if len(core) == 0:
        return None
    dist, idx = NearestNeighbors(n_neighbors=1).fit(x_real[core]).kneighbors(x_synth)
    synth_labels = np.where(dist[:, 0] <= eps, labels[core][idx[:, 0]], -1)
    unique = [k for k in np.unique(labels) if k >= 0]
    pockets, gaps = [], []
    for k in unique:
        real_share = float((labels == k).mean())
        if real_share > 0.05:
            continue  # only small, dense clusters are "rare pockets"
        synth_share = float((synth_labels == k).mean())
        description = _describe_cluster(sample.reset_index(drop=True), labels == k, numeric)
        pockets.append(
            {
                "cluster": int(k),
                "real_pct": clean_float(100 * real_share, 4),
                "synthetic_pct": clean_float(100 * synth_share, 4),
                "size": int((labels == k).sum()),
                "description": description,
            }
        )
        if (labels == k).sum() >= MIN_COUNT:
            gap = _gap(
                "rare_cluster",
                list(numeric),
                f"dense rare pocket {k} ({description})",
                int((labels == k).sum()),
                real_share,
                synth_share,
                {"cluster": int(k)},
            )
            if gap and gap["direction"] == "under":
                gaps.append(gap)
    return {
        "method": "dbscan",
        "eps": clean_float(eps, 4),
        "min_samples": min_samples,
        "n_clusters": len(unique),
        "real_noise_pct": clean_float(100 * float((labels == -1).mean()), 3),
        "synthetic_outside_density_pct": clean_float(100 * float((synth_labels == -1).mean()), 3),
        "rare_pockets": pockets,
        "gaps": gaps,
        "sample_size": len(x_real),
        "note": "Exploratory: DBSCAN clusters depend on eps and feature scaling.",
    }


def anomaly_analysis(
    real: pd.DataFrame, synth: pd.DataFrame, kinds: dict[str, str], seed: int
) -> dict[str, Any] | None:
    if len(real) < 100 or len(synth) < 10:
        return None
    encoder = MixedEncoder(kinds, scaling="standard")
    shuffled = real.sample(frac=1.0, random_state=seed)
    split = int(len(shuffled) * 0.8)
    fit_part, ref_part = shuffled.iloc[:split], shuffled.iloc[split:]
    x_fit = encoder.fit_transform(fit_part)
    x_ref, x_synth = encoder.transform(ref_part), encoder.transform(synth)
    if x_fit.shape[1] == 0:
        return None

    forest = IsolationForest(n_estimators=200, random_state=seed).fit(x_fit)
    threshold = float(np.quantile(forest.score_samples(x_fit), ANOMALY_QUANTILE))
    real_rate = float((forest.score_samples(x_ref) < threshold).mean())
    synth_rate = float((forest.score_samples(x_synth) < threshold).mean())

    lof_sample = x_fit[np.random.default_rng(seed).choice(len(x_fit), size=min(5000, len(x_fit)), replace=False)]
    lof = LocalOutlierFactor(n_neighbors=min(20, len(lof_sample) - 1), novelty=True).fit(lof_sample)
    lof_real_rate = float((lof.predict(x_ref) == -1).mean())
    lof_synth_rate = float((lof.predict(x_synth) == -1).mean())

    # Do rare real records have nearby synthetic counterparts?
    real_scores = forest.score_samples(x_ref)
    rare_mask = real_scores < threshold
    nn = NearestNeighbors(n_neighbors=1).fit(x_synth)
    nn_dist = nn.kneighbors(x_ref)[0][:, 0]
    typical = float(np.median(nn_dist[~rare_mask])) if (~rare_mask).any() else float(np.median(nn_dist))
    uncovered = float((nn_dist[rare_mask] > 2 * typical).mean()) if rare_mask.any() else None

    interpretation: list[str] = []
    if synth_rate < 0.5 * max(real_rate, 1e-9):
        interpretation.append(
            "Synthetic data contains far fewer unusual records than real data: rare or "
            "extreme patterns may have been smoothed away."
        )
    elif synth_rate > 2 * max(real_rate, 0.01):
        interpretation.append(
            "Synthetic data contains many records that look anomalous relative to real data: "
            "the generator may produce implausible combinations."
        )
    else:
        interpretation.append("The share of anomalous-looking records is similar in both datasets.")
    if uncovered is not None and uncovered > 0.5:
        interpretation.append(f"{100 * uncovered:.0f}% of rare real records have no close synthetic neighbour.")
    return {
        "isolation_forest": {
            "real_holdout_rate_pct": clean_float(100 * real_rate, 3),
            "synthetic_rate_pct": clean_float(100 * synth_rate, 3),
            "expected_rate_pct": 100 * ANOMALY_QUANTILE,
        },
        "local_outlier_factor": {
            "real_holdout_rate_pct": clean_float(100 * lof_real_rate, 3),
            "synthetic_rate_pct": clean_float(100 * lof_synth_rate, 3),
        },
        "rare_real_uncovered_pct": clean_float(100 * uncovered, 3) if uncovered is not None else None,
        "interpretation": interpretation,
        "note": "Exploratory: statistical outliers are not necessarily meaningful rare patterns; "
        "they can be noise or data-entry errors.",
    }


# --- Orchestration ----------------------------------------------------------------------


def run_coverage(
    real: pd.DataFrame,
    synth: pd.DataFrame,
    kinds: dict[str, str],
    *,
    target: str | None = None,
    seed: int = 42,
    max_rows: int = 20_000,
) -> dict[str, Any]:
    if len(real) > max_rows:
        real = real.sample(n=max_rows, random_state=seed)
    if len(synth) > max_rows:
        synth = synth.sample(n=max_rows, random_state=seed)
    real = real.reset_index(drop=True)
    synth = synth.reset_index(drop=True)
    categorical = [c for c, k in kinds.items() if k == "categorical"]
    numeric = [c for c, k in kinds.items() if analysis_kind(k) == "numerical"]
    warnings: list[str] = []

    cat_gaps, cat_summary = category_coverage(real, synth, categorical)
    num_gaps, num_summary = numeric_coverage(real, synth, numeric)
    minority = minority_class_coverage(real, synth, target) if target and target in categorical else None
    combos = combination_coverage(real, synth, kinds, target)
    clusters = density = anomalies = None
    try:
        clusters = cluster_coverage(real, synth, kinds, seed)
    except ValueError as exc:
        warnings.append(f"Cluster comparison skipped: {exc}")
    try:
        density = density_pockets(real, synth, kinds, seed)
    except (ValueError, MemoryError) as exc:
        warnings.append(f"Density-based (DBSCAN) analysis skipped: {exc}")
    try:
        anomalies = anomaly_analysis(real, synth, kinds, seed)
    except ValueError as exc:
        warnings.append(f"Anomaly analysis skipped: {exc}")
    if len(real) < 100:
        warnings.append("Fewer than 100 real rows: cluster, density and anomaly analyses are skipped.")

    gaps: list[dict[str, Any]] = []
    gaps += sorted(cat_gaps, key=lambda g: g["real_pct"] - g["synthetic_pct"], reverse=True)[:MAX_GAPS_PER_TYPE]
    gaps += sorted(num_gaps, key=lambda g: g["real_pct"] - g["synthetic_pct"], reverse=True)[:MAX_GAPS_PER_TYPE]
    if minority:
        for cls in minority["classes"]:
            if cls["severity"] != "none":
                share = (cls["real_pct"] or 0) / 100
                synth_share = (cls["synthetic_pct"] or 0) / 100
                gap = _gap(
                    "minority_class",
                    [target],
                    f"{target} = '{cls['class']}'",
                    0,
                    share,
                    synth_share,
                    {"values": [cls["class"]]},
                )
                if gap and gap["direction"] == "under":
                    gap["real_count"] = int(round(share * len(real)))
                    gaps.append(gap)
    gaps += combos["gaps"]
    if clusters:
        gaps += clusters["gaps"]
    if density:
        gaps += density["gaps"]
    severity_rank = {"high": 0, "medium": 1, "low": 2}
    gaps.sort(key=lambda g: (severity_rank.get(g["severity"], 3), -((g["real_pct"] or 0) - (g["synthetic_pct"] or 0))))
    for i, gap in enumerate(gaps):
        gap["id"] = f"gap-{i + 1}"

    components: dict[str, float] = {}
    if cat_summary:
        components["categories"] = float(np.mean([s["overlap"] for s in cat_summary]))
    if num_summary:
        components["numerical_segments"] = float(np.mean([s["segment_overlap"] for s in num_summary]))
    if combos["mean_pairwise_overlap"] is not None:
        components["combinations"] = float(combos["mean_pairwise_overlap"])
    if clusters:
        components["clusters"] = float(clusters["overlap"])
    score = 100 * float(np.mean(list(components.values()))) if components else None
    material = [g for g in gaps if g["direction"] == "under" and g["severity"] in ("medium", "high")]

    return {
        "gaps": gaps,
        "n_gaps": len(material),
        "severity_counts": {
            level: sum(1 for g in gaps if g["severity"] == level) for level in ("high", "medium", "low")
        },
        "category_summary": cat_summary,
        "numeric_summary": num_summary,
        "minority_class": minority,
        "combinations": {k: v for k, v in combos.items() if k != "gaps"},
        "clusters": clusters,
        "density": density,
        "anomalies": anomalies,
        "coverage_score": clean_float(score, 2),
        "score_components": {k: clean_float(v) for k, v in components.items()},
        "methodology": METHODOLOGY,
        "warnings": warnings,
    }
