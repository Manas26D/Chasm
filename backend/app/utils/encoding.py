"""Mixed-type encoder for distance-based methods (clustering, anomaly detection, privacy).

The encoder is always **fitted on real data only** and then applied to synthetic data, so
both datasets live in the same feature space defined by the reference distribution.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pandas as pd

from app.utils.columns import analysis_kind

MISSING_TOKEN = "__missing__"
OTHER_TOKEN = "__other__"


class MixedEncoder:
    """Numerical: median-impute then scale. Categorical: top-k one-hot (+other, +missing).

    ``scaling="standard"`` uses z-scores (for clustering / anomaly detection).
    ``scaling="minmax"`` maps the real range to [0, 1] and weights one-hot columns by
    1/sqrt(2) so a category mismatch contributes the same squared distance (1) as a full-range
    numerical difference — a Euclidean analogue of Gower distance (used for privacy).
    """

    def __init__(self, kinds: dict[str, str], scaling: Literal["standard", "minmax"] = "standard", top_k: int = 20):
        self.kinds = {c: analysis_kind(k) for c, k in kinds.items()}
        self.scaling = scaling
        self.top_k = top_k
        self.numeric_params: dict[str, tuple[float, float, float]] = {}
        self.categories: dict[str, list[str]] = {}

    @property
    def numeric_columns(self) -> list[str]:
        return [c for c, k in self.kinds.items() if k == "numerical"]

    @property
    def categorical_columns(self) -> list[str]:
        return [c for c, k in self.kinds.items() if k == "categorical"]

    def fit(self, real: pd.DataFrame) -> MixedEncoder:
        for column in self.numeric_columns:
            values = real[column].astype(float)
            median = float(values.median()) if values.notna().any() else 0.0
            filled = values.fillna(median)
            if self.scaling == "standard":
                center, scale = float(filled.mean()), float(filled.std(ddof=0))
            else:
                center, scale = float(filled.min()), float(filled.max() - filled.min())
            self.numeric_params[column] = (median, center, scale if scale > 0 else 1.0)
        for column in self.categorical_columns:
            labels = real[column].astype(object).where(real[column].notna(), MISSING_TOKEN).astype(str)
            self.categories[column] = list(labels.value_counts().index[: self.top_k]) + [OTHER_TOKEN]
        return self

    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        blocks: list[np.ndarray] = []
        for column in self.numeric_columns:
            median, center, scale = self.numeric_params[column]
            values = frame[column].astype(float).fillna(median).to_numpy()
            blocks.append(((values - center) / scale).reshape(-1, 1))
        weight = 1 / np.sqrt(2) if self.scaling == "minmax" else 1.0
        for column in self.categorical_columns:
            known = self.categories[column]
            labels = frame[column].astype(object).where(frame[column].notna(), MISSING_TOKEN).astype(str)
            labels = labels.where(labels.isin(known), OTHER_TOKEN)
            codes = pd.Categorical(labels, categories=known).codes
            onehot = np.zeros((len(frame), len(known)), dtype=float)
            onehot[np.arange(len(frame)), codes] = weight
            blocks.append(onehot)
        if not blocks:
            return np.zeros((len(frame), 0))
        return np.hstack(blocks).astype(np.float64)

    def fit_transform(self, real: pd.DataFrame) -> np.ndarray:
        return self.fit(real).transform(real)
