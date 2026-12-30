"""Static PNG charts for the PDF report (matplotlib object API — thread-safe, no pyplot state).

Palette (validated reference instance, light mode): real = slot 1 blue, synthetic = slot 2
orange, combined = slot 3 aqua; diverging blue↔red with a neutral grey midpoint; severity uses
the reserved status colours and is always accompanied by a text label in the report tables.
"""

from __future__ import annotations

import io
from typing import Any

import matplotlib

matplotlib.use("Agg")
import numpy as np  # noqa: E402
from matplotlib.backends.backend_agg import FigureCanvasAgg  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

REAL = "#257de0"
SYNTHETIC = "#f47230"
COMBINED = "#00b894"
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
DIVERGING = LinearSegmentedColormap.from_list("chasm_div", ["#257de0", "#efefef", "#dc3c3d"])
SERIES = {"real": REAL, "synthetic": SYNTHETIC, "combined": COMBINED}


def _figure(width: float = 7.0, height: float = 3.0) -> tuple[Figure, Any]:
    fig = Figure(figsize=(width, height), dpi=150)
    FigureCanvasAgg(fig)
    ax = fig.add_subplot(111)
    ax.set_facecolor("white")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
        ax.spines[side].set_linewidth(0.8)
    ax.tick_params(colors=INK_2, labelsize=7, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    return fig, ax


def _png(fig: Figure) -> bytes:
    buffer = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buffer, format="png", facecolor="white")
    return buffer.getvalue()


def _legend(ax: Any, n: int = 2) -> None:
    """Legend above the plot area so it never covers marks."""
    ax.legend(frameon=False, fontsize=7, labelcolor=INK_2, loc="lower left", bbox_to_anchor=(0, 1.01), ncol=n,
              handlelength=1.2, borderaxespad=0)


def feature_similarity_chart(features: list[dict[str, Any]]) -> bytes | None:
    rows = [f for f in features if f.get("similarity") is not None][:25]
    if not rows:
        return None
    rows.sort(key=lambda f: f["similarity"])
    fig, ax = _figure(7.0, max(2.0, 0.22 * len(rows) + 0.8))
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    y = np.arange(len(rows))
    ax.barh(y, [f["similarity"] for f in rows], height=0.55, color=REAL)
    ax.set_yticks(y, [f["column"] for f in rows], fontsize=7, color=INK)
    ax.set_xlim(0, 1.1)
    ax.set_xticks([0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Similarity (1 − KS / 1 − TVD)", fontsize=7, color=INK_2)
    for i, f in enumerate(rows):
        ax.text(f["similarity"] + 0.01, i, f"{f['similarity']:.2f}", va="center", fontsize=6, color=INK_2)
    return _png(fig)


def distribution_chart(feature: dict[str, Any]) -> bytes | None:
    dist = feature.get("distribution") or {}
    fig, ax = _figure(3.4, 2.3)
    if dist.get("type") == "histogram":
        bins = dist["bins"]
        centers = np.arange(len(bins))
        width = 0.4
        ax.bar(centers - width / 2, [b["real"] for b in bins], width=width, color=REAL, label="Real")
        ax.bar(centers + width / 2, [b["synthetic"] for b in bins], width=width, color=SYNTHETIC, label="Synthetic")
        step = max(1, len(bins) // 5)
        ax.set_xticks(centers[::step], [f"{b['start']:.3g}" for b in bins][::step], fontsize=6)
    elif dist.get("type") == "categorical":
        cats = dist["categories"][:10]
        x = np.arange(len(cats))
        ax.bar(x - 0.2, [c["real"] for c in cats], width=0.4, color=REAL, label="Real")
        ax.bar(x + 0.2, [c["synthetic"] for c in cats], width=0.4, color=SYNTHETIC, label="Synthetic")
        ax.set_xticks(x, [str(c["category"])[:12] for c in cats], fontsize=6, rotation=30, ha="right")
    else:
        return None
    ax.set_title(f"{feature['column']} ({feature['severity']})", fontsize=8, color=INK, loc="left", pad=16)
    ax.set_ylabel("Share of rows", fontsize=7, color=INK_2)
    _legend(ax)
    return _png(fig)


def correlation_difference_chart(correlation: dict[str, Any]) -> bytes | None:
    columns = correlation.get("columns") or []
    if len(columns) < 2:
        return None
    matrix = np.array([[np.nan if v is None else v for v in row] for row in correlation["difference"]], dtype=float)
    size = min(len(columns), 15)
    matrix = matrix[:size, :size]
    fig, ax = _figure(4.6, 3.8)
    ax.grid(False)
    image = ax.imshow(matrix, cmap=DIVERGING, vmin=-1, vmax=1)
    ax.set_xticks(range(size), [c[:12] for c in columns[:size]], rotation=45, ha="right", fontsize=6)
    ax.set_yticks(range(size), [c[:12] for c in columns[:size]], fontsize=6)
    bar = fig.colorbar(image, ax=ax, shrink=0.8)
    bar.ax.tick_params(labelsize=6, colors=INK_2)
    bar.set_label("Synthetic − real correlation", fontsize=7, color=INK_2)
    return _png(fig)


def coverage_gap_chart(gaps: list[dict[str, Any]]) -> bytes | None:
    rows = [g for g in gaps if g.get("direction") == "under"][:10]
    if not rows:
        return None
    fig, ax = _figure(7.0, 0.32 * len(rows) + 1.0)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", color=GRID, linewidth=0.6)
    y = np.arange(len(rows))[::-1]
    ax.barh(y + 0.18, [g["real_pct"] for g in rows], height=0.34, color=REAL, label="Real")
    ax.barh(y - 0.18, [g["synthetic_pct"] for g in rows], height=0.34, color=SYNTHETIC, label="Synthetic")
    ax.set_yticks(y, [g["description"][:60] for g in rows], fontsize=6, color=INK)
    ax.set_xlabel("Share of rows (%)", fontsize=7, color=INK_2)
    _legend(ax)
    return _png(fig)


def ml_chart(models: list[dict[str, Any]], metric: str) -> bytes | None:
    if not models:
        return None
    fig, ax = _figure(6.0, 2.6)
    x = np.arange(len(models))
    width = 0.26
    for offset, (key, label) in zip(
        (-width, 0, width), (("trtr", "Train real"), ("tstr", "Train synthetic"), ("combined", "Real + synthetic"))
    ):
        values = [m["primary_values"].get(key) or 0 for m in models]
        ax.bar(
            x + offset,
            values,
            width=width - 0.02,
            color=SERIES["real" if key == "trtr" else "synthetic" if key == "tstr" else "combined"],
            label=label,
        )
    ax.set_xticks(x, [m["name"] for m in models], fontsize=7, color=INK)
    ax.set_ylabel(metric, fontsize=7, color=INK_2)
    _legend(ax, 3)
    return _png(fig)


def dcr_chart(histogram: list[dict[str, Any]]) -> bytes | None:
    if not histogram:
        return None
    fig, ax = _figure(6.0, 2.4)
    centers = [(b["start"] + b["end"]) / 2 for b in histogram]
    ax.plot(
        centers, [b["baseline"] for b in histogram], color=REAL, linewidth=1.6, label="Unseen real → real (baseline)"
    )
    ax.plot(centers, [b["synthetic"] for b in histogram], color=SYNTHETIC, linewidth=1.6, label="Synthetic → real")
    ax.set_xlabel("Distance to closest real record", fontsize=7, color=INK_2)
    ax.set_ylabel("Share of records", fontsize=7, color=INK_2)
    _legend(ax)
    return _png(fig)


def representation_chart(rows: list[dict[str, Any]], subgroup: str) -> bytes | None:
    rows = rows[:12]
    if not rows:
        return None
    fig, ax = _figure(6.0, 2.4)
    x = np.arange(len(rows))
    ax.bar(x - 0.2, [r["real_pct"] for r in rows], width=0.4, color=REAL, label="Real")
    ax.bar(x + 0.2, [r["synthetic_pct"] for r in rows], width=0.4, color=SYNTHETIC, label="Synthetic")
    ax.set_xticks(x, [str(r["group"])[:14] for r in rows], fontsize=7, rotation=20, ha="right")
    ax.set_ylabel(f"Share of rows by {subgroup} (%)", fontsize=7, color=INK_2)
    _legend(ax)
    return _png(fig)
