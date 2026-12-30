"""Output integrity: results must be correct on inputs with known answers, invariant to irrelevant changes,
deterministic for a fixed seed, consistent across JSON / CSV / PDF, and valid on randomly generated data."""

from __future__ import annotations

import csv
import io
from typing import Any

import numpy as np
import pandas as pd
import pytest
from conftest import make_customers, upload
from invariants import check_results, strict_json

FAST = {"models": ["linear"], "compute_shap": False}


def _upload_id(client, frame, role) -> str:
    response = upload(client, frame, role)
    assert response.status_code == 201, response.text
    return response.json()["dataset"]["id"]


def run(client, real_id: str, synth_id: str, **config) -> dict[str, Any]:
    created = client.post(
        "/api/analyses", json={"real_dataset_id": real_id, "synthetic_dataset_id": synth_id, **FAST, **config}
    )
    assert created.status_code == 202, created.text
    detail = strict_json(client.get(f"/api/analyses/{created.json()['id']}").text)
    check_results(detail)
    return detail


def analyse(client, real, synth, **config) -> dict[str, Any]:
    return run(client, _upload_id(client, real, "real"), _upload_id(client, synth, "synthetic"), **config)


def _without_timings(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _without_timings(v) for k, v in value.items() if k not in ("duration_seconds", "fit_seconds")}
    if isinstance(value, list):
        return [_without_timings(v) for v in value]
    return value


# --- Known answers --------------------------------------------------------------------------------


def test_identical_copy_is_perfect_fidelity_and_maximum_privacy_risk(client):
    real = make_customers(600, 11)
    detail = analyse(client, real, real.copy(), target_column="target", subgroup_column="group")
    results = detail["results"]
    assert detail["fidelity_score"] == pytest.approx(100, abs=0.05)
    assert detail["coverage_score"] == pytest.approx(100, abs=0.05)
    assert {f["severity"] for f in results["statistics"]["features"]} == {"none"}
    assert all(f["effect_size"] == pytest.approx(0, abs=1e-9) for f in results["statistics"]["features"])
    assert results["coverage"]["n_gaps"] == 0
    privacy = results["privacy"]
    assert privacy["exact_match_rate"] == 1.0 and privacy["exact_matches"] == len(real)
    assert detail["privacy_risk"] == "high"


def test_independent_draw_from_same_distribution(client):
    detail = analyse(client, make_customers(3000, 21), make_customers(3000, 22), target_column="target")
    results = detail["results"]
    assert detail["fidelity_score"] >= 90
    assert detail["coverage_score"] >= 85
    assert detail["utility_score"] >= 90
    # A few coincidental matches are expected: 9M record pairs over five low-cardinality columns.
    assert results["privacy"]["exact_match_rate"] <= 0.002
    assert detail["privacy_risk"] in ("low", "medium")
    # Independent samples of the same process: no feature may show a high-severity gap.
    assert all(f["severity"] in ("none", "low") for f in results["statistics"]["features"])


def test_shifted_feature_is_detected_and_named(client):
    real = make_customers(2000, 31)
    synth = make_customers(2000, 32)
    synth["income"] = synth["income"] * 1.6
    synth["region"] = "north"
    results = analyse(client, real, synth)["results"]
    severities = {f["column"]: f["severity"] for f in results["statistics"]["features"]}
    assert severities["income"] == "high" and severities["region"] == "high"
    assert severities["age"] in ("none", "low")
    under = [g for g in results["coverage"]["gaps"] if g["direction"] == "under"]
    assert any(g["features"] == ["region"] and g["severity"] == "high" for g in under)


def test_fidelity_orders_by_degradation(client):
    real = make_customers(1500, 41)
    real_id = _upload_id(client, real, "real")
    scores = []
    for noise in (0.0, 0.3, 1.0):
        synth = make_customers(1500, 42)
        rng = np.random.default_rng(1)
        synth["income"] = synth["income"] + rng.normal(0, noise * synth["income"].std() * 2, len(synth))
        synth["age"] = (synth["age"] + rng.normal(0, noise * 30, len(synth))).round()
        scores.append(run(client, real_id, _upload_id(client, synth, "synthetic"))["fidelity_score"])
    assert scores[0] > scores[1] > scores[2], scores


# --- Invariance and determinism -----------------------------------------------------------------------


def test_same_seed_gives_identical_results(client):
    real_id = _upload_id(client, make_customers(500, 51), "real")
    synth_id = _upload_id(client, make_customers(500, 52), "synthetic")
    config = {"target_column": "target", "subgroup_column": "group", "models": ["linear", "random_forest"]}
    first = run(client, real_id, synth_id, **config)["results"]
    second = run(client, real_id, synth_id, **config)["results"]
    assert _without_timings(first) == _without_timings(second)


def test_row_and_column_order_do_not_change_distribution_results(client):
    real = make_customers(800, 61)
    synth = make_customers(800, 62)
    real_id = _upload_id(client, real, "real")
    base = run(client, real_id, _upload_id(client, synth, "synthetic"))["results"]
    shuffled = synth.sample(frac=1, random_state=3)[list(reversed(synth.columns))]
    other = run(client, real_id, _upload_id(client, shuffled, "synthetic"))["results"]
    assert base["statistics"]["fidelity_score"] == pytest.approx(other["statistics"]["fidelity_score"], abs=1e-6)
    for a, b in zip(base["statistics"]["features"], other["statistics"]["features"], strict=True):
        assert a["column"] == b["column"] and a["severity"] == b["severity"]
        assert a["effect_size"] == pytest.approx(b["effect_size"], abs=1e-9)
    assert base["coverage"]["coverage_score"] == pytest.approx(other["coverage"]["coverage_score"], abs=1e-6)
    assert base["privacy"]["exact_matches"] == other["privacy"]["exact_matches"]


def test_renamed_synthetic_columns_map_back(client):
    real = make_customers(500, 71)
    synth = make_customers(500, 72)
    renamed = synth.rename(columns={"income": "Income", "region": "REGION"})
    real_id = _upload_id(client, real, "real")
    base = run(client, real_id, _upload_id(client, synth, "synthetic"))
    mapped = run(
        client,
        real_id,
        _upload_id(client, renamed, "synthetic"),
        column_mapping={"age": "age", "income": "Income", "region": "REGION", "group": "group", "target": "target"},
    )
    assert base["fidelity_score"] == pytest.approx(mapped["fidelity_score"], abs=1e-6)


# --- JSON / CSV / PDF agreement -----------------------------------------------------------------------


@pytest.fixture(scope="module")
def reported(client):
    real_id = _upload_id(client, make_customers(800, 81), "real")
    synth = make_customers(800, 82)
    synth.loc[synth.sample(frac=0.5, random_state=0).index, "region"] = "north"
    detail = run(
        client,
        real_id,
        _upload_id(client, synth, "synthetic"),
        target_column="target",
        subgroup_column="group",
        models=["linear", "random_forest"],
    )
    return detail


def _csv(client, detail, kind) -> list[dict[str, str]]:
    response = client.get(f"/api/analyses/{detail['id']}/report", params={"format": "csv", "kind": kind})
    assert response.status_code == 200 and response.headers["content-type"].startswith("text/csv")
    return list(csv.DictReader(io.StringIO(response.text)))


def _same(text: str, value: Any) -> bool:
    if value is None:
        return text == ""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(text) == pytest.approx(float(value), rel=1e-9, abs=1e-12)
    return text == str(value)


def test_summary_csv_matches_json(client, reported):
    rows = {r["metric"]: r["value"] for r in _csv(client, reported, "summary")}
    scores = reported["results"]["scores"]
    for key in ("fidelity", "coverage", "utility", "privacy_risk", "statistical_gaps", "coverage_gaps"):
        assert _same(rows[f"{key}_score" if key in ("fidelity", "coverage", "utility") else key], scores[key]), key
    for module, state in reported["results"]["module_status"].items():
        assert rows[f"module_{module}"] == state["status"]


def test_feature_csv_matches_json(client, reported):
    rows = {r["column"]: r for r in _csv(client, reported, "features")}
    features = reported["results"]["statistics"]["features"]
    assert set(rows) == {f["column"] for f in features}
    for f in features:
        row = rows[f["column"]]
        assert row["severity"] == f["severity"]
        assert _same(row["effect_size"], f["effect_size"]) and _same(row["similarity"], f["similarity"])
        for metric in ("ks_statistic", "ks_pvalue", "tvd", "jsd", "mean_real", "mean_synthetic"):
            assert _same(row[metric], f["metrics"].get(metric)), (f["column"], metric)


def test_ml_and_privacy_csv_match_json(client, reported):
    ml_rows = _csv(client, reported, "ml")
    models = reported["results"]["ml_utility"]["models"]
    assert {r["model"] for r in ml_rows} == {m["name"] for m in models}
    for model in models:
        for experiment, outcome in model["experiments"].items():
            row = next(r for r in ml_rows if r["model"] == model["name"] and r["experiment"] == experiment)
            assert row["status"] == outcome["status"]
            for metric, value in (outcome.get("metrics") or {}).items():
                if metric in row and not isinstance(value, (list, dict)):
                    assert _same(row[metric], value), (model["model"], experiment, metric)
    privacy = {r["metric"]: r["value"] for r in _csv(client, reported, "privacy")}
    assert privacy["risk_level"] == reported["results"]["privacy"]["risk_level"]
    assert _same(privacy["exact_matches"], reported["results"]["privacy"]["exact_matches"])


def test_pdf_states_the_json_scores(client, reported):
    pypdf = pytest.importorskip("pypdf")
    response = client.get(f"/api/analyses/{reported['id']}/report")
    assert response.status_code == 200 and response.content.startswith(b"%PDF")
    text = " ".join(page.extract_text() for page in pypdf.PdfReader(io.BytesIO(response.content)).pages)
    text = " ".join(text.split())
    scores = reported["results"]["scores"]
    assert f"{scores['fidelity']:,.1f} / 100" in text
    assert f"{scores['coverage']:,.1f} / 100" in text
    assert f"{scores['utility']:,.1f} %" in text
    assert scores["privacy_risk"] in text
    assert (
        "differential privacy" not in text.lower()
        or "not differential privacy" in text.lower()
        or ("no differential privacy" in text.lower())
    )


def test_listing_and_dashboard_agree_with_detail(client, reported):
    listing = strict_json(client.get("/api/analyses").text)
    summary = next(a for a in listing if a["id"] == reported["id"])
    for key in ("fidelity_score", "coverage_score", "utility_score", "privacy_risk", "gap_count"):
        assert summary[key] == reported[key], key
    strict_json(client.get("/api/dashboard").text)


# --- Seeded fuzz ----------------------------------------------------------------------------------------


def _random_frame(rng: np.random.Generator, n: int, spec: list[tuple[str, str]]) -> pd.DataFrame:
    data: dict[str, Any] = {}
    for name, kind in spec:
        if kind == "normal":
            values = rng.normal(rng.uniform(-1e3, 1e3), rng.uniform(0.01, 1e3), n)
        elif kind == "skewed":
            values = rng.lognormal(0, rng.uniform(0.5, 2.5), n)
        elif kind == "integer":
            values = rng.integers(0, int(rng.integers(3, 1000)), n).astype(float)
        elif kind == "binary":
            values = rng.choice([0, 1], n, p=[0.85, 0.15]).astype(float)
        elif kind == "category":
            levels = [f"L{i}" for i in range(int(rng.integers(2, 40)))]
            weights = rng.dirichlet(np.ones(len(levels)) * rng.uniform(0.1, 3))
            values = rng.choice(levels, n, p=weights).astype(object)
        elif kind == "date":
            days = rng.integers(0, 3000, n)
            values = (pd.Timestamp("2015-01-01") + pd.to_timedelta(days, unit="D")).strftime("%Y-%m-%d").to_numpy()
        else:  # pragma: no cover - spec is generated below
            raise AssertionError(kind)
        series = pd.Series(values, dtype=object if kind in ("category", "date") else float)
        missing = rng.uniform(0, 0.3) if rng.random() < 0.5 else 0.0
        series[rng.random(n) < missing] = np.nan
        data[name] = series
    return pd.DataFrame(data)


@pytest.mark.parametrize("seed", range(10))
def test_fuzz_random_datasets(client, seed):
    rng = np.random.default_rng(1000 + seed)
    kinds = ["normal", "skewed", "integer", "binary", "category", "date"]
    spec = [(f"col_{i}", str(rng.choice(kinds))) for i in range(int(rng.integers(2, 9)))]
    spec.append(("label", "category"))
    real = _random_frame(rng, int(rng.integers(40, 1500)), spec)
    synth = _random_frame(rng, int(rng.integers(40, 1500)), spec)
    if rng.random() < 0.5:  # sometimes make the synthetic data a noisy copy, to exercise privacy paths
        copy = real.sample(frac=min(1.0, len(synth) / len(real)), random_state=seed).reset_index(drop=True)
        synth = pd.concat([copy, synth.iloc[: len(synth) // 3]], ignore_index=True)
    columns = [c for c, _ in spec]
    config = {
        "target_column": str(rng.choice(columns)) if rng.random() < 0.8 else None,
        "subgroup_column": None,
        "normalize_categories": bool(rng.random() < 0.5),
        "random_state": int(rng.integers(0, 10_000)),
        "test_size": float(rng.choice([0.1, 0.25, 0.5])),
        "models": ["linear", "lightgbm"] if rng.random() < 0.5 else ["linear"],
    }
    candidates = [c for c in columns if c != config["target_column"]]
    if rng.random() < 0.6:
        config["subgroup_column"] = str(rng.choice(candidates))
    real_id = _upload_id(client, real, "real")
    synth_id = _upload_id(client, synth, "synthetic")
    created = client.post(
        "/api/analyses",
        json={"real_dataset_id": real_id, "synthetic_dataset_id": synth_id, "compute_shap": False, **config},
    )
    assert created.status_code == 202, created.text
    detail = strict_json(client.get(f"/api/analyses/{created.json()['id']}").text)
    if detail["status"] == "failed":
        assert "Internal error" not in detail["error"], detail["error"]
        return
    results = check_results(detail, allow_failed_modules=True)
    for name, state in results["module_status"].items():
        if state["status"] == "failed":
            assert "Internal error" not in state["error"], (name, state)
    # Every export must render for any completed analysis.
    assert client.get(f"/api/analyses/{detail['id']}/report").status_code == 200
    for kind in ("summary", "features", "coverage", "ml", "privacy", "fairness"):
        assert (
            client.get(f"/api/analyses/{detail['id']}/report", params={"format": "csv", "kind": kind}).status_code
            == 200
        )
    insights = client.post(f"/api/analyses/{detail['id']}/insights", json={"use_llm": False})
    assert insights.status_code == 200 and strict_json(insights.text)["source"] == "deterministic"
