"""SDV generation workflow: isolation split, evaluation, versioning, comparison and validation."""

from __future__ import annotations

import pytest
from conftest import make_customers, upload

from app.services.generation import sdv_available

pytestmark = pytest.mark.skipif(not sdv_available(), reason="SDV is not installed")


@pytest.fixture(scope="module")
def real_id(client):
    return upload(client, make_customers(500, 40), "real", "gen_source.csv").json()["dataset"]["id"]


def test_generator_catalogue(client):
    body = client.get("/api/generation/generators").json()
    assert body["available"] is True
    assert {g["key"] for g in body["generators"]} == {"gaussian_copula", "ctgan", "tvae", "copulagan"}


def test_parameter_validation(client, real_id):
    too_many_epochs = client.post(
        "/api/generation/jobs", json={"real_dataset_id": real_id, "generator": "ctgan", "params": {"epochs": 10_000}}
    )
    assert too_many_epochs.status_code == 422
    unknown = client.post(
        "/api/generation/jobs",
        json={"real_dataset_id": real_id, "generator": "gaussian_copula", "params": {"epochs": 5}},
    )
    assert unknown.status_code == 422
    bad_batch = client.post(
        "/api/generation/jobs", json={"real_dataset_id": real_id, "generator": "ctgan", "params": {"batch_size": 25}}
    )
    assert bad_batch.status_code == 422


def test_generate_evaluate_iterate_compare(client, real_id):
    job = client.post(
        "/api/generation/jobs",
        json={
            "real_dataset_id": real_id,
            "generator": "gaussian_copula",
            "target_column": "target",
            "subgroup_column": "group",
            "models": ["linear"],
            "num_rows": 300,
        },
    ).json()
    job = client.get(f"/api/generation/jobs/{job['id']}").json()
    assert job["status"] == "completed", job["error"]
    train = client.get(f"/api/datasets/{job['train_dataset_id']}").json()
    holdout = client.get(f"/api/datasets/{job['holdout_dataset_id']}").json()
    output = client.get(f"/api/datasets/{job['output_dataset_id']}").json()
    assert train["n_rows"] == 400 and holdout["n_rows"] == 100 and output["n_rows"] == 300
    assert output["role"] == "synthetic" and output["source"] == "generated"

    analysis = client.get(f"/api/analyses/{job['analysis_id']}").json()
    assert analysis["status"] == "completed"
    assert analysis["real_dataset_id"] == job["train_dataset_id"]  # compared against the source training data
    assert analysis["holdout_dataset_id"] == job["holdout_dataset_id"]
    ml = analysis["results"]["ml_utility"]
    assert ml["n_real_test"] == 100  # evaluated on the isolated holdout
    assert analysis["results"]["privacy"]["membership_inference"]["status"] == "completed"

    suggestions = client.get(f"/api/generation/jobs/{job['id']}/suggestions").json()["suggestions"]
    assert suggestions
    nxt = suggestions[0]
    v2 = client.post(
        "/api/generation/jobs",
        json={
            "real_dataset_id": real_id,
            "generator": "gaussian_copula",
            "params": {"default_distribution": "truncnorm"},
            "parent_job_id": job["id"],
            "target_column": "target",
            "models": ["linear"],
            "num_rows": 300,
        },
    ).json()
    v2 = client.get(f"/api/generation/jobs/{v2['id']}").json()
    assert v2["status"] == "completed" and v2["version"] == 2 and v2["lineage_id"] == job["lineage_id"]
    assert v2["train_dataset_id"] == job["train_dataset_id"]  # same split → comparable versions
    comparison = client.get(f"/api/generation/jobs/{v2['id']}/compare").json()
    assert {m["metric"] for m in comparison["metrics"]} >= {"fidelity", "coverage", "utility"}
    for metric in comparison["metrics"]:
        assert metric["verdict"] in ("improved", "regressed", "unchanged", "not comparable")
    assert set(comparison["confirmed_improvements"]) <= {
        m["metric"] for m in comparison["metrics"] if m["verdict"] == "improved"
    }
    assert nxt["generator"] in ("gaussian_copula", "ctgan", "tvae", "copulagan")


def test_ctgan_short_run(client, real_id):
    job = client.post(
        "/api/generation/jobs",
        json={
            "real_dataset_id": real_id,
            "generator": "ctgan",
            "params": {"epochs": 2, "batch_size": 100},
            "num_rows": 100,
            "auto_evaluate": False,
        },
    ).json()
    job = client.get(f"/api/generation/jobs/{job['id']}").json()
    assert job["status"] == "completed", job["error"]
    assert client.get(f"/api/datasets/{job['output_dataset_id']}").json()["n_rows"] == 100


def test_split_datasets_cannot_seed_generation(client, real_id):
    jobs = client.get(f"/api/generation/jobs?real_dataset_id={real_id}").json()
    split_id = jobs[0]["train_dataset_id"]
    response = client.post("/api/generation/jobs", json={"real_dataset_id": split_id, "generator": "gaussian_copula"})
    assert response.status_code == 422


def test_source_deleted_during_training_leaves_no_orphans(client, monkeypatch):
    from app.core.database import session_scope
    from app.services import datasets as dataset_service
    from app.services import generation

    source = upload(client, make_customers(300, 77), "real", "doomed_source.csv").json()["dataset"]["id"]
    before = {d["id"] for d in client.get("/api/datasets").json()}
    original_fit = generation._fit

    def fit_then_delete_source(synthesizer, frame):
        original_fit(synthesizer, frame)
        with session_scope() as session:
            dataset_service.delete_dataset(session, source)

    monkeypatch.setattr(generation, "_fit", fit_then_delete_source)
    created = client.post(
        "/api/generation/jobs", json={"real_dataset_id": source, "generator": "gaussian_copula", "auto_evaluate": False}
    )
    # Inline execution finishes before the response, so the job is already gone: a clean 404, not a 500.
    assert created.status_code == 404, created.text
    assert created.json()["error"]["code"] == "generation_job_not_found"
    after = {d["id"] for d in client.get("/api/datasets").json()}
    assert after == before - {source}  # no output, train or holdout dataset left behind
