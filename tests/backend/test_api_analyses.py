"""Analysis API end to end: create → run → results → insights → reports; error paths."""

from __future__ import annotations

import io
import time

import pandas as pd
import pytest
from conftest import make_customers, upload


@pytest.fixture(scope="module")
def completed_analysis(client):
    samples = {d["original_filename"]: d["id"] for d in client.post("/api/datasets/samples").json()}
    real, flawed = samples["customers_real.csv"], samples["customers_synthetic_flawed.csv"]
    mapping = client.post(
        "/api/datasets/schema-match", json={"real_dataset_id": real, "synthetic_dataset_id": flawed}
    ).json()["suggested_mapping"]
    assert mapping["monthly_spend"] == "Monthly_Spend"
    response = client.post(
        "/api/analyses",
        json={
            "real_dataset_id": real,
            "synthetic_dataset_id": flawed,
            "column_mapping": mapping,
            "normalize_categories": True,
            "target_column": "churn",
            "subgroup_column": "gender",
            "models": ["linear", "random_forest"],
            "compute_shap": False,
        },
    )
    assert response.status_code == 202
    detail = client.get(f"/api/analyses/{response.json()['id']}").json()
    assert detail["status"] == "completed", detail["error"]
    return detail


def test_all_modules_complete_with_real_results(completed_analysis):
    results = completed_analysis["results"]
    assert {k: v["status"] for k, v in results["module_status"].items()} == {
        "statistics": "completed",
        "coverage": "completed",
        "ml_utility": "completed",
        "privacy": "completed",
        "fairness": "completed",
    }
    assert completed_analysis["fidelity_score"] == results["statistics"]["fidelity_score"]
    assert results["overview"]["column_mapping"]["monthly_spend"] == "Monthly_Spend"
    # Known, documented flaws of the flawed sample are detected.
    assert results["privacy"]["exact_matches"] == 40 and results["privacy"]["risk_level"] == "high"
    assert any(g["type"] == "category" and g["values"] == ["islands"] for g in results["coverage"]["gaps"])
    top_pair = results["statistics"]["correlation"]["top_pairs"][0]
    assert {top_pair["a"], top_pair["b"]} == {"income", "credit_score"}
    age = next(f for f in results["statistics"]["features"] if f["column"] == "age")
    assert age["severity"] in ("medium", "high")
    assert results["recommendations"] and all("evidence" in r for r in results["recommendations"])


def test_faithful_sample_scores_higher_than_flawed(client, completed_analysis):
    samples = {d["original_filename"]: d["id"] for d in client.post("/api/datasets/samples").json()}
    response = client.post(
        "/api/analyses",
        json={
            "real_dataset_id": samples["customers_real.csv"],
            "synthetic_dataset_id": samples["customers_synthetic_good.csv"],
            "target_column": "churn",
            "models": ["linear"],
            "compute_shap": False,
        },
    )
    good = client.get(f"/api/analyses/{response.json()['id']}").json()
    assert good["status"] == "completed"
    assert good["fidelity_score"] > completed_analysis["fidelity_score"]
    assert good["utility_score"] > completed_analysis["utility_score"]
    assert good["privacy_risk"] == "low"


def test_insights_fallback_and_persistence(client, completed_analysis):
    analysis_id = completed_analysis["id"]
    assert client.get(f"/api/analyses/{analysis_id}/insights").status_code == 404
    insights = client.post(f"/api/analyses/{analysis_id}/insights", json={"use_llm": True}).json()
    assert insights["source"] == "deterministic" and insights["fallback_reason"]
    assert (
        client.get(f"/api/analyses/{analysis_id}/insights").json()["executive_summary"] == insights["executive_summary"]
    )


def test_pdf_report(client, completed_analysis):
    response = client.get(f"/api/analyses/{completed_analysis['id']}/report?format=pdf")
    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert response.content[:5] == b"%PDF-" and len(response.content) > 50_000


@pytest.mark.parametrize("kind", ["summary", "features", "coverage", "ml", "privacy", "fairness"])
def test_csv_exports(client, completed_analysis, kind):
    response = client.get(f"/api/analyses/{completed_analysis['id']}/report?format=csv&kind={kind}")
    assert response.status_code == 200
    frame = pd.read_csv(io.StringIO(response.text))
    assert len(frame) > 0


def test_csv_export_unknown_kind(client, completed_analysis):
    response = client.get(f"/api/analyses/{completed_analysis['id']}/report?format=csv&kind=bogus")
    assert response.status_code == 422 and response.json()["error"]["code"] == "unknown_export"


def test_dashboard_reflects_analyses(client, completed_analysis):
    body = client.get("/api/dashboard").json()
    assert body["totals"]["completed_analyses"] >= 1
    assert body["averages"]["fidelity"] is not None
    assert body["uses_sample_data"] is True
    assert body["feature_quality"]


def test_validation_errors(client, real_frame):
    real_id = upload(client, real_frame, "real").json()["dataset"]["id"]
    same = client.post("/api/analyses", json={"real_dataset_id": real_id, "synthetic_dataset_id": real_id})
    assert same.status_code == 422
    wrong_role = client.post(
        "/api/analyses",
        json={
            "real_dataset_id": real_id,
            "synthetic_dataset_id": upload(client, real_frame, "real").json()["dataset"]["id"],
        },
    )
    assert wrong_role.status_code == 422 and wrong_role.json()["error"]["code"] == "wrong_role"
    unknown_field = client.post(
        "/api/analyses", json={"real_dataset_id": real_id, "synthetic_dataset_id": "x", "bogus": 1}
    )
    assert unknown_field.status_code == 422


def test_bad_mapping_fails_with_clear_message(client, real_frame, synth_frame):
    real_id = upload(client, real_frame, "real").json()["dataset"]["id"]
    synth_id = upload(client, synth_frame, "synthetic").json()["dataset"]["id"]
    created = client.post(
        "/api/analyses",
        json={
            "real_dataset_id": real_id,
            "synthetic_dataset_id": synth_id,
            "column_mapping": {"age": "does_not_exist"},
        },
    ).json()
    detail = client.get(f"/api/analyses/{created['id']}").json()
    assert detail["status"] == "failed" and "do not exist" in detail["error"]
    report = client.get(f"/api/analyses/{created['id']}/report")
    assert report.status_code == 422 and report.json()["error"]["code"] == "analysis_not_completed"


def test_missing_target_skips_ml_explicitly(client, real_frame, synth_frame):
    real_id = upload(client, real_frame, "real").json()["dataset"]["id"]
    synth_id = upload(client, synth_frame, "synthetic").json()["dataset"]["id"]
    created = client.post("/api/analyses", json={"real_dataset_id": real_id, "synthetic_dataset_id": synth_id})
    results = client.get(f"/api/analyses/{created.json()['id']}").json()["results"]
    assert results["module_status"]["ml_utility"] == {"status": "skipped", "reason": "No target column selected."}
    assert results["module_status"]["fairness"]["status"] == "skipped"


def test_background_execution_path(client, monkeypatch):
    """Run through the real thread pool (not inline) and poll status transitions."""
    from app.core.config import get_settings

    monkeypatch.setattr(get_settings(), "run_jobs_inline", False)
    real_id = upload(client, make_customers(300, 30), "real").json()["dataset"]["id"]
    synth_id = upload(client, make_customers(300, 31), "synthetic").json()["dataset"]["id"]
    created = client.post(
        "/api/analyses",
        json={
            "real_dataset_id": real_id,
            "synthetic_dataset_id": synth_id,
            "target_column": "target",
            "models": ["linear"],
        },
    ).json()
    assert created["status"] in ("pending", "running")
    deadline = time.time() + 120
    status = created["status"]
    while time.time() < deadline and status not in ("completed", "failed"):
        time.sleep(0.5)
        status = client.get(f"/api/analyses/{created['id']}/status").json()["status"]
    assert status == "completed"


def test_delete_analysis(client, real_frame, synth_frame):
    real_id = upload(client, real_frame, "real").json()["dataset"]["id"]
    synth_id = upload(client, synth_frame, "synthetic").json()["dataset"]["id"]
    created = client.post("/api/analyses", json={"real_dataset_id": real_id, "synthetic_dataset_id": synth_id}).json()
    assert client.delete(f"/api/analyses/{created['id']}").status_code == 204
    assert client.get(f"/api/analyses/{created['id']}").status_code == 404


def test_concurrent_runs_and_delete_during_run(client, monkeypatch, caplog):
    """Two analyses run concurrently in the thread pool; deleting one's dataset mid-run removes it
    cleanly while the other still completes with intact results."""
    from app.core.config import get_settings

    monkeypatch.setattr(get_settings(), "run_jobs_inline", False)
    body = {"target_column": "target", "models": ["linear", "random_forest"], "compute_shap": False}
    keep_real = upload(client, make_customers(1500, 40), "real").json()["dataset"]["id"]
    keep_synth = upload(client, make_customers(1500, 41), "synthetic").json()["dataset"]["id"]
    doomed_real = upload(client, make_customers(1500, 42), "real").json()["dataset"]["id"]
    doomed_synth = upload(client, make_customers(1500, 43), "synthetic").json()["dataset"]["id"]
    kept = client.post("/api/analyses", json={"real_dataset_id": keep_real, "synthetic_dataset_id": keep_synth, **body})
    doomed = client.post(
        "/api/analyses", json={"real_dataset_id": doomed_real, "synthetic_dataset_id": doomed_synth, **body}
    )
    assert kept.status_code == doomed.status_code == 202
    deadline = time.time() + 60
    while (
        time.time() < deadline
        and client.get(f"/api/analyses/{doomed.json()['id']}/status").json()["status"] == "pending"
    ):
        time.sleep(0.05)
    assert client.delete(f"/api/datasets/{doomed_real}").status_code in (200, 204)
    assert client.get(f"/api/analyses/{doomed.json()['id']}").status_code == 404

    deadline = time.time() + 180
    status = "pending"
    while time.time() < deadline and status not in ("completed", "failed"):
        time.sleep(0.5)
        status = client.get(f"/api/analyses/{kept.json()['id']}/status").json()["status"]
    assert status == "completed"
    from invariants import check_results, strict_json

    check_results(strict_json(client.get(f"/api/analyses/{kept.json()['id']}").text))
    # Give the orphaned job time to finish, then make sure it neither crashed nor resurrected its row.
    time.sleep(3)
    assert client.get(f"/api/analyses/{doomed.json()['id']}").status_code == 404
    assert not [r for r in caplog.records if "crashed" in r.getMessage()]


@pytest.mark.parametrize("module", ["analysis_runner", "generation"])
def test_status_update_tolerates_row_deleted_mid_update(client, monkeypatch, module):
    """A job writing progress while its row is deleted must not crash (it is simply discarded)."""
    import importlib

    from sqlalchemy.orm import Session

    from app.core.database import session_scope
    from app.models.orm import Analysis, Dataset, GenerationJob

    service = importlib.import_module(f"app.services.{module}")
    model = Analysis if module == "analysis_runner" else GenerationJob
    real_id = upload(client, make_customers(60, 1), "real").json()["dataset"]["id"]
    with session_scope() as session:
        dataset = session.get(Dataset, real_id)
        fields = (
            {"name": "race", "real_dataset_id": real_id, "synthetic_dataset_id": real_id, "config": {}}
            if model is Analysis
            else {"real_dataset_id": real_id, "generator": "gaussian_copula", "params": {}, "lineage_id": "lin"}
        )
        row = model(**fields)
        session.add(row)
        session.flush()
        row_id = row.id
        assert dataset is not None
    original_get = Session.get

    def get_then_delete(self, entity, ident, *args, **kwargs):
        found = original_get(self, entity, ident, *args, **kwargs)
        if entity is model and ident == row_id:
            with session_scope() as other:
                other.delete(original_get(other, model, row_id))
        return found

    monkeypatch.setattr(Session, "get", get_then_delete)
    service._update(row_id, progress=50.0)  # must not raise
    monkeypatch.setattr(Session, "get", original_get)
    with session_scope() as session:
        assert session.get(model, row_id) is None
