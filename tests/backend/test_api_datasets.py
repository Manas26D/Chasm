"""Dataset API: upload validation, profiling, preview, schema matching, samples, deletion."""

from __future__ import annotations

import io

import pandas as pd
from conftest import upload


def test_health(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["database"] == "ok"
    assert body["gemini_configured"] is False


def test_upload_and_profile(client, real_frame):
    response = upload(client, real_frame, "real", "customers.csv")
    assert response.status_code == 201
    dataset = response.json()["dataset"]
    assert dataset["n_rows"] == 400 and dataset["n_columns"] == 5 and dataset["role"] == "real"
    assert dataset["name"] == "customers"

    profile = client.get(f"/api/datasets/{dataset['id']}/profile").json()["profile"]
    kinds = {c["name"]: c["kind"] for c in profile["columns"]}
    assert kinds == {
        "age": "numerical",
        "income": "numerical",
        "region": "categorical",
        "group": "categorical",
        "target": "categorical",
    }
    age = next(c for c in profile["columns"] if c["name"] == "age")
    assert age["numeric"]["min"] >= 18 and age["numeric"]["max"] <= 80
    assert abs(age["numeric"]["mean"] - real_frame["age"].mean()) < 1e-6

    preview = client.get(f"/api/datasets/{dataset['id']}/preview?rows=5").json()
    assert preview["columns"] == list(real_frame.columns) and len(preview["rows"]) == 5

    csv_profile = client.get(f"/api/datasets/{dataset['id']}/profile?format=csv")
    assert csv_profile.status_code == 200 and csv_profile.text.startswith("column,kind")


def test_rejects_non_csv_extension(client, real_frame):
    response = upload(client, real_frame, "real", "data.xlsx")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_file_type"


def test_rejects_empty_file(client):
    response = upload(client, b"", "real")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "empty_file"


def test_rejects_header_only(client):
    response = upload(client, b"a,b,c\n", "real")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "no_rows"


def test_rejects_malformed_csv(client):
    response = upload(client, b"a,b\n1,2\n3,4,5,6\n7,8\n", "real")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "malformed_csv"


def test_rejects_binary_file(client):
    response = upload(client, b"PK\x03\x04\x00\x00binary", "real")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "not_csv"


def test_rejects_duplicate_columns(client):
    response = upload(client, b"a,b,a\n1,2,3\n", "real")
    assert response.status_code == 422
    assert response.json()["error"]["details"]["columns"] == ["a"]


def test_rejects_oversized_file(client, monkeypatch):
    from app.core.config import get_settings

    monkeypatch.setattr(get_settings(), "max_upload_mb", 1)
    big = b"x,y\n" + b"1234567890,1234567890\n" * 60_000
    response = upload(client, big, "real")
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "payload_too_large"


def test_invalid_role_is_rejected(client, real_frame):
    response = upload(client, real_frame, "holdout")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "request_validation_failed"


def test_semicolon_delimiter_and_missing_values(client):
    content = b"name;score;city\nann;1.5;\nbob;;oslo\ncid;3.5;rome\n"
    response = upload(client, content, "real", "semi.csv")
    assert response.status_code == 201
    warnings = response.json()["warnings"]
    assert any("delimiter" in w for w in warnings)
    profile = client.get(f"/api/datasets/{response.json()['dataset']['id']}/profile").json()["profile"]
    score = next(c for c in profile["columns"] if c["name"] == "score")
    assert score["n_missing"] == 1


def test_filename_is_sanitised(client, real_frame):
    response = upload(client, real_frame, "real", "../../etc/evil<script>.csv")
    assert response.status_code == 201
    dataset = response.json()["dataset"]
    assert "/" not in dataset["original_filename"] and "<" not in dataset["original_filename"]
    assert dataset["original_filename"].endswith(".csv")


def test_not_found_has_structured_error(client):
    response = client.get("/api/datasets/doesnotexist")
    assert response.status_code == 404
    assert response.json() == {
        "error": {"code": "dataset_not_found", "message": "Dataset 'doesnotexist' was not found.", "details": {}}
    }


def test_schema_match_reports_mismatches(client, real_frame):
    synth = real_frame.rename(columns={"income": "Income"}).drop(columns=["group"])
    synth["extra_col"] = 1.0
    synth["region"] = synth["region"].str.upper()
    real_id = upload(client, real_frame, "real").json()["dataset"]["id"]
    synth_id = upload(client, synth, "synthetic").json()["dataset"]["id"]
    result = client.post(
        "/api/datasets/schema-match", json={"real_dataset_id": real_id, "synthetic_dataset_id": synth_id}
    ).json()
    by_column = {c["real_column"]: c for c in result["columns"]}
    assert by_column["income"]["synthetic_column"] == "Income"
    assert by_column["income"]["match_method"] == "normalized"
    assert by_column["group"]["synthetic_column"] is None
    issue_types = {(i["type"], i["column"]) for i in result["issues"]}
    assert ("missing_column", "group") in issue_types
    assert ("extra_column", "extra_col") in issue_types
    assert ("category_representation", "region") in issue_types
    assert result["suggested_mapping"]["income"] == "Income"


def test_schema_match_type_mismatch(client, real_frame):
    synth = real_frame.copy()
    synth["age"] = ["young" if a < 40 else "old" for a in synth["age"]]
    real_id = upload(client, real_frame, "real").json()["dataset"]["id"]
    synth_id = upload(client, synth, "synthetic").json()["dataset"]["id"]
    result = client.post(
        "/api/datasets/schema-match", json={"real_dataset_id": real_id, "synthetic_dataset_id": synth_id}
    ).json()
    assert any(i["type"] == "type_mismatch" and i["column"] == "age" for i in result["issues"])


def test_samples_load_idempotently(client):
    first = client.post("/api/datasets/samples")
    assert first.status_code == 201
    second = client.post("/api/datasets/samples").json()
    assert [d["id"] for d in first.json()] == [d["id"] for d in second]
    assert all(d["source"] == "sample" and "CC0" in d["description"] for d in second)


def test_delete_dataset_cascades_to_analyses(client, real_frame, synth_frame):
    real_id = upload(client, real_frame, "real").json()["dataset"]["id"]
    synth_id = upload(client, synth_frame, "synthetic").json()["dataset"]["id"]
    analysis = client.post(
        "/api/analyses",
        json={
            "real_dataset_id": real_id,
            "synthetic_dataset_id": synth_id,
            "modules": {
                "statistics": True,
                "coverage": False,
                "ml_utility": False,
                "privacy": False,
                "fairness": False,
            },
        },
    ).json()
    impact = client.get(f"/api/datasets/{real_id}/deletion-impact").json()
    assert impact["analyses"] == 1
    deleted = client.delete(f"/api/datasets/{real_id}").json()
    assert deleted["deleted_dataset_ids"] == [real_id]
    assert deleted["deleted_analysis_ids"] == [analysis["id"]]
    assert client.get(f"/api/datasets/{real_id}").status_code == 404
    assert client.get(f"/api/analyses/{analysis['id']}").status_code == 404
    assert client.get(f"/api/datasets/{synth_id}").status_code == 200


def test_download_returns_normalised_csv(client, real_frame):
    dataset_id = upload(client, real_frame, "real").json()["dataset"]["id"]
    response = client.get(f"/api/datasets/{dataset_id}/download")
    assert response.status_code == 200
    downloaded = pd.read_csv(io.StringIO(response.text))
    assert list(downloaded.columns) == list(real_frame.columns) and len(downloaded) == len(real_frame)


def test_health_reports_unwritable_storage(client, monkeypatch):
    from app.api.routes import system

    monkeypatch.setattr(system, "_storage_writable", lambda: False)
    response = client.get("/api/health")
    assert response.status_code == 503
    assert response.json()["status"] == "degraded" and response.json()["storage"] == "not writable"


def test_health_reports_database_failure(client, monkeypatch):
    from sqlalchemy.exc import OperationalError
    from sqlalchemy.orm import Session

    def broken(self, *args, **kwargs):
        raise OperationalError("SELECT 1", {}, Exception("database is locked"))

    monkeypatch.setattr(Session, "execute", broken)
    response = client.get("/api/health")
    assert response.status_code == 503 and response.json()["database"] == "unavailable"
    assert "locked" not in response.text  # driver messages are logged, not returned
