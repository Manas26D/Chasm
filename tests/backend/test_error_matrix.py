"""Error matrix: malformed uploads, degenerate data, bad configurations and API misuse.

Every case must end in one of two ways: a completed analysis whose output passes the integrity
invariants, or a clear, structured error. A 500, an "Internal error" module status or a non-finite
number in the JSON is a failure.
"""

from __future__ import annotations

import io

import numpy as np
import pandas as pd
import pytest
from conftest import csv_bytes, make_customers, upload
from invariants import check_results, strict_json

FAST = {"models": ["linear"], "compute_shap": False}


def _id(response) -> str:
    assert response.status_code == 201, response.text
    return response.json()["dataset"]["id"]


def analyse(client, real, synth, *, holdout=None, expect_failure=False, allow_failed_modules=False, **config):
    """Upload both datasets, run an analysis inline and return (detail, results)."""
    body = {
        "real_dataset_id": _id(upload(client, real, "real")),
        "synthetic_dataset_id": _id(upload(client, synth, "synthetic")),
    }
    if holdout is not None:
        body["holdout_dataset_id"] = _id(upload(client, holdout, "real"))
    body.update({**FAST, **config})
    created = client.post("/api/analyses", json=body)
    assert created.status_code == 202, created.text
    response = client.get(f"/api/analyses/{created.json()['id']}")
    assert response.status_code == 200
    detail = strict_json(response.text)
    if expect_failure:
        assert detail["status"] == "failed", detail["status"]
        assert detail["error"] and "Internal error" not in detail["error"], detail["error"]
        return detail, None
    return detail, check_results(detail, allow_failed_modules=allow_failed_modules)


def error_code(response) -> str:
    body = strict_json(response.text)
    assert "error" in body and body["error"]["message"], body
    return body["error"]["code"]


# --- Upload parsing -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("content", "code"),
    [
        (b"   \n\n  \n", "empty_file"),
        (b"\n\n", "empty_file"),
        (b"a,b\n1,2\n3,4,5,6\n", "malformed_csv"),
        (b"PK\x03\x04\x14\x00\x06\x00" + b"\x00" * 64, "not_csv"),
        (b"\x1f\x8b\x08\x00" + b"\x00" * 64, "not_csv"),
        (b"a,a ,b\n1,2,3\n", "duplicate_columns"),
    ],
    ids=["whitespace-only", "blank-lines", "ragged-row", "zip-xlsx", "gzip", "duplicate-after-trim"],
)
def test_rejected_uploads(client, content, code):
    response = upload(client, content, "real")
    assert response.status_code == 422, response.text
    assert error_code(response) == code


def test_upload_without_file_or_role(client):
    no_file = client.post("/api/datasets/upload", data={"role": "real"})
    assert no_file.status_code == 422 and error_code(no_file)
    no_role = client.post("/api/datasets/upload", files={"file": ("a.csv", io.BytesIO(b"a,b\n1,2\n"), "text/csv")})
    assert no_role.status_code == 422 and error_code(no_role)


def test_extension_is_case_insensitive(client):
    response = upload(client, b"a,b\n1,x\n2,y\n", "real", filename="data.CSV")
    assert response.status_code == 201, response.text


@pytest.mark.parametrize("filename", ["data.xlsx", "data", "data.csv.exe", "data.tsv", "data.txt"])
def test_rejected_extensions(client, filename):
    response = upload(client, b"a,b\n1,2\n", "real", filename=filename)
    assert response.status_code == 422, response.text


@pytest.mark.parametrize(
    ("encoded", "label"),
    [
        ("name,city\nJosé,Zürich\nRenée,Köln\n".encode("utf-8-sig"), "utf-8-bom"),
        ("name,city\nJosé,Zürich\nRenée,Köln\n".encode("cp1252"), "cp1252"),
        ("name,city\nJosé,Zürich\nRenée,Köln\n".encode("utf-16"), "utf-16-bom"),
        ("name,city\r\nJosé,Zürich\r\nRenée,Köln\r\n".encode(), "crlf"),
    ],
)
def test_encodings_round_trip(client, encoded, label):
    response = upload(client, encoded, "real")
    assert response.status_code == 201, (label, response.text)
    dataset_id = response.json()["dataset"]["id"]
    stored = client.get(f"/api/datasets/{dataset_id}/download")
    frame = pd.read_csv(io.BytesIO(stored.content))
    assert list(frame.columns) == ["name", "city"], label
    assert frame["city"].tolist() == ["Zürich", "Köln"], label


@pytest.mark.parametrize("delimiter", [",", ";", "\t", "|"])
def test_delimiters_and_quoting(client, delimiter):
    rows = [["id_text", "note", "value"], ["a", f'"has {delimiter} inside"', "1.5"], ["b", '"line\nbreak"', "2.5"]]
    rows += [[f"r{i}", f"n{i}", str(i)] for i in range(20)]
    content = "\n".join(delimiter.join(r) for r in rows).encode()
    response = upload(client, content, "real")
    assert response.status_code == 201, response.text
    dataset = response.json()["dataset"]
    assert dataset["n_columns"] == 3 and dataset["n_rows"] == 22


def test_unicode_and_hostile_column_names(client):
    frame = pd.DataFrame(
        {
            "=cmd|' /C calc'!A0": np.arange(60) % 7,
            "名前": ["甲", "乙", "丙"] * 20,
            "emoji 🚀": np.linspace(0, 1, 60),
            "<script>alert(1)</script>": ["x", "y"] * 30,
            "a" * 300: np.arange(60) * 1.5,
        }
    )
    response = upload(client, frame, "real")
    assert response.status_code == 201, response.text
    dataset_id = response.json()["dataset"]["id"]
    profile = client.get(f"/api/datasets/{dataset_id}/profile")
    assert profile.status_code == 200
    # The profile CSV is opened in spreadsheets: formula-like cells must be neutralised.
    exported = client.get(f"/api/datasets/{dataset_id}/profile?format=csv")
    assert exported.status_code == 200
    assert "\n=cmd" not in exported.text and ",=cmd" not in exported.text and "'=cmd" in exported.text


@pytest.mark.parametrize("filename", ["名前 データ.csv", 'quote"d;name.csv', "emoji🚀.csv", "naïve résumé.csv"])
def test_non_ascii_filenames_in_downloads(client, filename):
    response = upload(client, csv_bytes(make_customers(60, 1)), "real", filename=filename)
    assert response.status_code == 201, response.text
    dataset_id = response.json()["dataset"]["id"]
    for path in (f"/api/datasets/{dataset_id}/profile?format=csv", f"/api/datasets/{dataset_id}/download"):
        download = client.get(path)
        assert download.status_code == 200, (path, download.text)
        disposition = download.headers["content-disposition"]
        assert disposition.startswith("attachment;") and "\n" not in disposition


def test_infinite_and_extreme_values_are_not_propagated(client):
    real = make_customers(300, 1)
    synth = make_customers(300, 2)
    real["income"] = real["income"].astype(object)
    real.loc[:4, "income"] = ["inf", "-inf", "1e400", "nan", "Infinity"]
    synth["income"] = synth["income"].astype(float)
    synth.loc[:2, "income"] = [1e308, -1e308, 1e-308]
    detail, results = analyse(client, real, synth, target_column="target", subgroup_column="group")
    income = next(f for f in results["statistics"]["features"] if f["column"] == "income")
    assert income["severity"] in ("none", "low", "medium", "high")


# --- Degenerate datasets ------------------------------------------------------------------------


def test_tiny_datasets(client):
    real, synth = make_customers(12, 3), make_customers(10, 4)
    detail, results = analyse(client, real, synth, target_column="target", subgroup_column="group")
    for name in ("ml_utility", "fairness"):
        assert results["module_status"][name]["status"] in ("completed", "skipped", "failed")


def test_single_row_datasets(client):
    # One row: every column is constant, so nothing can be compared. The analysis must say so.
    real, synth = make_customers(1, 3), make_customers(1, 4)
    detail, _ = analyse(client, real, synth, expect_failure=True)
    assert "No analysable columns" in detail["error"]


def test_single_shared_column(client):
    real = pd.DataFrame({"x": np.random.default_rng(0).normal(size=200)})
    synth = pd.DataFrame({"x": np.random.default_rng(1).normal(size=200)})
    detail, results = analyse(client, real, synth)
    assert results["module_status"]["statistics"]["status"] == "completed"


def test_all_categorical(client):
    rng = np.random.default_rng(5)

    def frame(seed):
        r = np.random.default_rng(seed)
        return pd.DataFrame(
            {c: r.choice(list("abcd"), 300) for c in ("p", "q", "r")} | {"t": r.choice(["y", "n"], 300)}
        )

    del rng
    analyse(client, frame(1), frame(2), target_column="t", subgroup_column="p")


def test_all_numeric_with_regression_target(client):
    def frame(seed):
        r = np.random.default_rng(seed)
        x = r.normal(size=(400, 3))
        return pd.DataFrame(
            {"a": x[:, 0], "b": x[:, 1], "c": x[:, 2], "y": x @ [1.0, -2.0, 0.5] + r.normal(0, 0.1, 400)}
        )

    detail, results = analyse(client, frame(1), frame(2), target_column="y", task_type="auto")
    ml = results["ml_utility"]
    assert ml["task_type"] == "regression"
    assert all(m["experiments"]["trtr"]["status"] == "completed" for m in ml["models"])


def test_constant_and_empty_columns(client):
    real = make_customers(200, 1).assign(const="same", empty=np.nan, const_num=5)
    synth = make_customers(200, 2).assign(const="same", empty=np.nan, const_num=5)
    detail, results = analyse(client, real, synth, target_column="target")
    analysed = {f["column"] for f in results["statistics"]["features"]}
    assert not analysed & {"const", "empty", "const_num"}


def test_constant_target_skips_ml_with_reason(client):
    real = make_customers(200, 1).assign(target="yes")
    synth = make_customers(200, 2).assign(target="yes")
    detail, results = analyse(client, real, synth, target_column="target", subgroup_column="group")
    assert results["module_status"]["ml_utility"] == {
        "status": "skipped",
        "reason": "Target column 'target' has a single distinct value in the real data.",
    }
    assert results["module_status"]["statistics"]["status"] == "completed"
    assert results["module_status"]["fairness"]["status"] == "completed"


def test_single_class_in_synthetic_only(client):
    synth = make_customers(300, 2).assign(target="no")
    detail, results = analyse(client, make_customers(300, 1), synth, target_column="target", allow_failed_modules=True)
    status = results["module_status"]["ml_utility"]
    assert status["status"] in ("completed", "failed")
    if status["status"] == "completed":
        # TRTR still works; TSTR cannot train a classifier on one class and must say so, not score it.
        for model in results["ml_utility"]["models"]:
            assert model["experiments"]["trtr"]["status"] == "completed"
            tstr = model["experiments"]["tstr"]
            assert tstr["status"] != "completed" or tstr["metrics"]["f1_macro"] <= 0.5, tstr


def test_all_missing_target(client):
    real = make_customers(200, 1)
    real["target"] = np.nan
    detail, results = analyse(client, real, make_customers(200, 2), target_column="target")
    assert "no non-missing values" in results["module_status"]["ml_utility"]["reason"]


def test_mostly_missing_target(client):
    real = make_customers(300, 1)
    real.loc[real.index[5:], "target"] = np.nan
    analyse(client, real, make_customers(300, 2), target_column="target", allow_failed_modules=True)


def test_high_cardinality_target(client):
    real = make_customers(400, 1).assign(target=[f"class_{i % 150}" for i in range(400)])
    synth = make_customers(400, 2).assign(target=[f"class_{(i * 7) % 150}" for i in range(400)])
    analyse(client, real, synth, target_column="target", task_type="classification", allow_failed_modules=True)


def test_synthetic_target_has_unseen_classes(client):
    synth = make_customers(300, 2)
    synth.loc[:40, "target"] = "maybe"
    analyse(client, make_customers(300, 1), synth, target_column="target", subgroup_column="group")


def test_positive_class_not_present(client):
    analyse(
        client,
        make_customers(300, 1),
        make_customers(300, 2),
        target_column="target",
        positive_class="absent",
        allow_failed_modules=True,
    )


def test_numeric_subgroup_and_tiny_groups(client):
    real = make_customers(300, 1)
    synth = make_customers(300, 2)
    real["group"] = ["rare"] * 3 + ["common"] * 297
    analyse(client, real, synth, target_column="target", subgroup_column="group")
    analyse(client, make_customers(300, 5), make_customers(300, 6), target_column="target", subgroup_column="income")


def test_datetime_and_mixed_type_columns(client):
    def frame(seed):
        r = np.random.default_rng(seed)
        base = pd.Timestamp("2020-01-01")
        return pd.DataFrame(
            {
                "when": [(base + pd.Timedelta(days=int(d))).strftime("%Y-%m-%d") for d in r.integers(0, 900, 300)],
                "mixed": r.choice(["1", "2", "x", "", "3.5"], 300),
                "num": r.normal(size=300),
                "t": r.choice(["a", "b"], 300),
            }
        )

    detail, results = analyse(client, frame(1), frame(2), target_column="t")
    kinds = {f["column"]: f.get("kind") for f in results["statistics"]["features"]}
    assert "when" in kinds


def test_duplicate_rows_and_exact_copy(client):
    real = make_customers(300, 1)
    detail, results = analyse(client, real, pd.concat([real] * 2, ignore_index=True), target_column="target")
    assert results["privacy"]["exact_match_rate"] == 1.0
    assert detail["privacy_risk"] == "high"


def test_column_type_override_and_exclusion(client):
    detail, results = analyse(
        client,
        make_customers(300, 1),
        make_customers(300, 2),
        column_types={"age": "categorical"},
        excluded_columns=["income"],
        target_column="target",
    )
    features = {f["column"]: f for f in results["statistics"]["features"]}
    assert "income" not in features and features["age"]["kind"] == "categorical"


def test_excluding_every_column_fails_cleanly(client):
    analyse(
        client,
        make_customers(100, 1),
        make_customers(100, 2),
        excluded_columns=["age", "income", "region", "group", "target"],
        expect_failure=True,
    )


def test_no_overlapping_columns_fails_cleanly(client):
    real = pd.DataFrame({"a": range(50), "b": ["x"] * 25 + ["y"] * 25})
    synth = pd.DataFrame({"c": range(50), "d": ["x"] * 50})
    analyse(client, real, synth, expect_failure=True)


def test_holdout_with_membership_inference(client):
    detail, results = analyse(
        client,
        make_customers(400, 1),
        make_customers(400, 2),
        holdout=make_customers(200, 3),
        target_column="target",
        run_membership_inference=True,
    )
    assert results["privacy"]["membership_inference"] is not None


def test_holdout_with_different_columns(client):
    holdout = make_customers(200, 3).drop(columns=["income"])
    real_id = _id(upload(client, make_customers(300, 1), "real"))
    synth_id = _id(upload(client, make_customers(300, 2), "synthetic"))
    hold_id = _id(upload(client, holdout, "real"))
    created = client.post(
        "/api/analyses",
        json={
            "real_dataset_id": real_id,
            "synthetic_dataset_id": synth_id,
            "holdout_dataset_id": hold_id,
            "target_column": "target",
            **FAST,
        },
    )
    if created.status_code == 202:
        detail = strict_json(client.get(f"/api/analyses/{created.json()['id']}").text)
        if detail["status"] == "failed":
            assert "Internal error" not in detail["error"]
        else:
            check_results(detail, allow_failed_modules=True)
    else:
        assert created.status_code == 422 and error_code(created)


# --- Configuration and API misuse --------------------------------------------------------------


def test_unknown_ids_are_404(client):
    real_id = _id(upload(client, make_customers(50, 1), "real"))
    for body in (
        {"real_dataset_id": "nope", "synthetic_dataset_id": real_id},
        {"real_dataset_id": real_id, "synthetic_dataset_id": "nope"},
    ):
        response = client.post("/api/analyses", json=body)
        assert response.status_code in (404, 422) and error_code(response)
    for path in (
        "/api/analyses/nope",
        "/api/analyses/nope/report",
        "/api/analyses/nope/report?format=csv",
        "/api/datasets/nope",
        "/api/datasets/nope/profile",
        "/api/generation/jobs/nope",
    ):
        response = client.get(path)
        assert response.status_code == 404, (path, response.status_code)
        assert error_code(response)
    assert client.delete("/api/datasets/nope").status_code == 404


def test_holdout_must_be_real_and_distinct(client):
    real_id = _id(upload(client, make_customers(50, 1), "real"))
    synth_id = _id(upload(client, make_customers(50, 2), "synthetic"))
    for holdout in (real_id, synth_id):
        response = client.post(
            "/api/analyses",
            json={"real_dataset_id": real_id, "synthetic_dataset_id": synth_id, "holdout_dataset_id": holdout},
        )
        assert response.status_code == 422 and error_code(response)


def test_membership_inference_requires_holdout(client):
    real_id = _id(upload(client, make_customers(100, 1), "real"))
    synth_id = _id(upload(client, make_customers(100, 2), "synthetic"))
    response = client.post(
        "/api/analyses",
        json={"real_dataset_id": real_id, "synthetic_dataset_id": synth_id, "run_membership_inference": True, **FAST},
    )
    if response.status_code == 202:
        detail = strict_json(client.get(f"/api/analyses/{response.json()['id']}").text)
        results = check_results(detail)
        assert results["privacy"].get("membership_inference") in (None, {}) or "skipped" in str(
            results["privacy"]["membership_inference"]
        )
    else:
        assert response.status_code == 422


@pytest.mark.parametrize(
    "patch",
    [
        {"models": []},
        {"models": ["svm"]},
        {"test_size": 0.9},
        {"test_size": "big"},
        {"random_state": -1},
        {"task_type": "clustering"},
        {"column_types": {"age": "datetime"}},
        {"column_mapping": ["age"]},
        {"modules": {"statistics": "yes please"}},
        {"name": "x" * 500},
        {"target_column": "group", "subgroup_column": "group"},
    ],
)
def test_invalid_analysis_payloads(client, patch):
    body = {"real_dataset_id": "a", "synthetic_dataset_id": "b", **patch}
    response = client.post("/api/analyses", json=body)
    assert response.status_code == 422, (patch, response.text)
    assert error_code(response)


def test_target_not_in_mapping(client):
    analyse(client, make_customers(100, 1), make_customers(100, 2), target_column="does_not_exist", expect_failure=True)


def test_malformed_requests(client):
    raw = client.post("/api/analyses", content=b"{not json", headers={"content-type": "application/json"})
    assert raw.status_code == 422 and error_code(raw)
    wrong_type = client.post("/api/analyses", content=b"real=1", headers={"content-type": "text/plain"})
    assert wrong_type.status_code == 422 and error_code(wrong_type)
    array = client.post("/api/analyses", json=[1, 2])
    assert array.status_code == 422 and error_code(array)
    assert client.put("/api/analyses").status_code == 405
    missing = client.get("/api/definitely-not-a-route")
    assert missing.status_code == 404 and error_code(missing)
    assert client.get("/api/analyses?status=bogus").status_code in (200, 422)
    assert client.get("/api/analyses?limit=-5").status_code in (200, 422)


def test_export_of_unfinished_or_failed_analysis(client):
    detail, _ = analyse(
        client, make_customers(100, 1), make_customers(100, 2), target_column="nope", expect_failure=True
    )
    for path in ("report", "report?format=csv&kind=features", "report?format=csv&kind=summary"):
        response = client.get(f"/api/analyses/{detail['id']}/{path}")
        assert response.status_code == 422 and error_code(response) == "analysis_not_completed"


def test_insights_on_failed_analysis(client):
    detail, _ = analyse(
        client, make_customers(100, 1), make_customers(100, 2), target_column="nope", expect_failure=True
    )
    response = client.post(f"/api/analyses/{detail['id']}/insights", json={"use_llm": False})
    assert response.status_code in (404, 422) and error_code(response)


def test_dataset_in_use_is_deleted_with_its_analyses(client):
    real = make_customers(150, 1)
    detail, _ = analyse(client, real, make_customers(150, 2))
    assert client.delete(f"/api/datasets/{detail['real_dataset_id']}").status_code in (200, 204)
    assert client.get(f"/api/analyses/{detail['id']}").status_code == 404
    listing = strict_json(client.get("/api/analyses").text)
    assert all(a["id"] != detail["id"] for a in listing)


def test_dataset_file_missing_from_storage(client):
    from app.services.storage import dataset_path

    real_id = _id(upload(client, make_customers(100, 1), "real"))
    synth_id = _id(upload(client, make_customers(100, 2), "synthetic"))
    dataset_path(synth_id).unlink()
    created = client.post("/api/analyses", json={"real_dataset_id": real_id, "synthetic_dataset_id": synth_id, **FAST})
    if created.status_code == 202:
        detail = strict_json(client.get(f"/api/analyses/{created.json()['id']}").text)
        assert detail["status"] == "failed" and "missing" in detail["error"].lower()
    else:
        assert error_code(created)
    download = client.get(f"/api/datasets/{synth_id}/download")
    assert download.status_code in (404, 410, 422) and error_code(download)


def test_upload_large_number_of_columns_is_limited(client, monkeypatch):
    from app.core.config import get_settings

    monkeypatch.setattr(get_settings(), "max_columns", 10)
    frame = pd.DataFrame(np.zeros((5, 11)), columns=[f"c{i}" for i in range(11)])
    response = upload(client, csv_bytes(frame), "real")
    assert response.status_code == 422 and error_code(response) == "too_many_columns"


# --- Storage cache and column coercion -------------------------------------------------------------


def test_frame_cache_respects_memory_budget_and_isolates_callers(tmp_path, monkeypatch):
    from app.services import storage

    monkeypatch.setattr(storage, "_cache", type(storage._cache)())
    paths = []
    for i in range(3):
        path = tmp_path / f"d{i}.csv"
        make_customers(2000, i).to_csv(path, index=False)
        paths.append(path)
    one = int(pd.read_csv(paths[0]).memory_usage(deep=True).sum())
    monkeypatch.setattr(storage, "_CACHE_BYTES", int(one * 2.5))
    for path in paths:
        storage.load_frame(path)
    assert len(storage._cache) == 2 and sum(n for _, n in storage._cache.values()) <= storage._CACHE_BYTES
    first = storage.load_frame(paths[2])
    first.loc[0, "age"] = -999
    assert storage.load_frame(paths[2]).loc[0, "age"] != -999  # callers get copies
    monkeypatch.setattr(storage, "_CACHE_BYTES", one // 2)
    storage._cache.clear()
    assert len(storage.load_frame(paths[0])) == 2000 and not storage._cache  # too large to cache


def test_numeric_coercion_rules():
    from app.utils.columns import MAX_ABS_VALUE, coerce_column

    raw = pd.Series(["1.5", "inf", "-inf", "1e400", "nan", "x", "-2", str(MAX_ABS_VALUE), "-1e149"], dtype=object)
    values = coerce_column(raw, "numerical").tolist()
    assert values[0] == 1.5 and values[6] == -2.0 and values[8] == -1e149
    assert all(np.isnan(values[i]) for i in (1, 2, 3, 4, 5, 7))


def test_nullable_dtypes_are_missing_not_a_category():
    from app.utils.columns import coerce_column

    labels = coerce_column(pd.Series([1, None, 2], dtype="Int64"), "categorical").tolist()
    assert labels[0] == "1" and labels[2] == "2" and isinstance(labels[1], float) and np.isnan(labels[1])


@pytest.mark.parametrize(
    ("content", "canonical"),
    [
        (b'a,b,c\r\n1,x,2.5\r\n2,"y, z",\r\n3,w,1e-7\r\n' * 10, True),
        ("a,b\n1,é\n2,ü\n".encode("utf-8-sig"), False),
        (b"a;b\n1;2\n3;4\n", False),
        (b" a ,b\n1,2\n3,4\n", False),
    ],
    ids=["canonical-crlf-quoted", "bom", "semicolon", "header-whitespace"],
)
def test_stored_copy_loads_back_identically(client, content, canonical, tmp_path):
    """Whether the upload is moved into storage as-is or re-serialised, what later analyses load must
    equal what was parsed and profiled at upload time."""
    from app.services import storage

    source = tmp_path / "upload.csv"
    source.write_bytes(content)
    parsed = storage.parse_csv_file(source)
    assert parsed.canonical is canonical
    response = upload(client, content, "real")
    assert response.status_code == 201, response.text
    stored = storage.load_frame(storage.dataset_path(response.json()["dataset"]["id"]))
    pd.testing.assert_frame_equal(stored, parsed.frame, check_dtype=True)
    raw = storage.dataset_path(response.json()["dataset"]["id"]).read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf") and raw.split(b"\n", 1)[0].count(b",") == stored.shape[1] - 1
