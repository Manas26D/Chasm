"""Fitness-for-purpose verdicts: threshold edges, known-answer cases, consistency and API exposure."""

from __future__ import annotations

import io

import pytest
from conftest import make_customers, upload
from invariants import check_results, strict_json

from app.services.readiness import FAIL, PASS, THRESHOLDS, VERDICT_LABELS, assess_readiness

FAST = {"models": ["linear"], "compute_shap": False}


def _run(client, real, synth, **config):
    real_id = upload(client, real, "real").json()["dataset"]["id"]
    synth_id = upload(client, synth, "synthetic").json()["dataset"]["id"]
    created = client.post(
        "/api/analyses", json={"real_dataset_id": real_id, "synthetic_dataset_id": synth_id, **FAST, **config}
    )
    detail = strict_json(client.get(f"/api/analyses/{created.json()['id']}").text)
    check_results(detail)
    return detail


def _cases(detail) -> dict:
    return {u["id"]: u for u in assess_readiness(detail["results"])["use_cases"]}


@pytest.mark.parametrize(
    ("key", "value", "expected"),
    [
        ("ml_utility", 90, "pass"),
        ("ml_utility", 89.99, "caution"),
        ("ml_utility", 75, "caution"),
        ("ml_utility", 74.9, "fail"),
        ("bi_high_gaps", 0, "pass"),
        ("bi_high_gaps", 1, "caution"),
        ("bi_high_gaps", 2, "fail"),
        ("share_mia_auc", 0.6, "pass"),
        ("share_mia_auc", 0.65, "caution"),
        ("share_mia_auc", 0.71, "fail"),
    ],
)
def test_threshold_edges(key, value, expected):
    assert THRESHOLDS[key].status(value) == expected


def test_verdicts_are_consistent_with_their_criteria(client):
    detail = _run(
        client, make_customers(600, 1), make_customers(600, 2), target_column="target", subgroup_column="group"
    )
    assessment = assess_readiness(detail["results"])
    assert set(assessment["counts"]) == set(VERDICT_LABELS) and sum(assessment["counts"].values()) == 4
    for case in assessment["use_cases"]:
        statuses = {c["status"] for c in case["criteria"]}
        expected = "not_ready" if FAIL in statuses else "ready" if statuses == {PASS} else "caution"
        assert case["verdict"] == expected and case["verdict_label"] == VERDICT_LABELS[expected]
        for c in case["criteria"]:
            assert c["threshold"] and c["evidence"] and c["display"]
            assert (c["action"] is None) == (c["status"] == PASS)


def test_exact_copy_is_never_ready_to_share(client):
    real = make_customers(400, 3)
    cases = _cases(_run(client, real, real.copy(), target_column="target"))
    assert cases["sharing"]["verdict"] == "not_ready"
    copies = next(c for c in cases["sharing"]["criteria"] if c["id"] == "share_copies")
    assert copies["status"] == "fail" and copies["display"] == "400"
    assert cases["analytics"]["verdict"] == "ready"  # statistically it is perfect
    assert cases["testing"]["verdict"] == "not_ready"  # high privacy risk blocks test use too


def test_good_independent_draw_is_ready_for_ml_and_analytics(client):
    cases = _cases(_run(client, make_customers(2500, 5), make_customers(2500, 6), target_column="target"))
    assert cases["ml_training"]["verdict"] in ("ready", "caution")
    assert all(c["status"] != "fail" for c in cases["ml_training"]["criteria"])
    assert cases["analytics"]["verdict"] in ("ready", "caution")
    mia = next(c for c in cases["sharing"]["criteria"] if c["id"] == "share_mia_auc")
    assert mia["status"] == "not_tested" and "holdout" in mia["action"]


def test_broken_synthetic_data_is_not_ready(client):
    synth = make_customers(1500, 8)
    synth["income"] = synth["income"] * 2.5
    synth["region"] = "north"
    synth["target"] = "no"
    cases = _cases(_run(client, make_customers(1500, 7), synth, target_column="target"))
    assert cases["analytics"]["verdict"] == "not_ready"
    assert cases["ml_training"]["verdict"] == "not_ready"


def test_skipped_modules_are_not_assessed_with_reason(client):
    detail = _run(client, make_customers(300, 9), make_customers(300, 10), modules={"privacy": False})
    cases = _cases(detail)
    assert cases["ml_training"]["verdict"] == "not_assessed"
    assert "No target column selected" in cases["ml_training"]["summary"]
    assert cases["sharing"]["verdict"] == "not_assessed" and cases["sharing"]["criteria"] == []
    assert not any(c["id"] == "qa_privacy" for c in cases["testing"]["criteria"])


def test_readiness_endpoint_exports_and_dashboard(client):
    detail = _run(client, make_customers(500, 11), make_customers(500, 12), target_column="target")
    response = client.get(f"/api/analyses/{detail['id']}/readiness")
    assert response.status_code == 200
    body = strict_json(response.text)
    assert body == assess_readiness(detail["results"])
    csv_text = client.get(f"/api/analyses/{detail['id']}/report", params={"format": "csv", "kind": "readiness"}).text
    assert csv_text.splitlines()[0] == "use_case,verdict,check,status,value,threshold,detail"
    assert len(csv_text.splitlines()) == 1 + sum(max(1, len(u["criteria"])) for u in body["use_cases"])
    pypdf = pytest.importorskip("pypdf")
    pdf = client.get(f"/api/analyses/{detail['id']}/report").content
    text = " ".join(page.extract_text() for page in pypdf.PdfReader(io.BytesIO(pdf)).pages)
    assert "Fitness for purpose" in text and body["headline"].split(";")[0][:20] in " ".join(text.split())
    dashboard = strict_json(client.get("/api/dashboard").text)
    assert dashboard["latest_readiness"]["use_cases"][0]["id"] == "ml_training"


def test_readiness_of_unfinished_analysis_is_rejected(client):
    real_id = upload(client, make_customers(100, 13), "real").json()["dataset"]["id"]
    synth_id = upload(client, make_customers(100, 14), "synthetic").json()["dataset"]["id"]
    created = client.post(
        "/api/analyses",
        json={"real_dataset_id": real_id, "synthetic_dataset_id": synth_id, "target_column": "nope", **FAST},
    )
    response = client.get(f"/api/analyses/{created.json()['id']}/readiness")
    assert response.status_code == 422 and response.json()["error"]["code"] == "analysis_not_completed"


def _privacy_only(**privacy):
    return {"module_status": {"privacy": {"status": "completed"}}, "privacy": privacy}


def _sharing_checks(results):
    case = next(u for u in assess_readiness(results)["use_cases"] if u["id"] == "sharing")
    return case, {c["id"]: c for c in case["criteria"]}


@pytest.mark.parametrize(
    ("mia", "status", "hint"),
    [
        ({"status": "completed", "auc": 0.82}, FAIL, "memorised"),
        ({"status": "completed", "auc": 0.65}, "caution", "memorised"),
        ({"status": "completed", "auc": 0.51}, PASS, None),
        ({"status": "skipped", "reason": "no holdout"}, "not_tested", "holdout"),
    ],
)
def test_membership_inference_action_matches_what_happened(mia, status, hint):
    case, checks = _sharing_checks(_privacy_only(risk_level="low", exact_matches=0, membership_inference=mia))
    check = checks["share_mia_auc"]
    assert check["status"] == status
    if hint is None:
        assert check["action"] is None
    else:
        assert hint in check["action"]
    # A tested, high-scoring attack blocks sharing; an untested one only cautions.
    assert case["verdict"] == {FAIL: "not_ready", PASS: "ready"}.get(status, "caution")


def test_privacy_risk_action_scales_with_level():
    _, medium = _sharing_checks(_privacy_only(risk_level="medium", exact_matches=0))
    _, high = _sharing_checks(_privacy_only(risk_level="high", exact_matches=3))
    assert medium["share_risk"]["status"] == "caution" and "Review" in medium["share_risk"]["action"]
    assert high["share_risk"]["status"] == FAIL and high["share_risk"]["action"].startswith("Do not release")
    assert high["share_copies"]["status"] == FAIL and high["share_copies"]["display"] == "3"
