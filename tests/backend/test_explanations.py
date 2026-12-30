"""AI explanations: deterministic fallback, Gemini success, validation and failure handling."""

from __future__ import annotations

import json

import httpx
import pytest
from pydantic import SecretStr

from app.core.config import Settings
from app.services.explanations.gemini import GeminiClient
from app.services.explanations.service import generate_insights
from app.services.explanations.validation import allowed_numbers, unverified_numbers, validate_llm_output

RESULTS = {
    "overview": {"real_rows": 4000, "synthetic_rows": 3332, "n_columns_analysed": 12, "target": "churn"},
    "scores": {"fidelity": 91.25, "coverage": 88.4, "utility": 77.9, "privacy_risk": "high"},
    "statistics": {
        "fidelity_score": 91.25,
        "n_gaps": 2,
        "features": [
            {
                "column": "age",
                "kind": "numerical",
                "severity": "medium",
                "effect_size": 0.117,
                "explanation": "Synthetic values are shifted lower.",
                # Raw-ish per-bin data must never reach the LLM; the sentinel proves it is filtered out.
                "distribution": {
                    "type": "histogram",
                    "bins": [{"start": 987654.321, "end": 1, "real": 1, "synthetic": 1}],
                },
            }
        ],
        "correlation": None,
    },
    "module_status": {"statistics": {"status": "completed"}},
    "recommendations": [{"title": "Age gap", "severity": "medium", "evidence": "KS 0.117", "action": "Retrain."}],
}


def _gemini_settings() -> Settings:
    settings = Settings()
    settings.gemini_api_key = SecretStr("test-key")
    return settings


def _client(handler) -> GeminiClient:
    return GeminiClient(_gemini_settings(), transport=httpx.MockTransport(handler))


def _reply(content: dict) -> dict:
    return {"candidates": [{"content": {"parts": [{"text": json.dumps(content)}]}}]}


VALID = {
    "executive_summary": "Fidelity is 91.25 out of 100. Privacy risk is high.",
    "statistics": "The age feature shows a medium gap (effect size 0.117).",
    "coverage": "Coverage is 88.4.",
    "ml_utility": "Utility is 77.9% of real performance.",
    "privacy": "Risk is high.",
    "fairness": "Not assessed.",
    "recommendations": [{"title": "Fix age", "text": "Try more epochs and re-evaluate."}],
}


def test_deterministic_fallback_without_key():
    insights = generate_insights(RESULTS, use_llm=True, client=GeminiClient(Settings(gemini_api_key=SecretStr(""))))
    assert insights["source"] == "deterministic"
    assert "No Gemini API key" in insights["fallback_reason"]
    assert "91.2" in insights["executive_summary"]  # formatted from computed facts
    assert {s["module"] for s in insights["sections"]} == {
        "statistics",
        "coverage",
        "ml_utility",
        "privacy",
        "fairness",
    }


def test_gemini_success_and_no_raw_data_sent():
    captured = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["body"] = json.loads(request.content)
        captured["key_in_url"] = "test-key" in str(request.url)
        captured["header"] = request.headers.get("x-goog-api-key")
        return httpx.Response(200, json=_reply(VALID))

    insights = generate_insights(RESULTS, client=_client(handler))
    assert insights["source"] == "gemini"
    assert insights["executive_summary"].startswith("Fidelity is 91.25")
    assert captured["header"] == "test-key" and not captured["key_in_url"]
    sent = captured["body"]["contents"][0]["parts"][0]["text"]
    assert sent.startswith("FACTS:") and "987654.321" not in sent  # aggregate facts only


def test_invented_numbers_are_removed():
    content = {**VALID, "coverage": "Coverage is 88.4. About 63.7% of seniors are missing."}
    cleaned, report = validate_llm_output(content, {"scores": RESULTS["scores"], "x": [0.117, 77.9]})
    assert cleaned is not None
    assert "63.7" not in cleaned["coverage"] and "88.4" in cleaned["coverage"]
    assert report["sentences_removed"] == 1


def test_mostly_invented_response_is_rejected():
    def handler(request):
        bad = {key: "Values were 12.34 and 56.78." for key in VALID if key != "recommendations"}
        return httpx.Response(200, json=_reply({**bad, "recommendations": []}))

    insights = generate_insights(RESULTS, client=_client(handler))
    assert insights["source"] == "deterministic"
    assert "failed validation" in insights["fallback_reason"]


def test_precision_aware_number_matching():
    allowed = allowed_numbers({"a": 0.0123, "b": 75.6})
    assert unverified_numbers("a is 0.012 and b is 76 or 75.6%", allowed) == []
    assert unverified_numbers("a is 0.06", allowed) == ["0.06"]


@pytest.mark.parametrize(
    ("status", "expected"),
    [(429, "rate limit"), (401, "rejected the API key"), (503, "unavailable"), (404, "not found")],
)
def test_http_failures_fall_back(status, expected, monkeypatch):
    monkeypatch.setattr("app.services.explanations.gemini.time.sleep", lambda _: None)
    insights = generate_insights(RESULTS, client=_client(lambda request: httpx.Response(status, json={})))
    assert insights["source"] == "deterministic"
    assert expected in insights["fallback_reason"]


def test_timeout_and_network_errors_fall_back():
    def timeout(request):
        raise httpx.ReadTimeout("slow", request=request)

    def offline(request):
        raise httpx.ConnectError("down", request=request)

    assert "did not respond in time" in generate_insights(RESULTS, client=_client(timeout))["fallback_reason"]
    assert "network error" in generate_insights(RESULTS, client=_client(offline))["fallback_reason"]


def test_non_json_answer_falls_back():
    response = {"candidates": [{"content": {"parts": [{"text": "not json at all"}]}}]}
    insights = generate_insights(RESULTS, client=_client(lambda request: httpx.Response(200, json=response)))
    assert insights["source"] == "deterministic" and "not valid JSON" in insights["fallback_reason"]


def test_rate_limit_retries_once(monkeypatch):
    calls = []
    monkeypatch.setattr("app.services.explanations.gemini.time.sleep", lambda _: None)

    def handler(request):
        calls.append(1)
        return httpx.Response(429 if len(calls) == 1 else 200, json={} if len(calls) == 1 else _reply(VALID))

    assert generate_insights(RESULTS, client=_client(handler))["source"] == "gemini"
    assert len(calls) == 2
