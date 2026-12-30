"""Minimal Gemini REST client (``generateContent``) with explicit error classification.

The API key is sent in the ``x-goog-api-key`` header (never in URLs or logs) and is only
ever read from server-side configuration.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

import httpx

from app.core.config import Settings

logger = logging.getLogger("chasm.gemini")


class LLMError(Exception):
    """A classified, user-presentable LLM failure."""

    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind  # not_configured | auth | rate_limited | timeout | network | unavailable | bad_response
        self.message = message


SYSTEM_INSTRUCTION = """You explain the results of a synthetic-data evaluation to technical stakeholders.
Rules:
1. Use ONLY the facts in the FACTS JSON. Never invent, estimate, compute or round metrics into new numbers.
   Any number you write must appear in FACTS (percentages may be written with a % sign).
2. Do not claim formal privacy guarantees or differential privacy. Privacy results are heuristics.
3. Fairness results are diagnostic, not proof of fairness or legal compliance.
4. Recommendations are experiments to try; never promise they will fix a gap.
5. Be concise, specific and plain-spoken. No marketing language.
Return JSON with exactly these keys:
{"executive_summary": str (3-5 sentences),
 "statistics": str, "coverage": str, "ml_utility": str, "privacy": str, "fairness": str,
 "recommendations": [{"title": str, "text": str}] (3-6 items)}"""

RESPONSE_SCHEMA = {
    "type": "OBJECT",
    "properties": {
        "executive_summary": {"type": "STRING"},
        "statistics": {"type": "STRING"},
        "coverage": {"type": "STRING"},
        "ml_utility": {"type": "STRING"},
        "privacy": {"type": "STRING"},
        "fairness": {"type": "STRING"},
        "recommendations": {
            "type": "ARRAY",
            "items": {
                "type": "OBJECT",
                "properties": {"title": {"type": "STRING"}, "text": {"type": "STRING"}},
                "required": ["title", "text"],
            },
        },
    },
    "required": ["executive_summary", "statistics", "coverage", "ml_utility", "privacy", "fairness", "recommendations"],
}


class GeminiClient:
    def __init__(self, settings: Settings, transport: httpx.BaseTransport | None = None):
        self.settings = settings
        self.transport = transport

    @property
    def configured(self) -> bool:
        return self.settings.gemini_configured

    def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        if not self.configured:
            raise LLMError("not_configured", "No Gemini API key is configured (set CHASM_GEMINI_API_KEY).")
        url = f"{self.settings.gemini_base_url}/models/{self.settings.gemini_model}:generateContent"
        headers = {
            "x-goog-api-key": self.settings.gemini_api_key.get_secret_value(),
            "Content-Type": "application/json",
        }
        attempts = 2
        for attempt in range(attempts):
            try:
                with httpx.Client(timeout=self.settings.gemini_timeout_seconds, transport=self.transport) as client:
                    response = client.post(url, headers=headers, json=body)
            except httpx.TimeoutException as exc:
                raise LLMError("timeout", "The Gemini API did not respond in time.") from exc
            except httpx.HTTPError as exc:
                raise LLMError("network", "Could not reach the Gemini API (network error).") from exc
            if response.status_code == 200:
                try:
                    return response.json()
                except json.JSONDecodeError as exc:
                    raise LLMError("bad_response", "The Gemini API returned invalid JSON.") from exc
            if response.status_code in (401, 403):
                raise LLMError("auth", "The Gemini API rejected the API key.")
            if response.status_code == 404:
                raise LLMError("unavailable", f"Gemini model '{self.settings.gemini_model}' was not found.")
            if response.status_code == 429 or response.status_code >= 500:
                if attempt + 1 < attempts:
                    retry_after = response.headers.get("retry-after", "")
                    delay = min(float(retry_after), 5.0) if retry_after.replace(".", "", 1).isdigit() else 2.0
                    time.sleep(delay)
                    continue
                if response.status_code == 429:
                    raise LLMError("rate_limited", "The Gemini API rate limit was reached. Try again later.")
                raise LLMError("unavailable", f"The Gemini API is unavailable (HTTP {response.status_code}).")
            raise LLMError("bad_response", f"The Gemini API returned HTTP {response.status_code}.")
        raise LLMError("unavailable", "The Gemini API is unavailable.")  # pragma: no cover

    @staticmethod
    def _text(payload: dict[str, Any]) -> str:
        try:
            candidate = payload["candidates"][0]
            parts = candidate["content"]["parts"]
            return "".join(part.get("text", "") for part in parts)
        except (KeyError, IndexError, TypeError) as exc:
            reason = (payload.get("promptFeedback") or {}).get("blockReason")
            raise LLMError("bad_response", f"Gemini returned no content{f' ({reason})' if reason else ''}.") from exc

    def explain(self, facts: dict[str, Any]) -> dict[str, Any]:
        body = {
            "systemInstruction": {"parts": [{"text": SYSTEM_INSTRUCTION}]},
            "contents": [{"role": "user", "parts": [{"text": "FACTS:\n" + json.dumps(facts, ensure_ascii=False)}]}],
            "generationConfig": {
                "temperature": 0.2,
                "responseMimeType": "application/json",
                "responseSchema": RESPONSE_SCHEMA,
                "maxOutputTokens": 2048,
            },
        }
        text = self._text(self._post(body))
        try:
            return json.loads(text)
        except json.JSONDecodeError as exc:
            raise LLMError("bad_response", "Gemini's answer was not valid JSON.") from exc

    def ping(self) -> dict[str, Any]:
        started = time.perf_counter()
        body = {
            "contents": [{"role": "user", "parts": [{"text": "Reply with the single word: ok"}]}],
            "generationConfig": {"maxOutputTokens": 8, "temperature": 0},
        }
        self._text(self._post(body))
        return {"ok": True, "latency_ms": round(1000 * (time.perf_counter() - started))}
