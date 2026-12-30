"""Explanation service: Gemini when available and valid, deterministic text otherwise."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from typing import Any

from app.core.config import get_settings
from app.services.explanations.deterministic import deterministic_insights
from app.services.explanations.facts import build_facts
from app.services.explanations.gemini import GeminiClient, LLMError
from app.services.explanations.validation import TEXT_KEYS, validate_llm_output

logger = logging.getLogger("chasm.explanations")

SECTION_TITLES = {
    "statistics": "Statistical fidelity",
    "coverage": "Coverage gaps",
    "ml_utility": "Downstream ML utility",
    "privacy": "Privacy",
    "fairness": "Fairness",
}


def generate_insights(
    results: dict[str, Any], *, use_llm: bool = True, client: GeminiClient | None = None
) -> dict[str, Any]:
    settings = get_settings()
    facts = build_facts(results)
    client = client or GeminiClient(settings)
    base = {"generated_at": datetime.now(UTC).isoformat(), "facts_used": facts}
    fallback_reason: str | None = None
    validation: dict[str, Any] | None = None

    if not use_llm:
        fallback_reason = "AI explanations were not requested."
    elif not client.configured:
        fallback_reason = "No Gemini API key is configured; showing deterministic explanations."
    else:
        try:
            raw = client.explain(facts)
            content, validation = validate_llm_output(raw, facts)
            if content is not None:
                logger.info(
                    "Generated Gemini insights (%d sentences, %d removed)",
                    validation["sentences"],
                    validation["sentences_removed"],
                )
                return {
                    **base,
                    "source": "gemini",
                    "model": settings.gemini_model,
                    "fallback_reason": None,
                    "executive_summary": content["executive_summary"],
                    "sections": [
                        {"module": key, "title": SECTION_TITLES[key], "text": content[key]}
                        for key in TEXT_KEYS
                        if key != "executive_summary"
                    ],
                    "recommendations": content["recommendations"],
                    "validation": validation,
                }
            fallback_reason = f"The AI response failed validation: {validation['rejected_reason']}"
        except LLMError as exc:
            logger.warning("Gemini unavailable (%s)", exc.kind)
            fallback_reason = f"{exc.message} Showing deterministic explanations instead."

    content = deterministic_insights(facts)
    return {
        **base,
        "source": "deterministic",
        "model": None,
        "fallback_reason": fallback_reason,
        **content,
        "validation": validation,
    }
