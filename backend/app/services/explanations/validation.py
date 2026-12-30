"""Validate LLM output against the fact sheet.

Every number in the generated text must match a number present in the facts (allowing the
×100 percentage form and ordinary rounding). Sentences containing unverifiable numbers are
removed; if too much is removed, the whole response is rejected.
"""

from __future__ import annotations

import re
from typing import Any

_NUMBER = re.compile(r"(?<![A-Za-z_])-?\d+(?:,\d{3})*(?:\.\d+)?")
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
TEXT_KEYS = ("executive_summary", "statistics", "coverage", "ml_utility", "privacy", "fairness")
MAX_SECTION_CHARS = 2500
# Small integers are used for counting and list numbering ("three gaps", "1.").
ALWAYS_ALLOWED = {float(i) for i in range(0, 11)} | {100.0}


def _collect_numbers(obj: Any, out: set[float]) -> None:
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        out.add(float(obj))
        out.add(float(obj) * 100)
        return
    if isinstance(obj, str):
        for match in _NUMBER.findall(obj):
            out.add(float(match.replace(",", "")))
        return
    if isinstance(obj, dict):
        for key, value in obj.items():
            _collect_numbers(key, out)
            _collect_numbers(value, out)
    elif isinstance(obj, (list, tuple)):
        for value in obj:
            _collect_numbers(value, out)


def allowed_numbers(facts: dict[str, Any]) -> set[float]:
    numbers: set[float] = set(ALWAYS_ALLOWED)
    _collect_numbers(facts, numbers)
    return numbers


def _tolerance(token: str) -> float:
    """Half a unit in the last digit the text wrote: '0.49' → 0.005, '76' → 0.5."""
    decimals = len(token.split(".")[1]) if "." in token else 0
    return 0.5 * 10 ** (-decimals) + 1e-9


def _matches(token: str, allowed: set[float]) -> bool:
    value = abs(float(token.replace(",", "")))
    tolerance = _tolerance(token)
    return any(abs(abs(candidate) - value) <= tolerance for candidate in allowed)


def unverified_numbers(text: str, allowed: set[float]) -> list[str]:
    return [token for token in _NUMBER.findall(text) if not _matches(token, allowed)]


def _clean_text(text: str, allowed: set[float], stats: dict[str, int]) -> str:
    kept = []
    for sentence in _SENTENCE.split(text.strip()):
        if not sentence:
            continue
        stats["sentences"] += 1
        numbers = _NUMBER.findall(sentence)
        stats["numbers_checked"] += len(numbers)
        if unverified_numbers(sentence, allowed):
            stats["sentences_removed"] += 1
            continue
        kept.append(sentence)
    return " ".join(kept)[:MAX_SECTION_CHARS]


def validate_llm_output(raw: Any, facts: dict[str, Any]) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Return (validated content or None if rejected, validation report)."""
    report: dict[str, Any] = {"sentences": 0, "numbers_checked": 0, "sentences_removed": 0, "rejected_reason": None}
    if not isinstance(raw, dict):
        report["rejected_reason"] = "Response was not a JSON object."
        return None, report
    missing = [key for key in TEXT_KEYS if not isinstance(raw.get(key), str) or not raw.get(key).strip()]
    if missing:
        report["rejected_reason"] = f"Response is missing required field(s): {', '.join(missing)}."
        return None, report
    allowed = allowed_numbers(facts)
    cleaned: dict[str, Any] = {key: _clean_text(raw[key], allowed, report) for key in TEXT_KEYS}
    recs = []
    for item in raw.get("recommendations") or []:
        if (
            not isinstance(item, dict)
            or not isinstance(item.get("title"), str)
            or not isinstance(item.get("text"), str)
        ):
            continue
        title = _clean_text(item["title"], allowed, report)[:160]
        text = _clean_text(item["text"], allowed, report)
        if title and text:
            recs.append({"title": title, "text": text})
    cleaned["recommendations"] = recs[:8]
    if report["sentences"] and report["sentences_removed"] / report["sentences"] > 0.3:
        report["rejected_reason"] = (
            f"{report['sentences_removed']} of {report['sentences']} sentences contained "
            "numbers not found in the computed results."
        )
        return None, report
    if not cleaned["executive_summary"]:
        report["rejected_reason"] = "The executive summary contained only unverifiable numbers."
        return None, report
    return cleaned, report
