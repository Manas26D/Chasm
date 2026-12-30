"""Deterministic explanations: plain-language summaries built directly from computed facts.

Used whenever Gemini is not configured, unavailable, rate-limited, or returns a response that
fails validation. Every number in the output comes straight from the fact sheet.
"""

from __future__ import annotations

from typing import Any


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f}%"


def _score(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.1f}/100"


def _statistics(facts: dict[str, Any]) -> str:
    stats = facts.get("statistics")
    if not stats:
        return "Statistical comparison was not run."
    gaps = stats.get("largest_gaps") or []
    material = [g for g in gaps if g["severity"] in ("medium", "high")]
    text = f"Statistical fidelity is {_score(stats.get('fidelity_score'))}. "
    if material:
        text += f"{stats.get('features_with_material_gaps')} feature(s) show material distribution gaps. "
        worst = material[0]
        text += f"The largest is '{worst['column']}' (effect size {worst['effect_size']:.3f}): {worst['explanation']} "
    else:
        text += "No feature shows a material distribution gap (all effect sizes below 0.10). "
    pair = stats.get("most_changed_correlation")
    if pair and pair.get("difference") is not None and abs(pair["difference"]) >= 0.1:
        text += (
            f"The relationship between '{pair['a']}' and '{pair['b']}' changed most: correlation "
            f"{pair['real']} in real data vs {pair['synthetic']} in synthetic data."
        )
    return text.strip()


def _coverage(facts: dict[str, Any]) -> str:
    cov = facts.get("coverage")
    if not cov:
        return "Coverage analysis was not run."
    gaps = cov.get("top_gaps") or []
    text = f"Coverage score is {_score(cov.get('coverage_score'))} with {cov.get('material_gaps')} material gap(s). "
    for gap in gaps[:3]:
        text += (
            f"{gap['description']}: {_pct(gap['synthetic_pct'])} of synthetic rows vs "
            f"{_pct(gap['real_pct'])} of real rows ({gap['severity']}). "
        )
    if gaps:
        text += "Models trained on this synthetic data see these segments less often and may be less reliable for them."
    else:
        text += "No real-data segment with sufficient support is materially underrepresented."
    return text.strip()


def _ml(facts: dict[str, Any]) -> str:
    ml = facts.get("ml_utility")
    if not ml:
        return "ML utility was not evaluated."
    if ml.get("status") != "completed":
        return f"ML utility was not evaluated: {ml.get('reason') or 'no target column selected'}."
    text = (
        f"For predicting '{ml['target']}' ({ml['task_type']}), models trained on synthetic data reach "
        f"{_pct(ml.get('utility_score'))} of real-data performance on average (capped at 100%). "
    )
    metric = ml.get("primary_metric")
    for model in ml.get("models", [])[:4]:
        text += f"{model['name']}: {metric} {model['trtr']} (real) vs {model['tstr']} (synthetic)"
        text += f", {model['combined']} (combined). " if model.get("combined") is not None else ". "
    return text.strip()


def _privacy(facts: dict[str, Any]) -> str:
    priv = facts.get("privacy")
    if not priv:
        return "Privacy analysis was not run."
    if priv.get("status") != "completed":
        return "Privacy analysis could not be completed for this dataset."
    reasons = " ".join(priv.get("reasons") or [])
    return (
        f"Privacy risk indicator: {priv['risk_level']}. {reasons} These are heuristic similarity checks, "
        "not a formal privacy guarantee."
    )


def _fairness(facts: dict[str, Any]) -> str:
    fair = facts.get("fairness")
    if not fair:
        return "No subgroup column was selected, so fairness was not assessed."
    findings = fair.get("findings") or []
    text = f"Subgroup analysis on '{fair['subgroup']}': "
    text += " ".join(findings[:3]) if findings else "no material representation or performance differences were found."
    return text + " This is a diagnostic, not a compliance assessment."


def deterministic_insights(facts: dict[str, Any]) -> dict[str, Any]:
    scores = facts.get("scores") or {}
    recs = facts.get("recommendations") or []
    headline = []
    if scores.get("fidelity") is not None:
        headline.append(f"statistical fidelity {_score(scores['fidelity'])}")
    if scores.get("coverage") is not None:
        headline.append(f"coverage {_score(scores['coverage'])}")
    if scores.get("utility") is not None:
        headline.append(f"ML utility {_pct(scores['utility'])} of real-data performance")
    if scores.get("privacy_risk"):
        headline.append(f"privacy risk {scores['privacy_risk']}")
    summary = (
        "This synthetic dataset scores " + ", ".join(headline) + "." if headline else "No scored modules were run."
    )
    top = [r for r in recs if r["severity"] in ("high", "medium")]
    if top:
        summary += f" The most important issue: {top[0]['title'].rstrip('.')} — {top[0]['evidence']}"
    return {
        "executive_summary": summary,
        "sections": [
            {"module": "statistics", "title": "Statistical fidelity", "text": _statistics(facts)},
            {"module": "coverage", "title": "Coverage gaps", "text": _coverage(facts)},
            {"module": "ml_utility", "title": "Downstream ML utility", "text": _ml(facts)},
            {"module": "privacy", "title": "Privacy", "text": _privacy(facts)},
            {"module": "fairness", "title": "Fairness", "text": _fairness(facts)},
        ],
        "recommendations": [{"title": r["title"], "text": f"{r['evidence']} {r['action']}"} for r in recs[:6]],
    }
