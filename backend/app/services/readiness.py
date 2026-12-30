"""Fitness-for-purpose verdicts: "can this synthetic data be used for X?"

The verdicts are a deterministic reading of metrics an analysis has already computed. Nothing is
re-measured, and nothing is estimated beyond what the modules report. Every criterion states its value,
its thresholds and the evidence it came from, so a verdict can always be traced and challenged.

Status of one criterion:  pass | caution | fail | not_tested
Verdict of one use case:  ready | caution | not_ready | not_assessed
    not_assessed  a module the use case depends on did not run
    not_ready     at least one criterion failed
    caution       no failure, but at least one caution or untested optional check
    ready         every criterion passed

Every criterion that is evaluated counts towards the verdict. ``required`` only records whether a
criterion is always part of its use case (True) or is added when the module that measures it ran
(False, e.g. fidelity inside "Train ML models"); it never softens a failure.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

PASS, CAUTION, FAIL, NOT_TESTED = "pass", "caution", "fail", "not_tested"

VERDICT_LABELS = {
    "ready": "Ready",
    "caution": "Use with caution",
    "not_ready": "Not ready",
    "not_assessed": "Not assessed",
}


@dataclass(frozen=True)
class Threshold:
    """Pass at or beyond ``good``; caution at or beyond ``fair``; otherwise fail."""

    good: float
    fair: float
    higher_is_better: bool = True

    def status(self, value: float) -> str:
        if self.higher_is_better:
            return PASS if value >= self.good else CAUTION if value >= self.fair else FAIL
        return PASS if value <= self.good else CAUTION if value <= self.fair else FAIL

    def describe(self, fmt: Callable[[float], str]) -> str:
        op = "≥" if self.higher_is_better else "≤"
        return f"pass {op} {fmt(self.good)} · caution {op} {fmt(self.fair)}"


# Every threshold in one place (documented in docs/METHODOLOGY.md, section "Fitness for purpose").
THRESHOLDS: dict[str, Threshold] = {
    "ml_utility": Threshold(90, 75),
    "ml_fidelity": Threshold(85, 70),
    "ml_coverage_high_gaps": Threshold(0, 2, higher_is_better=False),
    "ml_minority_ratio": Threshold(0.8, 0.5),
    "bi_fidelity": Threshold(90, 80),
    "bi_relationships": Threshold(0.9, 0.8),
    "bi_high_gaps": Threshold(0, 1, higher_is_better=False),
    "bi_missingness": Threshold(0.05, 0.15, higher_is_better=False),
    "bi_category_coverage": Threshold(100, 90),
    "qa_coverage": Threshold(85, 70),
    "qa_category_coverage": Threshold(100, 90),
    "qa_range_coverage": Threshold(99, 95),
    "share_mia_auc": Threshold(0.6, 0.7, higher_is_better=False),
    "share_fidelity": Threshold(70, 50),
}


def _num(value: float, digits: int = 1) -> str:
    return f"{value:,.{digits}f}"


def _criterion(
    key: str,
    label: str,
    value: float | None,
    fmt: Callable[[float], str],
    evidence: str,
    action: str,
    *,
    required: bool = True,
) -> dict[str, Any]:
    threshold = THRESHOLDS[key]
    if value is None:
        status = NOT_TESTED
        shown = "not measured"
    else:
        status = threshold.status(float(value))
        shown = fmt(float(value))
    return {
        "id": key,
        "label": label,
        "value": None if value is None else round(float(value), 6),
        "display": shown,
        "threshold": threshold.describe(fmt),
        "status": status,
        "required": required,
        "evidence": evidence,
        "action": action if status in (CAUTION, FAIL, NOT_TESTED) else None,
    }


def _fixed(
    key: str, label: str, status: str, display: str, threshold: str, evidence: str, action: str
) -> dict[str, Any]:
    return {
        "id": key,
        "label": label,
        "value": None,
        "display": display,
        "threshold": threshold,
        "status": status,
        "required": True,
        "evidence": evidence,
        "action": action if status != PASS else None,
    }


def _completed(results: dict[str, Any], module: str) -> dict[str, Any] | None:
    state = (results.get("module_status") or {}).get(module) or {}
    return results.get(module) if state.get("status") == "completed" and results.get(module) else None


def _verdict(criteria: list[dict[str, Any]]) -> str:
    statuses = [c["status"] for c in criteria]
    if FAIL in statuses:
        return "not_ready"
    if CAUTION in statuses or NOT_TESTED in statuses:
        return "caution"
    return "ready"


def _use_case(
    key: str, title: str, question: str, requires: list[str], results: dict[str, Any], build: Callable[[], list]
) -> dict[str, Any]:
    missing = [m for m in requires if _completed(results, m) is None]
    base = {"id": key, "title": title, "question": question, "requires": requires}
    if missing:
        reasons = []
        for module in missing:
            state = (results.get("module_status") or {}).get(module) or {}
            why = state.get("reason") or state.get("error") or "did not run"
            reasons.append(f"{module.replace('_', ' ')}: {why}")
        return {
            **base,
            "verdict": "not_assessed",
            "verdict_label": VERDICT_LABELS["not_assessed"],
            "summary": "Needs " + " and ".join(m.replace("_", " ") for m in missing) + ". " + " ".join(reasons),
            "criteria": [],
        }
    criteria = build()
    verdict = _verdict(criteria)
    failed = [c["label"] for c in criteria if c["status"] == FAIL]
    cautions = [c["label"] for c in criteria if c["status"] in (CAUTION, NOT_TESTED)]
    if verdict == "ready":
        summary = f"All {len(criteria)} checks passed."
    elif verdict == "not_ready":
        summary = "Blocked by: " + ", ".join(failed) + "."
    else:
        summary = "No blockers; review: " + ", ".join(cautions) + "."
    return {
        **base,
        "verdict": verdict,
        "verdict_label": VERDICT_LABELS[verdict],
        "summary": summary,
        "criteria": criteria,
    }


# ----------------------------------------------------------------------------------- use cases


def _ml_training(results: dict[str, Any]) -> list[dict[str, Any]]:
    ml, stats, cov = results["ml_utility"], _completed(results, "statistics"), _completed(results, "coverage")
    task = ml.get("task_type", "classification")
    criteria: list[dict[str, Any]] = [
        _criterion(
            "ml_utility",
            "Model performance retained (TSTR vs TRTR)",
            ml.get("utility_score"),
            lambda v: f"{_num(v)} %",
            "Mean over models of the real-test-set score of a model trained on synthetic data, relative to one "
            "trained on real data.",
            "Models trained on this data lose accuracy on real data. Try a stronger generator (CTGAN/TVAE) or more "
            "epochs, and check the coverage gaps that involve the target.",
        ),
    ]
    if stats:
        criteria.append(
            _criterion(
                "ml_fidelity",
                "Statistical fidelity",
                stats.get("fidelity_score"),
                lambda v: f"{_num(v)} / 100",
                "70 % marginal + 30 % relationship similarity.",
                "Distributions or correlations differ from the real data; see the statistical comparison.",
                required=False,
            )
        )
    if cov:
        high = int((cov.get("severity_counts") or {}).get("high", 0))
        criteria.append(
            _criterion(
                "ml_coverage_high_gaps",
                "High-severity coverage gaps",
                high,
                lambda v: f"{int(v)}",
                "Segments of the real data that are missing or strongly under-represented in the synthetic data.",
                "A model never sees these segments. Condition or oversample them in the generator.",
                required=False,
            )
        )
        minority = cov.get("minority_class") or {}
        if task == "classification" and minority.get("minority_ratio") is not None:
            criteria.append(
                _criterion(
                    "ml_minority_ratio",
                    f"Minority class kept ('{minority.get('minority_class')}')",
                    minority["minority_ratio"],
                    lambda v: f"{_num(v, 2)} × real share",
                    "Synthetic share of the rarest target class divided by its real share.",
                    "The rare class is under-represented; models will under-predict it. Oversample it or use "
                    "conditional sampling on the target.",
                    required=False,
                )
            )
    fairness = _completed(results, "fairness")
    if fairness:
        flagged = [r for r in fairness.get("representation", []) if r.get("status") in ("under", "over")]
        criteria.append(
            _fixed(
                "ml_subgroups",
                f"Subgroup representation ('{fairness.get('subgroup_column')}')",
                PASS if not flagged else CAUTION,
                "proportional" if not flagged else f"{len(flagged)} group(s) mis-represented",
                "pass: every group within 0.8–1.25 × its real share",
                "Group shares in synthetic vs real data (the subgroup you chose).",
                "Some groups are over- or under-represented; models may perform unevenly across them. See Fairness.",
            )
        )
    return criteria


def _analytics(results: dict[str, Any]) -> list[dict[str, Any]]:
    stats = results["statistics"]
    counts = stats.get("severity_counts") or {}
    missing = stats.get("missingness") or {}
    criteria: list[dict[str, Any]] = [
        _criterion(
            "bi_fidelity",
            "Statistical fidelity",
            stats.get("fidelity_score"),
            lambda v: f"{_num(v)} / 100",
            "70 % marginal + 30 % relationship similarity.",
            "Aggregates computed on this data will differ from the real figures. Inspect the lowest-similarity "
            "features first.",
        ),
        _criterion(
            "bi_relationships",
            "Relationships preserved",
            stats.get("relationship_similarity"),
            lambda v: _num(v, 3),
            "Similarity of correlation (numeric) and Cramér's V (categorical) structure, on meaningful pairs.",
            "Cross-tabs and correlations will not match reality. Use a generator that models dependencies "
            "(Gaussian copula, CTGAN).",
        ),
        _criterion(
            "bi_high_gaps",
            "Features with a high distribution gap",
            int(counts.get("high", 0)),
            lambda v: f"{int(v)}",
            "Features whose KS statistic or TVD is ≥ 0.20.",
            "Reports that break down by these features will be misleading. Fix their distributions first.",
        ),
        _criterion(
            "bi_missingness",
            "Missing-value patterns preserved (TVD)",
            missing.get("pattern_tvd") if missing.get("has_missing_values", True) else 0.0,
            lambda v: _num(v, 3),
            "Total variation distance between the missing-value co-occurrence patterns.",
            "Completeness metrics and counts will differ. Keep missing values in the generator's training data.",
            required=False,
        ),
    ]
    cov = _completed(results, "coverage")
    if cov:
        presence, evidence = _category_presence(cov)
        criteria.append(
            _criterion(
                "bi_category_coverage",
                "Every real category present",
                presence,
                lambda v: f"{_num(v)} %",
                evidence,
                "Breakdowns by these columns will silently lose the missing values' segments.",
                required=False,
            )
        )
    return criteria


def _category_presence(cov: dict[str, Any]) -> tuple[float | None, str]:
    categories = cov.get("category_summary") or []
    total = sum(int(c.get("n_categories", 0)) for c in categories)
    covered = sum(int(c.get("n_covered", 0)) for c in categories)
    missing = [c["column"] for c in categories if int(c.get("n_covered", 0)) < int(c.get("n_categories", 0))]
    evidence = f"{covered} of {total} real category values appear in the synthetic data" if total else "No categories"
    if missing:
        evidence += f"; incomplete: {', '.join(missing[:5])}"
    return (100 * covered / total if total else None), evidence + "."


def _testing(results: dict[str, Any]) -> list[dict[str, Any]]:
    cov = results["coverage"]
    numerics = cov.get("numeric_summary") or []
    category_pct, category_evidence = _category_presence(cov)
    inside = [n for n in numerics if n.get("real_within_synthetic_range_pct") is not None]
    worst = min(inside, key=lambda n: n["real_within_synthetic_range_pct"], default=None)
    criteria = [
        _criterion(
            "qa_coverage",
            "Overall coverage",
            cov.get("coverage_score"),
            lambda v: f"{_num(v)} / 100",
            "Mean overlap of categories, numeric segments, feature combinations and clusters.",
            "Test data will miss real-world cases. Review the coverage gaps and add the missing segments.",
        ),
        _criterion(
            "qa_category_coverage",
            "Real category values present",
            category_pct,
            lambda v: f"{_num(v)} %",
            category_evidence,
            "Some real values never occur, so code paths that handle them go untested. Add them explicitly.",
            required=False,
        ),
        _criterion(
            "qa_range_coverage",
            "Real values inside the synthetic range" + (f" (worst: '{worst['column']}')" if worst else ""),
            worst["real_within_synthetic_range_pct"] if worst else None,
            lambda v: f"{_num(v, 2)} %",
            "Share of real values that fall between the synthetic minimum and maximum, for the weakest numeric "
            "column. Robust to a single extreme real value, unlike a min–max span.",
            "Real values outside the synthetic range will never be produced, so boundary cases go untested. "
            "Widen the generator's numeric bounds or add edge cases.",
            required=False,
        ),
    ]
    privacy = _completed(results, "privacy")
    if privacy:
        risk = privacy.get("risk_level")
        criteria.append(
            _fixed(
                "qa_privacy",
                "Privacy risk indicator",
                {"low": PASS, "medium": CAUTION}.get(risk, FAIL),
                f"{risk}",
                "pass: low · caution: medium · fail: high",
                "Test environments are usually less protected than production.",
                "Records close to real people would sit in a less protected environment. Address the privacy "
                "findings first.",
            )
        )
    return criteria


def _sharing(results: dict[str, Any]) -> list[dict[str, Any]]:
    privacy = results["privacy"]
    risk = privacy.get("risk_level")
    mia = privacy.get("membership_inference") or {}
    copies = int(privacy.get("exact_matches") or 0)
    stats = _completed(results, "statistics")
    criteria = [
        _fixed(
            "share_risk",
            "Privacy risk indicator",
            {"low": PASS, "medium": CAUTION}.get(risk, FAIL),
            f"{risk}",
            "pass: low · caution: medium · fail: high",
            "; ".join(privacy.get("risk_reasons") or [])
            or "Exact copies, distance to closest record, membership test.",
            (
                "Review the privacy findings and remove near-copies before release."
                if risk == "medium"
                else "Do not release. Reduce memorisation (fewer epochs, more noise, deduplicate training data) "
                "and re-test."
            ),
        ),
        _fixed(
            "share_copies",
            "Exact copies of real records",
            PASS if copies == 0 else FAIL,
            f"{copies:,}",
            "pass: 0",
            "Synthetic rows identical to a real row on every analysed column.",
            "Remove the copied rows and investigate generator overfitting before any release.",
        ),
        _criterion(
            "share_mia_auc",
            "Membership-inference attack (AUC)",
            mia.get("auc") if mia.get("status") == "completed" else None,
            lambda v: _num(v, 3),
            "Distance-based attack distinguishing training records from unseen holdout records; 0.5 = no signal.",
            (
                "Training records are distinguishable from unseen ones, so the generator memorised them. Reduce "
                "memorisation (fewer epochs, deduplicated training data, more rows) and re-test."
                if mia.get("status") == "completed"
                else "Not tested: provide a real holdout the generator never saw, then re-run with membership "
                "inference."
            ),
            required=False,
        ),
    ]
    if stats:
        criteria.append(
            _criterion(
                "share_fidelity",
                "Useful to recipients (fidelity)",
                stats.get("fidelity_score"),
                lambda v: f"{_num(v)} / 100",
                "Shared data that does not resemble the real data has little value to its recipients.",
                "Recipients would draw wrong conclusions; improve fidelity before sharing.",
                required=False,
            )
        )
    return criteria


USE_CASES: list[tuple[str, str, str, list[str], Callable[[dict[str, Any]], list[dict[str, Any]]]]] = [
    (
        "ml_training",
        "Train ML models",
        "Will models trained on this data perform on real data?",
        ["ml_utility"],
        _ml_training,
    ),
    (
        "analytics",
        "Analytics & reporting",
        "Will dashboards and statistics computed on it match reality?",
        ["statistics"],
        _analytics,
    ),
    (
        "testing",
        "Software testing & QA",
        "Does it cover the cases real data contains, without exposing people?",
        ["coverage"],
        _testing,
    ),
    (
        "sharing",
        "Share externally",
        "Is it safe enough to hand to a partner or publish?",
        ["privacy"],
        _sharing,
    ),
]


def assess_readiness(results: dict[str, Any]) -> dict[str, Any]:
    """Verdicts for every use case, plus the overall headline and the most important fixes."""
    use_cases = [_use_case(k, t, q, req, results, lambda b=b: b(results)) for k, t, q, req, b in USE_CASES]
    assessed = [u for u in use_cases if u["verdict"] != "not_assessed"]
    groups = [
        ("Ready for", [u["title"] for u in assessed if u["verdict"] == "ready"]),
        ("Use with caution for", [u["title"] for u in assessed if u["verdict"] == "caution"]),
        ("Not ready for", [u["title"] for u in assessed if u["verdict"] == "not_ready"]),
    ]
    if not assessed:
        headline = "No use case could be assessed: enable the analysis modules."
    elif len(groups[0][1]) == len(assessed):
        headline = f"Ready for all {len(assessed)} assessed uses."
    else:
        headline = ". ".join(f"{label}: {', '.join(titles)}" for label, titles in groups if titles) + "."
    # Fix first: failed criteria (most use cases affected first), then cautions; one entry per criterion.
    fixes: dict[str, dict[str, Any]] = {}
    for case in use_cases:
        for c in case["criteria"]:
            if c["status"] in (FAIL, CAUTION) and c["action"]:
                entry = fixes.setdefault(
                    c["label"], {"label": c["label"], "status": c["status"], "action": c["action"], "use_cases": []}
                )
                entry["use_cases"].append(case["title"])
                if c["status"] == FAIL:
                    entry["status"] = FAIL
    fix_first = sorted(fixes.values(), key=lambda f: (f["status"] != FAIL, -len(f["use_cases"])))[:5]
    return {
        "headline": headline,
        "counts": {v: sum(u["verdict"] == v for u in use_cases) for v in VERDICT_LABELS},
        "use_cases": use_cases,
        "fix_first": fix_first,
        "method": (
            "Deterministic rules applied to the metrics this analysis computed; thresholds are shown with every "
            "check. Verdicts summarise evidence: they are not guarantees, and privacy indicators are empirical "
            "(no differential privacy)."
        ),
    }
