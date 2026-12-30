"""Deterministic, evidence-backed recommendations derived from computed analysis results.

Each recommendation cites the metric values that triggered it. Recommendations describe
experiments to try; they never claim that a change will fix a gap until a new evaluation
confirms it.
"""

from __future__ import annotations

from typing import Any

SEVERITY_ORDER = {"high": 0, "medium": 1, "low": 2, "info": 3}


def _rec(module: str, severity: str, title: str, evidence: str, action: str) -> dict[str, Any]:
    return {"module": module, "severity": severity, "title": title, "evidence": evidence, "action": action}


def build_recommendations(results: dict[str, Any]) -> list[dict[str, Any]]:
    recs: list[dict[str, Any]] = []
    stats = results.get("statistics") or {}
    coverage = results.get("coverage") or {}
    ml = results.get("ml_utility") or {}
    privacy = results.get("privacy") or {}
    fairness = results.get("fairness") or {}

    # --- Statistical fidelity -------------------------------------------------------
    high = [f for f in stats.get("features", []) if f["severity"] == "high"]
    if high:
        names = ", ".join(
            f"{f['column']} ({f['effect_size']:.2f})" for f in high[:5] if f.get("effect_size") is not None
        )
        recs.append(
            _rec(
                "statistics",
                "high",
                f"{len(high)} feature(s) have large distribution gaps",
                f"Effect size ≥ 0.20 for: {names}.",
                "Inspect these features on the Statistical Comparison page. For Gaussian Copula, try a different "
                "numerical distribution (e.g. 'beta' or 'gamma' for bounded or skewed columns); for GAN/VAE models, "
                "train for more epochs. Re-run the analysis to confirm any improvement.",
            )
        )
    corr = stats.get("correlation") or {}
    if corr.get("max_abs_difference") is not None and corr["max_abs_difference"] >= 0.2:
        pair = corr["top_pairs"][0]
        recs.append(
            _rec(
                "statistics",
                "medium" if corr["max_abs_difference"] < 0.4 else "high",
                "Feature relationships are not preserved",
                f"Correlation between {pair['a']} and {pair['b']} is {pair['synthetic']} in synthetic data vs "
                f"{pair['real']} in real data (mean absolute difference {corr['mean_abs_difference']}).",
                "Models that capture joint structure (Gaussian Copula, CTGAN with more epochs, CopulaGAN) usually "
                "preserve correlations better than independent sampling. Compare generators on this pair.",
            )
        )
    for feature in stats.get("features", []):
        missing = (feature.get("metrics") or {}).get("n_missing_categories") or 0
        coverage_pct = (feature.get("metrics") or {}).get("weighted_category_coverage")
        if missing and coverage_pct is not None and coverage_pct < 0.99:
            recs.append(
                _rec(
                    "statistics",
                    "medium",
                    f"Categories of '{feature['column']}' are missing",
                    f"{missing} real categor{'y' if missing == 1 else 'ies'} absent; they cover "
                    f"{100 * (1 - coverage_pct):.1f}% of real rows.",
                    "Use conditional sampling (SDV `sample_from_conditions`) to generate rows for the missing "
                    "categories, or check whether rare categories were dropped by preprocessing.",
                )
            )
    missingness = stats.get("missingness") or {}
    big_missing = [m for m in missingness.get("per_column", []) if abs(m.get("difference") or 0) >= 0.05]
    if big_missing:
        recs.append(
            _rec(
                "statistics",
                "low",
                "Missing-value rates differ",
                ", ".join(
                    f"{m['column']}: {100 * m['synthetic_rate']:.1f}% vs {100 * m['real_rate']:.1f}%"
                    for m in big_missing[:4]
                ),
                "If missingness is informative, keep missing values in the generator's training data instead of "
                "imputing them beforehand.",
            )
        )

    # --- Coverage -------------------------------------------------------------------
    gaps = [g for g in coverage.get("gaps", []) if g["direction"] == "under" and g["severity"] in ("high", "medium")]
    if gaps:
        top = gaps[0]
        recs.append(
            _rec(
                "coverage",
                top["severity"],
                f"{len(gaps)} underrepresented segment(s) detected",
                f"Largest: {top['description']} — {top['synthetic_pct']:.2f}% synthetic vs "
                f"{top['real_pct']:.2f}% real.",
                "Oversample these segments with conditional generation, or train the generator on a rebalanced copy "
                "of the training data. Then re-evaluate subgroup coverage and downstream recall for the segment.",
            )
        )
    minority = coverage.get("minority_class") or {}
    if minority and (minority.get("minority_ratio") or 1) < 0.8:
        recs.append(
            _rec(
                "coverage",
                "high" if (minority["minority_ratio"] or 0) < 0.5 else "medium",
                f"Minority class '{minority['minority_class']}' is underrepresented",
                f"Synthetic share is {minority['minority_ratio']:.2f}× its real share.",
                "Generate additional minority-class rows with conditional sampling and check whether TSTR recall for "
                "this class improves.",
            )
        )
    anomalies = coverage.get("anomalies") or {}
    uncovered = anomalies.get("rare_real_uncovered_pct")
    if uncovered is not None and uncovered > 50:
        recs.append(
            _rec(
                "coverage",
                "low",
                "Rare real records lack close synthetic counterparts",
                f"{uncovered:.0f}% of anomalous-looking real records have no close synthetic neighbour (exploratory).",
                "Decide whether these records are meaningful rare cases or noise. If meaningful, consider generators "
                "that model tails better (CTGAN/TVAE with more epochs) and verify with the coverage report.",
            )
        )

    # --- ML utility -----------------------------------------------------------------
    if ml.get("status") == "completed":
        for model in ml.get("models", []):
            rel = model.get("tstr_relative")
            if rel is not None and rel < 0.9:
                values = model["primary_values"]
                recs.append(
                    _rec(
                        "ml_utility",
                        "high" if rel < 0.75 else "medium",
                        f"{model['name']} loses accuracy when trained on synthetic data",
                        f"{model['primary_metric']}: TRTR {values['trtr']}, TSTR {values['tstr']} "
                        f"({100 * rel:.0f}% of real-data performance).",
                        "Compare feature importances between TRTR and TSTR to find which relationships the synthetic "
                        "data fails to carry, and address the largest statistical gaps for those features first.",
                    )
                )
                break
        combined_gain = [m for m in ml.get("models", []) if (m.get("combined_relative") or 0) > 1.02]
        if combined_gain:
            m = combined_gain[0]
            recs.append(
                _rec(
                    "ml_utility",
                    "info",
                    "Synthetic data helps as augmentation",
                    f"{m['name']}: combined training reaches {100 * m['combined_relative']:.0f}% of TRTR performance.",
                    "Consider using synthetic data to augment real training data rather than replace it.",
                )
            )
    elif ml.get("status") == "skipped":
        recs.append(
            _rec(
                "ml_utility",
                "info",
                "ML utility was not evaluated",
                ml.get("reason", ""),
                "Select a target column to measure downstream model performance.",
            )
        )

    # --- Privacy --------------------------------------------------------------------
    if privacy.get("status") == "completed" and privacy.get("risk_level") in ("high", "medium"):
        recs.append(
            _rec(
                "privacy",
                privacy["risk_level"],
                f"Privacy risk indicator is {privacy['risk_level']}",
                " ".join(privacy.get("risk_reasons", [])[:2]),
                "Remove synthetic rows that exactly copy real rows, reduce over-fitting (fewer epochs, larger batch), "
                "and consider a generator with formal differential-privacy guarantees if records are sensitive. "
                "These checks are heuristics, not guarantees.",
            )
        )
    if privacy.get("exact_matches"):
        recs.append(
            _rec(
                "privacy",
                "high" if (privacy.get("exact_match_rate") or 0) >= 0.01 else "medium",
                "Synthetic data contains exact copies of real records",
                f"{privacy['exact_matches']} exact match(es) on the analysed columns.",
                "Filter exact copies before sharing the synthetic dataset.",
            )
        )

    # --- Fairness -------------------------------------------------------------------
    for finding in (fairness.get("findings") or [])[:3]:
        recs.append(
            _rec(
                "fairness",
                "medium",
                f"Subgroup finding ({fairness.get('subgroup_column')})",
                finding,
                "Use conditional generation to rebalance the affected group and compare per-group recall before and "
                "after. This is a diagnostic signal, not a compliance assessment.",
            )
        )

    if not recs:
        recs.append(
            _rec(
                "overall",
                "info",
                "No material gaps detected",
                "All modules returned results within the configured thresholds.",
                "Keep monitoring with new data; thresholds are heuristics and may need tuning per domain.",
            )
        )
    recs.sort(key=lambda r: SEVERITY_ORDER.get(r["severity"], 4))
    for i, rec in enumerate(recs):
        rec["id"] = f"rec-{i + 1}"
    return recs
