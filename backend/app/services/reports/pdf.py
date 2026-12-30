"""PDF evaluation report (ReportLab platypus) built from stored analysis results."""

from __future__ import annotations

import io
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

import matplotlib
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from app.services.readiness import assess_readiness
from app.services.explanations.deterministic import deterministic_insights
from app.services.explanations.facts import build_facts
from app.services.reports import charts

_FONT_DIR = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
FONT, FONT_BOLD = "DejaVuSans", "DejaVuSans-Bold"
_fonts_registered = False

INK = colors.HexColor("#191919")
INK_2 = colors.HexColor("#666666")
HAIRLINE = colors.HexColor("#e7e7e7")
HEADER_BG = colors.HexColor("#f4f5f7")
SEVERITY_COLOURS = {"high": "#dc3c3d", "medium": "#f18a59", "low": "#b07d00", "none": "#006c10", "unknown": "#666666"}


def _register_fonts() -> None:
    global _fonts_registered
    if _fonts_registered:
        return
    pdfmetrics.registerFont(TTFont(FONT, str(_FONT_DIR / "DejaVuSans.ttf")))
    pdfmetrics.registerFont(TTFont(FONT_BOLD, str(_FONT_DIR / "DejaVuSans-Bold.ttf")))
    _fonts_registered = True


def _styles() -> dict[str, ParagraphStyle]:
    base = ParagraphStyle("base", fontName=FONT, fontSize=9, leading=13, textColor=INK, alignment=TA_LEFT)
    return {
        "title": ParagraphStyle("title", parent=base, fontName=FONT_BOLD, fontSize=20, leading=24, spaceAfter=4),
        "subtitle": ParagraphStyle("subtitle", parent=base, textColor=INK_2, fontSize=10, spaceAfter=14),
        "h1": ParagraphStyle(
            "h1", parent=base, fontName=FONT_BOLD, fontSize=14, leading=18, spaceBefore=6, spaceAfter=8
        ),
        "h2": ParagraphStyle(
            "h2", parent=base, fontName=FONT_BOLD, fontSize=10.5, leading=14, spaceBefore=8, spaceAfter=4
        ),
        "body": base,
        "small": ParagraphStyle("small", parent=base, fontSize=7.5, leading=10, textColor=INK_2),
        "cell": ParagraphStyle("cell", parent=base, fontSize=7.5, leading=9.5),
        "bullet": ParagraphStyle("bullet", parent=base, leftIndent=10, bulletIndent=0, spaceAfter=3),
    }


def _p(text: Any, style: ParagraphStyle) -> Paragraph:
    return Paragraph(escape("" if text is None else str(text)), style)


def _fmt(value: Any, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:,.{digits}f}" if abs(value) < 1e6 else f"{value:.3e}"
    return str(value)


def _table(
    header: list[str], rows: list[list[Any]], styles: dict[str, ParagraphStyle], widths: list[float] | None = None
) -> Table:
    data = [[_p(h, styles["cell"]) for h in header]]
    for row in rows:
        data.append([cell if isinstance(cell, Paragraph) else _p(cell, styles["cell"]) for cell in row])
    table = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), HEADER_BG),
                ("LINEBELOW", (0, 0), (-1, -1), 0.4, HAIRLINE),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    return table


def _severity(text: str, styles: dict[str, ParagraphStyle]) -> Paragraph:
    colour = SEVERITY_COLOURS.get(text, "#666666")
    return Paragraph(f'<font color="{colour}">●</font> {escape(text)}', styles["cell"])


def _image(png: bytes | None, width_mm: float) -> Image | None:
    if not png:
        return None
    image = Image(io.BytesIO(png))
    ratio = image.imageHeight / image.imageWidth
    image.drawWidth = width_mm * mm
    image.drawHeight = width_mm * mm * ratio
    image.hAlign = "LEFT"
    return image


def _bullets(items: list[str], styles: dict[str, ParagraphStyle]) -> list[Paragraph]:
    return [Paragraph(escape(item), styles["bullet"], bulletText="•") for item in items if item]


def _module_unavailable(results: dict[str, Any], key: str, styles: dict[str, ParagraphStyle]) -> list[Any]:
    status = (results.get("module_status") or {}).get(key) or {}
    reason = status.get("reason") or status.get("error") or "Not run."
    return [_p(f"Not available — {status.get('status', 'not run')}: {reason}", styles["body"])]


def build_pdf(analysis: dict[str, Any], results: dict[str, Any], insights: dict[str, Any] | None) -> bytes:
    _register_fonts()
    s = _styles()
    story: list[Any] = []
    overview = results.get("overview") or {}
    datasets = overview.get("datasets") or {}
    scores = results.get("scores") or {}
    generated = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")

    # --- Title and executive summary ------------------------------------------
    story.append(_p("Synthetic Data Evaluation Report", s["title"]))
    story.append(_p(f"{analysis['name']} · generated by Chasm on {generated}", s["subtitle"]))
    content = insights if insights else deterministic_insights(build_facts(results))
    source = (insights or {}).get("source", "deterministic")
    story.append(_p("1. Executive summary", s["h1"]))
    story.append(_p(content.get("executive_summary"), s["body"]))
    story.append(Spacer(1, 4))
    story.append(
        _p(
            "Explanations source: "
            + (
                "Gemini (validated against computed metrics)"
                if source == "gemini"
                else "deterministic, generated from computed metrics"
            ),
            s["small"],
        )
    )
    story.append(Spacer(1, 8))
    score_rows = [
        [
            "Statistical fidelity",
            _fmt(scores.get("fidelity"), 1) + " / 100" if scores.get("fidelity") is not None else "—",
        ],
        ["Coverage", _fmt(scores.get("coverage"), 1) + " / 100" if scores.get("coverage") is not None else "—"],
        [
            "ML utility (TSTR ÷ TRTR)",
            _fmt(scores.get("utility"), 1) + " %" if scores.get("utility") is not None else "—",
        ],
        ["Privacy risk indicator", scores.get("privacy_risk") or "—"],
        ["Material coverage gaps", _fmt(scores.get("coverage_gaps"))],
        ["Features with material distribution gaps", _fmt(scores.get("statistical_gaps"))],
    ]
    story.append(_table(["Headline metric", "Value"], score_rows, s, [80 * mm, 60 * mm]))
    readiness = assess_readiness(results)
    story.append(Spacer(1, 8))
    story.append(_p("Fitness for purpose", s["h2"]))
    story.append(_p(readiness["headline"], s["body"]))
    story.append(
        _table(
            ["Use", "Verdict", "Why"],
            [[u["title"], u["verdict_label"], u["summary"]] for u in readiness["use_cases"]],
            s,
            [38 * mm, 30 * mm, 102 * mm],
        )
    )
    story.append(_p(readiness["method"], s["small"]))

    # --- Dataset information ----------------------------------------------------
    story.append(_p("2. Dataset information", s["h1"]))
    info = [
        ["Real dataset", datasets.get("real"), _fmt(overview.get("real_rows"))],
        ["Synthetic dataset", datasets.get("synthetic"), _fmt(overview.get("synthetic_rows"))],
    ]
    if datasets.get("holdout"):
        info.append(["Real holdout", datasets.get("holdout"), _fmt(overview.get("holdout_rows"))])
    story.append(_table(["Role", "Name", "Rows"], info, s, [35 * mm, 100 * mm, 30 * mm]))
    story.append(Spacer(1, 4))
    kinds = overview.get("kinds") or {}
    story.append(
        _p(
            f"{len(kinds)} columns analysed. Target: {overview.get('target') or 'none'}. "
            f"Subgroup: {overview.get('subgroup') or 'none'}.",
            s["body"],
        )
    )
    story += _bullets((results.get("schema") or {}).get("warnings", []), s)

    # --- Statistics ------------------------------------------------------------
    story.append(PageBreak())
    story.append(_p("3. Statistical fidelity analysis", s["h1"]))
    stats = results.get("statistics")
    if stats:
        story.append(
            _p(
                f"Fidelity score {_fmt(stats.get('fidelity_score'), 1)} / 100 (marginal similarity "
                f"{_fmt(stats.get('marginal_similarity'))}, relationship similarity "
                f"{_fmt(stats.get('relationship_similarity'))}).",
                s["body"],
            )
        )
        rows = []
        for f in stats["features"]:
            m = f.get("metrics") or {}
            test = (
                f"KS {_fmt(m.get('ks_statistic'))}, p={_fmt(m.get('ks_pvalue'), 4)}"
                if f["kind"] != "categorical"
                else f"TVD {_fmt(m.get('tvd'))}, χ² p={_fmt(m.get('chi2_pvalue'), 4)}"
            )
            rows.append(
                [
                    f["column"],
                    f["kind"],
                    _severity(f["severity"], s),
                    test,
                    _fmt(m.get("jsd")),
                    _p(f["explanation"], s["cell"]),
                ]
            )
        story.append(
            _table(
                ["Feature", "Kind", "Severity", "Test", "JSD", "Explanation"],
                rows,
                s,
                [25 * mm, 22 * mm, 19 * mm, 32 * mm, 12 * mm, 65 * mm],
            )
        )
        chart = _image(charts.feature_similarity_chart(stats["features"]), 165)
        if chart:
            story += [Spacer(1, 8), chart]
        worst = sorted(
            (f for f in stats["features"] if f.get("effect_size") is not None),
            key=lambda f: f["effect_size"],
            reverse=True,
        )[:2]
        images = [img for img in (_image(charts.distribution_chart(f), 80) for f in worst) if img]
        if images:
            story.append(KeepTogether([_p("Largest distribution gaps", s["h2"]), Table([images], hAlign="LEFT")]))
        if stats.get("correlation"):
            corr = stats["correlation"]
            block = [
                _p("Correlation structure", s["h2"]),
                _p(
                    f"Mean absolute correlation difference {_fmt(corr.get('mean_abs_difference'))}; "
                    f"maximum {_fmt(corr.get('max_abs_difference'))}.",
                    s["body"],
                ),
            ]
            img = _image(charts.correlation_difference_chart(corr), 110)
            if img:
                block.append(img)
            story.append(KeepTogether(block))
        story.append(_p(stats["methodology"]["significance_note"], s["small"]))
    else:
        story += _module_unavailable(results, "statistics", s)

    # --- Coverage ----------------------------------------------------------------
    story.append(PageBreak())
    story.append(_p("4. Coverage gap analysis", s["h1"]))
    cov = results.get("coverage")
    if cov:
        story.append(
            _p(
                f"Coverage score {_fmt(cov.get('coverage_score'), 1)} / 100 with {cov.get('n_gaps')} material "
                "(medium or high severity) underrepresented segments.",
                s["body"],
            )
        )
        rows = [
            [
                _severity(g["severity"], s),
                g["type"].replace("_", " "),
                _p(g["description"], s["cell"]),
                _fmt(g["real_pct"], 2),
                _fmt(g["synthetic_pct"], 2),
            ]
            for g in cov["gaps"][:15]
        ]
        if rows:
            story.append(
                _table(
                    ["Severity", "Type", "Segment", "Real %", "Synthetic %"],
                    rows,
                    s,
                    [20 * mm, 24 * mm, 88 * mm, 20 * mm, 22 * mm],
                )
            )
            img = _image(charts.coverage_gap_chart(cov["gaps"]), 165)
            if img:
                story += [Spacer(1, 8), img]
        anomalies = cov.get("anomalies") or {}
        if anomalies:
            story.append(_p("Anomaly-based exploration", s["h2"]))
            story += _bullets(anomalies.get("interpretation", []), s)
            story.append(_p(anomalies.get("note"), s["small"]))
    else:
        story += _module_unavailable(results, "coverage", s)

    # --- ML utility ---------------------------------------------------------------
    story.append(PageBreak())
    story.append(_p("5. ML utility evaluation", s["h1"]))
    ml = results.get("ml_utility")
    if ml and ml.get("status") == "completed":
        story.append(
            _p(
                f"Target '{ml['target']}' ({ml['task_type']}). Real train {ml['n_real_train']:,} rows, real test "
                f"{ml['n_real_test']:,} rows, synthetic train {ml['n_synthetic_train']:,} rows. Utility score "
                f"{_fmt(ml.get('utility_score'), 1)} %.",
                s["body"],
            )
        )
        is_cls = ml["task_type"] == "classification"
        metric_keys = ["accuracy", "f1_macro", "roc_auc", "recall"] if is_cls else ["mae", "rmse", "r2"]
        rows = []
        for model in ml["models"]:
            for exp, outcome in model["experiments"].items():
                metrics = outcome.get("metrics") or {}
                if outcome.get("status") != "completed":
                    rows.append(
                        [model["name"], exp.upper(), *(["—"] * len(metric_keys)), _p(outcome.get("reason"), s["cell"])]
                    )
                    continue
                rows.append(
                    [
                        model["name"],
                        exp.upper(),
                        *[_fmt(metrics.get(k)) for k in metric_keys],
                        _fmt((outcome.get("train_score") or {}).get("value")),
                    ]
                )
        story.append(_table(["Model", "Experiment", *metric_keys, "Train score"], rows, s))
        img = _image(charts.ml_chart(ml["models"], ml["models"][0]["primary_metric"] if ml["models"] else ""), 150)
        if img:
            story += [Spacer(1, 8), img]
        story.append(
            _p(
                "Train score is shown only to diagnose over-fitting; success is judged on the held-out real test set.",
                s["small"],
            )
        )
        story += _bullets(ml.get("warnings", []), s)
    elif ml:
        story.append(_p(f"Not evaluated: {ml.get('reason')}", s["body"]))
    else:
        story += _module_unavailable(results, "ml_utility", s)

    # --- Privacy ------------------------------------------------------------------
    story.append(PageBreak())
    story.append(_p("6. Privacy risk assessment", s["h1"]))
    priv = results.get("privacy")
    if priv and priv.get("status") == "completed":
        story.append(Paragraph(f"Risk indicator: <b>{escape(priv['risk_level'])}</b>", s["body"]))
        story += _bullets(priv.get("risk_reasons", []), s)
        dcr = priv.get("dcr") or {}
        rows = [
            ["Exact copies of real records", _fmt(priv.get("exact_matches"))],
            ["Suspiciously close records (≤ baseline 1st percentile)", _fmt(priv.get("suspicious_records"))],
            ["Share below baseline 5th-percentile DCR", f"{_fmt(dcr.get('share_below_p5_pct'), 2)} % (expected ≈ 5 %)"],
            ["Median DCR, synthetic ÷ baseline", _fmt(dcr.get("median_ratio"))],
            ["Baseline", priv.get("baseline_source")],
            ["Membership-inference AUC", _fmt((priv.get("membership_inference") or {}).get("auc"))],
        ]
        story.append(_table(["Indicator", "Value"], rows, s, [100 * mm, 65 * mm]))
        img = _image(charts.dcr_chart(dcr.get("histogram") or []), 150)
        if img:
            story += [Spacer(1, 8), img]
        story.append(_p("Limitations", s["h2"]))
        story += _bullets(priv.get("limitations", []), s)
    elif priv:
        story.append(_p(f"Not evaluated: {priv.get('reason')}", s["body"]))
    else:
        story += _module_unavailable(results, "privacy", s)

    # --- Fairness -----------------------------------------------------------------
    story.append(_p("7. Fairness assessment", s["h1"]))
    fair = results.get("fairness")
    if fair:
        rows = [
            [r["group"], _fmt(r["real_pct"], 2), _fmt(r["synthetic_pct"], 2), _fmt(r["ratio"], 2), r["status"]]
            for r in fair["representation"]
        ]
        story.append(
            _table([f"Group ({fair['subgroup_column']})", "Real %", "Synthetic %", "Ratio", "Status"], rows, s)
        )
        img = _image(charts.representation_chart(fair["representation"], fair["subgroup_column"]), 140)
        if img:
            story += [Spacer(1, 6), img]
        story += _bullets(fair.get("findings", []), s)
        story.append(_p(fair["disclaimer"], s["small"]))
    else:
        story += _module_unavailable(results, "fairness", s)

    # --- Recommendations ------------------------------------------------------------
    story.append(PageBreak())
    story.append(_p("8. Recommendations", s["h1"]))
    for rec in results.get("recommendations", []):
        story.append(
            KeepTogether(
                [
                    Paragraph(
                        f'<font color="{SEVERITY_COLOURS.get(rec["severity"], "#666666")}">●</font> '
                        f"<b>{escape(rec['title'])}</b> ({escape(rec['severity'])})",
                        s["body"],
                    ),
                    _p(f"Evidence: {rec['evidence']}", s["small"]),
                    _p(f"Suggested experiment: {rec['action']}", s["body"]),
                    Spacer(1, 5),
                ]
            )
        )

    # --- Limitations ----------------------------------------------------------------
    story.append(_p("9. Evaluation limitations", s["h1"]))
    limitations = [
        "Severity thresholds are heuristics; tune them for your domain and risk tolerance.",
        "Statistical significance is not practical importance: severity is judged by effect sizes.",
        "Coverage segments with very small real support are not evaluated, so extremely rare patterns may be missed.",
        "Anomaly-based coverage results are exploratory; outliers are not necessarily meaningful rare patterns.",
        "ML utility uses fixed hyperparameters and one train/test split; results vary with the random seed.",
        "Privacy indicators are empirical similarity checks and provide no formal privacy guarantee.",
        "Fairness results are diagnostic only and do not establish legal compliance.",
    ]
    story += _bullets(limitations, s)
    failed = {k: v for k, v in (results.get("module_status") or {}).items() if v.get("status") != "completed"}
    if failed:
        story.append(_p("Modules not completed", s["h2"]))
        story += _bullets(
            [f"{k}: {v.get('status')} — {v.get('reason') or v.get('error')}" for k, v in failed.items()], s
        )

    def _footer(canvas: Any, doc: Any) -> None:
        canvas.saveState()
        canvas.setFont(FONT, 7)
        canvas.setFillColor(INK_2)
        canvas.drawString(18 * mm, 10 * mm, f"Chasm · {analysis['name'][:80]}")
        canvas.drawRightString(A4[0] - 18 * mm, 10 * mm, f"Page {doc.page}")
        canvas.restoreState()

    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=18 * mm,
        rightMargin=18 * mm,
        topMargin=16 * mm,
        bottomMargin=18 * mm,
        title=f"Chasm report – {analysis['name']}",
        author="Chasm",
    )
    doc.build(story, onFirstPage=_footer, onLaterPages=_footer)
    return buffer.getvalue()
