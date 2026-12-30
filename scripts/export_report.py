"""Export a completed analysis to the repository's reports/ folder (PDF plus every CSV table).

The web UI streams reports straight to the browser; this script is for batch/CI use, reading the
same database as the API (configure it with the usual CHASM_* environment variables or .env).

    python scripts/export_report.py                 # list completed analyses
    python scripts/export_report.py <analysis_id>   # write reports/chasm_<name>.pdf and CSVs
    python scripts/export_report.py <id> --out DIR  # write somewhere else
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "backend"))

from sqlalchemy import select  # noqa: E402

from app.core.database import init_engine, session_scope  # noqa: E402
from app.core.errors import ChasmError  # noqa: E402
from app.models.orm import Analysis  # noqa: E402
from app.services import analysis_runner  # noqa: E402
from app.services.reports.csv_export import CSV_KINDS, export_csv  # noqa: E402
from app.services.reports.pdf import build_pdf  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("analysis_id", nargs="?", help="ID of a completed analysis (omit to list them)")
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "reports", help="output directory (default: reports/)")
    args = parser.parse_args(argv)

    init_engine()
    with session_scope() as db:
        if not args.analysis_id:
            rows = db.scalars(
                select(Analysis).where(Analysis.status == "completed").order_by(Analysis.created_at.desc())
            )
            found = False
            for row in rows:
                found = True
                print(f"{row.id}  {row.created_at:%Y-%m-%d %H:%M}  {row.name}")
            if not found:
                print("No completed analyses yet.")
            return 0
        try:
            analysis = analysis_runner.get_analysis(db, args.analysis_id)
            results = analysis_runner.results_or_error(analysis)
        except ChasmError as exc:
            print(f"error: {exc.message}", file=sys.stderr)
            return 1

        args.out.mkdir(parents=True, exist_ok=True)
        base = re.sub(r"[^A-Za-z0-9]+", "_", analysis.name).strip("_")[:80] or "analysis"
        pdf_path = args.out / f"chasm_report_{base}.pdf"
        pdf_path.write_bytes(build_pdf({"name": analysis.name, "id": analysis.id}, results, analysis.insights))
        print(f"wrote {pdf_path}")
        for kind in CSV_KINDS:
            csv_path = args.out / f"chasm_{kind}_{base}.csv"
            csv_path.write_text(export_csv(kind, analysis.name, results), encoding="utf-8", newline="")
            print(f"wrote {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
