"""Generate frontend test fixtures from real backend output for edge-case analyses.

    python scripts/make_frontend_fixtures.py

Writes frontend/src/test/generated/analyses.json: a list of {case, detail} entries produced by running
the actual analysis pipeline (inline, in a throwaway data directory). The Vitest suite renders every
results page with each one, so the UI is tested against the shapes the backend really produces for
regression, multiclass, skipped and degenerate modules, failed analyses and privacy edge cases.
Rerun after changing the results schema. The data is synthetic and generated here (no real records).
"""

from __future__ import annotations

import io
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
os.environ["CHASM_DATA_DIR"] = tempfile.mkdtemp(prefix="chasm-fixtures-")
os.environ["CHASM_RUN_JOBS_INLINE"] = "true"
os.environ["CHASM_GEMINI_API_KEY"] = ""
os.environ["CHASM_LOG_LEVEL"] = "WARNING"
sys.path.insert(0, str(ROOT / "backend"))

from fastapi.testclient import TestClient  # noqa: E402

from app.main import app  # noqa: E402

OUT = ROOT / "frontend" / "src" / "test" / "generated" / "analyses.json"


def customers(n: int, seed: int, shift: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 80, n)
    income = (20_000 + age * 900 + rng.normal(0, 8_000, n) * (1 + shift)).round()
    region = rng.choice(
        ["north", "south", "east", "west"], n, p=[0.4, 0.3, 0.2, 0.1] if not shift else [0.7, 0.2, 0.1, 0.0]
    )
    group = rng.choice(["a", "b"], n, p=[0.6, 0.4])
    score = 0.00004 * income + 0.6 * (region == "north") - 2.4 + rng.normal(0, 0.6, n)
    tier = np.digitize(score + rng.normal(0, 0.3, n), [-0.8, -0.2, 0.4])
    return pd.DataFrame(
        {
            "age": age,
            "income": income,
            "region": region,
            "group": group,
            "signup": (pd.Timestamp("2021-01-01") + pd.to_timedelta(rng.integers(0, 700, n), unit="D")).strftime(
                "%Y-%m-%d"
            ),
            "spend": (income * 0.01 + rng.normal(0, 40, n)).round(2),
            "tier": np.array(["bronze", "silver", "gold", "platinum"])[tier],
            "target": np.where(score > 0, "yes", "no"),
        }
    )


def main() -> None:
    cases: list[dict] = []
    with TestClient(app) as client:

        def upload(frame: pd.DataFrame, role: str, name: str) -> str:
            response = client.post(
                "/api/datasets/upload",
                files={"file": (f"{name}.csv", io.BytesIO(frame.to_csv(index=False).encode()), "text/csv")},
                data={"role": role, "name": name},
            )
            response.raise_for_status()
            return response.json()["dataset"]["id"]

        def run(case: str, real: pd.DataFrame, synth: pd.DataFrame, holdout: pd.DataFrame | None = None, **config):
            body = {
                "name": f"Fixture: {case}",
                "real_dataset_id": upload(real, "real", f"{case}_real"),
                "synthetic_dataset_id": upload(synth, "synthetic", f"{case}_synthetic"),
                "models": ["linear", "random_forest"],
                "compute_shap": True,
                **config,
            }
            if holdout is not None:
                body["holdout_dataset_id"] = upload(holdout, "real", f"{case}_holdout")
            created = client.post("/api/analyses", json=body)
            created.raise_for_status()
            analysis_id = created.json()["id"]
            if client.get(f"/api/analyses/{analysis_id}").json()["status"] == "completed":
                client.post(f"/api/analyses/{analysis_id}/insights", json={"use_llm": False}).raise_for_status()
            detail = client.get(f"/api/analyses/{analysis_id}").json()
            readiness = client.get(f"/api/analyses/{analysis_id}/readiness")
            entry = {"case": case, "detail": detail}
            if readiness.status_code == 200:
                entry["readiness"] = readiness.json()
            cases.append(entry)
            print(f"{case:22s} {detail['status']:10s} {detail.get('error') or ''}")

        run(
            "classification",
            customers(500, 1),
            customers(500, 2, shift=0.6),
            target_column="target",
            subgroup_column="group",
        )
        run("multiclass", customers(500, 3), customers(500, 4), target_column="tier", subgroup_column="region")
        run(
            "regression",
            customers(500, 5),
            customers(500, 6, shift=0.3),
            target_column="spend",
            subgroup_column="group",
        )
        run(
            "holdout_mia",
            customers(500, 7),
            customers(500, 8),
            holdout=customers(200, 9),
            target_column="target",
            run_membership_inference=True,
        )
        exact = customers(300, 10)
        run("exact_copy", exact, exact.copy(), target_column="target", subgroup_column="group")
        run(
            "modules_skipped",
            customers(300, 11),
            customers(300, 12),
            modules={"statistics": True, "coverage": True, "ml_utility": True, "privacy": False, "fairness": True},
        )
        constant = customers(14, 13).assign(target="yes")
        run(
            "degenerate_tiny",
            constant,
            customers(12, 14).assign(target="yes"),
            target_column="target",
            subgroup_column="group",
        )
        run("failed", customers(100, 15), customers(100, 16), target_column="no_such_column")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(cases, indent=1, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
