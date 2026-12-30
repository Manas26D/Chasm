"""Generate Chasm's bundled sample datasets.

All three files are produced by this script from a documented random process. They contain
no information about real people or organisations and are released under CC0 1.0.

* ``customers_real.csv``             — the reference ("real") dataset: 4,000 simulated bank customers.
* ``customers_synthetic_good.csv``   — a faithful synthetic version (fresh draw from the same process).
* ``customers_synthetic_flawed.csv`` — a deliberately flawed synthetic version with known, documented gaps:
    1. customers aged 55+ are heavily underrepresented (≈ 16% real → ≈ 4%);
    2. the 'Islands' region is missing entirely;
    3. the income ↔ credit_score relationship is broken (independently shuffled);
    4. the churn minority class is under-sampled;
    5. 40 rows are exact copies of real rows (a privacy red flag);
    6. 'gender' uses lower-case labels and 'monthly_spend' is renamed 'Monthly_Spend' (schema-matching demo).

Usage:  python scripts/generate_samples.py [output_dir]
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REGIONS = ["North", "South", "East", "West", "Central", "Islands"]
REGION_P = [0.24, 0.22, 0.2, 0.17, 0.12, 0.05]
EDUCATION = ["High school", "Bachelor", "Master", "Doctorate"]


def simulate(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    age = np.clip(rng.gamma(shape=9.0, scale=4.2, size=n) + 5, 18, 90).round()
    gender = rng.choice(["Female", "Male", "Non-binary"], size=n, p=[0.49, 0.48, 0.03])
    region = rng.choice(REGIONS, size=n, p=REGION_P)
    edu_logits = np.stack([np.zeros(n), 0.6 + 0.01 * (age - 40), 0.1 + 0.01 * (age - 40), -1.6 + 0.012 * (age - 40)], 1)
    edu_p = np.exp(edu_logits) / np.exp(edu_logits).sum(1, keepdims=True)
    education = np.array([rng.choice(EDUCATION, p=p) for p in edu_p])
    edu_bonus = (
        pd.Series(education).map({"High school": 0, "Bachelor": 0.25, "Master": 0.45, "Doctorate": 0.6}).to_numpy()
    )
    income = np.exp(10.2 + 0.012 * np.minimum(age, 60) + edu_bonus + rng.normal(0, 0.35, n)).round(-2)
    credit_score = np.clip(
        520 + 70 * (np.log(income) - 10.6) + 1.2 * (age - 40) + rng.normal(0, 45, n), 300, 850
    ).round()
    tenure = np.clip(rng.exponential(30, n) + 0.4 * (age - 18), 0, 240).round()
    num_products = np.clip(rng.poisson(1.2 + 0.006 * tenure), 1, 6)
    has_card = rng.random(n) < 0.55 + 0.05 * (num_products > 2)
    monthly_spend = np.clip(income / 12 * rng.beta(2, 9, n) + rng.normal(0, 60, n), 20, None).round(2)
    signup = pd.Timestamp("2015-01-01") + pd.to_timedelta(rng.integers(0, 365 * 9, n), unit="D")

    logit = (
        -1.3
        - 0.06 * (tenure - 30)
        - 0.8 * (num_products - 1)
        - 0.01 * (credit_score - 600)
        + 1.4 * (region == "Islands")
        + 0.06 * np.maximum(age - 60, 0)
        + rng.normal(0, 0.3, n)
    )
    churn = np.where(rng.random(n) < 1 / (1 + np.exp(-logit)), "Yes", "No")

    frame = pd.DataFrame(
        {
            "customer_id": np.arange(100_000, 100_000 + n),
            "age": age.astype(int),
            "gender": gender,
            "region": region,
            "education": education,
            "income": income,
            "credit_score": credit_score.astype(int),
            "tenure_months": tenure.astype(int),
            "num_products": num_products.astype(int),
            "has_credit_card": has_card,
            "monthly_spend": monthly_spend,
            "signup_date": signup.strftime("%Y-%m-%d"),
            "churn": churn,
        }
    )
    # Realistic missingness: income is sometimes not disclosed, spend missing for new customers.
    frame.loc[rng.random(n) < 0.04, "income"] = np.nan
    frame.loc[(frame["tenure_months"] < 3) & (rng.random(n) < 0.5), "monthly_spend"] = np.nan
    return frame


def flawed(real: pd.DataFrame, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    pool = simulate(9000, seed)
    pool = pool[pool["region"] != "Islands"]
    older = pool[pool["age"] >= 55]
    younger = pool[pool["age"] < 55]
    frame = pd.concat([younger.sample(3700, random_state=seed), older.sample(150, random_state=seed)])
    # Under-sample churners.
    churners = frame[frame["churn"] == "Yes"]
    frame = pd.concat([frame[frame["churn"] == "No"], churners.sample(frac=0.45, random_state=seed)])
    # Break the income ↔ credit_score relationship.
    frame["credit_score"] = rng.permutation(frame["credit_score"].to_numpy())
    # Leak exact copies of real rows.
    copies = real.sample(40, random_state=seed)
    frame = pd.concat([frame, copies]).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    frame["customer_id"] = np.arange(900_000, 900_000 + len(frame))
    frame["gender"] = frame["gender"].str.lower()
    return frame.rename(columns={"monthly_spend": "Monthly_Spend"})


def main(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    real = simulate(4000, seed=7)
    good = simulate(4000, seed=2024)
    good["customer_id"] = np.arange(500_000, 500_000 + len(good))
    bad = flawed(real, seed=99)
    real.to_csv(out_dir / "customers_real.csv", index=False)
    good.to_csv(out_dir / "customers_synthetic_good.csv", index=False)
    bad.to_csv(out_dir / "customers_synthetic_flawed.csv", index=False)
    for name, frame in (("real", real), ("good", good), ("flawed", bad)):
        age_col = frame["age"]
        print(
            f"{name:7s} rows={len(frame):5d}  age>=55={100 * (age_col >= 55).mean():5.1f}%  "
            f"churn={100 * (frame['churn'] == 'Yes').mean():5.1f}%"
        )


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "sample_data")
