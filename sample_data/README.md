# Sample datasets — synthetic, CC0 1.0

These files are **entirely synthetic**. A documented, seeded random process in
[`scripts/generate_samples.py`](../scripts/generate_samples.py) produced them, and they contain no information about
real people or organisations. They are released under **CC0 1.0** (public domain dedication).

Regenerate them (byte-for-byte reproducible) with:

```bash
python scripts/generate_samples.py            # writes into sample_data/
```

| File | Rows | Role |
|---|---|---|
| `customers_real.csv` | 4,000 | Plays the "real" dataset: simulated bank customers with a `churn` target. |
| `customers_synthetic_good.csv` | 4,000 | A faithful synthetic version (an independent draw from the same process). |
| `customers_synthetic_flawed.csv` | 3,332 | A deliberately flawed synthetic version with known gaps (see below). |

Columns: `customer_id`, `age`, `gender`, `region`, `education`, `income`, `credit_score`, `tenure_months`,
`num_products`, `has_credit_card`, `monthly_spend`, `signup_date`, `churn`.

Planted flaws in `customers_synthetic_flawed.csv`, all of which Chasm should detect:

1. Customers aged 55+ are heavily under-represented (≈ 16% of real rows → ≈ 4%). *Statistics, coverage.*
2. The `Islands` region is missing entirely. *Coverage, schema matching (missing category).*
3. The income ↔ credit-score relationship is broken (shuffled independently). *Correlation comparison.*
4. Churners (the minority class) are under-sampled. *Coverage, ML utility, fairness.*
5. 40 rows are exact copies of real rows. *Privacy.*
6. `gender` uses lower-case labels, and `monthly_spend` is renamed `Monthly_Spend`. *Schema matching.*

In the app, the API registers these as "Sample · …" datasets, and the dashboard shows a *Sample data mode* notice
whenever results based on them are displayed.
