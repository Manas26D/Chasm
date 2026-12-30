# Chasm — Synthetic Data Gap Analyzer

Chasm measures how well a synthetic tabular dataset stands in for the real data it was generated from.
It compares the two datasets column by column and as a whole. It finds the real segments the synthetic data fails to cover,
tests whether models trained on synthetic data still work on real data, flags possible memorisation of real records and
checks how a subgroup you choose is represented. It then explains the findings in plain language and exports them as PDF
and CSV reports. It can also train SDV generators and iterate on versions against an isolated holdout.

**What sets it apart: fitness-for-purpose verdicts.** Scores alone don't tell you whether you can *use* the data. For
every analysis, Chasm says whether the synthetic data is **Ready**, **Use with caution** or **Not ready** for four
concrete uses: training ML models, analytics and reporting, software testing and QA, and sharing externally. Each
verdict lists the measured checks behind it, with their published thresholds, plus a ranked "fix first" list.

![Dashboard](docs/screenshots/dashboard.png)

---

## Contents

1. [Problem statement](#problem-statement)
2. [Features](#features)
3. [Architecture](#architecture)
4. [Technology stack](#technology-stack)
5. [Folder structure](#folder-structure)
6. [Installation](#installation)
7. [Environment configuration](#environment-configuration)
8. [Running Chasm](#running-chasm)
9. [Sample datasets](#sample-datasets)
10. [API documentation](#api-documentation)
11. [Testing](#testing)
12. [Screenshots](#screenshots)
13. [Security and privacy](#security-and-privacy)
14. [Limitations](#limitations)
15. [Future enhancements](#future-enhancements)

## Problem statement

Teams use synthetic data to share, test and train without exposing real records. Whether synthetic data is
*good enough* is usually judged by a single similarity score, and one score hides the problems that matter:
- a customer segment that the generator never reproduced
- relationships between columns that were lost
- a model trained on synthetic data that fails on real cases
- synthetic rows that are copies of real people
- a subgroup that is under-represented

Chasm answers a more useful question: **where, specifically, does the synthetic data fall short, how much does it matter, and what should
be done about it?** Every number Chasm shows is computed from your data. Nothing is hard-coded or simulated.

## Features

| Module | What it does |
|---|---|
| **Readiness verdicts** | A verdict per use (train ML models · analytics & reporting · software testing & QA · share externally), derived deterministically from the computed metrics. Every check shows its value, its thresholds and its evidence. Failed checks come with a concrete fix, merged into a "fix first" list ranked by how many uses each one blocks. If a module did not run, the use is marked *not assessed*, with the reason; it is never guessed. Thresholds are in [docs/METHODOLOGY.md](docs/METHODOLOGY.md#10-fitness-for-purpose-readiness-verdicts). |
| **Datasets & profiling** | CSV upload with validation: size, type, encoding and delimiter detection, duplicate headers, row/column limits. Per-column profiles cover type, missing values, duplicates, IQR outliers, histograms, top categories and class imbalance. Sample data loads with one click. Deletion cascades to dependent records, and you see the impact before confirming. |
| **Schema matching** | Matches columns exactly, then by normalised name, then fuzzily (for example `monthly_spend` → `Monthly_Spend`). Detects type mismatches, degenerate columns, unseen categories and case/whitespace label variants. You can edit the mapping, override column types and exclude columns. Unmapped columns are reported, never silently dropped. |
| **Statistical comparison** | Numerical columns: KS test, Wasserstein distance (raw and IQR-normalised), Jensen–Shannon divergence on shared bins, mean/std differences, standardised mean difference and out-of-range share. Categorical columns: chi-square (only when Cochran's rule holds), total variation distance (TVD), JSD and category coverage. Also compares Pearson correlation matrices, bias-corrected Cramér's V associations and missing-value patterns. **Severity is judged by effect size, not p-values.** |
| **Coverage gaps** | Checks category coverage, value-range and decile coverage, 5% tails, minority target classes and every supported pair of features. Also covers KMeans cluster coverage (k chosen by silhouette), DBSCAN rare pockets, and IsolationForest/LOF anomaly rates fitted on real data only. Each gap carries its direction, severity, support and likely impact. |
| **ML utility** | **TRTR** (train real, test real), **TSTR** (train synthetic, test real) and **combined** experiments, using Logistic/Ridge regression, Random Forest, XGBoost and LightGBM. The real data is split *before* anything is fitted, and every experiment gets a fresh pipeline, so the held-out test rows never reach training. Includes classification and regression metrics, ROC curves, confusion matrices, native and SHAP feature importance, and a train-score overfitting check. |
| **Privacy indicators** | Exact copies of real rows, distance to closest record (DCR) against an unseen-real baseline, nearest-neighbour distance ratio, suspiciously close records and an optional distance-based membership-inference test (requires a holdout). Risk is rule-based and every rule is shown. **These are empirical indicators; Chasm makes no differential-privacy claim.** |
| **Fairness diagnostics** | For a subgroup column **you choose**: representation, target rate by group, fidelity within each group, and per-group model performance with disparities across TRTR/TSTR/combined. Chasm never guesses which columns are sensitive, flags groups too small to be reliable, and frames the results as diagnostics, not compliance. |
| **AI insights** | Explanations from Google Gemini, built only from aggregate computed facts and never from raw rows. Every number in the AI's text is checked against those facts. Sentences that can't be verified are removed, and the whole response is rejected if too many fail. Without a key, or on any failure, Chasm falls back to a deterministic summary and labels it as such. |
| **Generator** | SDV GaussianCopula, CTGAN, TVAE and CopulaGAN. Each run trains on a stratified train split and is auto-evaluated against the isolated holdout, including membership inference. You get evidence-based suggestions for the next run, new versions on the same split, and side-by-side version comparison. |
| **Reports** | A nine-section PDF (summary with the fitness-for-purpose verdicts, methodology, every module with charts, recommendations, limitations) and seven CSV tables, including every readiness check. CSV cells are protected against spreadsheet formula injection. `scripts/export_report.py` writes them into `reports/`. |
| **UI** | Fourteen pages plus the new-analysis form, with a guided four-step start, a readiness hero on the dashboard, one-click switching between result views, and loading, empty and error states, toasts, confirmation dialogs, light and dark themes, and responsive layout. Every chart has a table view, and status is always shown with an icon plus a label. |

## Architecture

```
┌──────────────────────── Browser ────────────────────────┐
│ React 19 + TypeScript SPA (Vite, Tailwind 4, Recharts)  │
│ pages → typed API client → /api/*                       │
└──────────────┬──────────────────────────────────────────┘
               │ JSON / multipart / file downloads
┌──────────────▼───────────── FastAPI ─────────────────────┐
│ api/routes   datasets · analyses · generation · system   │
│ services     storage → profiling → schema_matching       │
│              statistics · coverage · ml_utility ·        │
│              privacy · fairness · recommendations        │
│              explanations (facts → Gemini | fallback →   │
│              number validation) · reports (PDF/CSV)      │
│              generation (SDV) · jobs (thread pool)       │
│ core         settings (CHASM_*), errors, logging, DB     │
└──────┬──────────────────────────┬────────────────────────┘
       │ SQLAlchemy               │ files
┌──────▼──────────────┐   ┌───────▼──────────────────────────┐
│ SQLite (default) or │   │ data/datasets/<uuid>.csv         │
│ PostgreSQL          │   │ (normalised copies of uploads)   │
└─────────────────────┘   └──────────────────────────────────┘
```

* **Background jobs.** Analyses and generation jobs run in a bounded thread pool. Their status, progress and stage
  are stored in the database, and the UI polls for updates. Jobs interrupted by a restart are marked failed at startup,
  so nothing waits forever.
* **One analysis pipeline:** resolve mapping → prepare frames → statistics → coverage → ML utility → privacy →
  fairness → scores → recommendations. A failing module is recorded with its error, and the rest still complete.
* **No leakage:** the train/test split happens first. Encoders, scalers and models are fitted per experiment, on training rows only.
* Methodology details, formulas and thresholds: [docs/METHODOLOGY.md](docs/METHODOLOGY.md). Design notes: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Technology stack

| Layer | Technology (pinned, verified versions) |
|---|---|
| Frontend | React 19.3, TypeScript 6.0, Vite 8.4, Tailwind CSS 4.3, Recharts 3.11, Lucide icons, React Router 7 |
| Backend | Python 3.12 (3.11+ supported), FastAPI 0.169, Pydantic 2.14, SQLAlchemy 2.1, Uvicorn |
| Analysis | pandas 2.3, NumPy 2.5, SciPy 1.18, scikit-learn 1.10, XGBoost 3.5, LightGBM 4.7, SHAP 0.54 |
| Generation | SDV 2.2 (GaussianCopula, CTGAN, TVAE, CopulaGAN; PyTorch CPU) — optional |
| AI | Google Gemini via REST (`generateContent`, JSON schema output), deterministic fallback |
| Reports | ReportLab 5.2 (PDF), Matplotlib 3.11 (charts) |
| Storage | SQLite (WAL) by default; PostgreSQL via `psycopg` 3.3 |
| Testing | pytest 9, Vitest 5 + React Testing Library, Playwright 1.66, Ruff, ESLint 10, `tsc` |
| Deployment | Docker, Docker Compose, nginx |

## Folder structure

```
Chasm/
├── backend/
│   ├── app/
│   │   ├── api/routes/        # datasets, analyses, generation, system endpoints
│   │   ├── core/              # settings, errors, logging, database
│   │   ├── models/orm.py      # Dataset, Analysis, GenerationJob
│   │   ├── services/          # profiling, schema matching, statistics, coverage, ML utility,
│   │   │   ├── explanations/  #   privacy, fairness, jobs, generation, recommendations
│   │   │   └── reports/       # PDF + CSV export, report charts
│   │   ├── utils/             # column typing, encoding, serialisation, file helpers
│   │   └── main.py            # FastAPI app factory
│   ├── Dockerfile
│   ├── requirements.txt              # runtime
│   ├── requirements-generation.txt   # optional SDV
│   └── requirements-dev.txt          # + pytest, ruff
├── frontend/
│   ├── src/
│   │   ├── api/               # typed client + contract types
│   │   ├── components/        # layout, UI primitives, charts, results frame
│   │   ├── lib/               # formatting, hooks, theme, validation
│   │   ├── pages/             # the 12 pages (+ new-analysis form)
│   │   └── test/              # Vitest + RTL tests and fixtures
│   ├── e2e/                   # Playwright end-to-end tests
│   ├── Dockerfile, nginx.conf
│   └── package.json
├── tests/backend/             # pytest suite
├── sample_data/               # synthetic CC0 sample datasets (see below)
├── scripts/                   # generate_samples.py, export_report.py
├── docs/                      # methodology, architecture, progress log, screenshots
├── reports/                   # output folder for scripts/export_report.py
├── docker-compose.yml
├── .env.example
└── ruff.toml, pytest.ini
```

## Installation

Prerequisites: **Python 3.11+** (developed and tested on 3.12.10) and **Node.js 22+** (tested on 22.15, npm 11).

```bash
# 1. Python environment (from the repository root)
python -m venv .venv
# Windows:        .venv\Scripts\activate
# macOS / Linux:  source .venv/bin/activate
pip install -r backend/requirements-dev.txt

# 2. Optional: synthetic data generation (SDV + PyTorch). Install the CPU build of PyTorch first
#    to avoid downloading the much larger CUDA build:
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.16.0
pip install -r backend/requirements-generation.txt

# 3. Frontend
cd frontend
npm ci
```

Without step 2 everything works except the Generator page, which then explains that SDV is not installed.

## Environment configuration

Copy `.env.example` to `.env` in the repository root. **Every setting has a safe default; Chasm runs with no `.env` at all.**

| Variable | Default | Purpose |
|---|---|---|
| `CHASM_GEMINI_API_KEY` | *(empty)* | Enables AI-written explanations. Read only by the server and never sent to the browser. Empty means deterministic explanations. |
| `CHASM_GEMINI_MODEL` | `gemini-2.5-flash` | Gemini model name. |
| `CHASM_GEMINI_TIMEOUT_SECONDS` | `30` | Request timeout; on timeout Chasm falls back to the deterministic summary. |
| `CHASM_DATA_DIR` | `./data` | Uploaded/generated datasets and the SQLite database. |
| `CHASM_DATABASE_URL` | SQLite in `CHASM_DATA_DIR` | For PostgreSQL: `postgresql+psycopg://user:pass@host:5432/chasm`. |
| `CHASM_MAX_UPLOAD_MB` / `_MAX_ROWS` / `_MAX_COLUMNS` | `50` / `500000` / `500` | Upload limits. |
| `CHASM_ANALYSIS_WORKERS` | `2` | Concurrent background jobs. |
| `CHASM_ML_THREADS` | `0` | Threads per model fit (Random Forest, XGBoost, LightGBM). `0` uses every CPU available to the process (Linux cpusets are respected). With several workers on a small machine, set it to CPUs ÷ workers. |
| `CHASM_ML_MAX_ROWS` / `_PRIVACY_MAX_ROWS` / `_COVERAGE_MAX_ROWS` | `50000` / `20000` / `20000` | Above these, rows are sampled (reported in the results). |
| `CHASM_GENERATION_MAX_ROWS` / `_MAX_EPOCHS` | `50000` / `500` | Generator limits. |
| `CHASM_CORS_ORIGINS` | dev origins | Comma-separated browser origins allowed to call the API. |
| `CHASM_LOG_LEVEL` | `INFO` | Logging level. Logs never contain dataset values. |

## Running Chasm

### Local development (two terminals)

```bash
# Terminal 1: API on http://127.0.0.1:8000 (interactive docs at /docs)
cd backend
uvicorn app.main:app --reload --port 8000

# Terminal 2: web UI on http://localhost:5173 (proxies /api to port 8000)
cd frontend
npm run dev
```

Open http://localhost:5173 and click **Load sample data** on the dashboard. Then go to **Analyses → New analysis**,
choose *customers (real)* and *customers (synthetic, flawed)*, set the target to `churn` and the subgroup to `gender`, and run it.

### Production build without Docker

```bash
cd backend && uvicorn app.main:app --host 0.0.0.0 --port 8000 --workers 1   # API
cd frontend && npm run build && npx vite preview --port 4173               # serves dist/ and proxies /api
```

Run the API with **one worker process**. Jobs execute in that process's thread pool, and at startup Chasm marks
unfinished jobs as interrupted, so a second worker would fail the first one's running jobs. Scale with
`CHASM_ANALYSIS_WORKERS` and `CHASM_ML_THREADS` instead.

### Docker

```bash
docker compose up --build            # → http://localhost:8080
docker compose --profile postgres up --build   # also starts PostgreSQL; set CHASM_DATABASE_URL accordingly
CHASM_INSTALL_GENERATION=false docker compose up --build   # smaller image without SDV/PyTorch
```

nginx serves the UI and proxies `/api`, `/docs` and `/openapi.json` to the API container. Data persists in the
`chasm-data` volume. Other details:
- The API container runs as an unprivileged user with a single uvicorn worker.
- Its health check (`GET /api/health`) returns **503** when the database is unreachable or the data directory is not writable.
- The web container starts only once the API is healthy. With the `postgres` profile, the API also waits for PostgreSQL
  and retries its first connection for about 30 s.

After deploying, `scripts/smoke_test.sh http://<host>:8080` checks the running stack end to end:
- health and the web app;
- sample data, schema matching and a full analysis, with scores checked for range;
- the PDF and CSV reports and deterministic insights;
- cleanup.

### Continuous integration

`.github/workflows/ci.yml` runs on every push:
- backend lint and tests, with SDV;
- frontend typecheck, lint, unit tests, build and Playwright e2e;
- builds both Docker images, runs `docker compose up --wait` and the smoke test against SQLite, then again with the
  PostgreSQL profile.

All three jobs pass on GitHub Actions ([latest verified run](https://github.com/Manas26D/Chasm/actions/runs/52710817540), 2026-12-30). That run includes the
Docker build, the healthy compose start and the smoke test on both SQLite and PostgreSQL.

### Command-line report export

```bash
python scripts/export_report.py              # list completed analyses
python scripts/export_report.py <analysis_id> # writes reports/chasm_report_<name>.pdf and seven CSVs
```

## Sample datasets

`sample_data/` contains three CSV files generated by `scripts/generate_samples.py` (seeded, reproducible). **They are
entirely synthetic — no real person's data — and released under CC0 1.0.** In the UI they are named
"Sample · …", and the dashboard shows a *Sample data mode* notice when sample results are included.

| File | Rows | What it is |
|---|---|---|
| `customers_real.csv` | 4,000 | Simulated customer table with plausible structure: age, gender, region, education, income ↔ credit score correlation, tenure, products, spend, signup date and a churn target driven by a logistic model. Plays the role of the "real" data. |
| `customers_synthetic_good.csv` | 4,000 | A faithful synthetic version: a fresh, independent draw from the same generating process. Should score well everywhere. |
| `customers_synthetic_flawed.csv` | 3,332 | Deliberately flawed. Customers aged 55+ are under-represented (≈16% → 4%), the *Islands* region is missing, the income ↔ credit-score relationship is broken, churners are under-sampled, there are 40 exact copies of real rows, gender labels are lower-cased, and `monthly_spend` is renamed `Monthly_Spend`. Chasm should find every one of these. |

## API documentation

Interactive OpenAPI documentation is served by the backend at **`/docs`** (Swagger UI), and the schema at `/openapi.json`.
Errors share one shape: `{"error": {"code", "message", "details"}}`. Validation errors never echo submitted data.

| Method & path | Purpose |
|---|---|
| `GET /api/health` | Service status, version, SDV/Gemini availability |
| `GET /api/dashboard` | Aggregates across completed analyses |
| `GET /api/settings` · `POST /api/settings/llm/test` | Effective configuration (no secrets) · test the Gemini key |
| `POST /api/datasets/upload` | Multipart upload (`file`, `role` = real\|synthetic, optional `name`) → dataset + warnings |
| `POST /api/datasets/samples` | Register the bundled sample datasets (idempotent) |
| `GET /api/datasets` · `GET /api/datasets/{id}` | List (filter `?role=`) · metadata |
| `GET /api/datasets/{id}/profile` | Column profiles (`?format=csv` for CSV) |
| `GET /api/datasets/{id}/preview?rows=` · `/download` | First rows · stored CSV |
| `GET /api/datasets/{id}/deletion-impact` · `DELETE /api/datasets/{id}` | What will be removed · delete (cascades) |
| `POST /api/datasets/schema-match` | Suggested column mapping and schema issues for a real/synthetic pair |
| `POST /api/analyses` | Start an analysis (202). Body: datasets, optional holdout, mapping, type overrides, target, task, models, test size, seed, subgroup, modules, membership inference, SHAP |
| `GET /api/analyses` · `GET /api/analyses/{id}` · `/status` | List · full results · lightweight polling |
| `POST /api/analyses/{id}/insights` · `GET …/insights` | Generate (`{"use_llm": bool}`) · read explanations |
| `GET /api/analyses/{id}/readiness` | Fitness-for-purpose verdicts: headline, verdict per use, every check with value/threshold/evidence/action, fix-first list |
| `GET /api/analyses/{id}/report?format=pdf` · `?format=csv&kind=` | PDF report · CSV (`summary`, `readiness`, `features`, `coverage`, `ml`, `privacy`, `fairness`) |
| `DELETE /api/analyses/{id}` | Delete (409 while running) |
| `GET /api/generation/generators` | Generator catalogue, parameter specs, limits |
| `POST /api/generation/jobs` · `GET /api/generation/jobs` · `GET …/jobs/{id}` | Start · list · status |
| `GET /api/generation/jobs/{id}/suggestions` · `/compare?other_job_id=` | Next-experiment suggestions · version comparison |

## Testing

Run from the repository root unless noted. The **verified results** below come from the latest run on the development machine.

```bash
# Backend: unit + API integration tests (inline jobs, isolated temp data dir, no network)
pytest
ruff check . && ruff format --check .

# Frontend (from frontend/)
npm run typecheck
npm run lint
npm test             # Vitest + React Testing Library
npm run build        # production build

# End-to-end (from frontend/): starts an isolated backend on :8765 and the production build on :4179
npx playwright install chromium   # once
npm run e2e

# Regenerate the frontend's backend-produced fixtures after changing the results schema
python scripts/make_frontend_fixtures.py
```

| Check | Result |
|---|---|
| `pytest` | 217 passed, including 22 readiness-verdict tests. Without SDV installed, the generation tests skip by design. |
| `ruff check` / `ruff format --check` | clean |
| `npm run typecheck` / `npm run lint` | clean |
| `npm test` | 103 passed. This includes 64 renders: 8 results pages (readiness included) × 8 backend-generated edge-case analyses, every tab. |
| `npm run build` | succeeds |
| `scripts/smoke_test.sh` | passed against the API and the production frontend build, started locally |
| `npm run e2e` | 3 passed. (1) Server-side rejection of an invalid CSV. (2) Upload both datasets → profile → map schema → run analysis → readiness verdicts → every results page → explanation → PDF and CSV downloads → dashboard, with **no browser console errors**. (3) Generate v1 → suggestions → v2 on the same split → version comparison → profile the output. |
| GitHub Actions CI | All 3 jobs passed ([run](https://github.com/Manas26D/Chasm/actions/runs/52710817540)): backend, frontend incl. e2e, and Docker with the smoke test on SQLite and PostgreSQL. |

### Performance

These figures come from a stress run: 100,000 rows × 29 columns, a 38.7 MB CSV. The analysis used all five modules and
four models with SHAP, on a 4-CPU, 16 GB development machine. They are wall-clock times through the API.

| Step | Before optimisation | After |
|---|---|---|
| Upload (parse, profile, store) | 7.7 s | 3.3–4.1 s |
| Full analysis | 141 s | 97–111 s |
| — statistics / coverage / privacy | 8 / 16 / 7 s | 6.5 / 7.8 / 2.8 s |
| — ML utility (12 model fits) | 96 s | 72–80 s |

Each change keeps results identical on small data, and is tested for that:
- vectorised label coercion and Cramér's V;
- hashing rounded floats directly;
- choosing k for k-means on a sample;
- a 40,000-row bootstrap cap per Random Forest tree;
- storing already-canonical uploads without re-serialising them.

For large data, the bootstrap cap and the k-selection sample are documented in [METHODOLOGY](docs/METHODOLOGY.md).

What the tests cover includes:
- statistical metrics against known distributions
- severity thresholds
- coverage gaps planted in data
- a pipeline-fit spy proving test rows never reach training
- privacy detection of planted copies
- fairness findings
- Gemini integration through a mocked transport: a sentinel value proves raw data is never sent; fabricated numbers are removed; timeouts, 429 and 5xx fall back correctly
- report generation
- upload validation
- cascading deletes
- SDV generation (GaussianCopula and a 2-epoch CTGAN)
- an **error matrix** (`tests/backend/test_error_matrix.py`). Every case must either complete with valid output or fail
  with a specific message; a 500, an "Internal error" module status or a non-finite JSON number fails the test. Cases:
  - malformed, binary, UTF-16, cp1252 and BOM files, every delimiter, embedded quotes and newlines;
  - hostile and non-ASCII column names and filenames, `inf` and `1e308` values;
  - 1-row, constant, empty and all-missing targets, high-cardinality and unseen classes;
  - regression and datetime data, holdout mismatches, invalid payloads, missing files;
  - deleting a dataset during a running analysis, and concurrent runs.
- **output integrity** (`tests/backend/test_output_integrity.py`):
  - an exact copy scores 100 with a high privacy risk;
  - independent draws score high, and planted shifts are named;
  - fidelity decreases with added noise;
  - the same seed gives identical results;
  - row and column order do not matter;
  - CSV and PDF values equal the JSON;
  - a seeded fuzz over random datasets and configurations.
- **every results page and tab rendered with real backend output** for 8 edge-case analyses
  (`frontend/src/test/generated.test.tsx`). No text node or label may show `NaN`, `undefined`, `null`,
  `Infinity` or `[object Object]`.

`CHASM_SCREENSHOTS=1 npx playwright test screenshots` regenerates the screenshots below from a real run.

## Screenshots

All screenshots come from a real run on the bundled sample data (`frontend/e2e/screenshots.spec.ts`).

| | |
|---|---|
| ![Dashboard](docs/screenshots/dashboard.png) **Dashboard** | ![New analysis](docs/screenshots/new-analysis.png) **Schema mapping** |
| ![Readiness, flawed data](docs/screenshots/readiness.png) **Readiness: flawed synthetic data** | ![Readiness, good data](docs/screenshots/readiness-good.png) **Readiness: faithful synthetic data** |
| ![Statistics](docs/screenshots/statistics.png) **Statistical comparison** | ![Coverage](docs/screenshots/coverage.png) **Coverage gaps** |
| ![ML utility](docs/screenshots/ml-utility.png) **ML utility** | ![Privacy](docs/screenshots/privacy.png) **Privacy indicators** |
| ![Fairness](docs/screenshots/fairness.png) **Fairness diagnostics** | ![Insights](docs/screenshots/insights.png) **AI insights (deterministic fallback)** |
| ![Generator](docs/screenshots/generator.png) **Generator** | ![Statistics, dark](docs/screenshots/statistics-dark.png) **Dark mode** |

More, including phone-sized layouts, are in [docs/screenshots/](docs/screenshots/).

## Security and privacy

* The Gemini key is read from the server environment only. It is never returned by any endpoint, sent to the browser or logged.
* **Raw datasets are never sent to the AI.** The model receives a fact sheet of aggregate metrics, and a test enforces this.
* Uploads are size-limited while streaming and validated as text CSV (binary files are rejected). They are stored under
  random UUID names, the original filename is only displayed, and uploaded content is never executed.
* Error responses are generic for unexpected failures and never echo submitted data. Logs contain no dataset values.
* CSV exports neutralise spreadsheet formula injection (cells starting with `=`, `+`, `-`, `@`, tab or carriage return).
* Deleting a dataset removes its file plus every derived dataset, analysis and generation job, after showing the impact.
* Privacy results are empirical indicators. **No differential-privacy or other formal guarantee is claimed.**

## Limitations

* **Docker and PostgreSQL are verified in CI, not on the development machine** (Docker is not installed there). The CI
  `docker` job builds both images, starts the stack with `docker compose up --wait` and passes the end-to-end smoke test
  on SQLite and again with the PostgreSQL profile. The pytest suite itself runs on SQLite only.
* **Gemini was tested only through a mocked HTTP transport**; no live API key was available. Fallback behaviour is fully tested.
* Single-table CSV data only. Multi-table or relational synthetic data, sequences and free text are out of scope.
* Datetime columns are analysed as numbers (days since epoch), so seasonality is not assessed.
* Large datasets are sampled for ML (50k rows), privacy (20k) and clustering (20k). The results say when this happens.
  For k-means, k is chosen on at most 5,000 rows and the chosen model is then refitted on all rows. Random Forest trees
  each see a bootstrap of at most 40,000 rows.
* In numerical columns, `±inf` and magnitudes ≥ 10¹⁵⁰ are treated as missing, and the profile reports how many.
* Membership inference is a simple distance-based attack. A low AUC does not prove privacy, and stronger attacks may exist.
* Fixed, conservative model hyperparameters keep the TRTR/TSTR comparison fair, but they are not tuned for peak accuracy.
* The fidelity score is a summary: 70% marginal + 30% relationship similarity. Always read it alongside the gap list. A high
  score can coexist with a missing segment, as the flawed sample shows.
* Readiness verdicts use fixed, documented default thresholds; they cannot yet be configured per organisation. Treat
  the per-check values, not the verdict alone, as the record when your own acceptance criteria differ.
* Jobs run in an in-process thread pool: one API instance, no distributed queue, and no authentication or multi-user isolation.

## Future enhancements

* Configurable readiness policies: per-organisation thresholds and custom use cases, versioned with each analysis.
* Multi-table and time-series evaluation (referential integrity, temporal autocorrelation).
* Formal privacy: integrate differentially private generators with proper privacy accounting.
* Stronger membership- and attribute-inference attacks (shadow models).
* Authentication, per-user workspaces and a persistent job queue (e.g. Redis + RQ) for multi-instance deployments.
* Hyper-parameter search per experiment with nested cross-validation.
* Parquet/Excel uploads and direct database connectors.
* Report templating and scheduled re-evaluation of generators in CI.
