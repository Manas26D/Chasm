# Chasm — development progress

A living document, so work can resume across sessions without rebuilding completed modules.
Project name: **Chasm – Synthetic Data Gap Analyzer** (the original brief called it "SynGap AI").

## Status by phase

| Phase | Scope | Status |
|---|---|---|
| 1 | Repository, toolchain, pinned dependencies | Done |
| 2 | Upload, profiling, schema matching, statistics, coverage + tests | Done |
| 3 | ML utility (TRTR/TSTR/combined), privacy, fairness + tests | Done |
| 4 | React frontend: 12 pages + new-analysis form, all wired to the API | Done |
| 5 | Gemini explanations + fallback; SDV generation + iteration (backend + UI) | Done |
| 6 | PDF/CSV reports, CLI export, integration | Done |
| 7 | QA: tests, lint, type checks, build, e2e, responsive check, Docker files | Done (Docker and PostgreSQL verified in CI) |
| 8 | README, methodology/architecture docs, screenshots | Done |

## Verified results (latest run, 2026-12-30)

- Backend: `pytest`: 217 passed (22 of them readiness tests). `ruff check` and `ruff format --check` are clean on
  backend/, tests/ and scripts/. The clean no-SDV venv run (189 passed, 6 skipped) dates from 2026-12-29 and was not
  repeated.
- Frontend: `typecheck` and `lint` clean; Vitest 103 passed (64 of them render backend-generated edge cases across
  8 results pages, Readiness included); `npm run build` succeeds.
- E2E (Playwright, Chromium): 3 passed.
  - Invalid CSV rejection.
  - Full workflow: upload → profiling → schema mapping → analysis → readiness verdicts → all results pages (via
    the results strip and sidebar) → insights → PDF/CSV download → dashboard, with no console errors.
  - Generator: v1 → suggestions → v2 → compare → output profile.
- Screenshots regenerated from a real run (`CHASM_SCREENSHOTS=1 npx playwright test screenshots`), including
  `readiness.png`, `readiness-good.png` and `mobile-readiness.png`. Run that spec on its own: it loads sample data into
  the shared e2e data directory, so the workflow spec (which expects an empty start) fails if both run together.
- `scripts/smoke_test.sh` last passed on 2026-12-29; it was not re-run after the UI redesign.
- The sample datasets regenerate byte-for-byte from `scripts/generate_samples.py`.

## USP and UI redesign (2026-12-30)

**Fitness-for-purpose readiness verdicts** (`backend/app/services/readiness.py`): Ready / Use with caution /
Not ready / Not assessed for four uses (train ML models, analytics & reporting, software testing & QA, share
externally). The verdicts are deterministic rules on stored results, and every check carries its value, thresholds,
evidence and fix. Exposed through `GET /api/analyses/{id}/readiness`, the dashboard (`latest_readiness`), the PDF
("Fitness for purpose") and the `readiness` CSV. Thresholds are documented in METHODOLOGY section 10.

Calibration on the sample data:
- The faithful copy is ready for ML, analytics and testing. Sharing gets caution because membership inference is
  untested without a holdout.
- The flawed copy is caution for analytics and not ready for the other three uses.
- The range check uses "real values inside the synthetic range", because min–max overlap failed even good data.

Two bugs fixed after review:
- A tested, high membership-inference AUC showed the "not tested, add a holdout" fix.
- The UI's "advisory" tag implied that some failures don't block; every evaluated check counts.

**UI:**
- A violet accent token set, used for actions, selection and focus only (never for data series or status).
- Rounder cards and softer shadows.
- Sidebar: gradient logo, a "New analysis" call to action, and an accented active item.
- A Section / page trail in the header.
- Dashboard: a hero with the latest verdicts and score rings; a "Getting started" stepper derived from real totals;
  a welcome screen with value points.
- A results strip that switches between result views and marks skipped or failed modules.
- A new Readiness page.
- A friendlier upload drop zone.
- "Results" links now open Readiness.

`guide.txt` (repo root) is the presentation handbook: pitch, USP, architecture, methods, verified numbers, slide outline,
demo script with expected figures, and Q&A.

## Hardening pass (2026-12-29): optimisation, deployability, error matrix, output integrity

**Optimisations.** Measured on 100k × 29 rows. Small-data outputs are unchanged, and tests check that.
- Vectorised categorical label coercion.
- Sample-first numeric parse detection.
- Cramér's V via `bincount`.
- Direct float hashing for exact-match detection.
- k-means k chosen on ≤ 5,000 rows.
- Random Forest bootstrap capped at 40,000 rows per tree.
- `CHASM_ML_THREADS`, which respects cpusets.
- A memory-bounded dataset cache (512 MiB).
- Canonical uploads stored without re-serialisation.

Result: upload 7.7 s → 3.3–4.1 s; analysis 141 s → 97–111 s.

**Defects found by the new tests, all fixed:**
- `inf` / `1e400` / `±1e308` crashed uploads (histogram on a non-finite range). Numerical columns now treat ±inf and
  |x| ≥ 1e150 as missing, and the profile reports how many values.
- Preview responses could contain non-finite floats, making the JSON invalid.
- UTF-16 (BOM) files were rejected as binary.
- Nullable `<NA>` values became the literal category `"<NA>"`.
- Exact-match hashing treated `-0.0` and `0.0` as different values.
- A constant, empty or identifier target failed the whole analysis with a vague message. Now only ML (or fairness) is
  skipped, with the specific reason. A target that does not exist still fails the analysis.
- Downloading a dataset whose file was missing from storage returned a 500. It now returns a 404 with `dataset_file_missing`.
- **Race:** deleting a dataset while its job wrote progress raised `StaleDataError`, logged as a crash. Update writes for
  deleted rows are now discarded.
- **Race:** the create-job routes refreshed a row that could already be deleted, returning a 500. They now return a 404.
- **Race:** a generation job whose source was deleted during training could register an orphaned output dataset.

**Deployability:**
- Health check returns 503 when the database or storage is unusable; the UI shows "API degraded".
- Bounded database connect retry at startup.
- Compose: the API waits for PostgreSQL when the `postgres` profile is enabled.
- Dockerfile: writable caches, an explicit single worker, graceful shutdown.
- `scripts/smoke_test.sh`, verified here against a local API plus the production frontend build.
- `.github/workflows/ci.yml`, which includes Docker and Postgres smoke runs (passing since 2026-12-30, see below).

**New tests:**
- `test_error_matrix.py`
- `test_output_integrity.py`, including seeded fuzz and JSON/CSV/PDF agreement
- concurrency and delete-during-run tests
- the frontend `generated.test.tsx`, which renders every results page and tab with real backend output for 8 edge
  cases, using `scripts/make_frontend_fixtures.py`

## GitHub and CI (2026-12-30)

- Repository: https://github.com/Manas26D/Chasm (public). Commits are authored by Manas Dixit
  (`154881218+Manas26D@users.noreply.github.com`, set in this repo's local git config) and pushed as Manas26D.
- First CI run (commit `5f9762e`): backend passed, but two jobs failed.
  - docker: `smoke_test.sh` was committed without its executable bit (exit 126). The images had already built and the
    stack had started healthy.
  - frontend e2e: the generator test needed SDV, which that job did not install.
- Fixed in `6805419`:
  - the script is marked executable, and `.gitattributes` pins `*.sh` to LF;
  - SDV is installed in the frontend job, and the generator test skips clearly without SDV;
  - Playwright error context is printed on failure;
  - the actions moved to their Node 24 versions.
- Result: all three jobs passed (https://github.com/Manas26D/Chasm/actions/runs/52710817540). That covers the Docker build, `compose up --wait`, and the smoke test on SQLite
  and on PostgreSQL.

## Environment notes

- Python 3.12.10 venv at `.venv/` (created with uv); Node 22.15 / npm 11; Playwright Chromium installed.
- Docker is **not installed** on the development machine, and there is no local PostgreSQL server. Both are verified in
  CI instead (see "GitHub and CI").
- Files committed from Windows lose the executable bit: use `git update-index --chmod=+x <script>` for new shell
  scripts. `.gitattributes` keeps `*.sh` on LF endings.
- No Gemini key is available. The Gemini client is tested only via a mocked transport.
- SDV 2.2.1 changed `fit()`/`sample()` to use `{table_name: DataFrame}`; `services/generation.py` adapts to both APIs.

## Possible next steps

1. Run one live Gemini explanation with a real key.
2. Optionally run the pytest suite against PostgreSQL too (CI covers Postgres through the smoke test only).
3. See the README's "Future enhancements".
