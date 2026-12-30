# Chasm architecture

## Backend (`backend/app`)

| Package | Responsibility |
|---|---|
| `core/config.py` | `Settings` (pydantic-settings, prefix `CHASM_`, `.env` in the repo root). Relative paths resolve against the repository root. |
| `core/errors.py` | `ChasmError` hierarchy → `{"error": {code, message, details}}`. Request-validation errors drop the submitted input. Unexpected exceptions are logged server-side and return a generic 500. |
| `core/database.py` | SQLAlchemy engine/session. SQLite uses WAL and foreign keys; any SQLAlchemy URL works (PostgreSQL via psycopg). |
| `models/orm.py` | `Dataset`, `Analysis` (config, status/progress/stage, results JSON, insights JSON, denormalised scores) and `GenerationJob` (lineage, version, split dataset ids). |
| `services/storage.py` | Streaming upload with a size limit, CSV sniffing (encoding, delimiter), validation, normalised storage as `<uuid>.csv`, and an LRU frame cache. |
| `services/analysis_runner.py` | Creates, validates and runs analyses: stage-by-stage progress and per-module status (`completed`/`failed`/`skipped` with reason), plus scores and recommendations. |
| `services/jobs.py` | Bounded `ThreadPoolExecutor`. `CHASM_RUN_JOBS_INLINE` runs jobs synchronously (tests). Interrupted jobs are marked failed on startup. |
| `services/{statistics,coverage,ml_utility,privacy,fairness}.py` | The analysis modules. They are pure functions of DataFrames + column kinds, returning JSON-serialisable dicts (NaN → `null`). |
| `services/explanations/` | `facts.py` (aggregate fact sheet), `gemini.py` (REST client, injectable transport), `validation.py` (number checking), `deterministic.py` (fallback), `service.py` (orchestration). |
| `services/reports/` | `pdf.py` (ReportLab), `charts.py` (Matplotlib, Agg backend), `csv_export.py`. |
| `services/generation.py` | SDV adapter (1.x and 2.x APIs), job execution (split → fit → sample → register → evaluate), suggestions and version comparison. |
| `api/routes/` | Thin FastAPI routers. Mutating endpoints commit before enqueuing background work, so a job never reads uncommitted state. |

### Request lifecycle of an analysis

1. `POST /api/analyses` validates the configuration (datasets exist with the right roles; the mapping resolves; the target and subgroup are
   mapped; the holdout differs from the real set), stores an `Analysis` (status `pending`), commits and enqueues it. Returns 202.
2. The worker loads the frames and applies the mapping, kind overrides and normalisation, then runs each enabled module. Progress
   and the current stage are written between modules.
3. A failing module records its error message. The others continue. Scores are denormalised onto the row for the
   dashboard and list views.
4. The UI polls `/status` every 1.5 s and loads the full results once completed.

## Frontend (`frontend/src`)

* `api/types.ts` mirrors every response shape. `api/client.ts` wraps `fetch`, turns error bodies into `ApiError`,
  uses XHR for upload progress, and has `downloadFile()` to keep error responses from navigating away.
* `lib/useAsync.ts` derives `loading` from the settled dependency key; previous data stays visible during refreshes.
  `lib/usePolling.ts` polls while a job is active.
* `components/AnalysisResults.tsx` is the shared frame of every results page. It picks the analysis (URL → last used →
  latest), polls while running, and handles empty, failed and module-skipped states before rendering a page's content.
* `components/charts/` uses one palette (real `#257de0`, synthetic `#f47230`, combined `#00b894`, with dark-mode steps),
  thin marks and a hairline grid. Every chart has a **table view**, and status is never conveyed by colour alone.
* Pages are lazy-loaded; Recharts is split into its own chunk.

## Testing strategy

* **Backend**: unit tests per module on data with known planted gaps, API tests through `TestClient` with an isolated data
  directory, inline jobs, and a mocked Gemini transport (never the network).
* **Frontend**: Vitest + React Testing Library with a URL-routed `fetch` mock that fails unrouted requests loudly.
* **End-to-end**: Playwright starts the real backend on a throw-away data directory, plus the production build behind
  `vite preview`, and drives full workflows in Chromium. It asserts there are no console errors.
