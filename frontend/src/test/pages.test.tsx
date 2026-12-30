import { screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';
import { App } from '../App';
import { AnalysesPage } from '../pages/AnalysesPage';
import { DatasetsPage } from '../pages/DatasetsPage';
import { InsightsPage } from '../pages/InsightsPage';
import { MlUtilityPage } from '../pages/MlUtilityPage';
import { NewAnalysisPage } from '../pages/NewAnalysisPage';
import { ReportsPage } from '../pages/ReportsPage';
import { StatisticsPage } from '../pages/StatisticsPage';
import type { AnalysisDetail, Readiness } from '../api/types';
import { detail, schemaMatch, summary } from './fixtures';
import generated from './generated/analyses.json';
import { dataset, health, mockApi, renderPage, respond, settings } from './utils';

const emptyDashboard = {
  totals: { datasets: 0, real_datasets: 0, synthetic_datasets: 0, analyses: 0, completed_analyses: 0, running_analyses: 0, failed_analyses: 0, generation_jobs: 0 },
  averages: { fidelity: null, coverage: null, utility: null }, coverage_gaps: { latest: null, total: 0 },
  privacy: { latest: null, counts: { low: 0, medium: 0, high: 0 } }, latest_analysis: null, latest_readiness: null, recent_analyses: [], comparison: [],
  feature_quality: [], recent_recommendations: [], uses_sample_data: false,
};

describe('dashboard with results', () => {
  it('shows the latest readiness verdicts, score rings and the next step, linking to the readiness report', async () => {
    const fixture = (generated as unknown as { case: string; detail: AnalysisDetail; readiness?: Readiness }[]).find((c) => c.case === 'classification')!;
    const a = fixture.detail;
    const latest = {
      id: a.id, name: a.name, status: 'completed', progress: 100, real_dataset: 'real.csv', synthetic_dataset: 'synthetic.csv',
      fidelity_score: a.results!.scores.fidelity, coverage_score: a.results!.scores.coverage, utility_score: a.results!.scores.utility,
      privacy_risk: a.results!.scores.privacy_risk, gap_count: 3, created_at: a.created_at, completed_at: a.completed_at,
    };
    const readiness = fixture.readiness!;
    mockApi({
      'GET /api/health': health,
      'GET /api/dashboard': {
        ...emptyDashboard,
        totals: { ...emptyDashboard.totals, datasets: 2, real_datasets: 1, synthetic_datasets: 1, analyses: 1, completed_analyses: 1 },
        averages: { fidelity: latest.fidelity_score, coverage: latest.coverage_score, utility: latest.utility_score },
        latest_analysis: latest, recent_analyses: [latest], comparison: [latest],
        latest_readiness: { headline: readiness.headline, use_cases: readiness.use_cases.map(({ id, title, verdict, verdict_label }) => ({ id, title, verdict, verdict_label })) },
      },
    });
    renderPage(<App />, '/');
    expect(await screen.findByText(readiness.headline)).toBeInTheDocument();
    const verdicts = screen.getByRole('list', { name: 'Readiness per use' });
    for (const u of readiness.use_cases) expect(within(verdicts).getByText(u.title)).toBeInTheDocument();
    expect(screen.getByRole('figure', { name: new RegExp(`^Fidelity: ${latest.fidelity_score!.toFixed(1)} of 100$`) })).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'Open readiness report' })).toHaveAttribute('href', `/readiness?analysis=${a.id}`);
    // Data and an analysis exist but nothing was regenerated yet: the stepper points at step 4.
    expect(screen.getByText('Step 4 of 4: fix and regenerate.')).toBeInTheDocument();
  });
});

describe('navigation and shell', () => {
  it('renders the dashboard empty state, navigates between pages and toggles the theme', async () => {
    const user = userEvent.setup();
    mockApi({
      'GET /api/health': health, 'GET /api/dashboard': emptyDashboard, 'GET /api/datasets': [], 'GET /api/settings': settings,
    });
    renderPage(<App />, '/');
    expect(await screen.findByText('Welcome to Chasm')).toBeInTheDocument();
    expect(await screen.findByText('API v1.0.0')).toBeInTheDocument();

    const nav = screen.getByRole('navigation', { name: 'Main' });
    await user.click(within(nav).getByRole('link', { name: /datasets/i }));
    expect(await screen.findByRole('heading', { level: 1, name: 'Datasets' })).toBeInTheDocument();
    await user.click(within(nav).getByRole('link', { name: /settings/i }));
    expect(await screen.findByRole('heading', { level: 1, name: 'Settings' })).toBeInTheDocument();

    const toggle = screen.getByRole('button', { name: /switch to (dark|light) mode/i });
    const wasDark = document.documentElement.classList.contains('dark');
    await user.click(toggle);
    expect(document.documentElement.classList.contains('dark')).toBe(!wasDark);
  });

  it('shows a not-found page for unknown routes', async () => {
    mockApi({ 'GET /api/health': health });
    renderPage(<App />, '/nope');
    expect(await screen.findByText('Page not found')).toBeInTheDocument();
  });

  it('shows an unreachable indicator and an error with retry when the API is down', async () => {
    const user = userEvent.setup();
    vi.stubGlobal('fetch', vi.fn(async () => { throw new TypeError('Failed to fetch'); }));
    renderPage(<App />, '/');
    expect(await screen.findByText('API unreachable')).toBeInTheDocument();
    const alert = await screen.findByRole('alert');
    expect(alert).toHaveTextContent(/cannot reach the chasm api/i);
    mockApi({ 'GET /api/dashboard': emptyDashboard, 'GET /api/health': health });
    await user.click(within(alert).getByRole('button', { name: 'Retry' }));
    expect(await screen.findByText('Welcome to Chasm')).toBeInTheDocument();
  });
});

describe('datasets page', () => {
  it('validates the file type before uploading', async () => {
    const user = userEvent.setup({ applyAccept: false });
    const { calls } = mockApi({ 'GET /api/datasets': [], 'GET /api/settings': settings });
    renderPage(<DatasetsPage />, '/datasets');
    await screen.findByText(/no datasets yet/i);
    await user.upload(screen.getByTestId('file-input-real'), new File(['a,b'], 'notes.txt', { type: 'text/plain' }));
    expect(await screen.findByText('Only .csv files are accepted.')).toBeInTheDocument();
    expect(screen.queryByTestId('selected-real')).not.toBeInTheDocument();
    expect(calls.some((c) => c.method === 'POST')).toBe(false);
  });

  it('uploads a CSV and refreshes the list', async () => {
    const user = userEvent.setup();
    let listed: unknown[] = [];
    mockApi({ 'GET /api/datasets': () => listed, 'GET /api/settings': settings });
    const sent: FormData[] = [];
    class FakeXhr {
      status = 0; responseText = ''; upload: { onprogress?: (e: ProgressEvent) => void } = {};
      onload?: () => void; onerror?: () => void;
      open() {}
      send(form: FormData) {
        sent.push(form);
        listed = [dataset({ name: 'my data' })];
        this.status = 201;
        this.responseText = JSON.stringify({ dataset: dataset({ name: 'my data' }), warnings: ['Column "id" looks like an identifier.'] });
        queueMicrotask(() => this.onload?.());
      }
    }
    vi.stubGlobal('XMLHttpRequest', FakeXhr);
    renderPage(<DatasetsPage />, '/datasets');
    await screen.findByText(/no datasets yet/i);
    await user.upload(screen.getByTestId('file-input-real'), new File(['a,b\n1,2\n'], 'my data.csv', { type: 'text/csv' }));
    expect(screen.getByTestId('selected-real')).toHaveTextContent('my data.csv');
    const realCard = screen.getByTestId('file-input-real').closest('section')!;
    await user.click(within(realCard).getByRole('button', { name: 'Upload' }));
    expect(await screen.findByText('Real dataset uploaded')).toBeInTheDocument();
    expect(sent[0].get('role')).toBe('real');
    expect(sent[0].get('name')).toBe('my data');
    expect(await screen.findByText('Column "id" looks like an identifier.')).toBeInTheDocument();
    expect(await screen.findByRole('link', { name: 'Profile my data' })).toBeInTheDocument();
  });

  it('asks for confirmation, showing the impact, before deleting a dataset', async () => {
    const user = userEvent.setup();
    let deleted = false;
    mockApi({
      'GET /api/datasets': () => (deleted ? [] : [dataset()]), 'GET /api/settings': settings,
      'GET /api/datasets/real1/deletion-impact': { derived_datasets: 0, analyses: 2 },
      'DELETE /api/datasets/real1': () => { deleted = true; return { deleted_dataset_ids: ['real1'], deleted_analysis_ids: ['a', 'b'], deleted_generation_job_ids: [] }; },
    });
    renderPage(<DatasetsPage />, '/datasets');
    await user.click(await screen.findByRole('button', { name: 'Delete customers' }));
    const dialog = (await screen.findByRole('heading', { name: 'Delete dataset?' })).closest('dialog')!;
    expect(dialog).toHaveTextContent(/2 analyses/);
    expect(deleted).toBe(false);
    await user.click(within(dialog).getByRole('button', { name: 'Delete' }));
    await waitFor(() => expect(deleted).toBe(true));
    expect(await screen.findByText(/no datasets yet/i)).toBeInTheDocument();
  });
});

describe('new analysis form', () => {
  const routes = () => ({
    'GET /api/datasets': [dataset(), dataset({ id: 'syn1', name: 'customers_flawed', role: 'synthetic' })],
    'POST /api/datasets/schema-match': schemaMatch,
    'POST /api/analyses': respond(202, summary({ id: 'new1', status: 'pending' })),
    'GET /api/analyses': [],
  });

  it('shows the schema mapping and blocks submission until required fields are set', async () => {
    const user = userEvent.setup();
    const { calls } = mockApi(routes());
    renderPage(<NewAnalysisPage />, '/analyses/new?real=real1&synthetic=syn1');
    expect(await screen.findByRole('combobox', { name: 'Synthetic column for monthly_spend' })).toHaveValue('Monthly_Spend');
    expect(screen.getByText('Category labels differ only by case.')).toBeInTheDocument();
    expect(screen.getByRole('checkbox', { name: /normalise category labels/i })).toBeChecked();

    await user.click(screen.getByRole('button', { name: 'Run analysis' }));
    // Shown next to the field (and the first one again in the toast).
    expect((await screen.findAllByText(/select a target column/i)).length).toBeGreaterThan(0);
    expect(screen.getByLabelText('Target column').closest('div')).toHaveTextContent(/select a target column/i);
    expect(screen.getByLabelText('Subgroup column').closest('div')).toHaveTextContent(/select a subgroup column/i);
    expect(calls.some((c) => c.method === 'POST' && c.path === '/api/analyses')).toBe(false);
  });

  it('submits the edited mapping and configuration', async () => {
    const user = userEvent.setup();
    const { calls } = mockApi(routes());
    renderPage(<NewAnalysisPage />, '/analyses/new?real=real1&synthetic=syn1');
    await screen.findByRole('combobox', { name: 'Synthetic column for age' });
    await user.click(screen.getByRole('checkbox', { name: 'Include monthly_spend' }));
    await user.selectOptions(screen.getByRole('combobox', { name: 'Analyse age as' }), 'categorical');
    await user.selectOptions(screen.getByLabelText('Target column'), 'churn');
    await user.click(screen.getByRole('checkbox', { name: /fairness diagnostics/i }));
    await user.click(screen.getByRole('button', { name: 'Run analysis' }));
    await waitFor(() => expect(calls.some((c) => c.path === '/api/analyses' && c.method === 'POST')).toBe(true));
    const body = calls.find((c) => c.path === '/api/analyses' && c.method === 'POST')!.body as Record<string, unknown>;
    expect(body).toMatchObject({
      real_dataset_id: 'real1', synthetic_dataset_id: 'syn1', column_mapping: { age: 'age', churn: 'churn' },
      column_types: { age: 'categorical' }, target_column: 'churn', subgroup_column: null, normalize_categories: true,
      modules: { statistics: true, coverage: true, ml_utility: true, privacy: true, fairness: false },
    });
  });
});

describe('analysis results pages', () => {
  it('shows an empty state when no analysis exists', async () => {
    mockApi({ 'GET /api/analyses': [] });
    renderPage(<StatisticsPage />, '/statistics');
    expect(await screen.findByText('No analyses yet')).toBeInTheDocument();
  });

  it('renders statistical results with severity labels and feature detail', async () => {
    const user = userEvent.setup();
    mockApi({ 'GET /api/analyses': [summary()], 'GET /api/analyses/an1': detail() });
    renderPage(<StatisticsPage />, '/statistics?analysis=an1');
    expect(await screen.findByText('83.2')).toBeInTheDocument();
    const table = screen.getAllByRole('table')[0];
    const rows = within(table).getAllByRole('row');
    expect(rows[1]).toHaveTextContent('age');
    expect(rows[1]).toHaveTextContent('High');
    expect(rows[2]).toHaveTextContent('Negligible');
    // The table row carries the finding; selecting the feature adds its detail card.
    expect(screen.getAllByText('Region frequencies match closely.')).toHaveLength(1);
    await user.click(within(table).getByRole('button', { name: 'region' }));
    await waitFor(() => expect(screen.getAllByText('Region frequencies match closely.')).toHaveLength(2));
    await user.selectOptions(screen.getByRole('combobox', { name: 'Severity filter' }), 'high');
    expect(within(screen.getAllByRole('table')[0]).queryByRole('button', { name: 'region' })).not.toBeInTheDocument();
  });

  it('explains when a module was skipped instead of showing empty charts', async () => {
    mockApi({ 'GET /api/analyses': [summary()], 'GET /api/analyses/an1': detail() });
    renderPage(<MlUtilityPage />, '/ml-utility?analysis=an1');
    expect(await screen.findByText('Not evaluated in this analysis')).toBeInTheDocument();
    expect(screen.getByText(/no target column was selected/i)).toBeInTheDocument();
  });

  it('shows progress while an analysis runs, then the results', async () => {
    let status: 'running' | 'completed' = 'running';
    mockApi({
      'GET /api/analyses': [summary({ status: 'running' })],
      'GET /api/analyses/an1': () => (status === 'running' ? detail({ status: 'running', progress: 40, stage: 'Coverage analysis', results: null }) : detail()),
      'GET /api/analyses/an1/status': () => summary({ status, progress: status === 'running' ? 60 : 100 }),
    });
    renderPage(<StatisticsPage />, '/statistics?analysis=an1');
    expect(await screen.findByText('Analysis in progress')).toBeInTheDocument();
    expect(screen.getByRole('progressbar')).toHaveAttribute('aria-valuenow', '40');
    status = 'completed';
    expect(await screen.findByText('83.2', {}, { timeout: 4000 })).toBeInTheDocument();
  });

  it('shows a failed analysis with its error', async () => {
    mockApi({ 'GET /api/analyses': [summary({ status: 'failed' })], 'GET /api/analyses/an1': detail({ status: 'failed', error: 'Datasets share no columns.', results: null }) });
    renderPage(<StatisticsPage />, '/statistics?analysis=an1');
    expect(await screen.findByText('This analysis failed')).toBeInTheDocument();
    expect(screen.getByText('Datasets share no columns.')).toBeInTheDocument();
  });
});

describe('insights page', () => {
  it('generates the deterministic summary and disables Gemini without a key', async () => {
    const user = userEvent.setup();
    let generated = false;
    const insights = {
      generated_at: '2026-12-01T10:01:00Z', source: 'deterministic', model: null, fallback_reason: null,
      executive_summary: 'The synthetic data reproduces most features; age is the largest gap.', sections: [], recommendations: [], validation: null,
    };
    const { calls } = mockApi({
      'GET /api/analyses': [summary()], 'GET /api/health': health,
      'GET /api/analyses/an1': () => detail({ insights: generated ? insights as never : null }),
      'POST /api/analyses/an1/insights': () => { generated = true; return insights; },
    });
    renderPage(<InsightsPage />, '/insights?analysis=an1');
    expect(await screen.findByText('No explanation yet')).toBeInTheDocument();
    expect(await screen.findByText(/no gemini api key is configured/i)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /explain with gemini/i })).toBeDisabled();
    expect(screen.getByText('Fix the age distribution')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: /deterministic summary/i }));
    expect(await screen.findByText(/age is the largest gap/)).toBeInTheDocument();
    expect(calls.find((c) => c.method === 'POST')?.body).toEqual({ use_llm: false });
  });

  it('labels a fallback when the AI explanation was unavailable', async () => {
    const insights = {
      generated_at: '2026-12-01T10:01:00Z', source: 'deterministic', model: null, fallback_reason: 'Gemini request timed out.',
      executive_summary: 'Summary.', sections: [], recommendations: [], validation: null,
    };
    mockApi({ 'GET /api/analyses': [summary()], 'GET /api/health': { ...health, gemini_configured: true }, 'GET /api/analyses/an1': detail({ insights: insights as never }) });
    renderPage(<InsightsPage />, '/insights?analysis=an1');
    expect(await screen.findByText(/ai explanation unavailable/i)).toBeInTheDocument();
    expect(screen.getByText('Gemini request timed out.')).toBeInTheDocument();
    expect(screen.getByText('Deterministic summary', { selector: 'span' })).toBeInTheDocument();
  });
});

describe('reports and history', () => {
  it('downloads the PDF report and disables CSVs for modules that did not run', async () => {
    const user = userEvent.setup();
    const download = vi.fn(async () => new Response('%PDF-1.4', { status: 200, headers: { 'Content-Disposition': 'attachment; filename="report.pdf"' } }));
    mockApi({ 'GET /api/analyses': [summary()], 'GET /api/analyses/an1': detail() });
    const routed = globalThis.fetch;
    vi.stubGlobal('fetch', vi.fn((input: RequestInfo | URL, init?: RequestInit) => (String(input).includes('/report') ? download() : routed(input, init))));
    URL.createObjectURL = vi.fn(() => 'blob:report');
    URL.revokeObjectURL = vi.fn();
    renderPage(<ReportsPage />, '/reports?analysis=an1');
    await user.click(await screen.findByRole('button', { name: 'Download PDF' }));
    expect(await screen.findByText('Download started')).toBeInTheDocument();
    expect(download).toHaveBeenCalled();
    const mlRow = screen.getByText('ML utility', { selector: 'p' }).closest('li')!;
    expect(within(mlRow).getByRole('button', { name: 'CSV' })).toBeDisabled();
  });

  it('lists analyses with scores and prevents deleting a running one', async () => {
    mockApi({ 'GET /api/analyses': [summary(), summary({ id: 'an2', name: 'Running one', status: 'running', progress: 30, stage: 'Statistics' })] });
    renderPage(<AnalysesPage />, '/analyses');
    expect(await screen.findByText('Flawed vs real')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Delete Running one' })).toBeDisabled();
    expect(screen.getByRole('button', { name: 'Delete Flawed vs real' })).toBeEnabled();
    expect(screen.getAllByText('High risk')).toHaveLength(2);
  });
});
