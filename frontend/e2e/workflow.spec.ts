import { expect, test, type Page } from '@playwright/test';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const samples = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..', 'sample_data');
const sample = (name: string) => path.join(samples, name);

async function nav(page: Page, name: RegExp) {
  await page.getByRole('navigation', { name: 'Main' }).getByRole('link', { name }).click();
}

async function upload(page: Page, role: 'real' | 'synthetic', file: string) {
  await page.getByTestId(`file-input-${role}`).setInputFiles(sample(file));
  await expect(page.getByTestId(`selected-${role}`)).toContainText(file);
  const card = page.locator('section').filter({ has: page.getByTestId(`file-input-${role}`) });
  await card.getByRole('button', { name: 'Upload' }).click();
  await expect(page.getByText(role === 'real' ? 'Real dataset uploaded' : 'Synthetic dataset uploaded')).toBeVisible();
}

test.describe.configure({ mode: 'serial' });

test('rejects an invalid CSV with a clear server-side message', async ({ page }) => {
  await page.goto('/datasets');
  await page.getByTestId('file-input-real').setInputFiles({ name: 'bad.csv', mimeType: 'text/csv', buffer: Buffer.from('a,a\n1,2\n') });
  const card = page.locator('section').filter({ has: page.getByTestId('file-input-real') });
  await card.getByRole('button', { name: 'Upload' }).click();
  await expect(card.getByRole('alert')).toContainText('duplicate column names');
});

test('upload, configure, analyse, explore, explain and download the report', async ({ page }) => {
  // Definition of done: no console errors or uncaught exceptions anywhere in the workflow.
  const consoleErrors: string[] = [];
  page.on('console', (msg) => { if (msg.type() === 'error') consoleErrors.push(msg.text()); });
  page.on('pageerror', (err) => consoleErrors.push(err.message));
  await page.goto('/');
  await expect(page.getByText('Welcome to Chasm')).toBeVisible();
  await expect(page.getByText(/API v\d/)).toBeVisible();

  // 1. Upload a real and a synthetic dataset.
  await nav(page, /datasets/i);
  await upload(page, 'real', 'customers_real.csv');
  await upload(page, 'synthetic', 'customers_synthetic_flawed.csv');
  await expect(page.getByRole('link', { name: 'Profile customers_real' })).toBeVisible();

  // 2. Profile the real dataset.
  await page.getByRole('link', { name: 'Profile customers_real' }).click();
  await expect(page.getByRole('heading', { level: 1, name: /profiling/i })).toBeVisible();
  await expect(page.getByRole('cell', { name: 'monthly_spend' }).first()).toBeVisible();

  // 3. Configure the analysis, including the renamed column the schema matcher should map.
  await nav(page, /analyses/i);
  await page.getByRole('link', { name: 'New analysis' }).first().click();
  await page.getByLabel('Real dataset', { exact: true }).selectOption({ index: 1 });
  await page.getByLabel('Synthetic dataset', { exact: true }).selectOption({ index: 1 });
  await expect(page.getByLabel('Synthetic column for monthly_spend')).toHaveValue('Monthly_Spend');
  await page.getByLabel('Target column').selectOption('churn');
  await page.getByLabel('Subgroup column').selectOption('gender');
  await page.getByLabel('Analysis name (optional)').fill('E2E flawed vs real');
  await page.getByRole('button', { name: 'Run analysis' }).click();

  // 4. Wait for the background job to finish (the list polls).
  await expect(page).toHaveURL(/\/analyses\?highlight=/);
  const row = page.getByRole('row').filter({ hasText: 'E2E flawed vs real' });
  await expect(row.getByRole('link', { name: 'Results' })).toBeVisible({ timeout: 150_000 });
  await row.getByRole('link', { name: 'Results' }).click();

  // 5. Results open on the readiness verdicts: one card per use, each with a verdict and its checks.
  await expect(page.getByRole('heading', { level: 1, name: 'Readiness' })).toBeVisible();
  await expect(page.getByText('Fitness for purpose')).toBeVisible();
  for (const use of ['Train ML models', 'Analytics & reporting', 'Software testing & QA', 'Share externally']) {
    await expect(page.getByRole('heading', { level: 3, name: use })).toBeVisible();
  }
  const mlCard = page.getByRole('region', { name: 'Train ML models' });
  await expect(mlCard.getByText('Model performance retained (TSTR vs TRTR)')).toBeVisible();
  await expect(page.getByRole('heading', { name: 'Fix first' })).toBeVisible();

  // Every results page renders computed results; the results strip switches between them.
  await page.getByRole('navigation', { name: 'Result views' }).getByRole('link', { name: 'Statistics' }).click();
  await expect(page.getByRole('heading', { level: 1, name: 'Statistical comparison' })).toBeVisible();
  await expect(page.getByText('Fidelity score')).toBeVisible();
  await expect(page.getByRole('button', { name: 'age', exact: true })).toBeVisible();
  await page.getByRole('tab', { name: 'Relationships' }).click();
  await expect(page.getByText('Numerical correlations (Pearson)')).toBeVisible();

  await nav(page, /coverage/i);
  await expect(page.getByText('All coverage gaps')).toBeVisible();
  await expect(page.getByRole('cell', { name: /region = 'islands'/i }).first()).toBeVisible();

  await nav(page, /ml utility/i);
  await expect(page.getByText('Model comparison')).toBeVisible();
  await expect(page.getByText(/Target: churn/)).toBeVisible();

  await nav(page, /privacy/i);
  await expect(page.getByText('Distance to closest record (DCR)')).toBeVisible();
  await expect(page.getByText('These are empirical risk indicators, not guarantees')).toBeVisible();

  await nav(page, /fairness/i);
  await expect(page.getByText('Representation by group')).toBeVisible();

  // 6. Explanation: no Gemini key in this environment, so the deterministic summary is used.
  await nav(page, /insights/i);
  await expect(page.getByRole('button', { name: /explain with gemini/i })).toBeDisabled();
  await page.getByRole('button', { name: /deterministic summary/i }).click();
  await expect(page.getByText('Executive summary')).toBeVisible();

  // 7. Reports: a real PDF and CSV come back from the API.
  await nav(page, /reports/i);
  const [pdf] = await Promise.all([page.waitForEvent('download'), page.getByRole('button', { name: 'Download PDF' }).click()]);
  const pdfBytes = readFileSync(await pdf.path());
  expect(pdfBytes.subarray(0, 4).toString()).toBe('%PDF');
  expect(pdfBytes.length).toBeGreaterThan(20_000);
  expect(pdf.suggestedFilename()).toMatch(/\.pdf$/);

  const featureRow = page.getByRole('listitem').filter({ hasText: 'Feature comparison' });
  const [csv] = await Promise.all([page.waitForEvent('download'), featureRow.getByRole('button', { name: 'CSV' }).click()]);
  const csvText = readFileSync(await csv.path(), 'utf-8');
  expect(csvText.split('\n')[0]).toContain('column');
  expect(csvText).toContain('monthly_spend');

  // 8. The dashboard now summarises the analysis.
  await nav(page, /dashboard/i);
  await expect(page.getByText('Compare recent analyses')).toBeVisible();
  await expect(page.getByRole('link', { name: 'E2E flawed vs real' }).first()).toBeVisible();
  expect(consoleErrors).toEqual([]);
});

test('generate synthetic data, iterate on a version and compare', async ({ page, request }) => {
  const health = await (await request.get('/api/health')).json() as { sdv_available: boolean };
  test.skip(!health.sdv_available, 'SDV is not installed: pip install -r backend/requirements-generation.txt to run this test.');
  test.setTimeout(400_000);
  await page.goto('/generator');
  await expect(page.getByRole('heading', { level: 1, name: 'Synthetic data generator' })).toBeVisible();
  await page.getByLabel('Real dataset', { exact: true }).selectOption({ index: 0 });
  await page.getByLabel('Generator', { exact: true }).selectOption('gaussian_copula');
  await page.getByLabel('Rows to generate').fill('1500');
  await page.getByLabel('Target column (evaluation)').selectOption('churn');
  await page.getByRole('button', { name: 'Generate', exact: true }).click();
  await expect(page.getByText('Generation v1 started')).toBeVisible();

  // v1 trains, samples and is auto-evaluated against its isolated holdout.
  const v1 = page.getByRole('row').filter({ hasText: 'v1' });
  await expect(v1.getByRole('link', { name: 'Evaluation' })).toBeVisible({ timeout: 180_000 });
  await expect(v1.getByRole('button', { name: 'Suggest' })).toBeVisible({ timeout: 180_000 });

  // Suggestions come from v1's evaluation; using one prefills a new version on the same split.
  await v1.getByRole('button', { name: 'Suggest' }).click();
  const suggestions = page.locator('section').filter({ hasText: 'Suggestions for v1' });
  await expect(suggestions).toBeVisible();
  const useOne = suggestions.getByRole('button', { name: 'Use for next version' }).first();
  if (await useOne.count()) await useOne.click();
  else await v1.getByRole('button', { name: 'New version' }).click();
  await expect(page.getByText(/New version of v1/)).toBeVisible();
  await page.getByRole('button', { name: 'Generate v2' }).click();
  await expect(page.getByText('Generation v2 started')).toBeVisible();

  const v2 = page.getByRole('row').filter({ hasText: 'v2' });
  await expect(v2.getByRole('button', { name: 'Compare' })).toBeVisible({ timeout: 240_000 });
  await v2.getByRole('button', { name: 'Compare' }).click();
  const comparison = page.locator('section').filter({ hasText: 'Version 2 vs version 1' });
  await expect(comparison).toBeVisible();
  await expect(comparison.getByRole('cell', { name: /fidelity/i }).first()).toBeVisible();

  // The generated output is a real, profilable dataset.
  await v2.getByRole('link', { name: 'Output' }).click();
  await expect(page.getByRole('heading', { level: 1, name: 'Dataset profiling' })).toBeVisible();
});
