import { expect, test, type APIRequestContext } from '@playwright/test';
import { mkdirSync } from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

/**
 * Captures documentation screenshots of every page from a real run on the bundled sample data.
 * Opt-in (not part of the regular e2e suite): CHASM_SCREENSHOTS=1 npx playwright test screenshots
 */
test.skip(!process.env.CHASM_SCREENSHOTS, 'Set CHASM_SCREENSHOTS=1 to capture documentation screenshots.');

const outDir = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..', '..', 'docs', 'screenshots');

async function runAnalysis(request: APIRequestContext, body: Record<string, unknown>) {
  const created = await (await request.post('/api/analyses', { data: body })).json();
  await expect.poll(async () => (await (await request.get(`/api/analyses/${created.id}/status`)).json()).status, { timeout: 150_000 })
    .toBe('completed');
  return created.id as string;
}

test('capture every page', async ({ page, request }) => {
  test.setTimeout(420_000);
  mkdirSync(outDir, { recursive: true });
  const datasets = await (await request.post('/api/datasets/samples')).json() as { id: string; name: string; role: string }[];
  const real = datasets.find((d) => d.role === 'real')!;
  const good = datasets.find((d) => d.name.includes('faithful'))!;
  const flawed = datasets.find((d) => d.name.includes('flawed'))!;
  const config = { target_column: 'churn', subgroup_column: 'gender', normalize_categories: true, models: ['linear', 'random_forest', 'xgboost'] };
  const goodId = await runAnalysis(request, { ...config, name: 'Sample · good synthetic', real_dataset_id: real.id, synthetic_dataset_id: good.id });
  const flawedId = await runAnalysis(request, { ...config, name: 'Sample · flawed synthetic', real_dataset_id: real.id, synthetic_dataset_id: flawed.id });
  await request.post(`/api/analyses/${flawedId}/insights`, { data: { use_llm: false } });

  await page.setViewportSize({ width: 1440, height: 1000 });
  const pages: [string, string][] = [
    ['dashboard', '/'], ['datasets', '/datasets'], ['profiling', `/profiling?dataset=${real.id}`], ['analyses', '/analyses'],
    ['new-analysis', `/analyses/new?real=${real.id}&synthetic=${flawed.id}`], ['readiness', `/readiness?analysis=${flawedId}`],
    ['readiness-good', `/readiness?analysis=${goodId}`], ['statistics', `/statistics?analysis=${flawedId}`],
    ['coverage', `/coverage?analysis=${flawedId}`], ['ml-utility', `/ml-utility?analysis=${flawedId}`], ['privacy', `/privacy?analysis=${flawedId}`],
    ['fairness', `/fairness?analysis=${flawedId}`], ['insights', `/insights?analysis=${flawedId}`], ['generator', '/generator'],
    ['reports', `/reports?analysis=${flawedId}`], ['settings', '/settings'],
  ];
  // Responsive check: a phone-sized viewport for a few representative pages.
  await page.setViewportSize({ width: 390, height: 844 });
  for (const [name, url] of [['dashboard', '/'], ['readiness', `/readiness?analysis=${flawedId}`], ['new-analysis', pages[4][1]]] as const) {
    await page.goto(url);
    await page.waitForLoadState('networkidle');
    await page.waitForTimeout(400);
    await page.screenshot({ path: path.join(outDir, `mobile-${name}.png`), fullPage: false });
  }
  await page.setViewportSize({ width: 1440, height: 1000 });

  for (const theme of ['light', 'dark'] as const) {
    await page.goto('/');
    await page.evaluate((t) => localStorage.setItem('chasm.theme', t), theme);
    for (const [name, url] of pages) {
      await page.goto(url);
      await page.waitForLoadState('networkidle');
      await expect(page.getByRole('status')).toHaveCount(0, { timeout: 30_000 }).catch(() => undefined);
      await page.waitForTimeout(400);
      await page.screenshot({ path: path.join(outDir, `${name}${theme === 'dark' ? '-dark' : ''}.png`), fullPage: true });
    }
  }
});
