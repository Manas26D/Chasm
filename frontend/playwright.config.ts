import { defineConfig, devices } from '@playwright/test';
import { existsSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

/**
 * End-to-end tests run the real backend (isolated, throw-away data directory) and the production
 * build of the frontend served by `vite preview`, which proxies /api to that backend.
 */
const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const apiPort = Number(process.env.CHASM_E2E_API_PORT ?? 8765);
const webPort = Number(process.env.CHASM_E2E_WEB_PORT ?? 4179);
const python = process.env.CHASM_PYTHON
  ?? [path.join(repoRoot, '.venv', 'Scripts', 'python.exe'), path.join(repoRoot, '.venv', 'bin', 'python')].find(existsSync)
  ?? 'python';
// A fresh data directory per run; the web servers are launched from the main process.
const dataDir = process.env.CHASM_E2E_DATA_DIR ?? mkdtempSync(path.join(tmpdir(), 'chasm-e2e-'));
process.env.CHASM_E2E_DATA_DIR = dataDir; // workers re-evaluate this file; reuse the same directory

export default defineConfig({
  testDir: './e2e',
  timeout: 180_000,
  expect: { timeout: 15_000 },
  fullyParallel: false,
  workers: 1,
  retries: 0,
  reporter: [['list'], ['html', { open: 'never' }]],
  use: {
    baseURL: `http://127.0.0.1:${webPort}`,
    trace: 'retain-on-failure',
    screenshot: 'only-on-failure',
    acceptDownloads: true,
  },
  projects: [{ name: 'chromium', use: { ...devices['Desktop Chrome'] } }],
  webServer: [
    {
      command: `"${python}" -m uvicorn app.main:app --host 127.0.0.1 --port ${apiPort}`,
      cwd: path.join(repoRoot, 'backend'),
      url: `http://127.0.0.1:${apiPort}/api/health`,
      env: { CHASM_DATA_DIR: dataDir, CHASM_GEMINI_API_KEY: '', CHASM_LOG_LEVEL: 'WARNING', PYTHONIOENCODING: 'utf-8' },
      reuseExistingServer: false,
      timeout: 120_000,
    },
    {
      command: `npm run build && npx vite preview --host 127.0.0.1 --port ${webPort} --strictPort`,
      url: `http://127.0.0.1:${webPort}`,
      env: { CHASM_API_URL: `http://127.0.0.1:${apiPort}` },
      reuseExistingServer: false,
      timeout: 180_000,
    },
  ],
});
