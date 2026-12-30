/**
 * Renders every results page, and every tab on it, with real backend output for edge-case analyses
 * (regression, multiclass, skipped and degenerate modules, a failed analysis, an exact copy, a holdout
 * with membership inference). Regenerate the fixtures with `python scripts/make_frontend_fixtures.py`.
 */
import { act, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import type { ComponentType } from 'react';
import { describe, expect, it } from 'vitest';
import { ErrorBoundary } from '../components/ErrorBoundary';
import { CoveragePage } from '../pages/CoveragePage';
import { FairnessPage } from '../pages/FairnessPage';
import { InsightsPage } from '../pages/InsightsPage';
import { MlUtilityPage } from '../pages/MlUtilityPage';
import { PrivacyPage } from '../pages/PrivacyPage';
import { ReadinessPage } from '../pages/ReadinessPage';
import { ReportsPage } from '../pages/ReportsPage';
import { StatisticsPage } from '../pages/StatisticsPage';
import type { AnalysisDetail, Readiness } from '../api/types';
import cases from './generated/analyses.json';
import { health, mockApi, renderPage } from './utils';

const PAGES: [string, ComponentType, string][] = [
  ['readiness', ReadinessPage, '/readiness'],
  ['statistics', StatisticsPage, '/statistics'],
  ['coverage', CoveragePage, '/coverage'],
  ['ml utility', MlUtilityPage, '/ml-utility'],
  ['privacy', PrivacyPage, '/privacy'],
  ['fairness', FairnessPage, '/fairness'],
  ['insights', InsightsPage, '/insights'],
  ['reports', ReportsPage, '/reports'],
];

// Text that only appears when a value was rendered without being formatted or checked.
const BROKEN = /\bNaN\b|\bundefined\b|\[object Object\]|\bInfinity\b|\bnull\b/;

function expectCleanRender() {
  expect(screen.queryByText('This page could not be displayed')).not.toBeInTheDocument();
  // Check text nodes one by one: body.textContent joins adjacent cells ("undefinednumerical"), which
  // would hide a broken value from the word-boundary pattern.
  const walker = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  const broken: string[] = [];
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    if (BROKEN.test(node.textContent ?? '')) broken.push(`"${node.textContent}" in <${node.parentElement?.tagName.toLowerCase()}>`);
  }
  // Attribute values can carry the same defects (aria-label, title, chart labels).
  for (const element of document.body.querySelectorAll('[aria-label], [title]')) {
    for (const name of ['aria-label', 'title']) {
      const value = element.getAttribute(name);
      if (value && BROKEN.test(value)) broken.push(`${name}="${value}"`);
    }
  }
  expect(broken).toEqual([]);
}

describe.each(cases as { case: string; detail: AnalysisDetail; readiness?: Readiness }[])('backend fixture: $case', ({ detail, readiness }) => {
  it.each(PAGES)('renders the %s page and all of its tabs', async (_label, Page, path) => {
    const summary = Object.fromEntries(Object.entries(detail).filter(([key]) => !['results', 'config', 'insights'].includes(key)));
    const { calls } = mockApi({
      'GET /api/analyses': [summary],
      [`GET /api/analyses/${detail.id}`]: detail,
      [`GET /api/analyses/${detail.id}/status`]: summary,
      [`GET /api/analyses/${detail.id}/insights`]: detail.insights ?? { sections: [], recommendations: [] },
      ...(readiness ? { [`GET /api/analyses/${detail.id}/readiness`]: readiness } : {}),
      'GET /api/health': health,
    });
    const user = userEvent.setup();
    renderPage(<ErrorBoundary resetKey={path}><Page /></ErrorBoundary>, `${path}?analysis=${detail.id}`);
    // The detail request is issued while its spinner shows, so "requested and no spinner" means settled.
    await waitFor(() => {
      expect(calls.some((c) => c.path === `/api/analyses/${detail.id}`)).toBe(true);
      expect(screen.queryByRole('status')).not.toBeInTheDocument();
    });
    expect(screen.getByRole('combobox', { name: 'Analysis' })).toHaveValue(detail.id);
    expectCleanRender();
    if (detail.status === 'failed') {
      expect(screen.getByText(detail.error!)).toBeInTheDocument();
      return;
    }
    if (path === '/readiness') {
      // Every use case is shown with its verdict, and every check with its value.
      expect(readiness).toBeDefined();
      expect(screen.getByText(readiness!.headline, { selector: 'h2' })).toBeInTheDocument();
      for (const useCase of readiness!.use_cases) {
        expect(screen.getByRole('heading', { name: useCase.title })).toBeInTheDocument();
        for (const criterion of useCase.criteria) expect(screen.getAllByText(criterion.label).length).toBeGreaterThan(0);
      }
    }
    const features = detail.results?.statistics?.features ?? [];
    if (path === '/statistics' && features.length) {
      expect(screen.getAllByText(features[0].column).length).toBeGreaterThan(0);
    }
    // Visit every tab of every tab list, in order, checking each view.
    for (const list of screen.queryAllByRole('tablist')) {
      for (const tab of within(list).getAllByRole('tab')) {
        await act(async () => user.click(tab));
        expectCleanRender();
      }
    }
  });
});
