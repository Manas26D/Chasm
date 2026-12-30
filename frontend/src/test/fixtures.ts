import type { AnalysisDetail, AnalysisResults, AnalysisSummary, SchemaMatch, StatisticsResult } from '../api/types';

export function summary(overrides: Partial<AnalysisSummary> = {}): AnalysisSummary {
  return {
    id: 'an1', name: 'Flawed vs real', real_dataset_id: 'real1', synthetic_dataset_id: 'syn1', holdout_dataset_id: null,
    status: 'completed', progress: 100, stage: 'Completed', error: null, fidelity_score: 81.2, coverage_score: 77.5,
    utility_score: 74.9, privacy_risk: 'high', gap_count: 6, created_at: '2026-12-01T10:00:00Z',
    started_at: '2026-12-01T10:00:01Z', completed_at: '2026-12-01T10:00:09Z', ...overrides,
  };
}

export const statistics: StatisticsResult = {
  features: [
    {
      column: 'age', kind: 'numerical', severity: 'high', similarity: 0.71, effect_size: 0.29, missing_rate_real: 0,
      missing_rate_synthetic: 0, explanation: 'Synthetic ages are shifted towards younger customers.', warnings: [],
      metrics: { ks_statistic: 0.29, ks_pvalue: 0.0001, jsd: 0.12, wasserstein: 6.1, mean_real: 44.2, mean_synthetic: 38.9 },
      distribution: { type: 'histogram', bins: [{ start: 18, end: 30, real: 0.3, synthetic: 0.45 }, { start: 30, end: 60, real: 0.7, synthetic: 0.55 }] },
      box: null,
    },
    {
      column: 'region', kind: 'categorical', severity: 'none', similarity: 0.98, effect_size: 0.02, missing_rate_real: 0,
      missing_rate_synthetic: 0, explanation: 'Region frequencies match closely.', warnings: [],
      metrics: { tvd: 0.02, jsd: 0.001, chi2_statistic: 3.2, chi2_pvalue: 0.36, missing_categories: [], new_categories: [] },
      distribution: { type: 'categorical', categories: [{ category: 'North', real: 0.5, synthetic: 0.49 }] },
      box: null,
    },
  ],
  correlation: null,
  association: null,
  missingness: { per_column: [], patterns: [], pattern_tvd: 0, has_missing_values: false },
  marginal_similarity: 0.845, relationship_similarity: 0.8, fidelity_score: 83.15,
  severity_counts: { none: 1, low: 0, medium: 0, high: 1, unknown: 0 }, n_gaps: 1,
  methodology: { severity_metric: 'KS statistic / TVD' }, warnings: [],
};

export function results(overrides: Partial<AnalysisResults> = {}): AnalysisResults {
  return {
    overview: {
      datasets: { real: 'customers', synthetic: 'customers_flawed', holdout: null }, real_rows: 4000, synthetic_rows: 3332, holdout_rows: null,
      n_columns_analysed: 2, kinds: { age: 'numerical', region: 'categorical' }, column_mapping: { age: 'age', region: 'region' }, target: null, subgroup: null,
    },
    schema: { warnings: [], unmapped_real_columns: [] },
    statistics,
    module_status: {
      statistics: { status: 'completed', duration_seconds: 0.4 },
      ml_utility: { status: 'skipped', reason: 'No target column was selected.' },
    },
    recommendations: [{ id: 'r1', module: 'statistics', severity: 'high', title: 'Fix the age distribution', evidence: 'KS 0.29 on age.', action: 'Retrain with more epochs.' }],
    scores: { fidelity: 83.15, coverage: null, utility: null, privacy_risk: null, statistical_gaps: 1, coverage_gaps: null },
    duration_seconds: 1.2,
    ...overrides,
  };
}

export function detail(overrides: Partial<AnalysisDetail> = {}): AnalysisDetail {
  return {
    ...summary(),
    config: { real_dataset_id: 'real1', synthetic_dataset_id: 'syn1' },
    results: results(),
    insights: null,
    ...overrides,
  };
}

export const schemaMatch: SchemaMatch = {
  columns: [
    { real_column: 'age', real_kind: 'numerical', synthetic_column: 'age', synthetic_kind: 'numerical', match_method: 'exact', confidence: 1, compatible: true, include_by_default: true, category_differences: null, notes: [] },
    { real_column: 'churn', real_kind: 'categorical', synthetic_column: 'churn', synthetic_kind: 'categorical', match_method: 'exact', confidence: 1, compatible: true, include_by_default: true, category_differences: null, notes: [] },
    { real_column: 'monthly_spend', real_kind: 'numerical', synthetic_column: 'Monthly_Spend', synthetic_kind: 'numerical', match_method: 'normalized', confidence: 0.95, compatible: true, include_by_default: true, category_differences: null, notes: ['Matched by normalised name.'] },
  ],
  extra_synthetic_columns: [],
  issues: [{ type: 'category_representation', severity: 'medium', column: 'gender', message: 'Category labels differ only by case.' }],
  n_matched: 3, n_real_columns: 3, n_synthetic_columns: 3,
  suggested_mapping: { age: 'age', churn: 'churn', monthly_spend: 'Monthly_Spend' },
};
