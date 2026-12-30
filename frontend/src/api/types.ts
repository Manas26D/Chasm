/**
 * TypeScript mirror of the Chasm API contract (backend/app/schemas and service result shapes).
 * Metric values are `number | null`: null means the metric is undefined for this data and is
 * rendered as "—", never as zero.
 */

export type Num = number | null;
export type Severity = 'none' | 'low' | 'medium' | 'high' | 'unknown';
export type RiskLevel = 'low' | 'medium' | 'high';
export type DatasetRole = 'real' | 'synthetic';
export type ColumnKind = 'numerical' | 'categorical' | 'datetime' | 'identifier' | 'constant' | 'empty';
export type JobStatus = 'pending' | 'running' | 'completed' | 'failed';
export type ModelKey = 'linear' | 'random_forest' | 'xgboost' | 'lightgbm';
export type ModuleKey = 'statistics' | 'coverage' | 'ml_utility' | 'privacy' | 'fairness';

export interface ApiErrorBody {
  error: { code: string; message: string; details: Record<string, unknown> };
}

// ---------------------------------------------------------------- datasets
export interface Dataset {
  id: string;
  name: string;
  original_filename: string;
  role: DatasetRole;
  source: 'upload' | 'sample' | 'generated' | 'split' | string;
  n_rows: number;
  n_columns: number;
  size_bytes: number;
  description: string;
  parent_dataset_id: string | null;
  created_at: string;
}

export interface UploadResponse {
  dataset: Dataset;
  warnings: string[];
}

export interface HistogramBin {
  start: Num;
  end: Num;
  count: number;
}

export interface ColumnProfile {
  name: string;
  kind: ColumnKind;
  dtype: string;
  n_missing: number;
  missing_pct: Num;
  n_unique: number;
  numeric: {
    mean: Num; median: Num; std: Num; min: Num; max: Num; q1: Num; q3: Num; skewness: Num;
    n_zeros: number; n_outliers: number; outlier_pct: Num; outlier_bounds: [Num, Num]; histogram: HistogramBin[];
  } | null;
  categorical: {
    n_categories: number;
    top_categories: { value: string; count: number; pct: Num }[];
    other_count: number;
  } | null;
  warnings: string[];
}

export interface ClassBalance {
  column: string;
  n_classes: number;
  majority_class: string;
  minority_class: string;
  minority_pct: Num;
  imbalance_ratio: Num;
  is_imbalanced: boolean;
  classes: { value: string; count: number; pct: Num }[];
}

export interface DatasetProfile {
  n_rows: number;
  n_columns: number;
  n_duplicate_rows: number;
  duplicate_pct: Num;
  missing_cells: number;
  missing_pct: Num;
  memory_bytes: number;
  kind_counts: Partial<Record<ColumnKind, number>>;
  columns: ColumnProfile[];
  class_balance: ClassBalance[];
  warnings: string[];
}

export interface DatasetPreview {
  columns: string[];
  rows: (string | number | boolean | null)[][];
  total_rows: number;
}

export interface SchemaColumn {
  real_column: string;
  real_kind: ColumnKind;
  synthetic_column: string | null;
  synthetic_kind: ColumnKind | null;
  match_method: 'exact' | 'normalized' | 'fuzzy' | null;
  confidence: Num;
  compatible: boolean;
  include_by_default: boolean;
  category_differences: {
    missing_in_synthetic: string[];
    n_missing_in_synthetic: number;
    unseen_in_synthetic: string[];
    n_unseen_in_synthetic: number;
    case_or_whitespace_variants: { real: string; synthetic: string }[];
  } | null;
  notes: string[];
}

export interface SchemaIssue {
  type: string;
  severity: 'low' | 'medium' | 'high';
  column: string;
  message: string;
}

export interface SchemaMatch {
  columns: SchemaColumn[];
  extra_synthetic_columns: { name: string; kind: ColumnKind }[];
  issues: SchemaIssue[];
  n_matched: number;
  n_real_columns: number;
  n_synthetic_columns: number;
  suggested_mapping: Record<string, string>;
}

export interface DeleteResponse {
  deleted_dataset_ids: string[];
  deleted_analysis_ids: string[];
  deleted_generation_job_ids: string[];
}

// ---------------------------------------------------------------- analyses
export interface AnalysisConfig {
  name?: string | null;
  real_dataset_id: string;
  synthetic_dataset_id: string;
  holdout_dataset_id?: string | null;
  column_mapping?: Record<string, string> | null;
  excluded_columns?: string[];
  column_types?: Record<string, 'numerical' | 'categorical'>;
  normalize_categories?: boolean;
  target_column?: string | null;
  task_type?: 'auto' | 'classification' | 'regression';
  positive_class?: string | null;
  models?: ModelKey[];
  test_size?: number;
  random_state?: number;
  subgroup_column?: string | null;
  modules?: Record<ModuleKey, boolean>;
  run_membership_inference?: boolean;
  compute_shap?: boolean;
}

export interface AnalysisSummary {
  id: string;
  name: string;
  real_dataset_id: string;
  synthetic_dataset_id: string;
  holdout_dataset_id: string | null;
  status: JobStatus;
  progress: number;
  stage: string;
  error: string | null;
  fidelity_score: Num;
  coverage_score: Num;
  utility_score: Num;
  privacy_risk: RiskLevel | null;
  gap_count: number | null;
  created_at: string;
  started_at: string | null;
  completed_at: string | null;
}

export interface AnalysisDetail extends AnalysisSummary {
  config: AnalysisConfig;
  results: AnalysisResults | null;
  insights: Insights | null;
}

export interface ModuleStatus {
  status: 'completed' | 'failed' | 'skipped';
  error?: string;
  reason?: string;
  duration_seconds?: number;
}

export interface AnalysisResults {
  overview: {
    datasets: { real: string; synthetic: string; holdout: string | null };
    real_rows: number;
    synthetic_rows: number;
    holdout_rows: number | null;
    n_columns_analysed: number;
    kinds: Record<string, ColumnKind>;
    column_mapping: Record<string, string>;
    target: string | null;
    subgroup: string | null;
  };
  schema: { warnings: string[]; unmapped_real_columns: string[] };
  statistics?: StatisticsResult | null;
  coverage?: CoverageResult | null;
  ml_utility?: MlResult | null;
  privacy?: PrivacyResult | null;
  fairness?: FairnessResult | null;
  module_status: Partial<Record<ModuleKey, ModuleStatus>>;
  recommendations: Recommendation[];
  scores: {
    fidelity: Num; coverage: Num; utility: Num; privacy_risk: RiskLevel | null;
    statistical_gaps: number | null; coverage_gaps: number | null;
  };
  duration_seconds: number;
}

export interface Recommendation {
  id: string;
  module: string;
  severity: 'high' | 'medium' | 'low' | 'info';
  title: string;
  evidence: string;
  action: string;
}

// ---------------------------------------------------------------- statistics
export interface DistributionBin {
  start: Num;
  end: Num;
  real: Num;
  synthetic: Num;
  out_of_range?: boolean;
}

export interface BoxStats {
  min: Num; q1: Num; median: Num; q3: Num; max: Num; whisker_low: Num; whisker_high: Num;
}

export interface FeatureComparison {
  column: string;
  kind: ColumnKind;
  severity: Severity;
  similarity: Num;
  effect_size: Num;
  missing_rate_real: Num;
  missing_rate_synthetic: Num;
  explanation: string;
  warnings: string[];
  metrics: Record<string, Num | string | { category: string; real_pct?: Num; synthetic_pct?: Num }[] | number>;
  distribution:
    | { type: 'histogram'; bins: DistributionBin[] }
    | { type: 'categorical'; categories: { category: string; real: Num; synthetic: Num }[] }
    | null;
  box: { real: BoxStats; synthetic: BoxStats } | null;
}

export interface MatrixComparison {
  method: string;
  columns: string[];
  real: Num[][];
  synthetic: Num[][];
  difference: Num[][];
  mean_abs_difference: Num;
  max_abs_difference: Num;
  mean_abs_difference_meaningful?: Num;
  top_pairs: { a: string; b: string; real: Num; synthetic: Num; difference: Num }[];
  warnings: string[];
}

export interface StatisticsResult {
  features: FeatureComparison[];
  correlation: MatrixComparison | null;
  association: MatrixComparison | null;
  missingness: {
    per_column: { column: string; real_rate: Num; synthetic_rate: Num; difference: Num }[];
    patterns: { pattern: string; real_rate: Num; synthetic_rate: Num }[];
    pattern_tvd: Num;
    has_missing_values: boolean;
  };
  marginal_similarity: Num;
  relationship_similarity: Num;
  fidelity_score: Num;
  severity_counts: Record<Severity, number>;
  n_gaps: number;
  methodology: Record<string, string | Record<string, string>>;
  warnings: string[];
}

// ---------------------------------------------------------------- coverage
export interface CoverageGap {
  id: string;
  type: 'category' | 'numeric_range' | 'tail' | 'minority_class' | 'combination' | 'cluster' | 'rare_cluster';
  direction: 'under' | 'over';
  features: string[];
  description: string;
  real_count: number;
  real_pct: Num;
  synthetic_pct: Num;
  ratio: Num;
  severity: 'low' | 'medium' | 'high';
  impact: string;
  values?: string[];
}

export interface CoverageResult {
  gaps: CoverageGap[];
  n_gaps: number;
  severity_counts: Record<'high' | 'medium' | 'low', number>;
  category_summary: {
    column: string; n_categories: number; n_covered: number; coverage_pct: Num; weighted_coverage_pct: Num;
    overlap: Num;
  }[];
  numeric_summary: {
    column: string; real_min: Num; real_max: Num; synthetic_min: Num; synthetic_max: Num;
    range_coverage_pct: Num; real_within_synthetic_range_pct: Num; segment_overlap: Num;
  }[];
  minority_class: {
    target: string; minority_class: string; minority_ratio: Num;
    classes: { class: string; real_pct: Num; synthetic_pct: Num; ratio: Num; severity: Severity }[];
  } | null;
  combinations: {
    features_considered: string[]; n_supported_combinations: number; n_covered_combinations: number;
    combination_coverage_pct: Num; mean_pairwise_overlap: Num; n_gaps_total: number;
  };
  clusters: {
    k: number; silhouette: Num; overlap: Num;
    clusters: { cluster: number; real_pct: Num; synthetic_pct: Num; ratio: Num; size: number; description: string }[];
  } | null;
  density: {
    eps: Num; min_samples: number; n_clusters: number; real_noise_pct: Num; synthetic_outside_density_pct: Num;
    rare_pockets: { cluster: number; real_pct: Num; synthetic_pct: Num; size: number; description: string }[];
    note: string; sample_size: number;
  } | null;
  anomalies: {
    isolation_forest: { real_holdout_rate_pct: Num; synthetic_rate_pct: Num; expected_rate_pct: number };
    local_outlier_factor: { real_holdout_rate_pct: Num; synthetic_rate_pct: Num };
    rare_real_uncovered_pct: Num;
    interpretation: string[];
    note: string;
  } | null;
  coverage_score: Num;
  score_components: Record<string, Num>;
  methodology: Record<string, string>;
  warnings: string[];
}

// ---------------------------------------------------------------- ML utility
export interface ExperimentResult {
  status: 'completed' | 'skipped';
  reason?: string;
  label: string;
  n_train: number;
  n_test: number;
  warnings: string[];
  train_score?: { metric: string; value: Num };
  metrics?: {
    accuracy?: Num; balanced_accuracy?: Num; precision_macro?: Num; recall_macro?: Num; f1_macro?: Num;
    f1_weighted?: Num; roc_auc?: Num; precision?: Num; recall?: Num; f1?: Num; positive_class?: string;
    confusion_matrix?: { labels: string[]; matrix: number[][]; truncated: boolean };
    roc_curve?: { fpr: Num; tpr: Num }[] | null;
    mae?: Num; rmse?: Num; r2?: Num;
    prediction_sample?: { actual: Num; predicted: Num }[];
  };
  feature_importance?: { feature: string; importance: Num }[];
  shap_importance?: { feature: string; mean_abs_shap: Num; share: Num }[];
  duration_seconds?: number;
}

export type ExperimentKey = 'trtr' | 'tstr' | 'combined';

export interface ModelResult {
  model: ModelKey;
  name: string;
  hyperparameters: string;
  experiments: Record<ExperimentKey, ExperimentResult>;
  primary_metric: string;
  primary_values: Record<ExperimentKey, Num>;
  tstr_relative: Num;
  combined_relative: Num;
}

export interface MlResult {
  status: 'completed' | 'skipped';
  reason?: string;
  task_type: 'classification' | 'regression';
  target: string;
  features: string[];
  models_requested: ModelKey[];
  n_real_train: number;
  n_real_test: number;
  n_synthetic_train: number;
  positive_class?: string | null;
  models: ModelResult[];
  utility_score?: Num;
  utility_definition?: string;
  methodology?: Record<string, string>;
  warnings: string[];
}

// ---------------------------------------------------------------- privacy
export interface DistanceSummary {
  p1?: Num; p5?: Num; p25?: Num; median?: Num; p75?: Num; p95?: Num; mean?: Num;
}

export interface PrivacyResult {
  status: 'completed' | 'skipped';
  reason?: string;
  risk_level?: RiskLevel;
  risk_reasons?: string[];
  exact_matches: number;
  exact_match_rate: Num;
  synthetic_internal_duplicates?: number;
  n_synthetic_evaluated?: number;
  n_reference?: number;
  n_baseline?: number;
  baseline_source?: string;
  dcr?: {
    synthetic: DistanceSummary; baseline: DistanceSummary; median_ratio: Num; threshold_p5: Num; threshold_p1: Num;
    share_below_p5_pct: Num; expected_share_below_p5_pct: number;
    histogram: { start: Num; end: Num; synthetic: Num; baseline: Num }[];
  };
  nndr?: { synthetic: DistanceSummary; baseline: DistanceSummary };
  suspicious_records?: number;
  suspicious_rate_pct?: Num;
  suspicious_row_numbers?: number[];
  membership_inference?: {
    status: 'not_requested' | 'skipped' | 'completed';
    reason?: string; auc?: Num; advantage?: Num; risk_level?: RiskLevel; interpretation?: string;
    n_members?: number; n_non_members?: number; attack?: string;
  };
  risk_rules?: Record<RiskLevel, string>;
  distance?: string;
  limitations: string[];
  warnings: string[];
}

// ---------------------------------------------------------------- fairness
export interface GroupPerformance {
  group: string;
  n: number;
  reliable: boolean;
  accuracy?: Num; precision?: Num; recall?: Num; f1?: Num; selection_rate?: Num; base_rate?: Num;
  mae?: Num; rmse?: Num;
}

export interface Disparity {
  metric: string;
  difference: Num;
  ratio: Num;
  best_group: string;
  worst_group: string;
}

export interface FairnessResult {
  subgroup_column: string;
  subgroup_kind: ColumnKind;
  target: string | null;
  representation: {
    group: string; real_pct: Num; synthetic_pct: Num; ratio: Num; real_count: number;
    status: 'ok' | 'under' | 'over' | 'missing';
  }[];
  target_by_group: {
    group: string; n_real: number; n_synthetic: number; reliable: boolean;
    real_positive_rate?: Num; synthetic_positive_rate?: Num; real_mean?: Num; synthetic_mean?: Num; target_tvd?: Num;
  }[];
  fidelity_by_group: {
    group: string; mean_similarity: Num; reliable: boolean; least_similar_feature?: string | null;
    least_similarity?: Num; reason?: string;
  }[];
  performance: {
    model: ModelKey; task: string;
    experiments: Partial<Record<ExperimentKey, { groups: GroupPerformance[]; disparities: Record<string, Disparity> }>>;
  } | null;
  findings: string[];
  fairness_metrics_note: string;
  disclaimer: string;
  warnings: string[];
}

// ---------------------------------------------------------------- insights
export interface Insights {
  generated_at: string;
  source: 'gemini' | 'deterministic';
  model: string | null;
  fallback_reason: string | null;
  executive_summary: string;
  sections: { module: string; title: string; text: string }[];
  recommendations: { title: string; text: string }[];
  validation: { sentences: number; numbers_checked: number; sentences_removed: number; rejected_reason: string | null } | null;
}

// ---------------------------------------------------------------- generation
export type GeneratorKey = 'gaussian_copula' | 'ctgan' | 'tvae' | 'copulagan';

export interface GeneratorParamSpec {
  type: 'int' | 'float' | 'bool' | 'choice';
  default: number | boolean | string;
  min?: number;
  max?: number;
  multiple_of?: number;
  choices?: string[];
}

export interface GeneratorSpec {
  key: GeneratorKey;
  label: string;
  kind: string;
  description: string;
  params: Record<string, GeneratorParamSpec>;
}

export interface GeneratorCatalogue {
  available: boolean;
  sdv_version: string | null;
  install_hint: string | null;
  limits: { max_rows: number; max_epochs: number };
  generators: GeneratorSpec[];
}

export interface GenerationRequest {
  real_dataset_id: string;
  generator: GeneratorKey;
  params: Record<string, number | boolean | string>;
  num_rows?: number | null;
  holdout_fraction?: number;
  target_column?: string | null;
  subgroup_column?: string | null;
  models?: ModelKey[];
  random_state?: number;
  parent_job_id?: string | null;
  auto_evaluate?: boolean;
}

export interface GenerationJob {
  id: string;
  real_dataset_id: string;
  generator: GeneratorKey;
  params: GenerationRequest;
  parent_job_id: string | null;
  lineage_id: string;
  version: number;
  status: JobStatus;
  progress: number;
  stage: string;
  error: string | null;
  train_dataset_id: string | null;
  holdout_dataset_id: string | null;
  output_dataset_id: string | null;
  analysis_id: string | null;
  duration_seconds: Num;
  created_at: string;
  completed_at: string | null;
}

export interface GenerationSuggestion {
  generator: GeneratorKey;
  label: string;
  params: Record<string, number | boolean | string>;
  rationale: string;
}

export interface MetricDelta {
  metric: string;
  before: Num;
  after: Num;
  delta: Num;
  verdict: 'improved' | 'regressed' | 'unchanged' | 'not comparable';
  severity_before?: Severity;
  severity_after?: Severity;
}

export interface VersionComparison {
  job_id: string;
  other_job_id: string;
  version: number;
  other_version: number;
  metrics: MetricDelta[];
  features: MetricDelta[];
  confirmed_improvements: string[];
  regressions: string[];
  note: string;
}

// ---------------------------------------------------------------- system
export interface DashboardAnalysis {
  id: string;
  name: string;
  status: JobStatus;
  progress: number;
  real_dataset: string | null;
  synthetic_dataset: string | null;
  fidelity_score: Num;
  coverage_score: Num;
  utility_score: Num;
  privacy_risk: RiskLevel | null;
  gap_count: number | null;
  created_at: string;
  completed_at: string | null;
}

// ---------------------------------------------------------------- Fitness-for-purpose readiness
export type ReadinessVerdict = 'ready' | 'caution' | 'not_ready' | 'not_assessed';
export type ReadinessStatus = 'pass' | 'caution' | 'fail' | 'not_tested';
export type UseCaseId = 'ml_training' | 'analytics' | 'testing' | 'sharing';

export interface ReadinessCriterion {
  id: string;
  label: string;
  value: number | null;
  display: string;
  threshold: string;
  status: ReadinessStatus;
  required: boolean;
  evidence: string;
  action: string | null;
}

export interface ReadinessUseCase {
  id: UseCaseId;
  title: string;
  question: string;
  verdict: ReadinessVerdict;
  verdict_label: string;
  summary: string;
  requires: string[];
  criteria: ReadinessCriterion[];
}

export interface Readiness {
  headline: string;
  counts: Record<ReadinessVerdict, number>;
  use_cases: ReadinessUseCase[];
  fix_first: { label: string; status: ReadinessStatus; action: string; use_cases: string[] }[];
  method: string;
}

export interface ReadinessBrief {
  headline: string;
  use_cases: Pick<ReadinessUseCase, 'id' | 'title' | 'verdict' | 'verdict_label'>[];
}

export interface DashboardSummary {
  totals: {
    datasets: number; real_datasets: number; synthetic_datasets: number; analyses: number;
    completed_analyses: number; running_analyses: number; failed_analyses: number; generation_jobs: number;
  };
  averages: { fidelity: Num; coverage: Num; utility: Num };
  coverage_gaps: { latest: number | null; total: number };
  privacy: { latest: RiskLevel | null; counts: Record<RiskLevel, number> };
  latest_analysis: DashboardAnalysis | null;
  latest_readiness: ReadinessBrief | null;
  recent_analyses: DashboardAnalysis[];
  comparison: DashboardAnalysis[];
  feature_quality: { column: string; kind: ColumnKind; similarity: Num; severity: Severity }[];
  recent_recommendations: (Recommendation & { analysis_id: string; analysis_name: string })[];
  uses_sample_data: boolean;
}

export interface Health {
  status: 'ok' | 'degraded';
  version: string;
  database: string;
  storage?: string;
  sdv_available: boolean;
  gemini_configured: boolean;
}

export interface AppSettings {
  version: string;
  llm: { provider: string; configured: boolean; model: string; timeout_seconds: number; data_sent: string };
  limits: Record<string, number>;
  generation: { sdv_available: boolean; sdv_version: string | null };
  storage: { database: string };
}
