// Mirrors the dicts returned by python/fridai/*.py

export type ProblemType = 'classification' | 'regression'
export type ColumnKind = 'numeric' | 'categorical' | 'datetime'
export type ColumnWarning = 'constant' | 'high_missing' | 'id_like' | 'high_cardinality' | 'datetime'

export interface ColumnInfo {
  name: string
  kind: ColumnKind
  dtype: string
  missing: number
  missing_pct: number
  unique: number
  warnings: ColumnWarning[]
  default_feature: boolean
  stats?: { mean: number | null; std: number | null; min: number | null; median: number | null; max: number | null }
  top_values?: { value: string; count: number }[]
}

export interface Profile {
  name: string
  rows: number
  columns: number
  missing_cells: number
  missing_pct: number
  duplicate_rows: number
  memory_mb: number
  column_info: ColumnInfo[]
  preview: { columns: string[]; rows: (string | number | null)[][] }
  suggested_problem_types: Record<string, ProblemType>
  sample_target?: string
}

export interface Sample {
  key: string
  title: string
  description: string
  target: string
  task: ProblemType
}

export type ParamValue = number | string

export type ParamSpec =
  | { name: string; label: string; type: 'int'; min: number; max: number; step: number; default: number; help: string; none_label?: string }
  | { name: string; label: string; type: 'float'; min: number; max: number; default: number; help: string; log: boolean }
  | { name: string; label: string; type: 'choice'; options: string[]; default: string; help: string }

export interface ModelSpec {
  key: string
  label: string
  params: ParamSpec[]
  scaling: Scaling
  good_for: string[]
  watch_out: string
}

export interface Capabilities {
  samples: Sample[]
  models: Record<ProblemType, ModelSpec[]>
  slow_models: string[]
  slow_rows: Record<ProblemType, number>
  smote: boolean
  cv_folds: { min: number; max: number }
}

export interface ClassBalance {
  classes: { label: string; count: number }[]
  ratio: number
  level: 'balanced' | 'moderate' | 'severe'
  recommend_smote: boolean
}

export type Scaling = 'none' | 'standard' | 'minmax' | 'robust'

export interface Preprocessing {
  numeric_impute: 'median' | 'mean'
  scaling: Scaling
  encoding: 'onehot' | 'ordinal'
  outliers: 'keep' | 'cap' | 'remove'
}

export interface TrainConfig {
  target: string
  features: string[]
  problem_type: ProblemType
  test_size: number
  model: string
  params: Record<string, ParamValue>
  preprocessing: Preprocessing
  smote: boolean
  cv_folds: number
}

/** python/fridai/quality.py */
export interface QualityWarning {
  severity: 'high' | 'medium' | 'info'
  code: string
  message: string
  columns: string[]
}

export type QualityConfig = Pick<TrainConfig, 'target' | 'features' | 'problem_type' | 'test_size' | 'smote'>

export interface CvReport {
  folds: number
  primary: string
  metrics: Record<string, { scores: number[]; mean: number; std: number }>
}

export interface OutlierReport {
  mode: Preprocessing['outliers']
  columns: { column: string; outliers: number; lower: number; upper: number }[]
  rows_removed: number
  values_capped: number
}

export interface SmoteReport {
  before: { label: string; count: number }[]
  after: { label: string; count: number }[]
}

export type InputField =
  | { name: string; kind: 'numeric'; integer: boolean; min: number | null; max: number | null; default: number }
  | { name: string; kind: 'categorical'; options: string[]; default: string | null }

interface TrainResultBase {
  model: string
  model_key: string
  params: Record<string, ParamValue | null>
  preprocessing: Preprocessing
  outliers: OutlierReport
  smote: SmoteReport | null
  cv: CvReport | null
  target: string
  features: string[]
  n_train: number
  n_test: number
  test_size: number
  stratified: boolean
  classes: string[]
  feature_importance: { metric: 'accuracy' | 'r2'; /** Scores are null when the metric can't be computed: R² with a single test row. */
  items: { feature: string; importance: number | null; std: number | null }[] }
  notes: string[]
  /** The headline: a visible gain over the naive baseline. */
  better_than_guessing: boolean
  warnings: QualityWarning[]
  seconds: number
  input_schema: InputField[]
}

export interface ClassificationResult extends TrainResultBase {
  problem_type: 'classification'
  metrics: {
    accuracy: number
    balanced_accuracy: number
    precision_macro: number
    recall_macro: number
    f1_macro: number
  }
  baseline: { strategy: string; value: string; accuracy: number }
  per_class: { label: string; precision: number; recall: number; f1: number; support: number }[]
  confusion_matrix?: { labels: string[]; matrix: number[][] }
}

export interface RegressionResult extends TrainResultBase {
  problem_type: 'regression'
  /** r2 is null with a single test row. */
  metrics: { r2: number | null; mae: number; rmse: number }
  baseline: { strategy: string; value: number; mae: number; rmse: number }
  scatter: { actual: number[]; predicted: number[]; sampled: boolean }
}

export type TrainResult = ClassificationResult | RegressionResult

export interface Prediction {
  prediction: string | number
  probabilities?: { label: string; probability: number }[]
}

// ---- leaderboard (python/fridai/leaderboard.py) ----

/** Without `preprocessing.scaling`, each model gets its recommended scaling. */
export type LeaderboardConfig = Omit<TrainConfig, 'model' | 'params' | 'preprocessing'> & {
  preprocessing: Omit<Preprocessing, 'scaling'> & { scaling?: Scaling }
}

export type LeaderboardMetric = 'accuracy' | 'f1_macro' | 'r2' | 'mae'

export interface LeaderboardRow {
  key: string
  label: string
  /** null for the baseline, which doesn't look at the features. */
  scaling: Scaling | null
  cv: Partial<Record<LeaderboardMetric, { mean: number; std: number }>>
  test: Partial<Record<LeaderboardMetric, number>>
  fit_seconds: number
}

export interface Leaderboard {
  problem_type: ProblemType
  primary: LeaderboardMetric
  secondary: LeaderboardMetric
  folds: number
  n_train: number
  n_test: number
  rows: LeaderboardRow[]
  baseline: LeaderboardRow
  skipped: { key: string; label: string; reason: string }[]
  notes: string[]
  verdict: 'winner' | 'tie' | 'no_signal'
  winner: string | null
  tied: string[]
  suggested: string | null
  suggested_reason: 'best' | 'simplest' | 'fastest' | null
}

export interface LeaderboardEstimate {
  low: number
  high: number
  slowest: string
}

// ---- notebook export (python/fridai/notebook.py) ----

export interface NotebookExport {
  file_name: string
  content: string
  /** The user's file the notebook needs next to it; null when the data is included. */
  data_file: string | null
}

// ---- exploration (python/fridai/eda.py) ----

export interface NumericDetail {
  name: string
  kind: 'numeric'
  count: number
  missing: number
  stats: { mean: number; median: number; std: number; min: number; max: number; range: number; skew: number; zeros: number }
  shape: string
  histogram: { discrete: true; values: number[]; counts: number[] } | { discrete: false; edges: number[]; counts: number[] }
  box: { q1: number; median: number; q3: number; low: number; high: number; outliers: number[] }
  outliers: { applies: boolean; count: number; pct: number; lower: number | null; upper: number | null }
}

export interface CategoricalDetail {
  name: string
  kind: 'categorical'
  count: number
  missing: number
  unique: number
  categories: { value: string; count: number; pct: number }[]
  other: { categories: number; count: number }
}

export type ColumnDetail = NumericDetail | CategoricalDetail

export type Strength = 'strong' | 'moderate' | 'weak' | 'none'

export interface Correlations {
  method: 'pearson' | 'spearman'
  columns: string[]
  matrix: (number | null)[][]
  top_pairs: { a: string; b: string; r: number; strength: Strength }[]
  truncated: boolean
}

export interface ScatterData {
  x: string
  y: string
  color: string | null
  n: number
  sampled: boolean
  r: number
  strength: Strength
  trend: { slope: number; intercept: number }
  groups: { label: string; points: [number, number][] }[]
}

export interface OutliersOverview {
  columns: { column: string; count: number; pct: number; lower: number; upper: number; below: number; above: number }[]
  skipped: string[]
}

export interface WhatIf {
  feature: string
  kind: 'numeric' | 'categorical'
  values: (number | string)[]
  current: number | string | null
  series: { label: string; values: number[] }[]
  predicted?: string[]
}
