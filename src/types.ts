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

export interface TrainConfig {
  target: string
  features: string[]
  problem_type: ProblemType
  test_size: number
}

export type InputField =
  | { name: string; kind: 'numeric'; integer: boolean; min: number | null; max: number | null; default: number }
  | { name: string; kind: 'categorical'; options: string[]; default: string | null }

interface TrainResultBase {
  model: string
  target: string
  features: string[]
  n_train: number
  n_test: number
  test_size: number
  classes: string[]
  feature_importance: { feature: string; importance: number }[]
  notes: string[]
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
  metrics: { r2: number; mae: number; rmse: number }
  baseline: { strategy: string; value: number; mae: number; rmse: number }
  scatter: { actual: number[]; predicted: number[]; sampled: boolean }
}

export type TrainResult = ClassificationResult | RegressionResult

export interface Prediction {
  prediction: string | number
  probabilities?: { label: string; probability: number }[]
}
