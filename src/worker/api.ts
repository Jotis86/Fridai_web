// Typed, promise-based access to the Python worker.
import * as Comlink from 'comlink'
import type {
  Capabilities,
  ClassBalance,
  ColumnDetail,
  Correlations,
  Leaderboard,
  LeaderboardConfig,
  LeaderboardEstimate,
  LeaderboardRow,
  NotebookExport,
  OutliersOverview,
  Prediction,
  ProblemType,
  Profile,
  QualityConfig,
  QualityWarning,
  ScatterData,
  TrainConfig,
  TrainResult,
  WhatIf,
} from '../types'
import type { WorkerApi } from './pyodide.worker'

const worker = new Worker(new URL('./pyodide.worker.ts', import.meta.url), { type: 'module' })
const remote = Comlink.wrap<WorkerApi>(worker)

type Envelope<T> = { ok: true; data: T } | { ok: false; error: string; detail?: string }

/** Error caused by the user's data or choices; its message is safe to show as-is. */
export class FridaiError extends Error {
  detail?: string
  constructor(message: string, detail?: string) {
    super(message)
    this.name = 'FridaiError'
    this.detail = detail
  }
}

async function unwrap<T>(raw: Promise<string>): Promise<T> {
  const envelope = JSON.parse(await raw) as Envelope<T>
  if (!envelope.ok) {
    if (envelope.detail) console.error(envelope.detail)
    throw new FridaiError(envelope.error, envelope.detail)
  }
  return envelope.data
}

export const python = {
  init: (onProgress: (message: string) => void) => remote.init(Comlink.proxy(onProgress)),
  capabilities: () => unwrap<Capabilities>(remote.capabilities()),
  targetInfo: (target: string, problemType: ProblemType) =>
    unwrap<{ balance: ClassBalance | null }>(remote.targetInfo(target, problemType)),
  qualityCheck: (config: QualityConfig) =>
    unwrap<{ warnings: QualityWarning[] }>(remote.qualityCheck(JSON.stringify(config))),
  exploreColumn: (column: string) => unwrap<ColumnDetail>(remote.exploreColumn(column)),
  correlations: (method: 'pearson' | 'spearman') => unwrap<Correlations>(remote.correlations(method)),
  scatter: (x: string, y: string, color: string | null) => unwrap<ScatterData>(remote.scatter(x, y, color ?? '')),
  outliersOverview: () => unwrap<OutliersOverview>(remote.outliersOverview()),
  loadCsv: (text: string, name: string) => unwrap<Profile>(remote.loadCsv(text, name)),
  loadSample: (key: string) => unwrap<Profile>(remote.loadSample(key)),
  train: (config: TrainConfig) => unwrap<TrainResult>(remote.train(JSON.stringify(config))),
  predict: (values: Record<string, string | number | null>) =>
    unwrap<Prediction>(remote.predict(JSON.stringify(values))),
  whatIf: (values: Record<string, string | number | null>, feature: string) =>
    unwrap<WhatIf>(remote.whatIf(JSON.stringify(values), feature)),
  exportNotebook: () => unwrap<NotebookExport>(remote.exportNotebook()),
  leaderboardEstimate: (config: LeaderboardConfig) =>
    unwrap<LeaderboardEstimate>(remote.leaderboardEstimate(JSON.stringify(config))),
  // One call per model, so the UI can report progress and stop between models.
  leaderboardStart: (config: LeaderboardConfig) =>
    unwrap<{ pending: string[] }>(remote.leaderboardStart(JSON.stringify(config))),
  leaderboardStep: (key: string) => unwrap<LeaderboardRow>(remote.leaderboardStep(key)),
  leaderboardResult: () => unwrap<Leaderboard>(remote.leaderboardResult()),
}
