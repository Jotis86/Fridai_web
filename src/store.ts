import { create } from 'zustand'
import type {
  Capabilities,
  ClassBalance,
  Leaderboard,
  LeaderboardConfig,
  ModelSpec,
  ParamValue,
  Prediction,
  Preprocessing,
  ProblemType,
  Profile,
  TrainResult,
} from './types'
import { python } from './worker/api'

export type Step = 'data' | 'explore' | 'train' | 'results'
type RuntimeStatus = 'loading' | 'ready' | 'error'

const MAX_FILE_MB = 50
const DEFAULT_MODEL = 'random_forest'
const DEFAULT_CV_FOLDS = 5

interface State {
  runtime: RuntimeStatus
  runtimeMessage: string
  caps: Capabilities | null

  step: Step
  busy: null | 'loading-data' | 'training' | 'predicting'
  error: string | null

  profile: Profile | null
  target: string
  problemType: ProblemType
  features: string[]
  testSize: number
  balance: ClassBalance | null

  model: string
  params: Record<string, ParamValue>
  preprocessing: Preprocessing
  smote: boolean
  cvEnabled: boolean
  cvFolds: number
  /** Training from the leaderboard turned cross-validation on (or changed its folds). */
  cvAutoSet: boolean

  /** Progress of the running comparison, or null when idle. When cancelled it stays set
   *  until the model in progress finishes: Python is busy and can't take other work. */
  comparing: { done: number; total: number; key: string | null; cancelling: boolean } | null
  /** The last comparison and the setup it was run with. */
  leaderboard: { data: Leaderboard; config: LeaderboardConfig } | null

  result: TrainResult | null
  prediction: Prediction | null
  /** The form values behind `prediction`, reused by the what-if sweep. */
  predictionInputs: Record<string, string | number | null> | null

  startRuntime: () => Promise<void>
  goTo: (step: Step) => void
  loadFile: (file: File) => Promise<void>
  loadSample: (key: string) => Promise<void>
  resetData: () => void
  setTarget: (target: string) => void
  setProblemType: (type: ProblemType) => void
  toggleFeature: (name: string) => void
  setFeatures: (names: string[]) => void
  setTestSize: (size: number) => void
  setModel: (key: string) => void
  setParam: (name: string, value: ParamValue) => void
  resetParams: () => void
  setPreprocessing: (patch: Partial<Preprocessing>) => void
  setSmote: (on: boolean) => void
  setCv: (enabled: boolean, folds?: number) => void
  train: () => Promise<void>
  compareModels: () => Promise<void>
  cancelComparison: () => void
  /** Train one of the compared models with the same setup it was compared with. */
  trainCompared: (key: string) => Promise<void>
  predict: (values: Record<string, string | number | null>) => Promise<void>
  clearError: () => void
}

const message = (err: unknown) => (err instanceof Error ? err.message : String(err))

function defaultFeatures(profile: Profile, target: string): string[] {
  return profile.column_info.filter((c) => c.default_feature && c.name !== target).map((c) => c.name)
}

function defaultParams(spec: ModelSpec | undefined): Record<string, ParamValue> {
  return Object.fromEntries((spec?.params ?? []).map((p) => [p.name, p.default]))
}

const DEFAULT_PREPROCESSING: Preprocessing = { numeric_impute: 'median', scaling: 'none', encoding: 'onehot', outliers: 'keep' }

export function modelSpec(caps: Capabilities | null, problemType: ProblemType, key: string): ModelSpec | undefined {
  return caps?.models[problemType].find((m) => m.key === key)
}

/** The current setup as a comparison request, without the chosen model and its parameters. */
export function comparisonConfig(s: State): LeaderboardConfig {
  const recommended = modelSpec(s.caps, s.problemType, s.model)?.scaling
  const { scaling, ...preprocessing } = s.preprocessing
  return {
    target: s.target,
    features: s.profile!.column_info.map((c) => c.name).filter((n) => s.features.includes(n)),
    problem_type: s.problemType,
    test_size: s.testSize,
    // A scaling the user picked applies to every model; otherwise each gets its own.
    preprocessing: scaling === recommended ? preprocessing : { ...preprocessing, scaling },
    smote: s.problemType === 'classification' && s.smote,
    cv_folds: s.cvEnabled ? s.cvFolds : DEFAULT_CV_FOLDS,
  }
}

export const useStore = create<State>((set, get) => {
  /** State patch that drops a comparison when its setup changes: the finished table goes
   *  away and a running one stops as soon as the current model is done. */
  const dropComparison = () => {
    const { comparing } = get()
    return { leaderboard: null, comparing: comparing && { ...comparing, cancelling: true } }
  }

  const run = async (busy: NonNullable<State['busy']>, task: () => Promise<void>) => {
    set({ busy, error: null })
    try {
      await task()
    } catch (err) {
      set({ error: message(err) })
    } finally {
      set({ busy: null })
    }
  }

  /** Pick a model valid for the problem type, with its default parameters and scaling. */
  const chooseModel = (problemType: ProblemType, key: string) => {
    const { caps, preprocessing } = get()
    const spec = modelSpec(caps, problemType, key) ?? modelSpec(caps, problemType, DEFAULT_MODEL)
    set({
      model: spec?.key ?? DEFAULT_MODEL,
      params: defaultParams(spec),
      preprocessing: { ...preprocessing, scaling: spec?.scaling ?? 'none' },
    })
  }

  /** Settles once the SMOTE default for the current target is known. */
  let balanceReady: Promise<void> = Promise.resolve()

  /** Fetch class balance for the current target and pick the SMOTE default from it. */
  const refreshBalance = async () => {
    const { target, problemType, caps } = get()
    if (problemType !== 'classification') {
      set({ balance: null, smote: false })
      return
    }
    try {
      const { balance } = await python.targetInfo(target, problemType)
      if (get().target !== target) return // the user changed target meanwhile
      set({ balance, smote: Boolean(caps?.smote && balance?.recommend_smote) })
    } catch {
      set({ balance: null })
    }
  }

  const applyProfile = (profile: Profile) => {
    const target = profile.sample_target ?? profile.column_info[profile.column_info.length - 1].name
    const problemType = profile.suggested_problem_types[target]
    set({
      profile,
      target,
      problemType,
      features: defaultFeatures(profile, target),
      ...dropComparison(),
      result: null,
      prediction: null,
      step: 'data',
      preprocessing: DEFAULT_PREPROCESSING,
      cvEnabled: false,
      cvFolds: DEFAULT_CV_FOLDS,
      cvAutoSet: false,
    })
    chooseModel(problemType, DEFAULT_MODEL)
    balanceReady = refreshBalance()
  }

  return {
    runtime: 'loading',
    runtimeMessage: 'Preparing',
    caps: null,
    step: 'data',
    busy: null,
    error: null,
    profile: null,
    target: '',
    problemType: 'classification',
    features: [],
    testSize: 0.2,
    balance: null,
    model: DEFAULT_MODEL,
    params: {},
    preprocessing: DEFAULT_PREPROCESSING,
    smote: false,
    cvEnabled: false,
    cvFolds: DEFAULT_CV_FOLDS,
    cvAutoSet: false,
    comparing: null,
    leaderboard: null,
    result: null,
    prediction: null,
    predictionInputs: null,

    async startRuntime() {
      set({ runtime: 'loading', runtimeMessage: 'Preparing' })
      try {
        await python.init((runtimeMessage) => set({ runtimeMessage }))
        set({ runtime: 'ready', caps: await python.capabilities() })
      } catch (err) {
        set({ runtime: 'error', runtimeMessage: message(err) })
      }
    },

    goTo: (step) => set({ step, error: null }),

    loadFile: (file) =>
      run('loading-data', async () => {
        if (file.size > MAX_FILE_MB * 1024 * 1024) {
          throw new Error(`That file is over ${MAX_FILE_MB} MB. Browser training works best with smaller datasets.`)
        }
        applyProfile(await python.loadCsv(await file.text(), file.name))
      }),

    loadSample: (key) => run('loading-data', async () => applyProfile(await python.loadSample(key))),

    resetData: () => set({ ...dropComparison(), profile: null, result: null, prediction: null, step: 'data', error: null }),

    setTarget(target) {
      const { profile, features, model } = get()
      if (!profile) return
      // Keep the user's feature selection, but the new target can't be a feature,
      // and the old target becomes available again if it's a sensible default.
      const previous = get().target
      const prevInfo = profile.column_info.find((c) => c.name === previous)
      const next = features.filter((f) => f !== target)
      if (prevInfo?.default_feature && !next.includes(previous)) next.push(previous)
      const problemType = profile.suggested_problem_types[target]
      const typeChanged = problemType !== get().problemType
      set({ ...dropComparison(), target, problemType, features: next, result: null, balance: null })
      if (typeChanged) chooseModel(problemType, model)
      balanceReady = refreshBalance()
    },

    setProblemType(problemType) {
      set({ ...dropComparison(), problemType, result: null })
      chooseModel(problemType, get().model)
      balanceReady = refreshBalance()
    },

    toggleFeature(name) {
      const { features } = get()
      set({ ...dropComparison(), features: features.includes(name) ? features.filter((f) => f !== name) : [...features, name] })
    },

    setFeatures: (features) => set({ ...dropComparison(), features }),
    setTestSize: (testSize) => set({ ...dropComparison(), testSize }),
    setModel: (key) => chooseModel(get().problemType, key),
    setParam: (name, value) => set({ params: { ...get().params, [name]: value } }),
    resetParams: () => set({ params: defaultParams(modelSpec(get().caps, get().problemType, get().model)) }),
    setPreprocessing: (patch) => set({ ...dropComparison(), preprocessing: { ...get().preprocessing, ...patch } }),
    setSmote: (smote) => set({ ...dropComparison(), smote }),
    setCv: (cvEnabled, folds) => set({ ...dropComparison(), cvEnabled, cvFolds: folds ?? get().cvFolds, cvAutoSet: false }),

    train: () =>
      run('training', async () => {
        const s = get()
        const ordered = s.profile!.column_info.map((c) => c.name).filter((n) => s.features.includes(n))
        const result = await python.train({
          target: s.target,
          features: ordered,
          problem_type: s.problemType,
          test_size: s.testSize,
          model: s.model,
          params: s.params,
          preprocessing: s.preprocessing,
          smote: s.problemType === 'classification' && s.smote,
          cv_folds: s.cvEnabled ? s.cvFolds : 0,
        })
        set({ result, prediction: null, predictionInputs: null, step: 'results' })
      }),

    async compareModels() {
      const s = get()
      if (s.comparing) return
      const cancelled = () => get().comparing?.cancelling ?? true
      set({ comparing: { done: 0, total: 0, key: null, cancelling: false }, leaderboard: null, error: null })
      try {
        await balanceReady // or a target chosen just now would be compared without its SMOTE default
        if (cancelled()) return
        const config = comparisonConfig(get())
        const { pending } = await python.leaderboardStart(config)
        for (const [done, key] of pending.entries()) {
          if (cancelled()) return
          set({ comparing: { done, total: pending.length, key, cancelling: false } })
          await python.leaderboardStep(key)
        }
        if (cancelled()) return
        const data = await python.leaderboardResult()
        if (!cancelled()) set({ leaderboard: { data, config } })
      } catch (err) {
        if (!cancelled()) set({ error: message(err) })
      } finally {
        set({ comparing: null })
      }
    },

    cancelComparison: () => set(dropComparison()),

    async trainCompared(key) {
      const { leaderboard, caps, cvEnabled, cvFolds, cvAutoSet } = get()
      const row = leaderboard?.data.rows.find((r) => r.key === key)
      if (!leaderboard || !row) return
      const { config } = leaderboard
      set({
        model: key,
        params: defaultParams(modelSpec(caps, config.problem_type, key)),
        preprocessing: { ...config.preprocessing, scaling: row.scaling ?? 'none' },
        smote: config.smote,
        cvEnabled: true, // so the results show the same cross-validation scores as the table
        cvFolds: config.cv_folds,
        cvAutoSet: cvAutoSet || !cvEnabled || cvFolds !== config.cv_folds,
      })
      await get().train()
    },

    predict: (values) =>
      run('predicting', async () => {
        set({ prediction: await python.predict(values), predictionInputs: values })
      }),

    clearError: () => set({ error: null }),
  }
})
