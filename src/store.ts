import { create } from 'zustand'
import type { Prediction, ProblemType, Profile, Sample, TrainResult } from './types'
import { python } from './worker/api'

export type Step = 'data' | 'train' | 'results'
type RuntimeStatus = 'loading' | 'ready' | 'error'

const MAX_FILE_MB = 50

interface State {
  runtime: RuntimeStatus
  runtimeMessage: string
  samples: Sample[]

  step: Step
  busy: null | 'loading-data' | 'training' | 'predicting'
  error: string | null

  profile: Profile | null
  target: string
  problemType: ProblemType
  features: string[]
  testSize: number

  result: TrainResult | null
  prediction: Prediction | null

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
  train: () => Promise<void>
  predict: (values: Record<string, string | number | null>) => Promise<void>
  clearError: () => void
}

const message = (err: unknown) => (err instanceof Error ? err.message : String(err))

function defaultFeatures(profile: Profile, target: string): string[] {
  return profile.column_info.filter((c) => c.default_feature && c.name !== target).map((c) => c.name)
}

export const useStore = create<State>((set, get) => {
  const applyProfile = (profile: Profile) => {
    const target = profile.sample_target ?? profile.column_info[profile.column_info.length - 1].name
    set({
      profile,
      target,
      problemType: profile.suggested_problem_types[target],
      features: defaultFeatures(profile, target),
      result: null,
      prediction: null,
      step: 'data',
    })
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

  return {
    runtime: 'loading',
    runtimeMessage: 'Preparing',
    samples: [],
    step: 'data',
    busy: null,
    error: null,
    profile: null,
    target: '',
    problemType: 'classification',
    features: [],
    testSize: 0.2,
    result: null,
    prediction: null,

    async startRuntime() {
      set({ runtime: 'loading', runtimeMessage: 'Preparing' })
      try {
        await python.init((runtimeMessage) => set({ runtimeMessage }))
        set({ runtime: 'ready', samples: await python.listSamples() })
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

    resetData: () => set({ profile: null, result: null, prediction: null, step: 'data', error: null }),

    setTarget(target) {
      const { profile, features } = get()
      if (!profile) return
      // Keep the user's feature selection, but the new target can't be a feature,
      // and the old target becomes available again if it's a sensible default.
      const previous = get().target
      const prevInfo = profile.column_info.find((c) => c.name === previous)
      const next = features.filter((f) => f !== target)
      if (prevInfo?.default_feature && !next.includes(previous)) next.push(previous)
      set({ target, problemType: profile.suggested_problem_types[target], features: next, result: null })
    },

    setProblemType: (problemType) => set({ problemType, result: null }),

    toggleFeature(name) {
      const { features } = get()
      set({ features: features.includes(name) ? features.filter((f) => f !== name) : [...features, name] })
    },

    setFeatures: (features) => set({ features }),
    setTestSize: (testSize) => set({ testSize }),

    train: () =>
      run('training', async () => {
        const { target, features, problemType, testSize, profile } = get()
        const ordered = profile!.column_info.map((c) => c.name).filter((n) => features.includes(n))
        const result = await python.train({
          target,
          features: ordered,
          problem_type: problemType,
          test_size: testSize,
        })
        set({ result, prediction: null, step: 'results' })
      }),

    predict: (values) =>
      run('predicting', async () => {
        set({ prediction: await python.predict(values) })
      }),

    clearError: () => set({ error: null }),
  }
})
