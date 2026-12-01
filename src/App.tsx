import { Suspense, lazy, useEffect } from 'react'
import { Alert, Spinner } from './components/ui'
import { cx } from './components/cx'
import { DataStep } from './pages/DataStep'
import { TrainStep } from './pages/TrainStep'
import { useStore, type Step } from './store'

// The results page carries the charting library; load it only when needed.
const loadResults = () => import('./pages/ResultsStep')
const ResultsStep = lazy(() => loadResults().then((m) => ({ default: m.ResultsStep })))
const loadExplore = () => import('./pages/ExploreStep')
const ExploreStep = lazy(() => loadExplore().then((m) => ({ default: m.ExploreStep })))

const STEPS: { id: Step; label: string }[] = [
  { id: 'data', label: 'Data' },
  { id: 'explore', label: 'Explore' },
  { id: 'train', label: 'Train' },
  { id: 'results', label: 'Results' },
]

export default function App() {
  const { step, error, clearError, startRuntime } = useStore()

  useEffect(() => {
    void startRuntime()
  }, [startRuntime])

  // Prefetch the results chunk once the user has data, so it's ready after training.
  const hasData = useStore((s) => s.profile !== null)
  useEffect(() => {
    if (hasData) {
      void loadExplore()
      void loadResults()
    }
  }, [hasData])

  useEffect(() => {
    window.scrollTo({ top: 0 })
  }, [step])

  return (
    <div className="flex min-h-dvh flex-col">
      <Header />
      <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-6 sm:px-6 sm:py-8">
        {error && (
          <div className="mb-6">
            <Alert onClose={clearError}>{error}</Alert>
          </div>
        )}
        {step === 'data' && <DataStep />}
        {step === 'train' && <TrainStep />}
        {(step === 'explore' || step === 'results') && (
          <Suspense
            fallback={
              <p className="flex items-center gap-2 text-muted">
                <Spinner /> Loading…
              </p>
            }
          >
            {step === 'explore' ? <ExploreStep /> : <ResultsStep />}
          </Suspense>
        )}
      </main>
      <footer className="border-t border-line px-4 py-5 text-center text-xs text-muted">
        FridAI runs Python (pandas + scikit-learn) in your browser with Pyodide. Nothing you load is uploaded anywhere.
      </footer>
    </div>
  )
}

function Header() {
  const { step, goTo, profile, result, runtime, runtimeMessage } = useStore()
  const reachable: Record<Step, boolean> = { data: true, explore: profile !== null, train: profile !== null, results: result !== null }

  return (
    <header className="sticky top-0 z-10 border-b border-line bg-bg/85 backdrop-blur">
      <div className="mx-auto flex h-14 max-w-6xl items-center gap-4 px-4 sm:px-6">
        <button onClick={() => goTo('data')} className="flex items-center gap-2 font-semibold tracking-tight">
          <img src="/favicon.png" alt="" width={28} height={28} className="size-7 rounded-lg" />
          FridAI
        </button>

        <nav aria-label="Steps" className="mx-auto">
          <ol className="flex items-center gap-1 text-sm">
            {STEPS.map((s, i) => (
              <li key={s.id} className="flex items-center gap-1">
                {i > 0 && <span className="h-px w-3 bg-line sm:w-6" aria-hidden="true" />}
                <button
                  disabled={!reachable[s.id]}
                  onClick={() => goTo(s.id)}
                  aria-current={step === s.id ? 'step' : undefined}
                  className={cx(
                    'flex items-center gap-1.5 rounded-full px-2.5 py-1 font-medium transition-colors disabled:cursor-not-allowed',
                    step === s.id ? 'bg-brand-soft text-brand' : 'text-ink-2 hover:text-ink disabled:text-muted disabled:opacity-60',
                  )}
                >
                  <span
                    className={cx(
                      'grid size-5 place-items-center rounded-full text-[11px]',
                      step === s.id ? 'bg-brand text-on-brand' : 'bg-surface-2',
                    )}
                  >
                    {i + 1}
                  </span>
                  <span className="hidden sm:inline">{s.label}</span>
                </button>
              </li>
            ))}
          </ol>
        </nav>

        <RuntimeStatus status={runtime} message={runtimeMessage} />
      </div>
    </header>
  )
}

function RuntimeStatus({ status, message }: { status: 'loading' | 'ready' | 'error'; message: string }) {
  if (status === 'loading') {
    return (
      <span className="flex items-center gap-1.5 text-xs text-muted" title={message}>
        <Spinner className="size-3.5" /> <span className="hidden md:inline">Loading Python</span>
      </span>
    )
  }
  return (
    <span className="flex items-center gap-1.5 text-xs text-muted" title={status === 'ready' ? 'Python is running in this tab' : message}>
      <span className={cx('size-2 rounded-full', status === 'ready' ? 'bg-good' : 'bg-bad')} aria-hidden="true" />
      <span className="hidden md:inline">{status === 'ready' ? 'Python ready' : 'Python failed'}</span>
    </span>
  )
}
