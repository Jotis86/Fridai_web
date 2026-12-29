import { useState, type ReactNode } from 'react'
import { ActualVsPredictedChart, ConfusionMatrixChart, CvFoldsChart, ImportanceChart, ProbabilityBars, WhatIfChart } from '../components/charts'
import { QualityWarnings } from '../components/QualityWarnings'
import { Badge, Button, Card, CardHeader, Spinner, Stat } from '../components/ui'
import { fmtInt, fmtNum, fmtPct } from '../format'
import { useStore } from '../store'
import type { ClassificationResult, InputField, RegressionResult, TrainResult, WhatIf } from '../types'
import { useWorker } from '../useWorker'
import { python } from '../worker/api'

const SCALING_LABEL = { none: 'No scaling', standard: 'Standard scaling', minmax: 'Min-max scaling', robust: 'Robust scaling' } as const
const OUTLIER_LABEL = { keep: 'Outliers kept', cap: 'Outliers capped', remove: 'Outliers removed' } as const

export function ResultsStep() {
  const result = useStore((s) => s.result)!
  const goTo = useStore((s) => s.goTo)
  const cvAutoSet = useStore((s) => s.cvAutoSet)
  const measured = result.feature_importance.items.flatMap(({ feature, importance, std }) =>
    importance === null || std === null ? [] : [{ feature, importance, std }],
  )

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="text-sm text-muted">
            {result.model} · {result.problem_type} · trained in {result.seconds < 1 ? '<1' : result.seconds.toFixed(1)} s
          </p>
          <h1 className="text-2xl font-semibold tracking-tight">Predicting “{result.target}”</h1>
        </div>
        <ExportNotebook key={`export-${result.target}-${result.seconds}`}>
          <Button variant="secondary" onClick={() => goTo('train')}>
            ← Change setup
          </Button>
        </ExportNotebook>
      </div>

      <SetupSummary result={result} />

      {cvAutoSet && result.cv && (
        <p role="status" className="rounded-lg bg-brand-soft px-4 py-3 text-sm text-brand">
          Cross-validation was set to <b>{result.cv.folds} folds</b> to match the comparison table. It stays on for your next models; you can
          turn it off in the Train step.
        </p>
      )}

      <Headline result={result} />

      <QualityWarnings title="Before you trust it" subtitle="What we noticed in these results." warnings={result.warnings} />

      {result.notes.length > 0 && (
        <ul className="space-y-1 text-sm text-muted">
          {result.notes.map((n) => (
            <li key={n}>• {n}</li>
          ))}
        </ul>
      )}

      {result.problem_type === 'classification' ? <ClassificationDetails result={result} /> : <RegressionDetails result={result} />}

      {(result.cv || result.smote || result.outliers.columns.length > 0) && <TrainingDetails result={result} />}

      <div className="grid items-start gap-6 lg:grid-cols-5">
        <Card className="lg:col-span-3">
          <CardHeader
            title="What drives the predictions"
            subtitle={`How much the test ${result.feature_importance.metric === 'accuracy' ? 'accuracy' : 'R²'} drops when a column's values are shuffled. Bigger drop, more important.`}
          />
          <div className="px-3 py-4">
            {measured.length > 0 ? (
              <ImportanceChart data={measured} metric={result.feature_importance.metric} />
            ) : (
              <p className="px-2 text-sm text-muted">This can't be measured with a single test row. Use a bigger test set or add rows.</p>
            )}
          </div>
        </Card>
        <PredictPanel key={`${result.target}-${result.seconds}`} result={result} />
      </div>

      <WhatIfCard key={`whatif-${result.target}-${result.seconds}`} result={result} />
    </div>
  )
}

// ---- notebook export --------------------------------------------------------

/** The export button next to other actions (`children`), with its outcome below them. */
function ExportNotebook({ children }: { children: ReactNode }) {
  const isExample = useStore((s) => s.profile?.sample_target !== undefined)
  const [state, setState] = useState<{ busy?: boolean; done?: string; error?: string }>({})

  const download = async () => {
    setState({ busy: true })
    try {
      const { file_name, content, data_file } = await python.exportNotebook()
      const url = URL.createObjectURL(new Blob([content], { type: 'application/x-ipynb+json' }))
      const link = document.createElement('a')
      link.href = url
      link.download = file_name
      link.click()
      // Give the browser time to start the download before releasing the data.
      setTimeout(() => URL.revokeObjectURL(url), 10_000)
      setState({
        done: data_file
          ? `Notebook downloaded. Put “${data_file}” in the same folder before running it.`
          : 'Notebook downloaded. It runs on its own.',
      })
    } catch (err) {
      setState({ error: err instanceof Error ? err.message : String(err) })
    }
  }

  return (
    <div className="flex max-w-md flex-col gap-2 sm:items-end">
      <div className="flex flex-wrap gap-2">
        <Button variant="secondary" onClick={download} disabled={state.busy}>
          {state.busy && <Spinner />} Export notebook
        </Button>
        {children}
      </div>
      <p className="text-xs text-muted sm:text-right">
        {isExample
          ? 'The notebook includes this example dataset.'
          : 'The notebook includes the names of your file and its columns, but not its rows. Without a header row, the first row counts as the column names.'}
      </p>
      {(state.done || state.error) && (
        <p role="status" className={`text-sm sm:text-right ${state.error ? 'text-bad' : 'text-muted'}`}>
          {state.error ?? state.done}
        </p>
      )}
    </div>
  )
}

// ---- setup summary ---------------------------------------------------------

function SetupSummary({ result }: { result: TrainResult }) {
  const pre = result.preprocessing
  const params = Object.entries(result.params)
    .map(([k, v]) => `${k}=${v === null ? 'none' : typeof v === 'number' ? fmtNum(v) : v}`)
    .join(', ')
  const chips = [
    pre.numeric_impute === 'median' ? 'Gaps → median' : 'Gaps → mean',
    SCALING_LABEL[pre.scaling],
    pre.encoding === 'onehot' ? 'One-hot categories' : 'Ordinal categories',
    OUTLIER_LABEL[pre.outliers],
    ...(result.smote ? ['SMOTE'] : []),
    ...(result.cv ? [`${result.cv.folds}-fold CV`] : []),
  ]
  return (
    <div className="flex flex-wrap items-center gap-1.5" aria-label="Training setup">
      <Badge tone="brand">{result.model}</Badge>
      {chips.map((c) => (
        <Badge key={c}>{c}</Badge>
      ))}
      {params && <span className="tabular truncate text-xs text-muted">{params}</span>}
    </div>
  )
}

// ---- headline --------------------------------------------------------------

function Headline({ result }: { result: TrainResult }) {
  // Python decides, so the headline and the warnings below can't disagree.
  const good = !result.warnings.some((w) => w.code === 'not_better_than_baseline')
  let sentence: ReactNode

  if (result.problem_type === 'classification') {
    sentence = (
      <>
        On <b>{fmtInt(result.n_test)}</b> {result.n_test === 1 ? 'row' : 'rows'} it had never seen, the model was right <b>{fmtPct(result.metrics.accuracy)}</b> of the
        time. Always guessing “{result.baseline.value}” would be right {fmtPct(result.baseline.accuracy)}.
        {good && result.metrics.accuracy - result.baseline.accuracy <= 0.02 && (
          <>
            {' '}
            But guessing never finds the other classes, and the model finds them more often than chance would explain.
          </>
        )}
      </>
    )
  } else {
    const { mae } = result.metrics
    sentence = (
      <>
        On <b>{fmtInt(result.n_test)}</b> {result.n_test === 1 ? 'row' : 'rows'} it had never seen, predictions are off by <b>{fmtNum(mae)}</b> on average. Always guessing
        the average ({fmtNum(result.baseline.value)}) would be off by {fmtNum(result.baseline.mae)}.
        {good && result.metrics.r2 !== null && result.metrics.r2 <= 0.1 && (
          <> R² is low because a few rows are far off, but typical errors are clearly smaller.</>
        )}
      </>
    )
  }

  return (
    <div className="rounded-2xl border border-line bg-surface p-5">
      <Badge tone={good ? 'good' : 'warn'}>{good ? '✓ Better than guessing' : '! No better than guessing'}</Badge>
      <p className="mt-3 text-lg leading-relaxed text-pretty">{sentence}</p>
    </div>
  )
}

// ---- details ---------------------------------------------------------------

function ClassificationDetails({ result }: { result: ClassificationResult }) {
  const m = result.metrics
  return (
    <>
      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <Stat label="Accuracy" value={fmtPct(m.accuracy)} hint={`Baseline ${fmtPct(result.baseline.accuracy)}`} />
        <Stat label="Balanced accuracy" value={fmtPct(m.balanced_accuracy)} hint="Average recall per class" />
        <Stat label="Precision" value={fmtPct(m.precision_macro)} hint="Macro average" />
        <Stat label="F1 score" value={fmtPct(m.f1_macro)} hint="Macro average" />
      </div>
      <div className="grid items-start gap-6 lg:grid-cols-5">
        <Card className="lg:col-span-3">
          <CardHeader title="Confusion matrix" subtitle="Rows are the real class, columns what the model said. The diagonal is correct." />
          <div className="px-3 py-4">
            {result.confusion_matrix ? (
              <ConfusionMatrixChart labels={result.confusion_matrix.labels} matrix={result.confusion_matrix.matrix} />
            ) : (
              <p className="px-2 text-sm text-muted">Too many classes to draw.</p>
            )}
          </div>
        </Card>
        <Card className="lg:col-span-2">
          <CardHeader title="Per class" subtitle="Precision: when it says X, how often it's right. Recall: of the real X, how many it finds." />
          <div className="overflow-x-auto">
            <table className="tabular w-full text-sm">
              <thead>
                <tr className="border-b border-line text-left text-xs uppercase tracking-wide text-muted">
                  <th className="px-5 py-2.5 font-medium">Class</th>
                  <th className="px-2 py-2.5 text-right font-medium">Precision</th>
                  <th className="px-2 py-2.5 text-right font-medium">Recall</th>
                  <th className="px-5 py-2.5 text-right font-medium">Rows</th>
                </tr>
              </thead>
              <tbody>
                {result.per_class.map((c) => (
                  <tr key={c.label} className="border-b border-line last:border-0">
                    <td className="max-w-[140px] truncate px-5 py-2.5 font-medium" title={c.label}>
                      {c.label}
                    </td>
                    <td className="px-2 py-2.5 text-right">{fmtPct(c.precision, 0)}</td>
                    <td className="px-2 py-2.5 text-right">{fmtPct(c.recall, 0)}</td>
                    <td className="px-5 py-2.5 text-right text-muted">{fmtInt(c.support)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </Card>
      </div>
    </>
  )
}

function RegressionDetails({ result }: { result: RegressionResult }) {
  const m = result.metrics
  return (
    <>
      <div className="grid grid-cols-2 gap-3 md:grid-cols-3">
        <Stat label="R²" value={fmtNum(m.r2)} hint={m.r2 === null ? 'Needs at least 2 test rows' : `Explains ${fmtPct(Math.max(0, m.r2), 0)} of the variation`} />
        <Stat label="Mean absolute error" value={fmtNum(m.mae)} hint={`Baseline ${fmtNum(result.baseline.mae)}`} />
        <Stat label="RMSE" value={fmtNum(m.rmse)} hint={`Baseline ${fmtNum(result.baseline.rmse)}`} />
      </div>
      <Card>
        <CardHeader
          title="Actual vs. predicted"
          subtitle={`Each dot is a test row; the closer to the dashed line, the better.${result.scatter.sampled ? ' Showing a sample of 1,000.' : ''}`}
        />
        <div className="px-3 py-4">
          <ActualVsPredictedChart actual={result.scatter.actual} predicted={result.scatter.predicted} target={result.target} />
        </div>
      </Card>
    </>
  )
}

// ---- training details (CV, SMOTE, outliers) --------------------------------

const CV_LABEL: Record<string, string> = { accuracy: 'Accuracy', f1_macro: 'F1 (macro)', r2: 'R²', mae: 'MAE' }

function TrainingDetails({ result }: { result: TrainResult }) {
  const cv = result.cv
  const primary = cv ? cv.metrics[cv.primary] : null
  const isPct = cv?.primary === 'accuracy'
  const fmt = (v: number) => (isPct ? fmtPct(v) : fmtNum(v))
  const testScore = result.problem_type === 'classification' ? result.metrics.accuracy : result.metrics.r2

  return (
    <div className="grid items-start gap-6 lg:grid-cols-5">
      {cv && primary && (
        <Card className="lg:col-span-3">
          <CardHeader
            title="Cross-validation"
            subtitle={`${cv.folds} models trained on different slices of the training rows, each scored on the slice it didn't see.`}
          />
          <div className="px-5 pt-4">
            <div className="flex flex-wrap gap-x-8 gap-y-2">
              {Object.entries(cv.metrics).map(([name, m]) => (
                <div key={name}>
                  <div className="text-xs font-medium uppercase tracking-wide text-muted">{CV_LABEL[name] ?? name}</div>
                  <div className="tabular text-xl font-semibold">
                    {name === 'accuracy' || name === 'f1_macro' ? fmtPct(m.mean) : fmtNum(m.mean)}
                    <span className="ml-1 text-sm font-normal text-muted">
                      ± {name === 'accuracy' || name === 'f1_macro' ? fmtPct(m.std) : fmtNum(m.std)}
                    </span>
                  </div>
                </div>
              ))}
            </div>
            <p className="mt-2 text-sm text-ink-2">
              {testScore === null
                ? 'The test set is too small to compare with.'
                : Math.abs(primary.mean - testScore) <= Math.max(2 * primary.std, 0.03)
                ? `Consistent with the test set (${fmt(testScore)}).`
                : `The test set scored ${fmt(testScore)}, outside the usual cross-validation range. ${
                    testScore < primary.mean ? 'Expect results closer to that lower number.' : 'That split may be lucky; trust the average.'
                  }`}
            </p>
          </div>
          <div className="px-3 pb-3">
            <CvFoldsChart scores={primary.scores} mean={primary.mean} percent={isPct} label={CV_LABEL[cv.primary] ?? cv.primary} />
          </div>
        </Card>
      )}

      {(result.smote || result.outliers.columns.length > 0) && (
        <Card className={cv ? 'lg:col-span-2' : 'lg:col-span-5'}>
          <CardHeader title="Data preparation" subtitle="What changed in the training rows before fitting." />
          <div className="space-y-5 px-5 py-4 text-sm">
            {result.smote && (
              <div>
                <div className="font-medium">Class balancing (SMOTE)</div>
                <table className="tabular mt-2 w-full">
                  <thead>
                    <tr className="text-left text-xs uppercase tracking-wide text-muted">
                      <th className="py-1 font-medium">Class</th>
                      <th className="py-1 text-right font-medium">Before</th>
                      <th className="py-1 text-right font-medium">After</th>
                    </tr>
                  </thead>
                  <tbody>
                    {result.smote.before.map((b, i) => (
                      <tr key={b.label} className="border-t border-line">
                        <td className="max-w-[140px] truncate py-1.5" title={b.label}>
                          {b.label}
                        </td>
                        <td className="py-1.5 text-right text-ink-2">{fmtInt(b.count)}</td>
                        <td className="py-1.5 text-right">
                          {fmtInt(result.smote!.after[i].count)}
                          {result.smote!.after[i].count > b.count && (
                            <span className="ml-1 text-xs text-good">+{fmtInt(result.smote!.after[i].count - b.count)}</span>
                          )}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
                <p className="mt-2 text-xs text-muted">Synthetic rows are only used for fitting. The test set keeps its real class mix.</p>
              </div>
            )}
            {result.outliers.columns.length > 0 && (
              <div>
                <div className="font-medium">{OUTLIER_LABEL[result.outliers.mode]}</div>
                <ul className="mt-2 space-y-1">
                  {result.outliers.columns.map((c) => (
                    <li key={c.column} className="flex justify-between gap-3">
                      <span className="truncate" title={c.column}>
                        {c.column}
                      </span>
                      <span className="tabular shrink-0 text-ink-2">
                        {fmtInt(c.outliers)} outside {fmtNum(c.lower)} – {fmtNum(c.upper)}
                      </span>
                    </li>
                  ))}
                </ul>
                {result.outliers.mode === 'keep' && (
                  <p className="mt-2 text-xs text-muted">Detected only. Choose Cap or Remove in the setup to act on them.</p>
                )}
              </div>
            )}
          </div>
        </Card>
      )}
    </div>
  )
}

// ---- what-if ---------------------------------------------------------------

function WhatIfCard({ result }: { result: TrainResult }) {
  const inputs = useStore((s) => s.predictionInputs)
  const [feature, setFeature] = useState(() => result.feature_importance.items[0]?.feature ?? result.features[0])
  const values = inputs ?? initialValues(result.input_schema)
  const key = `${result.seconds}|${feature}|${JSON.stringify(values)}`
  const { data, error, loading } = useWorker<WhatIf>(key, () => python.whatIf(values, feature))
  const classification = result.problem_type === 'classification'
  const ordered = result.feature_importance.items.map((i) => i.feature).filter((f) => result.features.includes(f))

  return (
    <Card>
      <CardHeader
        title="What if…?"
        subtitle={
          inputs
            ? 'How the prediction for your case in “Try it” changes as one column varies, with every other column held fixed.'
            : 'How the prediction for a typical case changes as one column varies. Make a prediction in “Try it” to use your own case.'
        }
        action={
          <label className="flex items-center gap-2 text-sm">
            <span className="text-muted">Vary</span>
            <select value={feature} onChange={(e) => setFeature(e.target.value)} className="rounded-lg border border-line bg-surface px-3 py-1.5 text-sm">
              {ordered.map((f) => (
                <option key={f} value={f}>
                  {f}
                </option>
              ))}
            </select>
          </label>
        }
      />
      {error ? (
        <p className="px-5 py-6 text-sm text-bad">{error}</p>
      ) : !data ? (
        <p className="flex items-center gap-2 px-5 py-10 text-sm text-muted">
          <Spinner /> Calculating…
        </p>
      ) : (
        <div className={loading ? 'opacity-60 transition-opacity' : undefined}>
          <p className="px-5 pt-4 text-sm text-ink-2">{whatIfSummary(data, classification)}</p>
          <div className="px-3 py-3">
            <WhatIfChart data={data} probability={classification} />
          </div>
        </div>
      )}
    </Card>
  )
}

/** One sentence describing the sweep: the range covered and where the answer flips. */
function whatIfSummary(d: WhatIf, classification: boolean): string {
  const show = (v: number | string) => (typeof v === 'number' ? fmtNum(v) : `“${v}”`)
  const s = d.series[0]
  const lo = Math.min(...s.values)
  const hi = Math.max(...s.values)
  if (!classification) {
    if (hi - lo < 1e-9) return `Changing ${d.feature} doesn't move the prediction for this case.`
    const at = (v: number) => show(d.values[s.values.indexOf(v)])
    return `Across this range the predicted ${s.label} goes from ${fmtNum(lo)} (at ${at(lo)}) to ${fmtNum(hi)} (at ${at(hi)}).`
  }
  const flips: string[] = []
  d.predicted?.forEach((p, i) => {
    if (i > 0 && p !== d.predicted![i - 1]) flips.push(`“${p}” from ${show(d.values[i])}`)
  })
  const range =
    hi - lo < 0.005
      ? `The chance of “${s.label}” barely moves (${fmtPct(lo, 0)}).`
      : `The chance of “${s.label}” ranges from ${fmtPct(lo, 0)} to ${fmtPct(hi, 0)}.`
  if (d.kind === 'categorical' || flips.length === 0) {
    const classes = new Set(d.predicted)
    return classes.size === 1 ? `${range} The prediction stays “${[...classes][0]}” throughout.` : range
  }
  return `${range} The prediction changes to ${flips.slice(0, 3).join(', then ')}${flips.length > 3 ? '…' : ''}.`
}

// ---- prediction ------------------------------------------------------------

type Values = Record<string, string>

function initialValues(schema: InputField[]): Values {
  return Object.fromEntries(schema.map((f) => [f.name, f.default === null ? '' : String(f.default)]))
}

function PredictPanel({ result }: { result: TrainResult }) {
  const { predict, prediction, busy } = useStore()
  const [values, setValues] = useState<Values>(() => initialValues(result.input_schema))
  const fields = [...result.input_schema].sort(
    (a, b) =>
      result.feature_importance.items.findIndex((f) => f.feature === a.name) -
      result.feature_importance.items.findIndex((f) => f.feature === b.name),
  )

  return (
    <Card className="lg:col-span-2">
      <CardHeader title="Try it" subtitle="Fill in a new case and see what the model predicts. Most important columns first." />
      <form
        className="space-y-3 px-5 py-4"
        onSubmit={(e) => {
          e.preventDefault()
          void predict(values)
        }}
      >
        <div className="max-h-[360px] space-y-3 overflow-y-auto pr-1">
          {fields.map((f) => (
            <label key={f.name} className="block">
              <span className="flex justify-between gap-2 text-sm">
                <span className="truncate font-medium" title={f.name}>
                  {f.name}
                </span>
                {f.kind === 'numeric' && f.min !== null && (
                  <span className="tabular shrink-0 text-xs text-muted">
                    {fmtNum(f.min)} – {fmtNum(f.max)}
                  </span>
                )}
              </span>
              {f.kind === 'numeric' ? (
                <input
                  type="number"
                  step={f.integer ? 1 : 'any'}
                  value={values[f.name]}
                  onChange={(e) => setValues({ ...values, [f.name]: e.target.value })}
                  className="tabular mt-1 block w-full rounded-lg border border-line bg-surface px-3 py-1.5 text-sm"
                />
              ) : (
                <select
                  value={values[f.name]}
                  onChange={(e) => setValues({ ...values, [f.name]: e.target.value })}
                  className="mt-1 block w-full rounded-lg border border-line bg-surface px-3 py-1.5 text-sm"
                >
                  {f.options.map((o) => (
                    <option key={o} value={o}>
                      {o}
                    </option>
                  ))}
                </select>
              )}
            </label>
          ))}
        </div>
        <div className="flex gap-2 pt-1">
          <Button type="submit" disabled={busy === 'predicting'} className="flex-1">
            {busy === 'predicting' ? <Spinner /> : null} Predict
          </Button>
          <Button type="button" variant="secondary" onClick={() => setValues(initialValues(result.input_schema))}>
            Reset
          </Button>
        </div>
      </form>

      {prediction && (
        <div className="border-t border-line px-5 py-4" aria-live="polite">
          <p className="text-sm text-muted">Prediction for {result.target}</p>
          <p className="tabular mt-0.5 text-3xl font-semibold text-brand">
            {typeof prediction.prediction === 'number' ? fmtNum(prediction.prediction) : prediction.prediction}
          </p>
          {prediction.probabilities && (
            <div className="mt-3">
              <p className="mb-2 text-xs font-medium uppercase tracking-wide text-muted">How sure it is</p>
              <ProbabilityBars items={prediction.probabilities} />
            </div>
          )}
        </div>
      )}
    </Card>
  )
}
