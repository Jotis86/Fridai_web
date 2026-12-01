import { useState, type ReactNode } from 'react'
import { ActualVsPredictedChart, ConfusionMatrixChart, ImportanceChart, ProbabilityBars } from '../components/charts'
import { Badge, Button, Card, CardHeader, Spinner, Stat } from '../components/ui'
import { fmtInt, fmtNum, fmtPct } from '../format'
import { useStore } from '../store'
import type { ClassificationResult, InputField, RegressionResult, TrainResult } from '../types'

export function ResultsStep() {
  const result = useStore((s) => s.result)!
  const goTo = useStore((s) => s.goTo)

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="text-sm text-muted">
            {result.model} · {result.problem_type} · trained in {result.seconds < 1 ? '<1' : result.seconds.toFixed(1)} s
          </p>
          <h1 className="text-2xl font-semibold tracking-tight">Predicting “{result.target}”</h1>
        </div>
        <Button variant="secondary" onClick={() => goTo('train')}>
          ← Change setup
        </Button>
      </div>

      <Headline result={result} />

      {result.notes.length > 0 && (
        <ul className="space-y-1 text-sm text-muted">
          {result.notes.map((n) => (
            <li key={n}>• {n}</li>
          ))}
        </ul>
      )}

      {result.problem_type === 'classification' ? <ClassificationDetails result={result} /> : <RegressionDetails result={result} />}

      <div className="grid items-start gap-6 lg:grid-cols-5">
        <Card className="lg:col-span-3">
          <CardHeader
            title="What drives the predictions"
            subtitle="How much the model relies on each column (Random Forest importance, adds up to 100%)"
          />
          <div className="px-3 py-4">
            {result.feature_importance.length ? <ImportanceChart data={result.feature_importance} /> : <p className="px-2 text-sm text-muted">Not available.</p>}
          </div>
        </Card>
        <PredictPanel key={`${result.target}-${result.seconds}`} result={result} />
      </div>
    </div>
  )
}

// ---- headline --------------------------------------------------------------

function Headline({ result }: { result: TrainResult }) {
  let verdict: { good: boolean; text: string }
  let sentence: ReactNode

  if (result.problem_type === 'classification') {
    const lift = result.metrics.accuracy - result.baseline.accuracy
    verdict = lift > 0.02 ? { good: true, text: 'Better than guessing' } : { good: false, text: 'No better than guessing' }
    sentence = (
      <>
        On <b>{fmtInt(result.n_test)}</b> rows it had never seen, the model was right <b>{fmtPct(result.metrics.accuracy)}</b> of the
        time. Always guessing “{result.baseline.value}” would be right {fmtPct(result.baseline.accuracy)}.
      </>
    )
  } else {
    const { r2, mae } = result.metrics
    verdict = r2 > 0.1 ? { good: true, text: 'Better than guessing' } : { good: false, text: 'No better than guessing' }
    sentence = (
      <>
        On <b>{fmtInt(result.n_test)}</b> rows it had never seen, predictions are off by <b>{fmtNum(mae)}</b> on average. Always guessing
        the average ({fmtNum(result.baseline.value)}) would be off by {fmtNum(result.baseline.mae)}.
      </>
    )
  }

  return (
    <div className="rounded-2xl border border-line bg-surface p-5">
      <Badge tone={verdict.good ? 'good' : 'warn'}>{verdict.good ? '✓ ' : '! '}{verdict.text}</Badge>
      <p className="mt-3 text-lg leading-relaxed text-pretty">{sentence}</p>
      {!verdict.good && (
        <p className="mt-2 text-sm text-muted">
          The selected columns may not carry enough signal. Try adding more columns, or check that the target is what you expect.
        </p>
      )}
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
        <Stat label="R²" value={fmtNum(m.r2)} hint={`Explains ${fmtPct(Math.max(0, m.r2), 0)} of the variation`} />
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
      result.feature_importance.findIndex((f) => f.feature === a.name) - result.feature_importance.findIndex((f) => f.feature === b.name),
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
