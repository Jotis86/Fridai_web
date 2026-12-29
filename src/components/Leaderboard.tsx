import { useState } from 'react'
import { fmtNum, fmtPct } from '../format'
import { comparisonConfig, modelSpec, useStore } from '../store'
import type { Leaderboard, LeaderboardConfig, LeaderboardMetric, LeaderboardRow, Scaling } from '../types'
import { useDebounced, useWorker } from '../useWorker'
import { python } from '../worker/api'
import { cx } from './cx'
import { Badge, Button, Card, CardHeader, Spinner } from './ui'

const METRIC_LABEL: Record<LeaderboardMetric, string> = { accuracy: 'Accuracy', f1_macro: 'F1 (macro)', r2: 'R²', mae: 'MAE' }
const SCALING_LABEL: Record<Scaling, string> = { none: 'None', standard: 'Standard', minmax: 'Min-max', robust: 'Robust' }

const fmtMetric = (metric: LeaderboardMetric, v: number | null | undefined) =>
  v == null ? '—' : metric === 'accuracy' || metric === 'f1_macro' ? fmtPct(v) : fmtNum(v)
const fmtSeconds = (s: number) => (s < 0.01 ? '<0.01 s' : `${s.toFixed(2)} s`)

export function LeaderboardSection() {
  const s = useStore()
  const { comparing, leaderboard } = s
  return (
    <Card>
      <CardHeader
        title="Not sure which algorithm?"
        subtitle="Train them all with their default settings on the same rows, and see which one works best on your data."
        action={
          comparing ? (
            <Button variant="secondary" onClick={s.cancelComparison} disabled={comparing.cancelling}>
              Cancel
            </Button>
          ) : (
            <Button variant="secondary" onClick={() => s.compareModels()} disabled={s.busy !== null || s.features.length === 0}>
              Compare all models
            </Button>
          )
        }
      />
      {!comparing && !leaderboard && s.features.length > 0 && <TimeEstimate />}
      {comparing && <Progress />}
      {leaderboard && <Results data={leaderboard.data} />}
    </Card>
  )
}

const fmtDuration = (seconds: number) => (seconds < 90 ? `${Math.max(1, Math.round(seconds))} s` : `${Math.round(seconds / 60)} min`)

function TimeEstimate() {
  const config = JSON.stringify(comparisonConfig(useStore()))
  const key = useDebounced(config)
  const { data, loading } = useWorker(key, () => python.leaderboardEstimate(JSON.parse(key!) as LeaderboardConfig))
  if (loading || key !== config) return <p className="px-5 py-4 text-sm text-muted">Estimating the time…</p>
  if (!data) return null
  return (
    <p className="px-5 py-4 text-sm text-ink-2" aria-label="Estimated time">
      Estimated time: <b className="tabular font-medium">{fmtDuration(data.low)} to {fmtDuration(data.high)}</b>, depending on your computer.{' '}
      {data.high >= 10 && `Most of it is ${data.slowest}. `}You can cancel between models.
    </p>
  )
}

function Progress() {
  const { caps, problemType, comparing } = useStore()
  const { done, total, key, cancelling } = comparing!
  const label = cancelling ? 'Cancelling, finishing the current model' : key === null ? 'Preparing the data' : key === 'baseline' ? 'Scoring the baseline' : `Training ${modelSpec(caps, problemType, key)?.label ?? key}`
  return (
    <div className="px-5 py-5">
      <div className="flex items-center justify-between gap-3 text-sm">
        <span className="flex items-center gap-2" role="status">
          <Spinner /> {label}…
        </span>
        {total > 0 && (
          <span className="tabular text-muted">
            {done} of {total}
          </span>
        )}
      </div>
      <div
        role="progressbar"
        aria-label="Comparison progress"
        aria-valuemin={0}
        aria-valuemax={total || 1}
        aria-valuenow={done}
        className="mt-2 h-2 overflow-hidden rounded-full bg-surface-2"
      >
        <div className="h-full rounded-full bg-brand transition-[width]" style={{ width: `${total ? (done / total) * 100 : 0}%` }} />
      </div>
    </div>
  )
}

interface Column {
  id: string
  label: string
  value: (r: LeaderboardRow) => number | string
  render: (r: LeaderboardRow) => string
  /** Direction of the first click: best values on top. */
  ascending?: boolean
}

function buildColumns({ primary, secondary }: Leaderboard): Column[] {
  const cv = (m: LeaderboardMetric): Column => ({
    id: `cv-${m}`,
    label: `CV ${METRIC_LABEL[m]}`,
    value: (r) => r.cv[m]?.mean ?? NaN,
    render: (r) => `${fmtMetric(m, r.cv[m]?.mean)} ± ${fmtMetric(m, r.cv[m]?.std)}`,
    ascending: m === 'mae',
  })
  return [
    cv(primary),
    cv(secondary),
    { id: 'test', label: `Test ${METRIC_LABEL[primary]}`, value: (r) => r.test[primary] ?? NaN, render: (r) => fmtMetric(primary, r.test[primary]) },
    {
      id: 'scaling',
      label: 'Scaling',
      value: (r) => (r.scaling ? SCALING_LABEL[r.scaling] : ''),
      render: (r) => (r.scaling ? SCALING_LABEL[r.scaling] : '—'),
      ascending: true,
    },
    { id: 'time', label: 'Train time', value: (r) => r.fit_seconds, render: (r) => fmtSeconds(r.fit_seconds), ascending: true },
  ]
}

function Verdict({ data }: { data: Leaderboard }) {
  const name = (key: string | null) => data.rows.find((r) => r.key === key)?.label ?? ''
  const metric = METRIC_LABEL[data.primary]
  if (data.verdict === 'no_signal') {
    return (
      <p>
        <Badge tone="warn">! No clear signal</Badge> No model is clearly better than the baseline. The selected columns may not carry enough
        information about the target.
      </p>
    )
  }
  if (data.verdict === 'tie') {
    return (
      <p>
        <Badge tone="brand">Technical tie</Badge> {data.tied.map(name).join(', ')} score within one standard deviation in cross-validation, so
        the difference may be chance. We suggest <b>{name(data.suggested)}</b>, the{' '}
        {data.suggested_reason === 'simplest' ? 'simplest' : 'fastest to train'} of them.
      </p>
    )
  }
  return (
    <p>
      <Badge tone="good">✓ Clear winner</Badge> <b>{name(data.winner)}</b> has the best cross-validation {metric}, by more than one standard
      deviation.
    </p>
  )
}

// Stays in view while the metrics scroll sideways on narrow screens, so it needs a solid background.
const ACTION_CELL = 'sticky right-0 py-2.5 pr-3 pl-1.5 text-right sm:pr-5'

function Results({ data }: { data: Leaderboard }) {
  const { trainCompared, busy } = useStore()
  const columns = buildColumns(data)
  const [sort, setSort] = useState({ id: columns[0].id, ascending: Boolean(columns[0].ascending) })
  const column = columns.find((c) => c.id === sort.id) ?? columns[0]
  const rows = [...data.rows].sort((a, b) => {
    const [x, y] = [column.value(a), column.value(b)]
    const order = typeof x === 'string' ? x.localeCompare(String(y)) : x - Number(y)
    return sort.ascending ? order : -order
  })
  const badge = (key: string) =>
    key === data.winner ? (
      <Badge tone="good">Best</Badge>
    ) : data.tied.includes(key) ? (
      <Badge tone="brand">{key === data.suggested ? 'Tie · suggested' : 'Tie'}</Badge>
    ) : null

  return (
    <div>
      <div className="space-y-2 px-5 py-4 text-sm leading-relaxed">
        <Verdict data={data} />
        {data.problem_type === 'classification' && data.primary === 'f1_macro' && (
          <p className="text-muted">Ranked by F1 (macro) because the classes are imbalanced: accuracy would favour models that ignore the rare ones.</p>
        )}
      </div>
      <div className="relative overflow-x-auto border-t border-line">
        <table className="tabular w-full text-sm whitespace-nowrap" aria-label="Model comparison">
          <thead>
            <tr className="border-b border-line text-left text-xs text-muted">
              <th className="py-2.5 pr-2 pl-5 font-medium">Model</th>
              {columns.map((c) => {
                const active = c.id === column.id
                return (
                  <th key={c.id} className="px-1.5 py-2.5 align-bottom font-medium whitespace-normal" aria-sort={active ? (sort.ascending ? 'ascending' : 'descending') : 'none'}>
                    <button
                      className={cx('hover:text-ink', active && 'text-ink')}
                      onClick={() => setSort({ id: c.id, ascending: active ? !sort.ascending : Boolean(c.ascending) })}
                    >
                      {c.label} <span aria-hidden="true">{active ? (sort.ascending ? '↑' : '↓') : '↕'}</span>
                    </button>
                  </th>
                )
              })}
              <th className="py-2.5 pr-5 pl-1.5">
                <span className="sr-only">Action</span>
              </th>
            </tr>
          </thead>
          <tbody>
            {rows.map((r) => (
              <tr key={r.key} className={cx('border-b border-line', r.key === data.suggested && 'bg-brand-soft/40')}>
                <th scope="row" className="py-2.5 pr-2 pl-5 text-left font-medium max-sm:whitespace-normal">
                  <div>{r.label}</div>
                  {badge(r.key)}
                </th>
                {columns.map((c) => (
                  <td key={c.id} className="px-1.5 py-2.5">
                    {c.render(r)}
                  </td>
                ))}
                <td className={cx(ACTION_CELL, r.key === data.suggested ? 'bg-[color-mix(in_srgb,var(--brand-soft)_40%,var(--surface))]' : 'bg-surface')}>
                  <Button
                    variant={r.key === data.suggested ? 'primary' : 'secondary'}
                    className="px-2.5 py-1 text-xs"
                    disabled={busy !== null}
                    onClick={() => trainCompared(r.key)}
                    aria-label={`Train ${r.label}`}
                  >
                    Train
                  </Button>
                </td>
              </tr>
            ))}
            {data.skipped.map((m) => (
              <tr key={m.key} className="border-b border-line text-muted">
                <th scope="row" className="py-2.5 pr-2 pl-5 text-left font-medium">
                  {m.label}
                </th>
                <td colSpan={columns.length + 1} className="px-1.5 py-2.5 whitespace-normal">
                  {m.reason}
                </td>
              </tr>
            ))}
            <tr className="text-muted">
              <th scope="row" className="py-2.5 pr-2 pl-5 text-left font-medium">
                <div>Baseline</div>
                <div className="text-xs font-normal whitespace-normal">{data.baseline.label}</div>
              </th>
              {columns.map((c) => (
                <td key={c.id} className="px-1.5 py-2.5">
                  {c.render(data.baseline)}
                </td>
              ))}
              <td />
            </tr>
          </tbody>
        </table>
      </div>
      <p className="border-t border-line px-5 py-3 text-xs text-muted">
        CV: average ± standard deviation over {data.folds} folds of the training rows. The ranking uses it instead of the test score, so the
        test set stays a fair final check.
      </p>
      {data.notes.length > 0 && (
        <ul className="px-5 pb-3 text-xs text-muted">
          {data.notes.map((n) => (
            <li key={n}>• {n}</li>
          ))}
        </ul>
      )}
    </div>
  )
}
