import { useRef, useState } from 'react'
import { Badge, Button, Card, CardHeader, Spinner, Stat } from '../components/ui'
import { cx } from '../components/cx'
import { fmtInt, fmtNum } from '../format'
import { useStore } from '../store'
import type { ColumnInfo, ColumnWarning, Profile } from '../types'

const WARNING_LABEL: Record<ColumnWarning, string> = {
  constant: 'Constant',
  high_missing: 'Mostly empty',
  id_like: 'Looks like an ID',
  high_cardinality: 'Too many categories',
  datetime: 'Date',
}

export function DataStep() {
  const profile = useStore((s) => s.profile)
  return profile ? <ProfileView profile={profile} /> : <Welcome />
}

// ---- before any data -------------------------------------------------------

function Welcome() {
  const { runtime, caps, busy, loadSample } = useStore()
  const samples = caps?.samples ?? []
  const ready = runtime === 'ready'

  return (
    <div className="mx-auto max-w-4xl">
      <div className="py-8 text-center sm:py-12">
        <img src="/frida.png" alt="" width={96} height={96} className="mx-auto mb-5 size-24 rounded-3xl shadow-sm" />
        <h1 className="text-3xl font-semibold tracking-tight text-balance sm:text-4xl">
          Train a machine-learning model on your data, right in your browser
        </h1>
        <p className="mx-auto mt-4 max-w-2xl text-base text-ink-2 text-pretty">
          Upload a CSV, pick what you want to predict and FridAI builds, evaluates and explains a model. No code, no sign-up.
        </p>
        <p className="mt-3 inline-flex items-center gap-2 rounded-full bg-good-soft px-3 py-1 text-sm text-good">
          <LockIcon /> Your data never leaves this device. Python runs locally.
        </p>
      </div>

      <DropZone disabled={!ready || busy !== null} />

      <div className="mt-10">
        <h2 className="text-sm font-semibold uppercase tracking-wide text-muted">Or try an example</h2>
        <div className="mt-3 grid gap-3 sm:grid-cols-3">
          {(samples.length ? samples : PLACEHOLDER_SAMPLES).map((s) => (
            <button
              key={s.key}
              disabled={!ready || busy !== null}
              onClick={() => loadSample(s.key)}
              className="group rounded-xl border border-line bg-surface p-4 text-left transition-colors hover:border-brand disabled:cursor-not-allowed disabled:opacity-60 disabled:hover:border-line"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="font-medium">{s.title}</span>
                <Badge tone="brand">{s.task}</Badge>
              </div>
              <p className="mt-1.5 text-sm text-muted">{s.description}</p>
            </button>
          ))}
        </div>
      </div>
    </div>
  )
}

const PLACEHOLDER_SAMPLES = [
  { key: 'iris', title: 'Iris flowers', description: 'Predict the species (3 classes).', task: 'classification' },
  { key: 'churn', title: 'Customer churn (synthetic)', description: 'Predict whether a customer leaves.', task: 'classification' },
  { key: 'diabetes', title: 'Diabetes progression', description: 'Predict disease progression after one year.', task: 'regression' },
]

function DropZone({ disabled }: { disabled: boolean }) {
  const { loadFile, busy, runtime, runtimeMessage } = useStore()
  const input = useRef<HTMLInputElement>(null)
  const [over, setOver] = useState(false)

  const pick = (files: FileList | null) => {
    const file = files?.[0]
    if (file) void loadFile(file)
  }

  return (
    <div
      onDragOver={(e) => {
        e.preventDefault()
        if (!disabled) setOver(true)
      }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => {
        e.preventDefault()
        setOver(false)
        if (!disabled) pick(e.dataTransfer.files)
      }}
      className={cx(
        'flex flex-col items-center justify-center rounded-2xl border-2 border-dashed px-6 py-12 text-center transition-colors',
        over ? 'border-brand bg-brand-soft' : 'border-line bg-surface',
      )}
    >
      {busy === 'loading-data' ? (
        <p className="flex items-center gap-2 text-ink-2">
          <Spinner /> Reading your data…
        </p>
      ) : runtime === 'loading' ? (
        <>
          <p className="flex items-center gap-2 font-medium text-ink-2">
            <Spinner className="text-brand" /> {runtimeMessage}…
          </p>
          <p className="mt-2 max-w-md text-sm text-muted">
            The first visit downloads Python and scikit-learn (about 30 MB). Your browser caches them for next time.
          </p>
        </>
      ) : runtime === 'error' ? (
        <p className="max-w-md text-sm text-bad">
          Python couldn't start: {runtimeMessage}. Check your connection and reload the page.
        </p>
      ) : (
        <>
          <UploadIcon />
          <p className="mt-3 font-medium">Drop a CSV file here</p>
          <p className="mt-1 text-sm text-muted">Comma, semicolon or tab separated · first row is the header</p>
          <Button className="mt-4" onClick={() => input.current?.click()} disabled={disabled}>
            Choose file
          </Button>
          <input
            ref={input}
            type="file"
            accept=".csv,.tsv,.txt,text/csv"
            className="sr-only"
            onChange={(e) => {
              pick(e.target.files)
              e.target.value = ''
            }}
          />
        </>
      )}
    </div>
  )
}

// ---- after loading ---------------------------------------------------------

function ProfileView({ profile }: { profile: Profile }) {
  const { goTo, resetData } = useStore()
  const flagged = profile.column_info.filter((c) => c.warnings.length > 0)

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="text-sm text-muted">Dataset</p>
          <h1 className="text-2xl font-semibold tracking-tight">{profile.name}</h1>
        </div>
        <div className="flex gap-2">
          <Button variant="ghost" onClick={resetData}>
            Load another
          </Button>
          <Button variant="secondary" onClick={() => goTo('explore')}>
            Explore data
          </Button>
          <Button onClick={() => goTo('train')}>Continue to training →</Button>
        </div>
      </div>

      <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
        <Stat label="Rows" value={fmtInt(profile.rows)} />
        <Stat label="Columns" value={fmtInt(profile.columns)} />
        <Stat
          label="Missing cells"
          value={fmtInt(profile.missing_cells)}
          hint={profile.missing_cells ? `${profile.missing_pct.toFixed(1)}% of all values` : 'None, nice'}
        />
        <Stat
          label="Duplicate rows"
          value={fmtInt(profile.duplicate_rows)}
          hint={`${profile.memory_mb < 1 ? '<1' : profile.memory_mb.toFixed(1)} MB in memory`}
        />
      </div>

      {flagged.length > 0 && (
        <div className="rounded-xl border border-warn/30 bg-warn-soft px-4 py-3 text-sm text-warn">
          <span className="font-medium">Heads up:</span>{' '}
          {flagged.length === 1 ? '1 column has' : `${flagged.length} columns have`} quality flags. Flagged ID, constant and date columns are
          left out of training by default; you can change that in the next step.
        </div>
      )}

      <Card>
        <CardHeader title="Columns" subtitle="Type, completeness and a quick summary of each column" />
        <div className="overflow-x-auto">
          <table className="w-full min-w-[720px] text-sm">
            <thead>
              <tr className="border-b border-line text-left text-xs uppercase tracking-wide text-muted">
                <th className="px-5 py-2.5 font-medium">Column</th>
                <th className="px-3 py-2.5 font-medium">Type</th>
                <th className="px-3 py-2.5 font-medium">Missing</th>
                <th className="px-3 py-2.5 text-right font-medium">Unique</th>
                <th className="px-3 py-2.5 font-medium">Summary</th>
                <th className="px-5 py-2.5 font-medium">Flags</th>
              </tr>
            </thead>
            <tbody>
              {profile.column_info.map((c) => (
                <ColumnRow key={c.name} column={c} />
              ))}
            </tbody>
          </table>
        </div>
      </Card>

      <Card>
        <CardHeader title="Preview" subtitle={`First ${Math.min(profile.rows, profile.preview.rows.length)} rows`} />
        <div className="max-h-[420px] overflow-auto">
          <table className="w-full text-sm">
            <thead className="sticky top-0 bg-surface">
              <tr className="border-b border-line text-left">
                {profile.preview.columns.map((c) => (
                  <th key={c} className="px-4 py-2.5 font-medium whitespace-nowrap">
                    {c}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody className="tabular">
              {profile.preview.rows.map((row, i) => (
                <tr key={i} className="border-b border-line last:border-0">
                  {row.map((v, j) => (
                    <td key={j} className={cx('max-w-[220px] truncate px-4 py-2 whitespace-nowrap', v === null && 'text-muted italic')}>
                      {v === null ? 'missing' : typeof v === 'number' ? fmtNum(v) : v}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
    </div>
  )
}

function ColumnRow({ column: c }: { column: ColumnInfo }) {
  return (
    <tr className="border-b border-line last:border-0">
      <td className="max-w-[200px] truncate px-5 py-2.5 font-medium" title={c.name}>
        {c.name}
      </td>
      <td className="px-3 py-2.5">
        <Badge>{c.kind === 'numeric' ? 'Number' : c.kind === 'categorical' ? 'Text / category' : 'Date'}</Badge>
      </td>
      <td className="px-3 py-2.5">
        <div className="flex items-center gap-2">
          <span className="h-1.5 w-14 overflow-hidden rounded-full bg-surface-2" aria-hidden="true">
            <span className="block h-full rounded-full bg-warn" style={{ width: `${c.missing_pct}%` }} />
          </span>
          <span className={cx('tabular', c.missing ? 'text-ink' : 'text-muted')}>
            {c.missing ? `${c.missing_pct.toFixed(1)}%` : '0'}
          </span>
        </div>
      </td>
      <td className="tabular px-3 py-2.5 text-right">{fmtInt(c.unique)}</td>
      <td className="max-w-[280px] truncate px-3 py-2.5 text-ink-2">
        {c.stats ? (
          <span className="tabular">
            {fmtNum(c.stats.min)} – {fmtNum(c.stats.max)} · median {fmtNum(c.stats.median)}
          </span>
        ) : (
          c.top_values?.map((t) => t.value).join(', ')
        )}
      </td>
      <td className="px-5 py-2.5">
        <div className="flex flex-wrap gap-1">
          {c.warnings.map((w) => (
            <Badge key={w} tone="warn">
              {WARNING_LABEL[w]}
            </Badge>
          ))}
        </div>
      </td>
    </tr>
  )
}

function UploadIcon() {
  return (
    <svg className="size-10 text-brand" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.6" aria-hidden="true">
      <path d="M12 15V4m0 0-4 4m4-4 4 4" strokeLinecap="round" strokeLinejoin="round" />
      <path d="M4 15v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3" strokeLinecap="round" />
    </svg>
  )
}

function LockIcon() {
  return (
    <svg className="size-3.5" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2" aria-hidden="true">
      <rect x="5" y="11" width="14" height="9" rx="2" />
      <path d="M8 11V8a4 4 0 0 1 8 0v3" />
    </svg>
  )
}
