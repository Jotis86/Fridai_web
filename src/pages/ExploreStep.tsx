import { useCallback, useEffect, useState, type ReactNode } from 'react'
import { cx } from '../components/cx'
import { BoxPlotChart, CategoryBars, CorrelationHeatmap, ExploreScatter, HistogramChart, OutlierBars } from '../components/exploreCharts'
import { Badge, Button, Card, CardHeader, Segmented, Spinner, Stat } from '../components/ui'
import { fmtInt, fmtNum } from '../format'
import { useStore } from '../store'
import type { ColumnDetail, Correlations, OutliersOverview, Profile, ScatterData, Strength } from '../types'
import { python } from '../worker/api'

type Tab = 'columns' | 'correlations' | 'relationships' | 'outliers'

const STRENGTH_LABEL: Record<Strength, string> = { strong: 'Strong', moderate: 'Moderate', weak: 'Weak', none: 'None' }

/**
 * Run a worker call for a given key (e.g. the selected column) and keep its result.
 * Stale responses are ignored; the previous result stays on screen while the next loads.
 */
function useWorker<T>(key: string | null, fn: () => Promise<T>) {
  const [state, setState] = useState<{ key: string; data?: T; error?: string } | null>(null)
  useEffect(() => {
    if (key === null) return
    let live = true
    fn().then(
      (data) => live && setState({ key, data }),
      (err: unknown) => live && setState({ key, error: err instanceof Error ? err.message : String(err) }),
    )
    return () => {
      live = false
    }
    // `fn` is rebuilt every render; `key` captures everything it depends on.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key])
  const current = state?.key === key ? state : null
  return {
    data: current ? (current.data ?? null) : (state?.data ?? null),
    error: current?.error ?? null,
    loading: key !== null && current === null,
  }
}

/** Identifies the loaded dataset, so cached results reset when it changes. */
const datasetKey = (p: Profile | null) => (p ? `${p.name}|${p.rows}|${p.columns}` : '')

export function ExploreStep() {
  const profile = useStore((s) => s.profile)!
  const goTo = useStore((s) => s.goTo)
  const numeric = profile.column_info.filter((c) => c.kind === 'numeric')
  const categorical = profile.column_info.filter((c) => c.kind === 'categorical')

  const [tab, setTab] = useState<Tab>('columns')
  // Start on the first useful column, not an ID or a constant.
  const [column, setColumn] = useState(
    () =>
      (profile.column_info.find((c) => c.default_feature) ?? profile.column_info.find((c) => c.kind !== 'datetime') ?? profile.column_info[0])
        .name,
  )
  const [pair, setPair] = useState<{ x: string; y: string }>(() => ({
    x: numeric[0]?.name ?? '',
    y: numeric[1]?.name ?? numeric[0]?.name ?? '',
  }))

  const inspectColumn = useCallback((name: string) => {
    setColumn(name)
    setTab('columns')
  }, [])
  const inspectPair = useCallback((x: string, y: string) => {
    setPair({ x, y })
    setTab('relationships')
  }, [])

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-end justify-between gap-4">
        <div>
          <p className="text-sm text-muted">{profile.name}</p>
          <h1 className="text-2xl font-semibold tracking-tight">Explore your data</h1>
        </div>
        <div className="flex gap-2">
          <Button variant="secondary" onClick={() => goTo('data')}>
            ← Data overview
          </Button>
          <Button onClick={() => goTo('train')}>Continue to training →</Button>
        </div>
      </div>

      <div className="overflow-x-auto">
        <Segmented<Tab>
          label="Exploration view"
          value={tab}
          onChange={setTab}
          options={[
            { value: 'columns', label: 'Columns' },
            { value: 'correlations', label: 'Correlations' },
            { value: 'relationships', label: 'Relationships' },
            { value: 'outliers', label: 'Outliers' },
          ]}
        />
      </div>

      {tab === 'columns' && <ColumnsView profile={profile} column={column} onColumn={setColumn} />}
      {tab === 'correlations' &&
        (numeric.length >= 2 ? <CorrelationsView onPick={inspectPair} /> : <Empty>Correlations need at least two numeric columns.</Empty>)}
      {tab === 'relationships' &&
        (numeric.length >= 2 ? (
          <RelationshipsView numeric={numeric.map((c) => c.name)} categorical={categorical.map((c) => c.name)} pair={pair} onPair={setPair} />
        ) : (
          <Empty>Scatter plots need at least two numeric columns.</Empty>
        ))}
      {tab === 'outliers' && <OutliersView onPick={inspectColumn} />}
    </div>
  )
}

function Empty({ children }: { children: ReactNode }) {
  return <Card className="px-5 py-10 text-center text-sm text-muted">{children}</Card>
}

function Loading() {
  return (
    <p className="flex items-center gap-2 px-5 py-10 text-sm text-muted">
      <Spinner /> Calculating…
    </p>
  )
}

function ErrorText({ children }: { children: ReactNode }) {
  return <p className="px-5 py-6 text-sm text-bad">{children}</p>
}

// ---- columns -----------------------------------------------------------------

function ColumnsView({ profile, column, onColumn }: { profile: Profile; column: string; onColumn: (c: string) => void }) {
  const columns = profile.column_info.filter((c) => c.kind !== 'datetime')
  const { data, error, loading } = useWorker<ColumnDetail>(`${datasetKey(profile)}|${column}`, () => python.exploreColumn(column))

  return (
    <div className="grid items-start gap-6 lg:grid-cols-[220px_1fr]">
      {/* Mobile: dropdown. Desktop: list. */}
      <label className="block lg:hidden">
        <span className="text-sm font-medium">Column</span>
        <select value={column} onChange={(e) => onColumn(e.target.value)} className="mt-1.5 block w-full rounded-lg border border-line bg-surface px-3 py-2 text-sm">
          {columns.map((c) => (
            <option key={c.name} value={c.name}>
              {c.name}
            </option>
          ))}
        </select>
      </label>
      <Card className="hidden max-h-[640px] overflow-y-auto py-1.5 lg:block">
        <ul aria-label="Columns">
          {columns.map((c) => (
            <li key={c.name}>
              <button
                onClick={() => onColumn(c.name)}
                aria-current={c.name === column ? 'true' : undefined}
                className={cx(
                  'flex w-full items-center justify-between gap-2 px-3.5 py-2 text-left text-sm',
                  c.name === column ? 'bg-brand-soft font-medium text-brand' : 'hover:bg-surface-2',
                )}
              >
                <span className="truncate" title={c.name}>
                  {c.name}
                </span>
                <span className="shrink-0 text-xs text-muted">{c.kind === 'numeric' ? '123' : 'abc'}</span>
              </button>
            </li>
          ))}
        </ul>
      </Card>

      <div className="min-w-0">
        {loading && !data ? (
          <Card>
            <Loading />
          </Card>
        ) : error ? (
          <Card>
            <ErrorText>{error}</ErrorText>
          </Card>
        ) : data ? (
          data.kind === 'numeric' ? (
            <NumericColumn detail={data} />
          ) : (
            <CategoricalColumn detail={data} />
          )
        ) : null}
      </div>
    </div>
  )
}

function NumericColumn({ detail: d }: { detail: Extract<ColumnDetail, { kind: 'numeric' }> }) {
  const s = d.stats
  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <Stat label="Mean" value={fmtNum(s.mean)} hint={`Std. dev. ${fmtNum(s.std)}`} />
        <Stat label="Median" value={fmtNum(s.median)} hint={`Range ${fmtNum(s.range)}`} />
        <Stat label="Min – max" value={<span className="text-xl">{`${fmtNum(s.min)} – ${fmtNum(s.max)}`}</span>} />
        <Stat label="Missing" value={fmtInt(d.missing)} hint={`${fmtInt(d.count)} with values`} />
      </div>
      <Card>
        <CardHeader
          title={`Distribution of ${d.name}`}
          subtitle={
            <>
              The shape is {d.shape} (skewness {fmtNum(s.skew)}).
              {d.histogram.discrete ? ' One bar per value.' : ''}
            </>
          }
        />
        <div className="px-3 py-4">
          <HistogramChart detail={d} />
        </div>
      </Card>
      <Card>
        <CardHeader
          title="Box plot"
          subtitle={
            d.outliers.applies
              ? `The box holds the middle 50% of values; dots beyond the whiskers are outliers (${fmtInt(d.outliers.count)}, ${d.outliers.pct.toFixed(1)}%, outside ${fmtNum(d.outliers.lower)} – ${fmtNum(d.outliers.upper)}).`
              : 'The box holds the middle 50% of values. Too few distinct values to flag outliers.'
          }
        />
        <div className="px-3 py-3">
          <BoxPlotChart detail={d} />
        </div>
      </Card>
    </div>
  )
}

function CategoricalColumn({ detail: d }: { detail: Extract<ColumnDetail, { kind: 'categorical' }> }) {
  const top = d.categories[0]
  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <Stat label="Categories" value={fmtInt(d.unique)} />
        <Stat label="Most common" value={<span className="block truncate text-xl" title={top?.value}>{top?.value ?? '—'}</span>} hint={top ? `${top.pct.toFixed(1)}% of rows` : undefined} />
        <Stat label="With values" value={fmtInt(d.count)} />
        <Stat label="Missing" value={fmtInt(d.missing)} />
      </div>
      <Card>
        <CardHeader
          title={`Categories of ${d.name}`}
          subtitle={d.other.categories ? `Top ${d.categories.length} shown; the other ${d.other.categories} are grouped.` : 'Rows per category.'}
        />
        <div className="px-3 py-4">
          <CategoryBars detail={d} />
        </div>
      </Card>
    </div>
  )
}

// ---- correlations ------------------------------------------------------------

function CorrelationsView({ onPick }: { onPick: (a: string, b: string) => void }) {
  const profile = useStore((s) => s.profile)
  const [method, setMethod] = useState<'pearson' | 'spearman'>('pearson')
  const { data, error, loading } = useWorker<Correlations>(`${datasetKey(profile)}|${method}`, () => python.correlations(method))

  return (
    <div className="grid items-start gap-6 lg:grid-cols-5">
      <Card className="lg:col-span-3">
        <CardHeader
          title="Correlation matrix"
          subtitle="How strongly each pair of numeric columns moves together, from −1 (opposite) to +1 (together). Click a cell to see the pair."
          action={
            <Segmented
              label="Correlation method"
              value={method}
              onChange={setMethod}
              options={[
                { value: 'pearson', label: 'Pearson' },
                { value: 'spearman', label: 'Spearman' },
              ]}
            />
          }
        />
        {loading && !data ? <Loading /> : error ? <ErrorText>{error}</ErrorText> : data && (
          <div className="px-3 py-4">
            <CorrelationHeatmap data={data} onPick={onPick} />
            {data.truncated && <p className="px-2 text-xs text-muted">Showing the first {data.columns.length} numeric columns.</p>}
          </div>
        )}
      </Card>

      <Card className="lg:col-span-2">
        <CardHeader
          title="Strongest relationships"
          subtitle={method === 'pearson' ? 'Pearson measures straight-line relationships.' : 'Spearman also catches curved ones, as long as they only go up or only go down.'}
        />
        {data && (
          <ul className="divide-y divide-line">
            {data.top_pairs.map((p) => (
              <li key={`${p.a}-${p.b}`}>
                <button onClick={() => onPick(p.a, p.b)} className="flex w-full items-center justify-between gap-3 px-5 py-2.5 text-left text-sm hover:bg-surface-2">
                  <span className="min-w-0 truncate">
                    {p.a} <span className="text-muted">×</span> {p.b}
                  </span>
                  <span className="flex shrink-0 items-center gap-2">
                    <Badge tone={p.strength === 'strong' ? 'brand' : 'neutral'}>{STRENGTH_LABEL[p.strength]}</Badge>
                    <span className="tabular w-12 text-right font-medium">{p.r >= 0 ? '+' : '−'}{Math.abs(p.r).toFixed(2)}</span>
                  </span>
                </button>
              </li>
            ))}
          </ul>
        )}
        <p className="border-t border-line px-5 py-3 text-xs text-muted">
          |r| ≥ 0.7 strong · 0.4–0.7 moderate · 0.1–0.4 weak. Correlation is not causation, and an ID column is left out on purpose.
        </p>
      </Card>
    </div>
  )
}

// ---- relationships -----------------------------------------------------------

function RelationshipsView({
  numeric,
  categorical,
  pair,
  onPair,
}: {
  numeric: string[]
  categorical: string[]
  pair: { x: string; y: string }
  onPair: (p: { x: string; y: string }) => void
}) {
  const profile = useStore((s) => s.profile)
  const [color, setColor] = useState('')
  const same = pair.x === pair.y
  const { data, error, loading } = useWorker<ScatterData>(same ? null : `${datasetKey(profile)}|${pair.x}|${pair.y}|${color}`, () =>
    python.scatter(pair.x, pair.y, color || null),
  )

  const select = (label: string, value: string, options: string[], onChange: (v: string) => void, empty?: string) => (
    <label className="block min-w-0 flex-1">
      <span className="text-xs font-medium text-muted">{label}</span>
      <select value={value} onChange={(e) => onChange(e.target.value)} className="mt-1 block w-full rounded-lg border border-line bg-surface px-3 py-1.5 text-sm">
        {empty !== undefined && <option value="">{empty}</option>}
        {options.map((o) => (
          <option key={o} value={o}>
            {o}
          </option>
        ))}
      </select>
    </label>
  )

  return (
    <Card>
      <div className="flex flex-wrap gap-3 border-b border-line px-5 py-4">
        {select('Horizontal axis (x)', pair.x, numeric, (x) => onPair({ ...pair, x }))}
        {select('Vertical axis (y)', pair.y, numeric, (y) => onPair({ ...pair, y }))}
        {select('Colour by', color, categorical, setColor, 'Nothing')}
      </div>
      {same ? (
        <ErrorText>Choose two different columns.</ErrorText>
      ) : loading && !data ? (
        <Loading />
      ) : error ? (
        <ErrorText>{error}</ErrorText>
      ) : (
        data && (
          <>
            <div className="flex flex-wrap items-baseline gap-x-6 gap-y-1 px-5 pt-4 text-sm">
              <span>
                Correlation <b className="tabular">r = {data.r.toFixed(2)}</b>
              </span>
              <Badge tone={data.strength === 'strong' ? 'brand' : 'neutral'}>
                {data.strength === 'none' ? 'No linear relationship' : `${STRENGTH_LABEL[data.strength]} ${data.r > 0 ? 'positive' : 'negative'}`}
              </Badge>
              <span className="text-muted">
                {fmtInt(data.n)} rows{data.sampled ? ' · showing a sample of 2,000' : ''} · dashed line = linear trend
              </span>
            </div>
            <div className="px-3 py-3">
              <ExploreScatter data={data} />
            </div>
            {color && data.groups.some((g) => g.label === 'Other') && (
              <p className="px-5 pb-4 text-xs text-muted">The three most common categories get their own colour; the rest are grouped as “Other”.</p>
            )}
          </>
        )
      )}
    </Card>
  )
}

// ---- outliers ----------------------------------------------------------------

function OutliersView({ onPick }: { onPick: (column: string) => void }) {
  const profile = useStore((s) => s.profile)
  const { data, error, loading } = useWorker<OutliersOverview>(datasetKey(profile), () => python.outliersOverview())
  const withOutliers = data?.columns.filter((c) => c.count > 0) ?? []

  return (
    <Card>
      <CardHeader
        title="Outliers per column"
        subtitle="Values beyond 1.5 × the interquartile range from the middle half of the data (the same rule the training option uses). Click a column to inspect it."
      />
      {loading && !data ? (
        <Loading />
      ) : error ? (
        <ErrorText>{error}</ErrorText>
      ) : (
        data && (
          <div className="px-3 py-4">
            {data.columns.length === 0 ? (
              <p className="px-2 text-sm text-muted">No numeric columns with enough distinct values to check.</p>
            ) : withOutliers.length === 0 ? (
              <p className="px-2 text-sm text-good">✓ No outliers found in {data.columns.length} numeric columns.</p>
            ) : (
              <OutlierBars data={{ ...data, columns: withOutliers }} onPick={onPick} />
            )}
            {withOutliers.length > 0 && withOutliers.length < data.columns.length && (
              <p className="px-2 pt-2 text-xs text-muted">
                No outliers in: {data.columns.filter((c) => c.count === 0).map((c) => c.column).join(', ')}.
              </p>
            )}
            {data.skipped.length > 0 && (
              <p className="px-2 pt-1 text-xs text-muted">Not checked (5 or fewer distinct values): {data.skipped.join(', ')}.</p>
            )}
          </div>
        )
      )}
    </Card>
  )
}
