import type { ReactNode } from 'react'
import { LeaderboardSection } from '../components/Leaderboard'
import { cx } from '../components/cx'
import { QualityWarnings } from '../components/QualityWarnings'
import { Badge, Button, Card, CardHeader, Segmented, Spinner, Switch } from '../components/ui'
import { fmtInt, fmtNum } from '../format'
import { modelSpec, useStore } from '../store'
import type { ClassBalance, ParamSpec, ParamValue, Preprocessing, ProblemType, QualityConfig, Scaling } from '../types'
import { useDebounced, useWorker } from '../useWorker'
import { python } from '../worker/api'

const WARNING_HINT: Record<string, string> = {
  constant: 'same value everywhere',
  id_like: 'looks like an ID',
  high_cardinality: 'too many categories',
  datetime: 'dates are not used yet',
  high_missing: 'mostly empty',
}

const SCALING_LABEL: Record<Scaling, string> = { none: 'None', standard: 'Standard', minmax: 'Min-max', robust: 'Robust' }

export function TrainStep() {
  const s = useStore()
  const profile = s.profile!
  const training = s.busy === 'training'

  return (
    <div className="mx-auto max-w-3xl space-y-6">
      <div>
        <p className="text-sm text-muted">{profile.name}</p>
        <h1 className="text-2xl font-semibold tracking-tight">Set up your model</h1>
      </div>

      <TargetSection />
      <FeaturesSection />
      <ModelSection />
      <PreprocessingSection />
      <EvaluationSection />
      <SetupWarnings />
      <LeaderboardSection />

      <div className="flex items-center justify-between gap-3">
        <Button variant="ghost" onClick={() => s.goTo('data')}>
          ← Back to data
        </Button>
        {s.comparing && (
          <p className="ml-auto text-right text-sm text-muted">
            {s.comparing.cancelling
              ? 'Cancelling the comparison. You can train once the current model finishes.'
              : 'You can train once the comparison finishes, or cancel it.'}
          </p>
        )}
        <Button onClick={() => s.train()} disabled={training || s.comparing !== null || s.features.length === 0} className="px-6 py-2.5">
          {training ? (
            <>
              <Spinner /> Training…
            </>
          ) : (
            'Train model'
          )}
        </Button>
      </div>
    </div>
  )
}

// ---- warnings about the setup ----------------------------------------------

function SetupWarnings() {
  const s = useStore()
  const config: QualityConfig = {
    target: s.target,
    features: s.features,
    problem_type: s.problemType,
    test_size: s.testSize,
    smote: s.problemType === 'classification' && s.smote,
  }
  const ready = s.features.length > 0
  const current = ready ? JSON.stringify(config) : null
  const key = useDebounced(current)
  const { data, error, loading } = useWorker(ready ? key : null, () => python.qualityCheck(JSON.parse(key!) as QualityConfig))
  if (!ready) return null
  // Until the answer for this setup arrives, the one on screen is about the previous setup.
  const checking = loading || key !== current
  return (
    <QualityWarnings
      title="Before you train"
      subtitle={checking ? 'Checking this setup…' : 'Things in this setup that could give you a misleading model.'}
      warnings={data?.warnings ?? []}
      empty={
        checking
          ? 'Checking this setup…'
          : error
          ? `The checks couldn't run with this setup. ${error}`
          : 'No problems detected. These checks only look for common mistakes, so there may be others they miss.'
      }
    />
  )
}

// ---- 1. target -------------------------------------------------------------

function TargetSection() {
  const s = useStore()
  const profile = s.profile!
  const targetInfo = profile.column_info.find((c) => c.name === s.target)!
  const suggested = profile.suggested_problem_types[s.target]
  const regressionBlocked = targetInfo.kind !== 'numeric'

  return (
    <Card>
      <CardHeader title="1. What do you want to predict?" subtitle="Pick the column the model should learn to guess." />
      <div className="space-y-5 px-5 py-5">
        <label className="block">
          <span className="text-sm font-medium">Target column</span>
          <select
            value={s.target}
            onChange={(e) => s.setTarget(e.target.value)}
            className="mt-1.5 block w-full rounded-lg border border-line bg-surface px-3 py-2 text-sm"
          >
            {profile.column_info.map((c) => (
              <option key={c.name} value={c.name}>
                {c.name}
              </option>
            ))}
          </select>
        </label>

        <div>
          <span className="text-sm font-medium">Type of problem</span>
          <div className="mt-1.5 flex flex-wrap items-center gap-3">
            <Segmented<ProblemType>
              label="Type of problem"
              value={s.problemType}
              onChange={(v) => !(v === 'regression' && regressionBlocked) && s.setProblemType(v)}
              options={[
                { value: 'classification', label: 'Classification' },
                { value: 'regression', label: 'Regression' },
              ]}
            />
            <span className="text-sm text-muted">
              {s.problemType === 'classification'
                ? `Predict one of ${targetInfo.unique} categories.`
                : 'Predict a number on a continuous scale.'}
              {s.problemType !== suggested && ` (We suggested ${suggested}.)`}
            </span>
          </div>
          {regressionBlocked && <p className="mt-2 text-xs text-muted">Regression needs a numeric target.</p>}
        </div>

        {s.problemType === 'classification' && s.balance && <ClassDistribution balance={s.balance} />}
      </div>
    </Card>
  )
}

function ClassDistribution({ balance }: { balance: ClassBalance }) {
  const total = balance.classes.reduce((a, c) => a + c.count, 0)
  const shown = balance.classes.slice(0, 8)
  const max = Math.max(...shown.map((c) => c.count))
  return (
    <div>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="text-sm font-medium">Class distribution</span>
        <Badge tone={balance.level === 'balanced' ? 'good' : 'warn'}>
          {balance.level === 'balanced' ? '✓ Balanced' : balance.level === 'moderate' ? '! Moderately imbalanced' : '! Severely imbalanced'}
          {' · '}
          {balance.ratio.toFixed(1)}:1
        </Badge>
      </div>
      <ul className="mt-2 space-y-1.5">
        {shown.map((c) => (
          <li key={c.label} className="grid grid-cols-[minmax(0,8rem)_1fr_5.5rem] items-center gap-3 text-sm">
            <span className="truncate" title={c.label}>
              {c.label}
            </span>
            <span className="h-2 overflow-hidden rounded-full bg-surface-2">
              <span className="block h-full rounded-full bg-brand" style={{ width: `${(c.count / max) * 100}%` }} />
            </span>
            <span className="tabular text-right text-ink-2">
              {fmtInt(c.count)} <span className="text-muted">· {Math.round((c.count / total) * 100)}%</span>
            </span>
          </li>
        ))}
      </ul>
      {balance.classes.length > shown.length && (
        <p className="mt-1 text-xs text-muted">+ {balance.classes.length - shown.length} more classes</p>
      )}
    </div>
  )
}

// ---- 2. features -----------------------------------------------------------

function FeaturesSection() {
  const s = useStore()
  const candidates = s.profile!.column_info.filter((c) => c.name !== s.target)
  const usable = candidates.filter((c) => c.kind !== 'datetime')

  return (
    <Card>
      <CardHeader
        title="2. Which columns can it use?"
        subtitle={`${s.features.length} of ${candidates.length} selected`}
        action={
          <div className="flex gap-1">
            <Button variant="ghost" className="px-2 py-1 text-xs" onClick={() => s.setFeatures(usable.map((c) => c.name))}>
              All
            </Button>
            <Button variant="ghost" className="px-2 py-1 text-xs" onClick={() => s.setFeatures([])}>
              None
            </Button>
            <Button
              variant="ghost"
              className="px-2 py-1 text-xs"
              onClick={() => s.setFeatures(candidates.filter((c) => c.default_feature).map((c) => c.name))}
            >
              Recommended
            </Button>
          </div>
        }
      />
      <ul className="grid gap-x-4 px-3 py-3 sm:grid-cols-2">
        {candidates.map((c) => {
          const disabled = c.kind === 'datetime'
          return (
            <li key={c.name}>
              <label
                className={cx(
                  'flex cursor-pointer items-center gap-3 rounded-lg px-2 py-2 hover:bg-surface-2',
                  disabled && 'cursor-not-allowed opacity-50 hover:bg-transparent',
                )}
              >
                <input
                  type="checkbox"
                  className="size-4 accent-[var(--brand)]"
                  checked={s.features.includes(c.name)}
                  disabled={disabled}
                  onChange={() => s.toggleFeature(c.name)}
                />
                <span className="min-w-0 flex-1 truncate text-sm" title={c.name}>
                  {c.name}
                </span>
                {c.warnings.length > 0 ? (
                  <Badge tone="warn">{WARNING_HINT[c.warnings[0]]}</Badge>
                ) : (
                  <span className="text-xs text-muted">{c.kind === 'numeric' ? 'number' : 'category'}</span>
                )}
              </label>
            </li>
          )
        })}
      </ul>
    </Card>
  )
}

// ---- 3. model --------------------------------------------------------------

function ModelSection() {
  const s = useStore()
  const models = s.caps?.models[s.problemType] ?? []
  const spec = modelSpec(s.caps, s.problemType, s.model)
  const trainRows = Math.round((s.profile?.rows ?? 0) * (1 - s.testSize))
  const classes = s.problemType === 'classification' && s.smote ? s.balance?.classes : undefined
  // SMOTE grows every class to the size of the largest one.
  const fittedRows = classes ? Math.round(Math.max(...classes.map((c) => c.count)) * classes.length * (1 - s.testSize)) : trainRows
  const slow = s.caps && s.caps.slow_models.includes(s.model) && fittedRows > s.caps.slow_rows[s.problemType]
  const changed = spec?.params.some((p) => s.params[p.name] !== p.default)

  return (
    <Card>
      <CardHeader title="3. Which algorithm?" subtitle="Each one learns differently. If unsure, start with the default and compare." />
      <div className="space-y-5 px-5 py-5">
        <div role="radiogroup" aria-label="Algorithm" className="grid gap-2 sm:grid-cols-2">
          {models.map((m) => {
            const selected = m.key === s.model
            return (
              <button
                key={m.key}
                role="radio"
                aria-checked={selected}
                onClick={() => s.setModel(m.key)}
                className={cx(
                  'rounded-lg border px-3.5 py-3 text-left transition-colors',
                  selected ? 'border-brand bg-brand-soft' : 'border-line hover:border-ink-2/40',
                )}
              >
                <span className="flex items-center justify-between gap-2">
                  <span className={cx('font-medium', selected && 'text-brand')}>{m.label}</span>
                  {m.key === 'random_forest' && <Badge>Default</Badge>}
                </span>
                <span className="mt-1 block text-xs text-muted">{m.good_for.join(' · ')}</span>
              </button>
            )
          })}
        </div>

        {spec && (
          <p className="text-sm text-ink-2">
            <span className="font-medium text-ink">Watch out:</span> {spec.watch_out}
          </p>
        )}
        {slow && (
          <p className="rounded-lg bg-warn-soft px-3 py-2 text-sm text-warn">
            {spec?.label} with {fmtInt(fittedRows)} training rows{fittedRows > trainRows && ', counting the ones SMOTE adds,'} may take a while in
            the browser.
            {s.problemType === 'classification'
              ? ' Balancing classes with SMOTE creates extra rows, which adds more time. Logistic Regression is much faster.'
              : ' Linear Regression is much faster.'}
          </p>
        )}

        {spec && spec.params.length > 0 ? (
          <details className="group rounded-lg border border-line" open={changed || undefined}>
            <summary className="flex cursor-pointer list-none items-center justify-between px-3.5 py-2.5 text-sm font-medium">
              <span>
                Parameters {changed && <Badge tone="brand">Customised</Badge>}
              </span>
              <span className="text-muted transition-transform group-open:rotate-180" aria-hidden="true">
                ▾
              </span>
            </summary>
            <div className="space-y-4 border-t border-line px-3.5 py-4">
              {spec.params.map((p) => (
                <ParamControl key={p.name} spec={p} value={s.params[p.name] ?? p.default} onChange={(v) => s.setParam(p.name, v)} />
              ))}
              <Button variant="ghost" className="px-2 py-1 text-xs" onClick={s.resetParams} disabled={!changed}>
                Reset to defaults
              </Button>
            </div>
          </details>
        ) : (
          spec && <p className="text-sm text-muted">This model has no parameters to tune.</p>
        )}
      </div>
    </Card>
  )
}

// Log-scaled sliders give fine control over small values (C = 0.01 … 100).
const LOG_STEPS = 100
const toSlider = (p: Extract<ParamSpec, { type: 'float' }>, v: number) =>
  p.log ? (Math.log(v / p.min) / Math.log(p.max / p.min)) * LOG_STEPS : v
const fromSlider = (p: Extract<ParamSpec, { type: 'float' }>, x: number) => {
  if (!p.log) return x
  const v = p.min * Math.pow(p.max / p.min, x / LOG_STEPS)
  return Number(v.toPrecision(2))
}

function ParamControl({ spec, value, onChange }: { spec: ParamSpec; value: ParamValue; onChange: (v: ParamValue) => void }) {
  const id = `param-${spec.name}`
  let control: ReactNode
  let display: string

  if (spec.type === 'choice') {
    display = ''
    control = (
      <Segmented<string> label={spec.label} value={String(value)} onChange={onChange} options={spec.options.map((o) => ({ value: o, label: o }))} />
    )
  } else if (spec.type === 'int') {
    const n = Number(value)
    display = spec.none_label && n >= spec.max ? spec.none_label : fmtInt(n)
    control = (
      <input id={id} type="range" min={spec.min} max={spec.max} step={spec.step} value={n} onChange={(e) => onChange(Number(e.target.value))} className="w-full" />
    )
  } else {
    const n = Number(value)
    display = fmtNum(n)
    control = (
      <input
        id={id}
        type="range"
        min={spec.log ? 0 : spec.min}
        max={spec.log ? LOG_STEPS : spec.max}
        step={spec.log ? 1 : (spec.max - spec.min) / 100}
        value={toSlider(spec, n)}
        onChange={(e) => onChange(fromSlider(spec, Number(e.target.value)))}
        className="w-full"
      />
    )
  }

  return (
    <div>
      <div className="flex items-baseline justify-between gap-3 text-sm">
        <label htmlFor={id} className="font-medium">
          {spec.label}
        </label>
        <span className="tabular text-ink-2">{display}</span>
      </div>
      <div className="mt-1.5">{control}</div>
      <p className="mt-1 text-xs text-muted">{spec.help}</p>
    </div>
  )
}

// ---- 4. preprocessing ------------------------------------------------------

function OptionRow({ label, hint, children }: { label: string; hint: ReactNode; children: ReactNode }) {
  return (
    <div className="grid gap-2 border-b border-line py-4 first:pt-0 last:border-0 last:pb-0 sm:grid-cols-[1fr_auto] sm:items-center sm:gap-6">
      <div>
        <div className="text-sm font-medium">{label}</div>
        <div className="mt-0.5 text-xs text-muted">{hint}</div>
      </div>
      <div className="overflow-x-auto">{children}</div>
    </div>
  )
}

function PreprocessingSection() {
  const s = useStore()
  const pre = s.preprocessing
  const spec = modelSpec(s.caps, s.problemType, s.model)
  const recommended = spec?.scaling ?? 'none'
  const hasCategorical = s.profile!.column_info.some((c) => s.features.includes(c.name) && c.kind === 'categorical')
  const hasNumeric = s.profile!.column_info.some((c) => s.features.includes(c.name) && c.kind === 'numeric')
  const set = <K extends keyof Preprocessing>(key: K) => (value: Preprocessing[K]) => s.setPreprocessing({ [key]: value } as Partial<Preprocessing>)

  return (
    <Card>
      <CardHeader title="4. How should the data be prepared?" subtitle="Learned from the training rows only, then applied the same way to new data." />
      <div className="px-5 py-5">
        <OptionRow label="Missing numbers" hint={hasNumeric ? 'Fill gaps in numeric columns with…' : 'No numeric columns selected.'}>
          <Segmented
            label="Missing numbers"
            value={pre.numeric_impute}
            onChange={set('numeric_impute')}
            options={[
              { value: 'median', label: 'Median' },
              { value: 'mean', label: 'Mean' },
            ]}
          />
        </OptionRow>

        <OptionRow
          label="Scaling"
          hint={
            <>
              Put numeric columns on a similar scale.{' '}
              {recommended === 'none' ? (
                <>
                  {spec?.label} doesn't need it.
                </>
              ) : (
                <>
                  Recommended for {spec?.label}: <b className="font-medium text-ink-2">{SCALING_LABEL[recommended]}</b>.
                </>
              )}
            </>
          }
        >
          <Segmented<Scaling>
            label="Scaling"
            value={pre.scaling}
            onChange={set('scaling')}
            options={(Object.keys(SCALING_LABEL) as Scaling[]).map((k) => ({ value: k, label: SCALING_LABEL[k] }))}
          />
        </OptionRow>

        <OptionRow
          label="Categories"
          hint={
            hasCategorical
              ? pre.encoding === 'onehot'
                ? 'One-hot: one yes/no column per category. Safe for every model.'
                : 'Ordinal: one number per category. Compact; best with tree models.'
              : 'No text columns selected.'
          }
        >
          <Segmented
            label="Categories"
            value={pre.encoding}
            onChange={set('encoding')}
            options={[
              { value: 'onehot', label: 'One-hot' },
              { value: 'ordinal', label: 'Ordinal' },
            ]}
          />
        </OptionRow>

        <OptionRow
          label="Outliers"
          hint={
            pre.outliers === 'keep'
              ? 'Extreme values (IQR rule) are left as they are.'
              : pre.outliers === 'cap'
                ? 'Extreme values in the training rows are clipped to the IQR limits.'
                : 'Training rows with extreme values are dropped. The test set is untouched.'
          }
        >
          <Segmented
            label="Outliers"
            value={pre.outliers}
            onChange={set('outliers')}
            options={[
              { value: 'keep', label: 'Keep' },
              { value: 'cap', label: 'Cap' },
              { value: 'remove', label: 'Remove' },
            ]}
          />
        </OptionRow>

        {s.problemType === 'classification' && (
          <OptionRow
            label="Balance classes (SMOTE)"
            hint={
              !s.caps?.smote
                ? 'Unavailable: imbalanced-learn could not be loaded. Reload the page to retry.'
                : s.balance?.recommend_smote
                  ? 'Recommended: creates synthetic examples of the rarer classes while training.'
                  : 'Classes are fairly balanced, so this is usually not needed.'
            }
          >
            <Switch label="Balance classes with SMOTE" checked={s.smote} onChange={s.setSmote} disabled={!s.caps?.smote} />
          </OptionRow>
        )}
      </div>
    </Card>
  )
}

// ---- 5. evaluation ---------------------------------------------------------

function EvaluationSection() {
  const s = useStore()
  const rows = s.profile!.rows
  const folds = s.caps?.cv_folds ?? { min: 3, max: 10 }

  return (
    <Card>
      <CardHeader
        title="5. How will we test it?"
        subtitle="Part of the data is kept aside and only used to check the model on rows it has never seen."
      />
      <div className="space-y-5 px-5 py-5">
        <label className="block">
          <div className="flex justify-between text-sm">
            <span className="font-medium">Test set</span>
            <span className="tabular text-ink-2">
              {Math.round(s.testSize * 100)}% · {fmtInt(Math.round(rows * s.testSize))} rows
            </span>
          </div>
          <input
            type="range"
            min={10}
            max={40}
            step={5}
            value={Math.round(s.testSize * 100)}
            onChange={(e) => s.setTestSize(Number(e.target.value) / 100)}
            className="mt-2 w-full"
          />
        </label>

        <div className="rounded-lg border border-line px-3.5 py-3">
          <div className="flex items-center justify-between gap-4">
            <div>
              <div className="text-sm font-medium">Cross-validation</div>
              <div className="mt-0.5 text-xs text-muted">
                Also train and score the model {s.cvEnabled ? s.cvFolds : 'k'} times on different slices of the training data, for a steadier
                estimate.
              </div>
            </div>
            <Switch label="Cross-validation" checked={s.cvEnabled} onChange={(on) => s.setCv(on)} />
          </div>
          {s.cvEnabled && s.cvAutoSet && (
            <p className="mt-2 rounded-lg bg-brand-soft px-3 py-2 text-xs text-brand">
              Set to {s.cvFolds} folds when you trained from the comparison table, so the scores match.
            </p>
          )}
          {s.cvEnabled && (
            <label className="mt-3 block">
              <div className="flex justify-between text-sm">
                <span>Folds</span>
                <span className="tabular text-ink-2">{s.cvFolds}</span>
              </div>
              <input
                type="range"
                min={folds.min}
                max={folds.max}
                value={s.cvFolds}
                onChange={(e) => s.setCv(true, Number(e.target.value))}
                className="mt-1.5 w-full"
              />
            </label>
          )}
        </div>
      </div>
    </Card>
  )
}
