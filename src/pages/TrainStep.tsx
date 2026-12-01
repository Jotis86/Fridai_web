import { Badge, Button, Card, CardHeader, Segmented, Spinner } from '../components/ui'
import { cx } from '../components/cx'
import { useStore } from '../store'
import type { ProblemType } from '../types'

const WARNING_HINT: Record<string, string> = {
  constant: 'same value everywhere',
  id_like: 'looks like an ID',
  high_cardinality: 'too many categories',
  datetime: 'dates are not used yet',
  high_missing: 'mostly empty',
}

export function TrainStep() {
  const s = useStore()
  const profile = s.profile!
  const targetInfo = profile.column_info.find((c) => c.name === s.target)!
  const suggested = profile.suggested_problem_types[s.target]
  const candidates = profile.column_info.filter((c) => c.name !== s.target)
  const regressionBlocked = targetInfo.kind !== 'numeric'
  const training = s.busy === 'training'
  const usable = candidates.filter((c) => c.kind !== 'datetime')

  return (
    <div className="mx-auto max-w-3xl space-y-6">
      <div>
        <p className="text-sm text-muted">{profile.name}</p>
        <h1 className="text-2xl font-semibold tracking-tight">Set up your model</h1>
      </div>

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
                {s.problemType !== suggested && ' (We suggested ' + suggested + '.)'}
              </span>
            </div>
            {regressionBlocked && <p className="mt-2 text-xs text-muted">Regression needs a numeric target.</p>}
          </div>
        </div>
      </Card>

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
            const checked = s.features.includes(c.name)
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
                    checked={checked}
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

      <Card>
        <CardHeader
          title="3. How will we test it?"
          subtitle="Part of the data is kept aside and only used to check the model on rows it has never seen."
        />
        <div className="px-5 py-5">
          <label className="block">
            <div className="flex justify-between text-sm">
              <span className="font-medium">Test set</span>
              <span className="tabular text-ink-2">
                {Math.round(s.testSize * 100)}% · {Math.round(profile.rows * s.testSize)} rows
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
          <p className="mt-4 rounded-lg bg-surface-2 px-3 py-2.5 text-sm text-ink-2">
            <span className="font-medium text-ink">Model: Random Forest.</span> A strong default that handles numbers and categories,
            needs no scaling and explains which columns matter. Missing values are filled in automatically (median for numbers, most
            common value for categories).
          </p>
        </div>
      </Card>

      <div className="flex items-center justify-between gap-3">
        <Button variant="ghost" onClick={() => s.goTo('data')}>
          ← Back to data
        </Button>
        <Button onClick={() => s.train()} disabled={training || s.features.length === 0} className="px-6 py-2.5">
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
