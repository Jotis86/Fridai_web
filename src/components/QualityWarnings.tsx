import type { QualityWarning } from '../types'
import { Badge, Card, CardHeader } from './ui'

const SEVERITY = {
  high: { order: 0, tone: 'bad', label: '! Important' },
  medium: { order: 1, tone: 'warn', label: '! Check' },
  info: { order: 2, tone: 'neutral', label: 'Good to know' },
} as const

interface Props {
  title: string
  subtitle: string
  warnings: QualityWarning[]
  /** Shown when there are no warnings. It must not claim that the data is clean. */
  empty?: string
}

/** Python's plain-language warnings. Without any, shows `empty` or nothing at all. */
export function QualityWarnings({ title, subtitle, warnings, empty }: Props) {
  if (warnings.length === 0) {
    if (!empty) return null
    return (
      <Card>
        <CardHeader title={title} subtitle={empty} />
      </Card>
    )
  }
  // Array.prototype.sort is stable, so the order from Python is kept within each severity.
  const sorted = [...warnings].sort((a, b) => SEVERITY[a.severity].order - SEVERITY[b.severity].order)
  return (
    <Card>
      <CardHeader title={title} subtitle={subtitle} />
      <ul aria-label={title} className="divide-y divide-line">
        {sorted.map((w) => (
          <li key={`${w.code}-${w.columns.join()}`} className="flex flex-col items-start gap-2 px-5 py-3.5 text-sm leading-relaxed sm:flex-row sm:gap-3">
            <Badge tone={SEVERITY[w.severity].tone}>{SEVERITY[w.severity].label}</Badge>
            <span>{w.message}</span>
          </li>
        ))}
      </ul>
    </Card>
  )
}
