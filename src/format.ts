const intFmt = new Intl.NumberFormat('en-US')

export const fmtInt = (n: number) => intFmt.format(n)

export const fmtPct = (n: number, digits = 1) => `${(n * 100).toFixed(digits)}%`

/** Compact number with sensible precision for any magnitude. */
export function fmtNum(n: number | null | undefined): string {
  if (n === null || n === undefined || Number.isNaN(n)) return '—'
  const abs = Math.abs(n)
  if (abs === 0) return '0'
  if (abs >= 1e6) return n.toExponential(2)
  if (abs >= 1000) return intFmt.format(Math.round(n))
  if (abs >= 1) return String(Number(n.toFixed(2)))
  if (abs >= 0.001) return String(Number(n.toPrecision(3)))
  return n.toExponential(2)
}
