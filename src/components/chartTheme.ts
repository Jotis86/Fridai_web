import { useMemo, useSyncExternalStore } from 'react'

// ---- theme -----------------------------------------------------------------

const darkQuery = window.matchMedia('(prefers-color-scheme: dark)')
const subscribe = (cb: () => void) => {
  darkQuery.addEventListener('change', cb)
  return () => darkQuery.removeEventListener('change', cb)
}

export interface ChartTheme {
  surface: string
  surface2: string
  text: string
  text2: string
  muted: string
  grid: string
  brand: string
  series: [string, string, string]
  other: string
  diverge: { neg: string; mid: string; pos: string }
  dark: boolean
}

export function useChartTheme(): ChartTheme {
  const dark = useSyncExternalStore(subscribe, () => darkQuery.matches)
  return useMemo(() => {
    const css = getComputedStyle(document.documentElement)
    const v = (name: string) => css.getPropertyValue(name).trim()
    return {
      surface: v('--surface'),
      surface2: v('--surface-2'),
      text: v('--text'),
      text2: v('--text-2'),
      muted: v('--muted'),
      grid: v('--chart-grid'),
      brand: v('--brand'),
      series: [v('--series-1'), v('--series-2'), v('--series-3')],
      other: v('--series-other'),
      diverge: { neg: v('--diverge-neg'), mid: v('--diverge-mid'), pos: v('--diverge-pos') },
      dark,
    }
  }, [dark])
}

export function tooltipBase(t: ChartTheme) {
  return {
    backgroundColor: t.surface,
    borderColor: t.grid,
    borderWidth: 1,
    textStyle: { color: t.text, fontSize: 12 },
    extraCssText: 'border-radius:8px;box-shadow:0 4px 16px rgba(0,0,0,.12);',
  }
}

export function axisBase(t: ChartTheme) {
  return {
    axisLine: { lineStyle: { color: t.grid } },
    axisTick: { show: false },
    axisLabel: { color: t.muted, fontSize: 11 },
    splitLine: { lineStyle: { color: t.grid } },
    nameTextStyle: { color: t.text2, fontSize: 12 },
  }
}
