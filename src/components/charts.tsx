import { BarChart, HeatmapChart, LineChart, ScatterChart } from 'echarts/charts'
import { GridComponent, MarkLineComponent, TooltipComponent, VisualMapComponent } from 'echarts/components'
import * as echarts from 'echarts/core'
import { CanvasRenderer } from 'echarts/renderers'
import type { EChartsCoreOption } from 'echarts/core'
import { useEffect, useMemo, useRef, useSyncExternalStore } from 'react'
import { fmtNum, fmtPct } from '../format'

echarts.use([BarChart, HeatmapChart, LineChart, ScatterChart, GridComponent, MarkLineComponent, TooltipComponent, VisualMapComponent, CanvasRenderer])

// ---- theme -----------------------------------------------------------------

const darkQuery = window.matchMedia('(prefers-color-scheme: dark)')
const subscribe = (cb: () => void) => {
  darkQuery.addEventListener('change', cb)
  return () => darkQuery.removeEventListener('change', cb)
}

interface ChartTheme {
  surface: string
  text: string
  text2: string
  muted: string
  grid: string
  brand: string
  dark: boolean
}

function useChartTheme(): ChartTheme {
  const dark = useSyncExternalStore(subscribe, () => darkQuery.matches)
  return useMemo(() => {
    const css = getComputedStyle(document.documentElement)
    const v = (name: string) => css.getPropertyValue(name).trim()
    return {
      surface: v('--surface'),
      text: v('--text'),
      text2: v('--text-2'),
      muted: v('--muted'),
      grid: v('--chart-grid'),
      brand: v('--brand'),
      dark,
    }
  }, [dark])
}

function tooltipBase(t: ChartTheme) {
  return {
    backgroundColor: t.surface,
    borderColor: t.grid,
    borderWidth: 1,
    textStyle: { color: t.text, fontSize: 12 },
    extraCssText: 'border-radius:8px;box-shadow:0 4px 16px rgba(0,0,0,.12);',
  }
}

function axisBase(t: ChartTheme) {
  return {
    axisLine: { lineStyle: { color: t.grid } },
    axisTick: { show: false },
    axisLabel: { color: t.muted, fontSize: 11 },
    splitLine: { lineStyle: { color: t.grid } },
    nameTextStyle: { color: t.text2, fontSize: 12 },
  }
}

// ---- base component --------------------------------------------------------

function EChart({ option, height, label }: { option: EChartsCoreOption; height: number; label: string }) {
  const ref = useRef<HTMLDivElement>(null)
  const chart = useRef<echarts.ECharts | null>(null)

  useEffect(() => {
    const el = ref.current!
    chart.current = echarts.init(el, undefined, { renderer: 'canvas' })
    const ro = new ResizeObserver(() => chart.current?.resize())
    ro.observe(el)
    return () => {
      ro.disconnect()
      chart.current?.dispose()
      chart.current = null
    }
  }, [])

  useEffect(() => {
    chart.current?.setOption(option, true)
  }, [option])

  return <div ref={ref} role="img" aria-label={label} style={{ height, width: '100%' }} />
}

// ---- charts ----------------------------------------------------------------

export function ImportanceChart({
  data,
  metric,
}: {
  data: { feature: string; importance: number; std: number }[]
  metric: 'accuracy' | 'r2'
}) {
  const t = useChartTheme()
  const rows = useMemo(() => data.slice(0, 15).reverse(), [data])
  const option = useMemo<EChartsCoreOption>(() => {
    // Accuracy drops read as percentage points; R² drops as plain numbers.
    const fmt = (v: number) => (metric === 'accuracy' ? `${(v * 100).toFixed(1)} pts` : fmtNum(Number(v.toPrecision(2))))
    return {
      grid: { left: 8, right: 64, top: 4, bottom: 4, containLabel: true },
      tooltip: {
        ...tooltipBase(t),
        trigger: 'axis',
        axisPointer: { type: 'shadow', shadowStyle: { color: t.grid, opacity: 0.4 } },
        formatter: (items: { dataIndex: number }[]) => {
          const r = rows[items[0].dataIndex]
          return `<b>${r.feature}</b><br/>Score drop ${fmt(r.importance)} <span style="opacity:.7">± ${fmt(r.std)}</span>`
        },
      },
      xAxis: { type: 'value', ...axisBase(t), axisLabel: { show: false }, splitLine: { show: false } },
      yAxis: {
        type: 'category',
        data: rows.map((r) => r.feature),
        ...axisBase(t),
        axisLine: { show: false },
        axisLabel: { color: t.text2, fontSize: 12, width: 140, overflow: 'truncate' },
      },
      series: [
        {
          type: 'bar',
          name: 'Score drop',
          data: rows.map((r) => r.importance),
          barMaxWidth: 18,
          itemStyle: { color: t.brand, borderRadius: [0, 4, 4, 0] },
          label: { show: true, position: 'right', color: t.text2, fontSize: 11, formatter: ({ value }: { value: number }) => fmt(value) },
        },
      ],
    }
  }, [rows, t, metric])
  return <EChart option={option} height={Math.max(120, rows.length * 30 + 16)} label="Feature importance bar chart" />
}

export function CvFoldsChart({ scores, mean, percent, label }: { scores: number[]; mean: number; percent: boolean; label: string }) {
  const t = useChartTheme()
  const option = useMemo<EChartsCoreOption>(() => {
    const fmt = (v: number) => (percent ? fmtPct(v) : fmtNum(v))
    const lo = Math.min(...scores)
    const hi = Math.max(...scores)
    const pad = Math.max((hi - lo) * 0.6, percent ? 0.02 : 0.05)
    return {
      grid: { left: 8, right: 16, top: 28, bottom: 8, containLabel: true },
      tooltip: {
        ...tooltipBase(t),
        trigger: 'axis',
        axisPointer: { type: 'shadow', shadowStyle: { color: t.grid, opacity: 0.4 } },
        formatter: (items: { dataIndex: number; value: number }[]) => `Fold ${items[0].dataIndex + 1}<br/>${label} <b>${fmt(items[0].value)}</b>`,
      },
      xAxis: { type: 'category', data: scores.map((_, i) => `Fold ${i + 1}`), ...axisBase(t), splitLine: { show: false } },
      yAxis: {
        type: 'value',
        min: Math.max(percent ? 0 : -Infinity, lo - pad),
        max: percent ? Math.min(1, hi + pad) : hi + pad,
        ...axisBase(t),
        axisLabel: { color: t.muted, fontSize: 11, formatter: fmt, showMinLabel: false, showMaxLabel: false },
      },
      series: [
        {
          type: 'bar',
          name: label,
          data: scores,
          barMaxWidth: 36,
          itemStyle: { color: t.brand, borderRadius: [4, 4, 0, 0] },
          markLine: {
            silent: true,
            symbol: 'none',
            lineStyle: { color: t.text2, type: 'dashed', width: 1.5 },
            label: { color: t.text2, fontSize: 11, formatter: `Mean ${fmt(mean)}`, position: 'insideEndTop' },
            data: [{ yAxis: mean }],
          },
        },
      ],
    }
  }, [scores, mean, percent, label, t])
  return <EChart option={option} height={220} label={`${label} for each cross-validation fold`} />
}

export function ConfusionMatrixChart({ labels, matrix }: { labels: string[]; matrix: number[][] }) {
  const t = useChartTheme()
  const option = useMemo<EChartsCoreOption>(() => {
    const max = Math.max(1, ...matrix.flat())
    // Light ink on dark cells, normal ink on light ones.
    const cells = matrix.flatMap((row, i) =>
      row.map((count, j) => ({
        value: [j, i, count] as [number, number, number],
        label: { color: count / max > 0.55 ? (t.dark ? t.surface : '#ffffff') : t.text },
      })),
    )
    const rowTotals = matrix.map((r) => r.reduce((a, b) => a + b, 0))
    return {
      grid: { left: 8, right: 8, top: 28, bottom: 40, containLabel: true },
      tooltip: {
        ...tooltipBase(t),
        formatter: ({ value }: { value: [number, number, number] }) => {
          const [j, i, count] = value
          const share = rowTotals[i] ? count / rowTotals[i] : 0
          return `Actual <b>${labels[i]}</b> → predicted <b>${labels[j]}</b><br/>${count} rows (${fmtPct(share, 0)} of actual ${labels[i]})`
        },
      },
      xAxis: {
        type: 'category',
        data: labels,
        name: 'Predicted',
        nameLocation: 'middle',
        nameGap: 28,
        ...axisBase(t),
        splitLine: { show: false },
        axisLabel: { color: t.text2, fontSize: 12, interval: 0, overflow: 'truncate', width: 80 },
      },
      yAxis: {
        type: 'category',
        data: labels,
        inverse: true,
        name: 'Actual',
        nameLocation: 'start', // top, since the axis is inverted
        nameGap: 10,
        ...axisBase(t),
        nameTextStyle: { color: t.text2, fontSize: 12, align: 'right' },
        splitLine: { show: false },
        axisLabel: { color: t.text2, fontSize: 12, overflow: 'truncate', width: 90 },
      },
      visualMap: {
        show: false,
        min: 0,
        max,
        inRange: { color: [t.surface, t.brand] },
      },
      series: [
        {
          type: 'heatmap',
          data: cells,
          itemStyle: { borderColor: t.surface, borderWidth: 2, borderRadius: 4 },
          label: {
            show: labels.length <= 10,
            fontSize: 13,
            fontWeight: 500,
            formatter: ({ value }: { value: [number, number, number] }) => String(value[2]),
          },
          emphasis: { itemStyle: { borderColor: t.text, borderWidth: 2 } },
        },
      ],
    }
  }, [labels, matrix, t])
  const size = Math.min(520, Math.max(240, labels.length * 56 + 80))
  return <EChart option={option} height={size} label="Confusion matrix: actual class by predicted class" />
}

export function ActualVsPredictedChart({ actual, predicted, target }: { actual: number[]; predicted: number[]; target: string }) {
  const t = useChartTheme()
  const option = useMemo<EChartsCoreOption>(() => {
    const all = [...actual, ...predicted]
    const lo = Math.min(...all)
    const hi = Math.max(...all)
    const pad = (hi - lo) * 0.04 || 1
    const min = lo - pad
    const max = hi + pad
    return {
      grid: { left: 8, right: 16, top: 28, bottom: 36, containLabel: true },
      tooltip: {
        ...tooltipBase(t),
        trigger: 'item',
        formatter: (p: { seriesIndex: number; value: [number, number] }) =>
          p.seriesIndex === 0 ? `Actual <b>${fmtNum(p.value[0])}</b><br/>Predicted <b>${fmtNum(p.value[1])}</b>` : 'Perfect prediction',
      },
      xAxis: {
        type: 'value',
        min,
        max,
        name: `Actual ${target}`,
        nameLocation: 'middle',
        nameGap: 26,
        ...axisBase(t),
        axisLabel: { color: t.muted, fontSize: 11, formatter: fmtNum, showMinLabel: false, showMaxLabel: false },
      },
      yAxis: {
        type: 'value',
        min,
        max,
        name: `Predicted ${target}`,
        nameLocation: 'end',
        nameGap: 12,
        ...axisBase(t),
        nameTextStyle: { color: t.text2, fontSize: 12, align: 'left' },
        axisLabel: { color: t.muted, fontSize: 11, formatter: fmtNum, showMinLabel: false, showMaxLabel: false },
      },
      series: [
        {
          type: 'scatter',
          name: 'Test rows',
          data: actual.map((a, i) => [a, predicted[i]]),
          symbolSize: 8,
          itemStyle: { color: t.brand, opacity: 0.7, borderColor: t.surface, borderWidth: 1 },
          emphasis: { scale: 1.6, itemStyle: { opacity: 1 } },
        },
        {
          type: 'line',
          name: 'Perfect prediction',
          data: [
            [min, min],
            [max, max],
          ],
          symbol: 'none',
          lineStyle: { color: t.muted, width: 1.5, type: 'dashed' },
          z: 1,
          silent: true,
        },
      ],
    }
  }, [actual, predicted, target, t])
  return <EChart option={option} height={340} label={`Scatter plot of actual versus predicted ${target}`} />
}

export function ProbabilityBars({ items }: { items: { label: string; probability: number }[] }) {
  // Plain HTML bars: a handful of values reads better without an axis.
  return (
    <ul className="space-y-2">
      {items.slice(0, 8).map((item, i) => (
        <li key={item.label} className="grid grid-cols-[minmax(0,8rem)_1fr_3rem] items-center gap-3 text-sm">
          <span className={i === 0 ? 'truncate font-medium' : 'truncate text-ink-2'} title={item.label}>
            {item.label}
          </span>
          <span className="h-2 overflow-hidden rounded-full bg-surface-2">
            <span className="block h-full rounded-full bg-brand" style={{ width: `${item.probability * 100}%`, opacity: i === 0 ? 1 : 0.55 }} />
          </span>
          <span className="tabular text-right text-ink-2">{fmtPct(item.probability, 0)}</span>
        </li>
      ))}
    </ul>
  )
}
