import type { EChartsCoreOption } from 'echarts/core'
import { useCallback, useMemo } from 'react'
import { fmtInt, fmtNum } from '../format'
import type { CategoricalDetail, Correlations, NumericDetail, OutliersOverview, ScatterData } from '../types'
import { EChart } from './charts'
import { axisBase, tooltipBase, useChartTheme } from './chartTheme'

// ---- numeric column ----------------------------------------------------------

export function HistogramChart({ detail }: { detail: NumericDetail }) {
  const t = useChartTheme()
  const option = useMemo<EChartsCoreOption>(() => {
    const h = detail.histogram
    const labels = h.discrete ? h.values.map((v) => fmtNum(v)) : h.counts.map((_, i) => fmtNum(h.edges[i]))
    const ranges = h.discrete
      ? h.values.map((v) => `= ${fmtNum(v)}`)
      : h.counts.map((_, i) => `${fmtNum(h.edges[i])} – ${fmtNum(h.edges[i + 1])}`)
    return {
      grid: { left: 8, right: 16, top: 12, bottom: 8, containLabel: true },
      tooltip: {
        ...tooltipBase(t),
        trigger: 'axis',
        axisPointer: { type: 'shadow', shadowStyle: { color: t.grid, opacity: 0.4 } },
        formatter: (items: { dataIndex: number; value: number }[]) => {
          const i = items[0].dataIndex
          return `${detail.name} ${ranges[i]}<br/><b>${fmtInt(items[0].value)}</b> rows`
        },
      },
      xAxis: {
        type: 'category',
        data: labels,
        ...axisBase(t),
        splitLine: { show: false },
        axisLabel: { color: t.muted, fontSize: 11, hideOverlap: true },
      },
      yAxis: { type: 'value', ...axisBase(t), axisLabel: { color: t.muted, fontSize: 11, formatter: fmtNum } },
      series: [
        {
          type: 'bar',
          name: 'Rows',
          data: h.counts,
          barCategoryGap: h.discrete ? '30%' : 2,
          itemStyle: { color: t.brand, borderRadius: [3, 3, 0, 0] },
        },
      ],
    }
  }, [detail, t])
  return <EChart option={option} height={260} label={`Histogram of ${detail.name}`} />
}

export function BoxPlotChart({ detail }: { detail: NumericDetail }) {
  const t = useChartTheme()
  const option = useMemo<EChartsCoreOption>(() => {
    const b = detail.box
    const all = [b.low, b.high, ...b.outliers]
    const lo = Math.min(...all)
    const hi = Math.max(...all)
    const pad = (hi - lo) * 0.03 || 1
    return {
      grid: { left: 8, right: 16, top: 8, bottom: 8, containLabel: true },
      tooltip: {
        ...tooltipBase(t),
        trigger: 'item',
        formatter: (p: { seriesIndex: number; value: number[] }) =>
          p.seriesIndex === 0
            ? [
                `Upper whisker <b>${fmtNum(b.high)}</b>`,
                `Q3 <b>${fmtNum(b.q3)}</b>`,
                `Median <b>${fmtNum(b.median)}</b>`,
                `Q1 <b>${fmtNum(b.q1)}</b>`,
                `Lower whisker <b>${fmtNum(b.low)}</b>`,
              ].join('<br/>')
            : `Outlier <b>${fmtNum(p.value[0])}</b>`,
      },
      xAxis: { type: 'value', min: lo - pad, max: hi + pad, ...axisBase(t), axisLabel: { color: t.muted, fontSize: 11, formatter: fmtNum, showMinLabel: false, showMaxLabel: false } },
      yAxis: { type: 'category', data: [''], ...axisBase(t), axisLine: { show: false } },
      series: [
        {
          type: 'boxplot',
          name: detail.name,
          data: [[b.low, b.q1, b.median, b.q3, b.high]],
          boxWidth: [24, 36],
          itemStyle: { color: t.surface, borderColor: t.brand, borderWidth: 2 },
          emphasis: { itemStyle: { borderColor: t.brand, borderWidth: 2.5 } },
        },
        {
          type: 'scatter',
          name: 'Outliers',
          data: b.outliers.map((v) => [v, 0]),
          symbolSize: 8,
          itemStyle: { color: t.brand, opacity: 0.55, borderColor: t.surface, borderWidth: 1 },
        },
      ],
    }
  }, [detail, t])
  return <EChart option={option} height={110} label={`Box plot of ${detail.name}`} />
}

// ---- categorical column ------------------------------------------------------

export function CategoryBars({ detail }: { detail: CategoricalDetail }) {
  const t = useChartTheme()
  const rows = useMemo(() => {
    const r = detail.categories.map((c) => ({ label: c.value, count: c.count, pct: c.pct, other: false }))
    if (detail.other.count) {
      r.push({
        label: `Other (${detail.other.categories})`,
        count: detail.other.count,
        pct: (detail.other.count / detail.count) * 100,
        other: true,
      })
    }
    return r.reverse()
  }, [detail])
  const option = useMemo<EChartsCoreOption>(
    () => ({
      grid: { left: 8, right: 88, top: 4, bottom: 4, containLabel: true },
      tooltip: {
        ...tooltipBase(t),
        trigger: 'axis',
        axisPointer: { type: 'shadow', shadowStyle: { color: t.grid, opacity: 0.4 } },
        formatter: (items: { dataIndex: number }[]) => {
          const r = rows[items[0].dataIndex]
          return `<b>${r.label}</b><br/>${fmtInt(r.count)} rows · ${r.pct.toFixed(1)}%`
        },
      },
      xAxis: { type: 'value', ...axisBase(t), axisLabel: { show: false }, splitLine: { show: false } },
      yAxis: {
        type: 'category',
        data: rows.map((r) => r.label),
        ...axisBase(t),
        axisLine: { show: false },
        axisLabel: { color: t.text2, fontSize: 12, width: 150, overflow: 'truncate' },
      },
      series: [
        {
          type: 'bar',
          name: 'Rows',
          data: rows.map((r) => ({ value: r.count, itemStyle: { color: r.other ? t.other : t.brand } })),
          barMaxWidth: 18,
          itemStyle: { borderRadius: [0, 4, 4, 0] },
          label: {
            show: true,
            position: 'right',
            color: t.text2,
            fontSize: 11,
            formatter: ({ dataIndex }: { dataIndex: number }) => `${fmtInt(rows[dataIndex].count)} · ${rows[dataIndex].pct.toFixed(0)}%`,
          },
        },
      ],
    }),
    [rows, t],
  )
  return <EChart option={option} height={Math.max(120, rows.length * 28 + 16)} label={`Bar chart of ${detail.name} categories`} />
}

// ---- correlations ------------------------------------------------------------

export function CorrelationHeatmap({ data, onPick }: { data: Correlations; onPick: (a: string, b: string) => void }) {
  const t = useChartTheme()
  const cols = data.columns
  const option = useMemo<EChartsCoreOption>(() => {
    const cells = data.matrix.flatMap((row, i) =>
      row.map((r, j) =>
        i === j
          ? // A column against itself is always 1: grey it out so the real pairs stand out.
            { value: [j, i, 1], visualMap: false, itemStyle: { color: t.surface2 }, label: { show: false } }
          : {
              value: [j, i, r ?? 0],
              // Strong cells are dark in both themes, so they get light ink.
              label: { color: r !== null && Math.abs(r) >= 0.6 ? '#ffffff' : t.text },
            },
      ),
    )
    return {
      grid: { left: 8, right: 8, top: 8, bottom: 56, containLabel: true },
      tooltip: {
        ...tooltipBase(t),
        formatter: ({ value }: { value: [number, number, number] }) =>
          value[0] === value[1] ? cols[value[0]] : `<b>${cols[value[1]]}</b> × <b>${cols[value[0]]}</b><br/>r = ${value[2].toFixed(2)}`,
      },
      xAxis: {
        type: 'category',
        data: cols,
        ...axisBase(t),
        splitLine: { show: false },
        axisLabel: { color: t.text2, fontSize: 11, rotate: cols.length > 6 ? 40 : 0, interval: 0, width: 90, overflow: 'truncate' },
      },
      yAxis: {
        type: 'category',
        data: cols,
        inverse: true,
        ...axisBase(t),
        splitLine: { show: false },
        axisLabel: { color: t.text2, fontSize: 11, interval: 0, width: 110, overflow: 'truncate' },
      },
      visualMap: {
        type: 'continuous',
        min: -1,
        max: 1,
        calculable: false,
        orient: 'horizontal',
        left: 'center',
        bottom: 0,
        itemWidth: 12,
        itemHeight: 160,
        text: ['+1', '−1'],
        textGap: 8,
        textStyle: { color: t.muted, fontSize: 11 },
        inRange: { color: [t.diverge.neg, t.diverge.mid, t.diverge.pos] },
      },
      series: [
        {
          type: 'heatmap',
          data: cells,
          itemStyle: { borderColor: t.surface, borderWidth: 2, borderRadius: 3 },
          label: { show: cols.length <= 10, fontSize: 11, formatter: ({ value }: { value: number[] }) => value[2].toFixed(2) },
          emphasis: { itemStyle: { borderColor: t.text, borderWidth: 2 } },
          cursor: 'pointer',
        },
      ],
    }
  }, [data, cols, t])
  const handleClick = useCallback(
    ({ data: d }: { data: unknown }) => {
      const [j, i] = (d as { value: number[] }).value
      if (i !== j) onPick(cols[j], cols[i])
    },
    [cols, onPick],
  )
  const size = Math.min(640, Math.max(300, cols.length * 44 + 120))
  return <EChart option={option} height={size} label="Correlation matrix heatmap" onClick={handleClick} />
}

// ---- scatter -----------------------------------------------------------------

// Shape is a second cue next to colour, so groups stay apart without relying on hue alone.
const SYMBOLS = ['circle', 'diamond', 'triangle', 'rect']

export function ExploreScatter({ data }: { data: ScatterData }) {
  const t = useChartTheme()
  const option = useMemo<EChartsCoreOption>(() => {
    const grouped = data.groups.length > 1
    const xs = data.groups.flatMap((g) => g.points.map((p) => p[0]))
    const xMin = Math.min(...xs)
    const xMax = Math.max(...xs)
    const { slope, intercept } = data.trend
    const color = (label: string, i: number) => (!grouped ? t.brand : label === 'Other' ? t.other : t.series[i % 3])
    return {
      // Thousands of points: skip the entry animation so the chart appears at once.
      animation: false,
      grid: { left: 8, right: 16, top: grouped ? 48 : 28, bottom: 36, containLabel: true },
      legend: grouped
        ? { top: 0, right: 0, itemWidth: 12, itemHeight: 12, textStyle: { color: t.text2, fontSize: 12 }, data: data.groups.map((g) => g.label) }
        : undefined,
      tooltip: {
        ...tooltipBase(t),
        trigger: 'item',
        formatter: (p: { seriesName: string; value: [number, number] }) =>
          p.seriesName === 'Trend'
            ? 'Linear trend'
            : `${grouped ? `<b>${p.seriesName}</b><br/>` : ''}${data.x} <b>${fmtNum(p.value[0])}</b><br/>${data.y} <b>${fmtNum(p.value[1])}</b>`,
      },
      xAxis: {
        type: 'value',
        scale: true,
        name: data.x,
        nameLocation: 'middle',
        nameGap: 26,
        ...axisBase(t),
        axisLabel: { color: t.muted, fontSize: 11, formatter: fmtNum },
      },
      yAxis: {
        type: 'value',
        scale: true,
        name: data.y,
        nameLocation: 'end',
        nameGap: 12,
        ...axisBase(t),
        nameTextStyle: { color: t.text2, fontSize: 12, align: 'left' },
        axisLabel: { color: t.muted, fontSize: 11, formatter: fmtNum },
      },
      series: [
        ...data.groups.map((g, i) => ({
          type: 'scatter',
          name: g.label,
          data: g.points,
          symbol: grouped ? SYMBOLS[g.label === 'Other' ? 3 : i % 3] : 'circle',
          symbolSize: 8,
          large: g.points.length > 1500,
          itemStyle: { color: color(g.label, i), opacity: 0.7, borderColor: t.surface, borderWidth: 1 },
          emphasis: { scale: 1.6, itemStyle: { opacity: 1 } },
        })),
        {
          type: 'line',
          name: 'Trend',
          data: [
            [xMin, slope * xMin + intercept],
            [xMax, slope * xMax + intercept],
          ],
          symbol: 'none',
          lineStyle: { color: t.text2, width: 1.5, type: 'dashed' },
          silent: true,
          z: 5,
        },
      ],
    }
  }, [data, t])
  return <EChart option={option} height={380} label={`Scatter plot of ${data.y} against ${data.x}`} />
}

// ---- outliers ----------------------------------------------------------------

export function OutlierBars({ data, onPick }: { data: OutliersOverview; onPick: (column: string) => void }) {
  const t = useChartTheme()
  const rows = useMemo(() => [...data.columns].reverse(), [data])
  const option = useMemo<EChartsCoreOption>(
    () => ({
      grid: { left: 8, right: 96, top: 4, bottom: 4, containLabel: true },
      tooltip: {
        ...tooltipBase(t),
        trigger: 'axis',
        axisPointer: { type: 'shadow', shadowStyle: { color: t.grid, opacity: 0.4 } },
        formatter: (items: { dataIndex: number }[]) => {
          const r = rows[items[0].dataIndex]
          return `<b>${r.column}</b><br/>${fmtInt(r.count)} outliers (${r.pct.toFixed(1)}%)<br/>${fmtInt(r.below)} below ${fmtNum(r.lower)} · ${fmtInt(r.above)} above ${fmtNum(r.upper)}<br/><span style="opacity:.7">Click to inspect</span>`
        },
      },
      xAxis: { type: 'value', ...axisBase(t), axisLabel: { show: false }, splitLine: { show: false } },
      yAxis: {
        type: 'category',
        data: rows.map((r) => r.column),
        ...axisBase(t),
        axisLine: { show: false },
        axisLabel: { color: t.text2, fontSize: 12, width: 150, overflow: 'truncate' },
      },
      series: [
        {
          type: 'bar',
          name: 'Outliers',
          data: rows.map((r) => r.pct),
          barMaxWidth: 18,
          cursor: 'pointer',
          itemStyle: { color: t.brand, borderRadius: [0, 4, 4, 0] },
          label: {
            show: true,
            position: 'right',
            color: t.text2,
            fontSize: 11,
            formatter: ({ dataIndex }: { dataIndex: number }) => `${fmtInt(rows[dataIndex].count)} · ${rows[dataIndex].pct.toFixed(1)}%`,
          },
        },
      ],
    }),
    [rows, t],
  )
  const handleClick = useCallback(({ dataIndex }: { dataIndex: number }) => onPick(rows[dataIndex].column), [rows, onPick])
  return <EChart option={option} height={Math.max(100, rows.length * 30 + 16)} label="Share of outliers per numeric column" onClick={handleClick} />
}
