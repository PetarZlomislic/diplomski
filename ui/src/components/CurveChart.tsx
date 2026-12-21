import { useEffect, useMemo, useRef, useState } from 'react'
import type { SeriesPoint } from '../api'

// src/analysis.py assigns each arm a colour from the light palette; these are the matching
// steps selected for a dark surface, so the series keep their identity in both themes instead
// of a light palette being shown on a dark panel. Both sets are validated (worst adjacent CVD
// delta-E 25.0 light / 27.6 dark) against the dashboard's own panel colours.
const DARK_STEP: Record<string, string> = {
  '#2a78d6': '#3987e5', // blue
  '#eb6834': '#d95926', // orange
  '#1baf7a': '#199e70', // aqua
  '#eda100': '#c98500', // yellow
  '#e87ba4': '#d55181', // magenta
  '#008300': '#008300', // green
  '#4a3aa7': '#9085e9', // violet
  '#e34948': '#e66767', // red
}

const W = 268
const H = 186
const M = { top: 10, right: 14, bottom: 30, left: 40 }
const PLOT_W = W - M.left - M.right
const PLOT_H = H - M.top - M.bottom

function useDarkMode(): boolean {
  const [dark, setDark] = useState(
    () => typeof window !== 'undefined' && window.matchMedia('(prefers-color-scheme: dark)').matches,
  )
  useEffect(() => {
    const mq = window.matchMedia('(prefers-color-scheme: dark)')
    const on = (e: MediaQueryListEvent) => setDark(e.matches)
    mq.addEventListener('change', on)
    return () => mq.removeEventListener('change', on)
  }, [])
  return dark
}

/** Four or five ticks spanning the domain, at readable round-ish values. */
function ticks(lo: number, hi: number, count = 4): number[] {
  if (hi <= lo) return [lo]
  const step = (hi - lo) / count
  return Array.from({ length: count + 1 }, (_, i) => lo + i * step)
}

interface FacetProps {
  degradation: string
  points: SeriesPoint[]
  colors: Record<string, string>
  metric: 'f1' | 'r'
  yDomain: [number, number]
  showBand: boolean
  showY: boolean
}

function Facet({ degradation, points, colors, metric, yDomain, showBand, showY }: FacetProps) {
  const [hover, setHover] = useState<number | null>(null)
  const svg = useRef<SVGSVGElement | null>(null)

  const severities = useMemo(
    () => [...new Set(points.map((p) => p.severity))].sort((a, b) => a - b),
    [points],
  )
  const byModel = useMemo(() => {
    const m = new Map<string, SeriesPoint[]>()
    for (const p of points) {
      if (!m.has(p.model)) m.set(p.model, [])
      m.get(p.model)!.push(p)
    }
    for (const list of m.values()) list.sort((a, b) => a.severity - b.severity)
    return m
  }, [points])

  if (!severities.length) return null

  // Per-facet x scale: temporal is measured in grid steps up to 8 while the others stop at 1,
  // so one shared x would squash them. Faceting is what makes separate scales legitimate.
  const xLo = severities[0]
  const xHi = severities[severities.length - 1]
  const x = (v: number) => M.left + (xHi === xLo ? PLOT_W / 2 : ((v - xLo) / (xHi - xLo)) * PLOT_W)
  const [yLo, yHi] = yDomain
  const y = (v: number) => M.top + PLOT_H - ((v - yLo) / (yHi - yLo || 1)) * PLOT_H

  const val = (p: SeriesPoint) => (metric === 'f1' ? p.f1 : p.r)
  const lo = (p: SeriesPoint) => (metric === 'f1' ? p.f1_min : p.r_min)
  const hi = (p: SeriesPoint) => (metric === 'f1' ? p.f1_max : p.r_max)

  const nearest = (clientX: number) => {
    const rect = svg.current?.getBoundingClientRect()
    if (!rect) return null
    const px = ((clientX - rect.left) / rect.width) * W
    let best = severities[0]
    for (const s of severities) if (Math.abs(x(s) - px) < Math.abs(x(best) - px)) best = s
    return best
  }

  const atHover = hover === null
    ? []
    : [...byModel.entries()]
        .map(([model, list]) => ({ model, point: list.find((p) => p.severity === hover) }))
        .filter((d) => d.point)
        .sort((a, b) => val(b.point!) - val(a.point!))

  return (
    <figure className="facet">
      <figcaption>
        {degradation}
        <span className="muted"> · {degradation === 'cross_modal_conflict' ? 'grid steps' : 'severity'}</span>
      </figcaption>
      <div className="facet-plot">
        <svg
          ref={svg}
          viewBox={`0 0 ${W} ${H}`}
          role="img"
          aria-label={`${degradation}: ${metric === 'f1' ? 'macro F1' : 'retention'} against severity`}
          onMouseMove={(e) => setHover(nearest(e.clientX))}
          onMouseLeave={() => setHover(null)}
        >
          {/* recessive grid */}
          {ticks(yLo, yHi).map((t) => (
            <g key={t}>
              <line
                x1={M.left}
                x2={M.left + PLOT_W}
                y1={y(t)}
                y2={y(t)}
                style={{ stroke: 'var(--grid)' }}
                strokeWidth={1}
              />
              {showY && (
                <text x={M.left - 6} y={y(t) + 3} textAnchor="end" className="tick">
                  {t.toFixed(metric === 'f1' ? 2 : 2)}
                </text>
              )}
            </g>
          ))}

          {hover !== null && (
            <line
              x1={x(hover)}
              x2={x(hover)}
              y1={M.top}
              y2={M.top + PLOT_H}
              style={{ stroke: 'var(--muted-line)' }}
              strokeWidth={1}
              strokeDasharray="3 3"
            />
          )}

          {/* min-max band across seeds, drawn under the lines */}
          {showBand &&
            [...byModel.entries()].map(([model, list]) => {
              const up = list.map((p) => `${x(p.severity)},${y(hi(p))}`)
              const down = [...list].reverse().map((p) => `${x(p.severity)},${y(lo(p))}`)
              return (
                <polygon
                  key={`band-${model}`}
                  points={[...up, ...down].join(' ')}
                  fill={colors[model]}
                  opacity={0.15}
                />
              )
            })}

          {[...byModel.entries()].map(([model, list]) => (
            <g key={model}>
              <polyline
                points={list.map((p) => `${x(p.severity)},${y(val(p))}`).join(' ')}
                fill="none"
                stroke={colors[model]}
                strokeWidth={2}
                strokeLinejoin="round"
                strokeLinecap="round"
              />
              {list.map((p) => (
                <circle
                  key={p.severity}
                  cx={x(p.severity)}
                  cy={y(val(p))}
                  r={hover === p.severity ? 5 : 4}
                  fill={colors[model]}
                  strokeWidth={2}
                  style={{ stroke: 'var(--panel)' }}
                />
              ))}
            </g>
          ))}

          <line
            x1={M.left}
            x2={M.left + PLOT_W}
            y1={M.top + PLOT_H}
            y2={M.top + PLOT_H}
            style={{ stroke: 'var(--axis)' }}
            strokeWidth={1}
          />
          {severities.map((s) => (
            <text key={s} x={x(s)} y={H - 10} textAnchor="middle" className="tick">
              {Number.isInteger(s) ? s : s.toFixed(1)}
            </text>
          ))}
        </svg>

        {atHover.length > 0 && (
          <div className={`tip ${x(hover!) > W / 2 ? 'tip-left' : 'tip-right'}`}>
            <strong>
              {degradation} @ {hover}
            </strong>
            {atHover.map(({ model, point }) => (
              <div key={model} className="tip-row">
                <span className="swatch" style={{ background: colors[model] }} />
                <span className="tip-name">{model}</span>
                <span className="tip-val">{val(point!).toFixed(3)}</span>
              </div>
            ))}
          </div>
        )}
      </div>
    </figure>
  )
}

export interface CurveChartProps {
  title: string
  ylabel: string
  metric: 'f1' | 'r'
  degradations: string[]
  series: Record<string, SeriesPoint[]>
  colors: Record<string, string>
  models: string[]
  seeds: number
}

export default function CurveChart({
  title,
  ylabel,
  metric,
  degradations,
  series,
  colors,
  models,
  seeds,
}: CurveChartProps) {
  const dark = useDarkMode()
  const themed = useMemo(() => {
    const out: Record<string, string> = {}
    for (const [model, hex] of Object.entries(colors)) {
      out[model] = dark ? (DARK_STEP[hex.toLowerCase()] ?? hex) : hex
    }
    return out
  }, [colors, dark])

  // One y domain across the facets of a chart, so a drop in one panel is comparable with
  // another. Separate x scales per facet, separate y between the two charts.
  const yDomain = useMemo<[number, number]>(() => {
    const vals: number[] = []
    for (const deg of degradations) {
      for (const p of series[deg] ?? []) {
        vals.push(metric === 'f1' ? p.f1_min : p.r_min, metric === 'f1' ? p.f1_max : p.r_max)
      }
    }
    if (!vals.length) return [0, 1]
    const lo = Math.min(...vals)
    const hi = Math.max(...vals)
    const pad = (hi - lo || 1) * 0.08
    return [Math.max(0, lo - pad), hi + pad]
  }, [degradations, series, metric])

  if (!degradations.length) return <p className="muted">No swept evaluations in this group.</p>

  return (
    <section>
      <header className="section-head">
        <h2>{title}</h2>
        <span className="muted small">{ylabel}</span>
      </header>

      <div className="legend">
        {models.map((m) => (
          <span key={m} className="legend-item">
            <span className="swatch" style={{ background: themed[m] }} />
            {m}
          </span>
        ))}
      </div>

      <div className="facets">
        {degradations.map((deg, i) => (
          <Facet
            key={deg}
            degradation={deg}
            points={series[deg] ?? []}
            colors={themed}
            metric={metric}
            yDomain={yDomain}
            showBand={seeds > 1}
            showY={i === 0}
          />
        ))}
      </div>

      {seeds <= 1 && (
        <p className="muted small">
          One seed in this group, so there is no min–max band: a single run is a line, not a
          range.
        </p>
      )}
    </section>
  )
}
