import { Fragment, useEffect, useMemo, useState } from 'react'
import { api, formatHours, type EvaluationResults, type HistoryItem } from '../api'

function Results({ runId }: { runId: string }) {
  const [res, setRes] = useState<EvaluationResults | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let live = true
    api
      .results(runId)
      .then((r) => live && setRes(r))
      .catch((e) => live && setError(String((e as Error).message ?? e)))
    return () => {
      live = false
    }
  }, [runId])

  if (error) return <p className="reason">{error}</p>
  if (!res) return <p className="muted small">Reading results…</p>

  const sorted = [...res.rows].sort(
    (a, b) =>
      a.degradation.localeCompare(b.degradation) || (a.severity ?? 0) - (b.severity ?? 0),
  )
  const clean = sorted.find((r) => r.degradation === 'none')?.f1_macro ?? null

  return (
    <div className="scroll-x">
      <table className="inner">
        <thead>
          <tr>
            <th>degradation</th>
            <th className="num">severity</th>
            <th>split</th>
            <th className="num">macro F1</th>
            <th className="num">vs clean</th>
            <th className="num">accuracy</th>
          </tr>
        </thead>
        <tbody>
          {sorted.map((r, i) => {
            const drop = clean !== null && r.f1_macro !== null ? r.f1_macro - clean : null
            return (
              <tr key={i}>
                <td className="mono">{r.degradation}</td>
                <td className="num">{r.severity?.toFixed(2) ?? '–'}</td>
                <td>{r.split}</td>
                <td className="num">{r.f1_macro?.toFixed(4) ?? '–'}</td>
                <td className={`num ${drop !== null && drop < -0.05 ? 'warn' : ''}`}>
                  {drop === null || r.degradation === 'none' ? '–' : drop.toFixed(4)}
                </td>
                <td className="num">{r.accuracy?.toFixed(4) ?? '–'}</td>
              </tr>
            )
          })}
        </tbody>
      </table>
      <p className="muted small">
        {res.rows.length} rows from <code>{res.run_dir}</code>
      </p>
    </div>
  )
}

export default function History() {
  const [items, setItems] = useState<HistoryItem[]>([])
  const [total, setTotal] = useState(0)
  const [query, setQuery] = useState('')
  const [status, setStatus] = useState('all')
  const [open, setOpen] = useState<string | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [loading, setLoading] = useState(true)

  useEffect(() => {
    api
      .history(200, 0)
      .then((r) => {
        setItems(r.items)
        setTotal(r.total)
      })
      .catch((e) => setError(String((e as Error).message ?? e)))
      .finally(() => setLoading(false))
  }, [])

  const statuses = useMemo(
    () => ['all', ...Array.from(new Set(items.map((i) => i.status))).sort()],
    [items],
  )

  const shown = useMemo(() => {
    const q = query.trim().toLowerCase()
    return items.filter((i) => {
      if (status !== 'all' && i.status !== status) return false
      if (!q) return true
      return (
        i.run_id.toLowerCase().includes(q) ||
        (i.model ?? '').toLowerCase().includes(q) ||
        i.run_dir.toLowerCase().includes(q)
      )
    })
  }, [items, query, status])

  if (loading) return <p className="muted">Scanning outputs/…</p>
  if (error) return <div className="banner error">{error}</div>

  return (
    <section>
      <header className="section-head">
        <h2>Past runs</h2>
        <span className="muted small">
          {shown.length} of {total}
        </span>
      </header>

      <div className="filters">
        <input
          value={query}
          onChange={(e) => setQuery(e.target.value)}
          placeholder="filter by model, run id or path"
          spellCheck={false}
        />
        <select value={status} onChange={(e) => setStatus(e.target.value)}>
          {statuses.map((s) => (
            <option key={s} value={s}>
              {s}
            </option>
          ))}
        </select>
      </div>

      <div className="scroll-x">
        <table>
          <thead>
            <tr>
              <th>run</th>
              <th>model</th>
              <th className="num">seed</th>
              <th>status</th>
              <th>started</th>
              <th className="num">train</th>
              <th className="num">evals</th>
              <th className="num">val F1</th>
              <th />
            </tr>
          </thead>
          <tbody>
            {shown.map((i) => (
              <Fragment key={i.run_id}>
                <tr>
                  <td className="mono small">{i.run_id}</td>
                  <td>{i.model ?? <span className="muted">—</span>}</td>
                  <td className="num">{i.seed ?? '–'}</td>
                  <td>
                    <span className={`pill ${i.status === 'COMPLETED' ? 'ok' : i.status === 'FAILED' ? 'bad' : 'busy'}`}>
                      {i.status}
                    </span>
                  </td>
                  <td className="small">
                    {i.started_at ? new Date(i.started_at).toLocaleString() : '—'}
                  </td>
                  <td className="num">{formatHours(i.train_seconds)}</td>
                  <td className="num">
                    {i.evaluations || '–'}
                    {i.eval_seconds ? <span className="muted"> ({formatHours(i.eval_seconds)})</span> : null}
                  </td>
                  <td className="num">{i.val_f1?.toFixed(3) ?? '–'}</td>
                  <td>
                    {i.has_results && (
                      <button
                        className="linkish"
                        onClick={() => setOpen(open === i.run_id ? null : i.run_id)}
                      >
                        {open === i.run_id ? 'hide' : 'results'}
                      </button>
                    )}
                  </td>
                </tr>
                {open === i.run_id && (
                  <tr>
                    <td colSpan={9}>
                      <Results runId={i.run_id} />
                    </td>
                  </tr>
                )}
              </Fragment>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  )
}
