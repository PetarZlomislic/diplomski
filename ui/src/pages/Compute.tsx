import { useMemo, useState } from 'react'
import type { ComputeStatus } from '../api'

export default function Compute({ status }: { status: ComputeStatus | null }) {
  const [showAll, setShowAll] = useState(false)

  const hardware = useMemo(() => {
    if (!status) return []
    return showAll ? status.hardware : status.hardware.filter((h) => h.gpu !== null)
  }, [status, showAll])

  if (!status) return <p className="muted">Reading quotas…</p>

  return (
    <>
      <section>
        <h2>What each service has left</h2>
        <div className="cards">
          {status.services.map((s) => (
            <article key={s.service} className={`card ${s.available ? 'ok' : 'bad'}`}>
              <header>
                <h3>{s.service === 'hf' ? 'HF Jobs' : 'Kaggle'}</h3>
                <span className={`pill ${s.available ? 'ok' : 'bad'}`}>
                  {s.available ? 'ready' : 'blocked'}
                </span>
              </header>

              {s.hours_left !== null ? (
                <>
                  <p className="big">
                    {s.hours_left.toFixed(1)}
                    <small> GPU h left</small>
                  </p>
                  {s.session_cap_h !== null && (
                    <div
                      className="meter"
                      title={`${s.hours_left.toFixed(1)} h left; one session can use at most ${s.session_cap_h} h`}
                    >
                      <div
                        className="meter-fill"
                        style={{ width: `${Math.min(100, (s.hours_left / 30) * 100)}%` }}
                      />
                    </div>
                  )}
                  {s.refreshes_at && (
                    <p className="muted small">
                      refills {new Date(s.refreshes_at).toLocaleDateString()} · session cap{' '}
                      {s.session_cap_h} h
                    </p>
                  )}
                </>
              ) : (
                <p className="big muted">
                  —<small>{s.balance_known ? ' unknown' : ' not exposed'}</small>
                </p>
              )}

              {s.reason && <p className="reason">{s.reason}</p>}
              {s.note && <p className="muted small">{s.note}</p>}
            </article>
          ))}
        </div>
      </section>

      <section>
        <header className="section-head">
          <h2>Where a job could run</h2>
          <label className="toggle">
            <input type="checkbox" checked={showAll} onChange={(e) => setShowAll(e.target.checked)} />
            include CPU-only
          </label>
        </header>
        <div className="scroll-x">
          <table>
            <thead>
              <tr>
                <th>flavor</th>
                <th>service</th>
                <th className="num">$/h</th>
                <th className="num">vCPU</th>
                <th>GPU</th>
                <th className="num">disk</th>
                <th className="num">RAM</th>
              </tr>
            </thead>
            <tbody>
              {hardware.map((h) => (
                <tr key={`${h.service}-${h.name}`}>
                  <td className="mono">{h.name}</td>
                  <td>{h.service}</td>
                  <td className="num">{h.price_per_hour === 0 ? 'free' : h.price_per_hour.toFixed(2)}</td>
                  <td className="num">{h.vcpu}</td>
                  <td>{h.gpu ?? <span className="muted">—</span>}</td>
                  <td className="num">{h.disk_gb.toFixed(0)} GB</td>
                  <td className="num">{h.ram_gb.toFixed(0)} GB</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="muted small">
          Prices come live from the Hub; Kaggle is free within the weekly quota. `submit.py auto`
          ranks these by cost plus the value of waiting.
        </p>
      </section>
    </>
  )
}
