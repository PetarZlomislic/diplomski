import { useState } from 'react'
import { formatHours, type JobList, type Submission } from '../api'

const TERMINAL = new Set(['COMPLETED', 'ERROR', 'CANCELED', 'DELETED'])

function stageClass(stage: string): string {
  if (stage === 'COMPLETED') return 'ok'
  if (stage === 'ERROR' || stage === 'CANCELED' || stage === 'DELETED') return 'bad'
  if (TERMINAL.has(stage)) return ''
  return 'busy'
}

function SubmissionRow({ sub }: { sub: Submission }) {
  const [open, setOpen] = useState(false)
  return (
    <>
      <tr className={sub.state === 'failed' ? 'bad-row' : undefined}>
        <td>
          <button className="linkish" onClick={() => setOpen((o) => !o)}>
            {open ? '▾' : '▸'} {sub.entry}
          </button>
        </td>
        <td>{sub.service}</td>
        <td className="mono small">{sub.overrides.join(' ') || <span className="muted">—</span>}</td>
        <td>
          <span className={`pill ${sub.state === 'failed' ? 'bad' : sub.state === 'submitting' ? 'busy' : 'ok'}`}>
            {sub.state}
          </span>
        </td>
        <td className="mono small">
          {sub.job_ids.length ? sub.job_ids.join(', ') : <span className="muted">—</span>}
        </td>
      </tr>
      {open && (
        <tr>
          <td colSpan={5}>
            {sub.error && <p className="reason">{sub.error}</p>}
            <pre className="log">{sub.log || '(no output yet)'}</pre>
          </td>
        </tr>
      )}
    </>
  )
}

export default function Jobs({ list }: { list: JobList | null }) {
  if (!list) return <p className="muted">Loading…</p>

  return (
    <>
      <section>
        <header className="section-head">
          <h2>Remote jobs</h2>
          {list.jobs.length > 0 && (
            <span className="muted">
              est. spend ${list.total_estimated_cost.toFixed(2)}
            </span>
          )}
        </header>
        {list.jobs.length === 0 ? (
          <p className="muted">
            No HF jobs tracked. Jobs appear here once submitted, and any sweep manifest in{' '}
            <code>outputs/sweeps/</code> is picked up too.
          </p>
        ) : (
          <div className="scroll-x">
            <table>
              <thead>
                <tr>
                  <th>job</th>
                  <th>stage</th>
                  <th>phase</th>
                  <th className="num">epoch</th>
                  <th className="num">step</th>
                  <th className="num">smp/s</th>
                  <th className="num">data wait</th>
                  <th className="num">val F1</th>
                  <th className="num">test F1</th>
                  <th className="num">run</th>
                  <th className="num">$</th>
                  <th>note</th>
                </tr>
              </thead>
              <tbody>
                {list.jobs.map((j) => (
                  <tr key={j.job_id}>
                    <td className="mono">{j.label}</td>
                    <td>
                      <span className={`pill ${stageClass(j.stage)}`}>{j.stage}</span>
                    </td>
                    <td>{j.phase || <span className="muted">—</span>}</td>
                    <td className="num">{j.epoch ?? '–'}</td>
                    <td className="num">
                      {j.step === null ? '–' : `${j.step}${j.max_steps ? `/${j.max_steps}` : ''}`}
                    </td>
                    <td className="num">{j.samples_per_s?.toFixed(0) ?? '–'}</td>
                    <td className={`num ${(j.data_wait_frac ?? 0) >= 0.3 ? 'warn' : ''}`}>
                      {j.data_wait_frac?.toFixed(2) ?? '–'}
                    </td>
                    <td className="num">{j.val_f1?.toFixed(3) ?? '–'}</td>
                    <td className="num">{j.test_f1?.toFixed(3) ?? '–'}</td>
                    <td className="num">{formatHours(j.running_seconds)}</td>
                    <td className="num">
                      {j.free ? <span className="muted">free</span> : j.estimated_cost.toFixed(2)}
                    </td>
                    <td className="small">{j.note}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
        <p className="muted small">
          A data wait at or above 0.30 is highlighted: the loader, not the GPU, is setting the
          pace. Kaggle is free inside the weekly quota. One kernel runs a whole{' '}
          <code>exp1_run</code>, so its row carries the arm it is on now, not one row per arm.
        </p>
      </section>

      <section>
        <h2>Submissions from this dashboard</h2>
        {list.submissions.length === 0 ? (
          <p className="muted">Nothing submitted yet.</p>
        ) : (
          <div className="scroll-x">
            <table>
              <thead>
                <tr>
                  <th>entry</th>
                  <th>service</th>
                  <th>overrides</th>
                  <th>state</th>
                  <th>job ids</th>
                </tr>
              </thead>
              <tbody>
                {list.submissions.map((s) => (
                  <SubmissionRow key={s.submission_id} sub={s} />
                ))}
              </tbody>
            </table>
          </div>
        )}
        <p className="muted small">
          Kaggle runs in one kernel, so it reports progress through the submission log rather than
          the job table above.
        </p>
      </section>
    </>
  )
}
