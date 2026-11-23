import { useEffect, useRef, useState } from 'react'
import { api, type ComputeStatus, type CostEstimate, type Submission } from '../api'

const ENTRIES = ['train', 'evaluate', 'exp1_run', 'prepare_data']

// Starting points, not a fixed menu: overrides stay free text so anything the CLI accepts works.
const PRESETS: { label: string; entry: string; overrides: string }[] = [
  { label: 'Smoke test (CPU)', entry: 'train', overrides: '+experiment=smoke' },
  { label: 'Train one arm', entry: 'train', overrides: 'model=opt seed=0' },
  { label: 'Exp1 pilot', entry: 'exp1_run', overrides: 'stage=pilot' },
]

export default function SubmitJob({
  compute,
  onDone,
}: {
  compute: ComputeStatus | null
  onDone: () => void
}) {
  const [entry, setEntry] = useState('train')
  const [service, setService] = useState('auto')
  const [overrides, setOverrides] = useState('model=opt seed=0')
  const [data, setData] = useState('')
  const [timeout_, setTimeout_] = useState('')
  const [timeValue, setTimeValue] = useState(1)
  const [allowDirty, setAllowDirty] = useState(false)
  const [busy, setBusy] = useState(false)
  const [result, setResult] = useState<Submission | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [est, setEst] = useState<CostEstimate | null>(null)
  const [estError, setEstError] = useState<string | null>(null)
  const [estimating, setEstimating] = useState(false)
  const inflight = useRef<AbortController | null>(null)

  const blocked = compute?.services.filter((s) => !s.available) ?? []

  // Re-price as the form changes, debounced: each estimate composes the Hydra config and may
  // fetch a dataset manifest, so it is too costly to run on every keystroke.
  useEffect(() => {
    const timer = window.setTimeout(() => {
      inflight.current?.abort()
      const ctrl = new AbortController()
      inflight.current = ctrl
      setEstimating(true)
      api
        .estimate(
          {
            entry,
            service,
            overrides: overrides.trim().split(/\s+/).filter(Boolean),
            data: data.trim().split(/\s+/).filter(Boolean),
            timeout: timeout_.trim() || null,
            time_value: timeValue,
            allow_dirty: true,
            dry_run: true,
          },
          ctrl.signal,
        )
        .then((e) => {
          setEst(e)
          setEstError(null)
        })
        .catch((e) => {
          if ((e as Error).name === 'AbortError') return
          setEst(null)
          setEstError(String((e as Error).message ?? e))
        })
        .finally(() => {
          if (!ctrl.signal.aborted) setEstimating(false)
        })
    }, 600)
    return () => window.clearTimeout(timer)
  }, [entry, service, overrides, data, timeout_, timeValue])

  async function send(dryRun: boolean) {
    setBusy(true)
    setError(null)
    setResult(null)
    try {
      const sub = await api.submit({
        entry,
        service,
        overrides: overrides.trim().split(/\s+/).filter(Boolean),
        data: data.trim().split(/\s+/).filter(Boolean),
        timeout: timeout_.trim() || null,
        time_value: timeValue,
        allow_dirty: allowDirty,
        dry_run: dryRun,
      })
      setResult(sub)
      // Follow it until the submit command exits, so the log and job id land here.
      let current = sub
      for (let i = 0; i < 150 && (current.state === 'submitting' || current.state === 'submitted'); i++) {
        await new Promise((r) => window.setTimeout(r, 1000))
        current = await api.submission(sub.submission_id)
        setResult(current)
      }
    } catch (e) {
      setError(String((e as Error).message ?? e))
    } finally {
      setBusy(false)
    }
  }

  return (
    <section className="narrow">
      <h2>Submit a job</h2>
      <p className="muted small">
        This runs <code>scripts/submit.py</code>, so a job started here is identical to one started
        from the terminal.
      </p>

      {blocked.length > 0 && (
        <div className="banner warn">
          {blocked.map((s) => (
            <div key={s.service}>
              <strong>{s.service}</strong> cannot take a job: {s.reason}
            </div>
          ))}
        </div>
      )}

      <div className="presets">
        {PRESETS.map((p) => (
          <button
            key={p.label}
            type="button"
            className="chip"
            onClick={() => {
              setEntry(p.entry)
              setOverrides(p.overrides)
            }}
          >
            {p.label}
          </button>
        ))}
      </div>

      <form
        onSubmit={(e) => {
          e.preventDefault()
          void send(false)
        }}
      >
        <div className="row">
          <label>
            Entrypoint
            <select value={entry} onChange={(e) => setEntry(e.target.value)}>
              {ENTRIES.map((x) => (
                <option key={x} value={x}>
                  {x}
                </option>
              ))}
            </select>
          </label>
          <label>
            Service
            <select value={service} onChange={(e) => setService(e.target.value)}>
              <option value="auto">auto — cheapest useful option</option>
              <option value="hf">hf — HF Jobs</option>
              <option value="kaggle">kaggle — one kernel</option>
            </select>
          </label>
        </div>

        <label>
          Hydra overrides
          <input
            value={overrides}
            onChange={(e) => setOverrides(e.target.value)}
            placeholder="model=opt seed=0 +experiment=exp1_pilot"
            spellCheck={false}
          />
          <small className="muted">Space separated, exactly as on the command line.</small>
        </label>

        <label>
          Extra datasets
          <input
            value={data}
            onChange={(e) => setData(e.target.value)}
            placeholder="owner/dataset owner/other"
            spellCheck={false}
          />
          <small className="muted">
            Only needed when the repo is not already in <code>data.data_uri</code>.
          </small>
        </label>

        <div className="row">
          <label>
            Timeout
            <input
              value={timeout_}
              onChange={(e) => setTimeout_(e.target.value)}
              placeholder="auto"
              disabled={service === 'kaggle'}
            />
            <small className="muted">
              {service === 'kaggle' ? 'Kaggle has no timeout flag.' : 'e.g. 4h, 90m.'}
            </small>
          </label>
          <label>
            Value of an hour waited
            <input
              type="number"
              min={0}
              step={0.5}
              value={timeValue}
              onChange={(e) => setTimeValue(Number(e.target.value))}
              disabled={service !== 'auto'}
            />
            <small className="muted">0 = cheapest, high = fastest. Used by auto.</small>
          </label>
        </div>

        <label className="checkbox">
          <input type="checkbox" checked={allowDirty} onChange={(e) => setAllowDirty(e.target.checked)} />
          Allow a dirty working tree
          <small className="muted">
            The job runs HEAD, so uncommitted changes will not be in it.
          </small>
        </label>

        <div className="actions">
          <button type="button" className="secondary" disabled={busy} onClick={() => void send(true)}>
            Dry run
          </button>
          <button type="submit" disabled={busy}>
            {busy ? 'Submitting…' : 'Submit'}
          </button>
        </div>
      </form>

      <div className="estimate">
        <header className="section-head">
          <h3>What it would cost</h3>
          {estimating && <span className="muted small">pricing…</span>}
        </header>

        {estError && (
          <p className="reason">
            Cannot price this yet — {estError}
          </p>
        )}

        {est && (
          <>
            <p className="muted small">
              {est.jobs} job{est.jobs === 1 ? '' : 's'}, {est.runs} run
              {est.runs === 1 ? '' : 's'}, {(est.train_samples / 1e3).toFixed(0)}k training
              samples, {est.gpu ? 'GPU' : 'CPU'}, data {est.data_gb.toFixed(1)} GB
              {!est.modelled && '; no speed model for this entry, so priced at the timeout'}
            </p>
            <div className="scroll-x">
              <table>
                <thead>
                  <tr>
                    <th>option</th>
                    <th className="num">time</th>
                    <th className="num">cost</th>
                    <th className="num">score</th>
                    <th>spec</th>
                  </tr>
                </thead>
                <tbody>
                  {est.options.map((o) => {
                    const picked = o.tags.includes('pick')
                    return (
                      <tr key={o.name} className={o.why_not ? 'muted' : undefined}>
                        <td className="mono">
                          {picked && <span className="pick">→ </span>}
                          {o.name}
                        </td>
                        <td className="num">
                          {o.why_not ? '' : o.hours < 1 ? `${Math.round(o.hours * 60)} min` : `${o.hours.toFixed(1)} h`}
                        </td>
                        <td className="num">{o.why_not ? '' : o.cost === 0 ? 'free' : `$${o.cost.toFixed(2)}`}</td>
                        <td className="num">{o.why_not ? '' : `$${o.score.toFixed(2)}`}</td>
                        <td className="small">
                          {o.why_not ? (
                            o.why_not
                          ) : (
                            <>
                              {o.gpu ?? 'CPU'}, {o.vcpu} vCPU
                              {o.loader_bound && <span className="warn"> · input-bound</span>}
                              {o.tags.filter((t) => t !== 'pick').length > 0 && (
                                <span className="muted"> [{o.tags.filter((t) => t !== 'pick').join(', ')}]</span>
                              )}
                            </>
                          )}
                        </td>
                      </tr>
                    )
                  })}
                </tbody>
              </table>
            </div>
            {est.hint && <p className="hint">{est.hint}</p>}
            <p className="muted small">
              Ranked by <code>submit.py</code>'s own planner, so these are the figures{' '}
              <code>auto</code> would act on. Whether a service can take a job <em>right now</em>{' '}
              is on the Compute tab — it is not checked here, to keep this fast.
            </p>
          </>
        )}
      </div>

      {error && <div className="banner error">{error}</div>}

      {result && (
        <div className="result">
          <header className="section-head">
            <h3>
              <span className={`pill ${result.state === 'failed' ? 'bad' : result.state === 'submitting' ? 'busy' : 'ok'}`}>
                {result.state}
              </span>
              {result.exit_code !== null && <span className="muted small"> exit {result.exit_code}</span>}
            </h3>
            {result.job_ids.length > 0 && (
              <button type="button" className="linkish" onClick={onDone}>
                watch it →
              </button>
            )}
          </header>
          {result.error && <p className="reason">{result.error}</p>}
          <pre className="log">{result.log}</pre>
        </div>
      )}
    </section>
  )
}
