import { useCallback, useEffect, useRef, useState } from 'react'
import { api, liveUrl, type ComputeStatus, type JobList } from './api'
import Compute from './pages/Compute'
import Jobs from './pages/Jobs'
import SubmitJob from './pages/SubmitJob'
import History from './pages/History'

type Tab = 'compute' | 'jobs' | 'submit' | 'history'

const TABS: { id: Tab; label: string }[] = [
  { id: 'compute', label: 'Compute' },
  { id: 'jobs', label: 'Jobs' },
  { id: 'submit', label: 'Submit' },
  { id: 'history', label: 'History' },
]

export default function App() {
  const [tab, setTab] = useState<Tab>('compute')
  const [compute, setCompute] = useState<ComputeStatus | null>(null)
  const [jobs, setJobs] = useState<JobList | null>(null)
  const [connected, setConnected] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const socket = useRef<WebSocket | null>(null)
  const retry = useRef<number | undefined>(undefined)

  // One socket for the whole app; the server pushes both feeds down it.
  const connect = useCallback(() => {
    const ws = new WebSocket(liveUrl())
    socket.current = ws
    ws.onopen = () => setConnected(true)
    ws.onmessage = (ev) => {
      try {
        const msg = JSON.parse(ev.data)
        if (msg.type === 'compute') setCompute(msg as ComputeStatus)
        else if (msg.type === 'jobs') setJobs(msg as JobList)
      } catch {
        /* ignore a malformed frame */
      }
    }
    ws.onclose = () => {
      setConnected(false)
      retry.current = window.setTimeout(connect, 3000)
    }
    ws.onerror = () => ws.close()
  }, [])

  useEffect(() => {
    // Seed from REST so the first paint is not empty: the socket's first poll is seconds away.
    api.computeStatus().then(setCompute).catch((e) => setError(String(e.message ?? e)))
    api.jobs().then(setJobs).catch(() => undefined)
    connect()
    return () => {
      window.clearTimeout(retry.current)
      socket.current?.close()
    }
  }, [connect])

  return (
    <div className="app">
      <header>
        <div className="title">
          <h1>robustness-eval</h1>
          <span className={connected ? 'live live-on' : 'live live-off'}>
            {connected ? 'live' : 'reconnecting…'}
          </span>
        </div>
        <nav>
          {TABS.map((t) => (
            <button key={t.id} className={tab === t.id ? 'active' : ''} onClick={() => setTab(t.id)}>
              {t.label}
              {t.id === 'jobs' && jobs?.jobs.length ? <span className="count">{jobs.jobs.length}</span> : null}
            </button>
          ))}
        </nav>
      </header>

      {error && <div className="banner error">{error}</div>}

      <main>
        {tab === 'compute' && <Compute status={compute} />}
        {tab === 'jobs' && <Jobs list={jobs} />}
        {tab === 'submit' && <SubmitJob compute={compute} onDone={() => setTab('jobs')} />}
        {tab === 'history' && <History />}
      </main>
    </div>
  )
}
