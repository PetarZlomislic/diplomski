// Types mirror the Pydantic models in dashboard/models.py.

export interface ServiceStatus {
  service: string
  available: boolean
  reason: string | null
  hours_left: number | null
  refreshes_at: string | null
  session_cap_h: number | null
  balance_known: boolean
  note: string | null
}

export interface HardwareOption {
  name: string
  service: string
  price_per_hour: number
  vcpu: number
  gpu: string | null
  disk_gb: number
  ram_gb: number
}

export interface ComputeStatus {
  services: ServiceStatus[]
  hardware: HardwareOption[]
}

export interface Submission {
  submission_id: string
  entry: string
  service: string
  overrides: string[]
  state: 'submitting' | 'submitted' | 'failed' | 'finished'
  job_ids: string[]
  submitted_at: string
  finished_at: string | null
  exit_code: number | null
  error: string | null
  log: string
}

export interface JobStatus {
  job_id: string
  label: string
  stage: string
  phase: string
  flavor: string
  epoch: number | null
  step: number | null
  max_steps: number | null
  samples_per_s: number | null
  data_wait_frac: number | null
  val_f1: number | null
  test_f1: number | null
  running_seconds: number
  estimated_cost: number
  free: boolean
  note: string
}

export interface JobList {
  jobs: JobStatus[]
  total_estimated_cost: number
  submissions: Submission[]
}

export interface CostOption {
  name: string
  service: string
  hours: number
  cost: number
  score: number
  gpu: string | null
  vcpu: number
  loader_bound: boolean
  tags: string[]
  why_not: string | null
}

export interface CostEstimate {
  options: CostOption[]
  jobs: number
  runs: number
  train_samples: number
  gpu: boolean
  data_gb: number
  modelled: boolean
  hint: string | null
}

export interface HistoryItem {
  run_id: string
  run_dir: string
  model: string | null
  seed: number | null
  status: string
  started_at: string | null
  train_seconds: number | null
  eval_seconds: number | null
  evaluations: number
  val_f1: number | null
  has_results: boolean
}

export interface HistoryResponse {
  items: HistoryItem[]
  total: number
  limit: number
  offset: number
}

export interface ResultsRow {
  run_id: string
  model: string
  degradation: string
  severity: number | null
  split: string
  seed: number | null
  f1_macro: number | null
  f1_micro: number | null
  accuracy: number | null
}

export interface EvaluationResults {
  run_dir: string
  rows: ResultsRow[]
}

export interface RunGroup {
  git_sha: string
  short_sha: string
  data_uri: string | null
  runs: number
  models: string[]
  seeds: number
  newest: number
  run_dirs: string[]
}

export interface CurvePoint {
  run_id: string
  model: string
  seed: number | null
  degradation: string
  severity: number
  f1: number
  clean: number
  retention: number
}

/** One arm at one severity, aggregated over seeds: mean with a min-max band. */
export interface SeriesPoint {
  model: string
  severity: number
  f1: number
  f1_min: number
  f1_max: number
  r: number
  r_min: number
  r_max: number
}

export interface Table1Row {
  model: string
  degradation: string
  n_seeds: number | null
  n_severities: number | null
  clean_mean: number | null
  AUDC_mean: number | null
  AUDC_min: number | null
  AUDC_max: number | null
  AUDC_rel_mean: number | null
  AUDC_rel_min: number | null
  AUDC_rel_max: number | null
  rank_AUDC: number | null
  rank_AUDC_rel: number | null
}

export interface OrderingRow {
  degradation: string
  order_AUDC: string | null
  order_AUDC_rel: string | null
  disagree: boolean | null
}

export interface HypothesisRow {
  hypothesis: string
  scope: string | null
  verdict: string | null
  evidence: string | null
  action: string | null
}

export interface AnalysisPayload {
  git_sha: string
  short_sha: string
  metric: string
  models: string[]
  degradations: string[]
  colors: Record<string, string>
  seeds: number
  curves: CurvePoint[]
  series: Record<string, SeriesPoint[]>
  table1: Table1Row[]
  orderings: OrderingRow[]
  hypotheses: HypothesisRow[]
}

export interface SubmitRequest {
  entry: string
  service: string
  overrides: string[]
  data: string[]
  timeout: string | null
  time_value: number
  allow_dirty: boolean
  dry_run: boolean
}

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`
    try {
      const body = await res.json()
      if (body?.detail) detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail)
    } catch {
      /* keep the status line */
    }
    throw new Error(detail)
  }
  return res.json() as Promise<T>
}

export const api = {
  computeStatus: () => fetch('/api/compute/status').then(json<ComputeStatus>),
  jobs: () => fetch('/api/jobs').then(json<JobList>),
  history: (limit = 50, offset = 0) =>
    fetch(`/api/history?limit=${limit}&offset=${offset}`).then(json<HistoryResponse>),
  results: (runId: string) =>
    fetch(`/api/results/${encodeURIComponent(runId)}`).then(json<EvaluationResults>),
  submit: (req: SubmitRequest) =>
    fetch('/api/jobs/submit', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(req),
    }).then(json<Submission>),
  estimate: (req: SubmitRequest, signal?: AbortSignal) =>
    fetch('/api/jobs/estimate', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(req),
      signal,
    }).then(json<CostEstimate>),
  submission: (id: string) =>
    fetch(`/api/submissions/${encodeURIComponent(id)}`).then(json<Submission>),
  analysisGroups: () => fetch('/api/analysis/groups').then(json<RunGroup[]>),
  analysis: (sha: string) =>
    fetch(`/api/analysis/${encodeURIComponent(sha)}`).then(json<AnalysisPayload>),
}

/** The dashboard pushes {type:'compute'|'jobs', ...} over this socket. */
export function liveUrl(): string {
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:'
  return `${proto}//${window.location.host}/api/live`
}

export function formatHours(seconds: number | null): string {
  if (seconds === null || seconds === undefined) return '–'
  if (seconds < 60) return `${Math.round(seconds)}s`
  if (seconds < 3600) return `${Math.round(seconds / 60)}m`
  return `${(seconds / 3600).toFixed(1)}h`
}
