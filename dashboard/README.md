# Dashboard

A local web UI over the existing CLI: what each compute service has left, a form that submits
jobs, live job state, and the results of past runs.

```bash
uv sync --extra dev --extra logging --extra web   # once
cd ui && npm install && npm run build && cd ..    # once, and after any ui/ change
uv run uvicorn dashboard.app:app --port 8000      # then open http://localhost:8000
```

Settings come from the same `.env` the CLI reads (`HF_TOKEN`, `HF_BUCKET`, `KAGGLE_KERNEL`,
`KAGGLE_MIRRORS`). There is no login and no database; nothing is cached to disk except the list
of submissions started here, in `outputs/dashboard/submissions.json`.

## Tabs

* **Compute** — Kaggle's remaining weekly GPU hours and when they refill, and every HF Jobs
  flavor with its live price. HF does not expose a credit balance over the API: a job either
  runs or is refused with a 402, and the card says so rather than showing a guess.
* **Jobs** — one row per tracked HF job (stage, phase, epoch, step, samples/s, data wait, F1,
  cost), the same fields `submit.py watch` prints, refreshed every 15 s over a websocket. Jobs
  submitted here and any `outputs/sweeps/*.tsv` on disk both appear. Below that, the submissions
  started from this dashboard with their captured output.
* **Submit** — entrypoint, service, and Hydra overrides as free text, exactly as on the command
  line. **Dry run** prints the command that would run without submitting, including `auto`'s
  full cost table.
* **History** — every run found under `outputs/`, filterable, with its evaluation results.

## How it fits the CLI

The dashboard does not reimplement any of the submission, pricing or polling logic:

| Dashboard | reuses |
| --- | --- |
| flavor list and prices | `plan.hf_options()` |
| Kaggle quota | `submit.gpu_quota()` |
| whether HF can run jobs | `submit.hf_unusable()` |
| submitting | `scripts/submit.py` as a subprocess |
| job state and log parsing | `submit.poll()`, `submit.JobState`, `submit.apply_event()` |
| cost per hour | `submit.PRICE_PER_H` |

Submission shells out rather than importing, so a job started in the browser takes the same
path as one started in the terminal — and `submit.py kaggle`, which blocks until its kernel
finishes, can run for hours in a background thread without holding a request open.

`dashboard/` sits outside `src/` on purpose. `src/` is what `bootstrap.py` installs on a Kaggle
kernel or HF Job, so it must stay free of platform specifics; `tests/test_env.py` enforces that.

## API

Served under `/api`, with generated docs at `/api/docs`.

```
GET  /api/compute/status          quotas + flavors
GET  /api/jobs                    cached job state, cost, recent submissions
POST /api/jobs/submit             start a submission (returns at once)
GET  /api/jobs/{job_id}/status    one job
GET  /api/jobs/{job_id}/logs      remote log lines from the Hub
GET  /api/submissions[/{id}]      submissions and their captured output
GET  /api/history                 runs found under outputs/
GET  /api/results/{run_id}        merged results CSVs for a run
WS   /api/live                    {"type":"compute"|"jobs", ...} every 15 s / 60 s
```

## Developing the UI

`npm run build` is only needed for the served build. For hot reload run the backend on 8000 and,
in another terminal, `cd ui && npm run dev` — Vite serves on 3000 and proxies `/api` (websocket
included) to 8000.
