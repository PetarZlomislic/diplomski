"""Submitting jobs, tracking the remote ones, and reading what they produced.

Submission shells out to `scripts/submit.py` so a job started here takes exactly the same path
as one started from the terminal. The command runs in a background thread: `submit.py kaggle`
polls its kernel until it finishes, which can take hours, and `die()` raises SystemExit, which
has no business reaching a request handler.

Remote state is read with submit.py's own poller (`submit.poll` folding events into a
`submit.JobState`), so the dashboard shows what `submit.py watch` shows. Polling happens on one
background refresh; request handlers serve the cache so a page load never waits on the network.
"""
import json
import os
import re
import subprocess
import sys
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from .bridge import ROOT, plan, submit
from .models import (CostEstimate, CostOption, EvaluationResults, HistoryItem, HistoryResponse,
                     JobListResponse, JobStatus, JobSubmitRequest, ResultsRow, Submission)

OUTPUTS = ROOT / "outputs"
SWEEPS = OUTPUTS / "sweeps"
STATE_DIR = OUTPUTS / "dashboard"
STATE_FILE = STATE_DIR / "submissions.json"
HF_JOB_RE = re.compile(r"[^/]+/[0-9a-f]{24}")  # an HF job id, as opposed to a Kaggle slug

_lock = threading.Lock()
_submissions: dict[str, Submission] = {}
_jobs: dict[str, "submit.JobState"] = {}
_labels: dict[str, str] = {}
# Hydra's config store is process-global and not reentrant, but FastAPI runs sync handlers in a
# threadpool: two estimates at once would corrupt each other's compose.
_planning = threading.Lock()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------- submissions

def _save() -> None:
    """Persist submissions so a server restart does not lose what was started."""
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    with _lock:
        data = [s.model_dump() for s in _submissions.values()]
    tmp = STATE_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(STATE_FILE)


def load_submissions() -> None:
    """Reload past submissions at startup; a half-written file must not stop the server."""
    if not STATE_FILE.exists():
        return
    try:
        data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return
    with _lock:
        for raw in data:
            try:
                sub = Submission(**raw)
            except Exception:
                continue
            if sub.state in ("submitting", "submitted"):
                # Its thread died with the old process; we can no longer follow the command.
                sub.state = "finished" if sub.job_ids else "failed"
                sub.error = sub.error or "the server restarted while this was running"
            _submissions[sub.submission_id] = sub


def _argv(req: JobSubmitRequest) -> list[str]:
    """The submit.py command line for this request."""
    if req.service not in ("auto", "hf", "kaggle"):
        raise ValueError(f"service must be auto, hf or kaggle, got {req.service!r}")
    if req.entry not in submit.ENTRIES:
        raise ValueError(f"entry must be one of {', '.join(submit.ENTRIES)}")
    argv = [sys.executable, str(ROOT / "scripts" / "submit.py"), req.service,
            "--entry", req.entry]
    if req.dry_run:
        argv.append("--dry-run")
    if req.allow_dirty:
        argv.append("--allow-dirty")
    for repo in req.data:
        argv += ["--data", repo]
    if req.timeout and req.service != "kaggle":  # kaggle has no --timeout
        argv += ["--timeout", req.timeout]
    if req.service == "auto":
        argv += ["--time-value", str(req.time_value)]
    # After `--` submit.py takes overrides verbatim, so a value with a leading dash is safe.
    if req.overrides:
        argv += ["--", *req.overrides]
    return argv


JOB_ID_RE = re.compile(r"^job_id=(\S+)$", re.MULTILINE)
KAGGLE_PUSH_RE = re.compile(r"^pushed (\S+);", re.MULTILINE)


def _follow(sub: Submission, argv: list[str]) -> None:
    """Run the submit command, streaming its output into the submission as it arrives."""
    try:
        proc = subprocess.Popen(argv, cwd=str(ROOT), stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1,
                                env=os.environ | {"PYTHONUTF8": "1"})
    except OSError as e:
        with _lock:
            sub.state, sub.error, sub.finished_at = "failed", str(e), _now()
        _save()
        return

    assert proc.stdout is not None
    for line in proc.stdout:
        with _lock:
            sub.log += line
            if (m := JOB_ID_RE.search(line)) or (m := KAGGLE_PUSH_RE.search(line)):
                if m[1] not in sub.job_ids:
                    sub.job_ids.append(m[1])
                    _labels[m[1]] = " ".join(sub.overrides)[:40] or sub.entry
                sub.state = "submitted"
    code = proc.wait()
    with _lock:
        sub.exit_code = code
        sub.finished_at = _now()
        if code == 0:
            sub.state = "finished"
        else:
            sub.state = "failed"
            tail = [ln for ln in sub.log.strip().splitlines() if ln.strip()]
            sub.error = tail[-1][:200] if tail else f"submit.py exited with {code}"
    _save()


def submit_job(req: JobSubmitRequest) -> Submission:
    """Start a submission and return at once; follow it through /api/submissions."""
    argv = _argv(req)
    sub = Submission(submission_id=uuid.uuid4().hex[:12], entry=req.entry, service=req.service,
                     overrides=list(req.overrides), state="submitting", dry_run=req.dry_run,
                     submitted_at=_now(), log=" ".join(argv) + "\n")
    with _lock:
        _submissions[sub.submission_id] = sub
    _save()
    threading.Thread(target=_follow, args=(sub, argv), daemon=True).start()
    return sub


def estimate(req: JobSubmitRequest) -> CostEstimate:
    """What this job would cost on every option, without submitting it.

    Ranked by submit.py's own planner, so the figures match what `auto` would print and then
    act on. Availability probes are skipped: they cost a Kaggle status call, the quota and a
    whoami, which an estimate refreshed as someone types must not pay. The Compute tab is
    where "can it run right now" is answered.
    """
    import argparse

    args = argparse.Namespace(
        entry=req.entry, data=list(req.data), sweep=False, gpu=None, min_disk=None,
        min_ram=None, timeout=req.timeout, time_value=req.time_value, deadline=None)
    if req.entry not in submit.ENTRIES:
        raise ValueError(f"entry must be one of {', '.join(submit.ENTRIES)}")
    with _planning:  # Hydra's compose is process-global
        planned = submit.rank_options(args, list(req.overrides), check_availability=False)

    runs = [r for j in planned.work.jobs if j for r in j]
    options = [
        CostOption(name=o.name, service="kaggle" if o.name == "kaggle" else "hf",
                   hours=o.hours, cost=o.cost, score=o.cost + req.time_value * o.hours,
                   gpu=o.gpu, vcpu=o.vcpu, loader_bound=o.loader_bound, tags=list(o.tags),
                   why_not=o.why_not)
        for o in planned.ranked
        # A GPU job cannot use a CPU flavor, exactly as show_plan filters them out.
        if not (planned.work.gpu and o.gpu is None)
    ]
    hint = None
    if (best := next((o for o in planned.ranked if not o.why_not), None)) is not None:
        room = best.vcpu - plan.WORKER_RESERVED_VCPU
        if best.loader_bound and (few := [r.workers for r in runs if r.workers < room]):
            hint = (f"{best.name} has {best.vcpu} vCPUs but runs use data.num_workers="
                    f"{min(few)}; data.num_workers={room} would load faster (it may change the "
                    "sample order, so keep it identical across arms)")
    return CostEstimate(options=options, jobs=len(planned.work.jobs), runs=len(runs),
                        train_samples=sum(r.train for r in runs), gpu=planned.work.gpu,
                        data_gb=planned.data_gb, modelled=planned.work.modelled, hint=hint)


def list_submissions(limit: int = 50) -> list[Submission]:
    with _lock:
        subs = sorted(_submissions.values(), key=lambda s: s.submitted_at, reverse=True)
        return [s.model_copy() for s in subs[:limit]]


def get_submission(submission_id: str) -> Submission | None:
    with _lock:
        sub = _submissions.get(submission_id)
        return sub.model_copy() if sub else None


# ---------------------------------------------------------------- remote job state

def _tracked() -> dict[str, str]:
    """{job_id: label} for every HF job we know of: ours, plus any sweep manifest on disk."""
    out: dict[str, str] = {}
    for tsv in sorted(SWEEPS.glob("*.tsv")) if SWEEPS.exists() else []:
        try:  # reuse submit.py's own label logic (model + seed out of the overrides)
            out.update(dict(submit.jobs_from_args([str(tsv)])))
        except SystemExit:
            continue
    with _lock:
        for sub in _submissions.values():
            for jid in sub.job_ids:
                out.setdefault(jid, _labels.get(jid, jid[-8:]))
    # An HF job id is <owner>/<24 hex>; a Kaggle kernel is <owner>/<slug> and is tracked apart,
    # since it has no HF job to inspect.
    return {j: lab for j, lab in out.items() if HF_JOB_RE.fullmatch(j)}


def _tracked_kernel() -> str | None:
    """The Kaggle kernel, when the dashboard has reason to believe it is in use."""
    kernel = os.environ.get("KAGGLE_KERNEL")
    if not kernel:
        return None
    with _lock:
        for sub in _submissions.values():
            if sub.service in ("kaggle", "auto") and not sub.dry_run:
                return kernel
    # Not ours, but a kernel left running from the CLI is still worth showing.
    return kernel if any((OUTPUTS / "kaggle").glob("*/*/kernel_log.json")) else None


def _state_for(job_id: str, label: str) -> "submit.JobState":
    with _lock:  # readers snapshot the dict, so only its shape needs guarding
        state = _jobs.get(job_id)
        if state is None:
            state = _jobs[job_id] = submit.JobState(job_id, label)
        return state


def refresh_jobs(tail: int = 120) -> None:
    """Poll every non-terminal job once and update the cache. Called by the background loop.

    HF and Kaggle are polled independently: one service being unreachable must not stop the
    other from reporting.
    """
    if kernel := _tracked_kernel():
        state = _state_for(kernel, kernel.split("/")[-1][:15])
        if not (state.stage in submit.TERMINAL and state.seen):
            try:
                from . import kaggle as kaggle_api

                kaggle_api.refresh_kernel(state, kernel)
            except Exception as e:
                state.note = f"kernel poll error: {type(e).__name__}"

    tracked = _tracked()
    if not tracked:
        return
    try:
        from huggingface_hub import HfApi
    except ImportError:
        return
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    for job_id, label in tracked.items():
        state = _state_for(job_id, label)
        if state.stage in submit.TERMINAL and state.seen:
            continue  # finished and already read: nothing more will change
        try:
            submit.poll(api, state, tail)
        except Exception as e:  # a network blip must not stop the other jobs
            state.note = f"poll error: {type(e).__name__}"


def _as_status(state: "submit.JobState") -> JobStatus:
    kaggle = not HF_JOB_RE.fullmatch(state.job_id)
    # Kaggle is free inside the weekly quota and PRICE_PER_H has no entry for it: say free
    # rather than imply a priced $0.00.
    cost = 0.0 if kaggle else state.running_s / 3600 * submit.PRICE_PER_H.get(state.flavor, 0.0)
    return JobStatus(job_id=state.job_id, label=state.label, stage=state.stage,
                     phase=state.phase, flavor="kaggle" if kaggle else state.flavor,
                     epoch=state.epoch, step=state.step,
                     max_steps=state.max_steps, samples_per_s=state.samples_per_s,
                     data_wait_frac=state.data_wait, val_f1=state.val_f1,
                     test_f1=state.test_f1, running_seconds=state.running_s,
                     estimated_cost=cost, free=kaggle, note=state.note)


def list_jobs() -> JobListResponse:
    """The cached job states; serves instantly, refreshed by the background loop."""
    with _lock:  # refresh_jobs may add a key while we read
        states = list(_jobs.values())
    jobs = [_as_status(s) for s in states]
    jobs.sort(key=lambda j: (j.stage in submit.TERMINAL, j.label))
    return JobListResponse(jobs=jobs, total_estimated_cost=sum(j.estimated_cost for j in jobs),
                           submissions=list_submissions(limit=10))


def job_status(job_id: str) -> JobStatus | None:
    state = _jobs.get(job_id)
    return _as_status(state) if state else None


def job_logs(job_id: str, tail: int = 200) -> list[str]:
    """The remote job's log lines, straight from the Hub."""
    try:
        from huggingface_hub import HfApi
    except ImportError:
        return []
    owner, _, jid = job_id.rpartition("/")
    api = HfApi(token=os.environ.get("HF_TOKEN"))
    try:
        return list(api.fetch_job_logs(job_id=jid, namespace=owner or None, tail=tail))
    except Exception as e:
        return [f"could not fetch logs: {type(e).__name__}: {e}"]


# ---------------------------------------------------------------- what ran, and what it produced

def _events(path: Path) -> list[dict]:
    """Every event of a run.jsonl. These files are small (tens of KB), so read them whole."""
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    return [e for line in lines if (e := submit.parse_line(line)) is not None]


def _config(run_dir: Path) -> tuple[dict, dict]:
    """(meta, cfg) out of run_config.yaml. meta has run_id/git_sha/model/data; the seed is
    in cfg, not meta."""
    path = run_dir / "run_config.yaml"
    if not path.exists():
        return {}, {}
    try:
        import yaml

        doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return doc.get("meta") or {}, doc.get("cfg") or {}
    except Exception:
        return {}, {}


def _history_item(run_jsonl: Path) -> HistoryItem:
    run_dir = run_jsonl.parent
    meta, cfg = _config(run_dir)
    seed = cfg.get("seed")
    item = HistoryItem(
        run_id=run_dir.name, run_dir=run_dir.relative_to(ROOT).as_posix(),
        model=meta.get("model"),
        seed=int(seed) if str(seed).lstrip("-").isdigit() else None,
        has_results=any(run_dir.glob("results/*.csv")) or (run_dir / "results.csv").exists())

    events = _events(run_jsonl)
    for e in events:
        if e.get("event") == "run_start" and item.started_at is None:
            item.started_at = e.get("ts")
            item.status = "RUNNING"  # until an ending event below says otherwise
        elif e.get("event") == "run_failed":
            item.status = "FAILED"
        elif e.get("event") == "run_end":
            # One run_end closes the training, then one closes each evaluation. Only the
            # training one carries the validation score.
            if e.get("entrypoint") == "evaluate":
                item.evaluations += 1
                item.eval_seconds = (item.eval_seconds or 0.0) + (e.get("duration_s") or 0.0)
            else:
                item.train_seconds = e.get("duration_s")
                item.val_f1 = e.get("best_val_f1_macro")
            if item.status != "FAILED":
                status = str(e.get("status") or "").lower()
                item.status = "COMPLETED" if status == "ok" else (status.upper() or "COMPLETED")
    return item


def history(limit: int = 50, offset: int = 0) -> HistoryResponse:
    """Every run on disk, newest first. Read live from outputs/; there is no index to go stale."""
    if not OUTPUTS.exists():
        return HistoryResponse(items=[], total=0, limit=limit, offset=offset)
    runs = sorted((p for p in OUTPUTS.rglob("run.jsonl") if p.is_file()),
                  key=lambda p: p.stat().st_mtime, reverse=True)
    page = [_history_item(p) for p in runs[offset:offset + limit]]
    return HistoryResponse(items=page, total=len(runs), limit=limit, offset=offset)


def _find_run_dir(run_id: str) -> Path | None:
    """The directory of a run, refusing anything that escapes outputs/."""
    if not re.fullmatch(r"[A-Za-z0-9._-]+", run_id):
        return None  # no separators: a run id must never walk the filesystem
    for candidate in OUTPUTS.rglob(run_id):
        if candidate.is_dir():
            resolved = candidate.resolve()
            if resolved.is_relative_to(OUTPUTS.resolve()):
                return resolved
    return None


def results(run_id: str) -> EvaluationResults | None:
    """Every results CSV of a run, merged. Read from disk on request."""
    run_dir = _find_run_dir(run_id)
    if run_dir is None:
        return None
    csvs = sorted(run_dir.glob("results/*.csv"))
    if (single := run_dir / "results.csv").exists():
        csvs.append(single)
    if not csvs:
        return None

    import pandas as pd

    frames = []
    for path in csvs:
        try:
            frames.append(pd.read_csv(path))
        except Exception:
            continue
    if not frames:
        return None
    df = pd.concat(frames, ignore_index=True)
    fields = set(ResultsRow.model_fields)
    rows = [ResultsRow(**{k: v for k, v in rec.items()
                          if k in fields and not pd.isna(v)})
            for rec in df.to_dict(orient="records")]
    return EvaluationResults(run_dir=run_dir.relative_to(ROOT).as_posix(), rows=rows)
