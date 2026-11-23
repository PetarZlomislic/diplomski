"""The dashboard: compute quotas, job submission, live job state and past results.

Run it with:  uv run uvicorn dashboard.app:app --port 8000
The API handlers are plain `def` on purpose, so FastAPI runs their blocking network and
subprocess calls in a worker thread rather than stalling the event loop.
"""
import asyncio
import contextlib

from fastapi import FastAPI, HTTPException, WebSocket
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from . import analysis as analysis_api
from . import jobs as jobs_api
from .bridge import ROOT
from .compute import compute_status
from .live import LiveFeed
from .models import (AnalysisPayload, ComputeStatus, CostEstimate, EvaluationResults,
                     HistoryResponse, JobListResponse, JobStatus, JobSubmitRequest, RunGroup,
                     Submission)

UI_DIST = ROOT / "ui" / "dist"
feed = LiveFeed()


@contextlib.asynccontextmanager
async def lifespan(app: FastAPI):
    jobs_api.load_submissions()
    task = asyncio.create_task(feed.run())
    try:
        yield
    finally:
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task


app = FastAPI(title="robustness-eval dashboard", version="0.1.0", lifespan=lifespan)
api = FastAPI(title="robustness-eval API")  # mounted at /api so the SPA catch-all cannot shadow it


@api.get("/compute/status", response_model=ComputeStatus)
def read_compute_status() -> ComputeStatus:
    return compute_status()


@api.post("/jobs/submit", response_model=Submission)
def post_submit(req: JobSubmitRequest) -> Submission:
    try:
        return jobs_api.submit_job(req)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))


@api.post("/jobs/estimate", response_model=CostEstimate)
def post_estimate(req: JobSubmitRequest) -> CostEstimate:
    """Price a job without submitting it. 422 on overrides Hydra cannot compose."""
    try:
        return jobs_api.estimate(req)
    except Exception as e:  # a half-typed override must read as a hint, not a 500
        raise HTTPException(status_code=422, detail=f"{type(e).__name__}: {e}"[:300])


@api.get("/jobs", response_model=JobListResponse)
def get_jobs() -> JobListResponse:
    return jobs_api.list_jobs()


@api.get("/submissions", response_model=list[Submission])
def get_submissions(limit: int = 50) -> list[Submission]:
    return jobs_api.list_submissions(limit)


@api.get("/submissions/{submission_id}", response_model=Submission)
def get_one_submission(submission_id: str) -> Submission:
    if (sub := jobs_api.get_submission(submission_id)) is None:
        raise HTTPException(status_code=404, detail="no such submission")
    return sub


# HF job ids are <owner>/<24 hex>, so the path parameter has to swallow the slash.
@api.get("/jobs/{job_id:path}/status", response_model=JobStatus)
def get_job_status(job_id: str) -> JobStatus:
    if (status := jobs_api.job_status(job_id)) is None:
        raise HTTPException(status_code=404, detail="job not tracked")
    return status


@api.get("/jobs/{job_id:path}/logs")
def get_job_logs(job_id: str, tail: int = 200) -> JSONResponse:
    return JSONResponse({"job_id": job_id, "lines": jobs_api.job_logs(job_id, tail)})


@api.get("/history", response_model=HistoryResponse)
def get_history(limit: int = 50, offset: int = 0) -> HistoryResponse:
    return jobs_api.history(limit, offset)


@api.get("/results/{run_id}", response_model=EvaluationResults)
def get_results(run_id: str) -> EvaluationResults:
    if (res := jobs_api.results(run_id)) is None:
        raise HTTPException(status_code=404, detail="no results for this run")
    return res


@api.get("/analysis/groups", response_model=list[RunGroup])
def get_groups() -> list[RunGroup]:
    """Runs grouped by commit. A comparison is drawn within one group, never across."""
    return analysis_api.groups()


@api.get("/analysis/{sha}", response_model=AnalysisPayload)
def get_analysis(sha: str, metric: str = "f1_macro") -> AnalysisPayload:
    if metric not in ("f1_macro", "f1_micro", "accuracy"):
        raise HTTPException(status_code=422, detail="metric must be f1_macro, f1_micro or accuracy")
    try:
        payload = analysis_api.analysis(sha, metric)
    except Exception as e:
        raise HTTPException(status_code=422, detail=f"{type(e).__name__}: {e}"[:300])
    if payload is None:
        raise HTTPException(status_code=404, detail="no runs for that commit")
    return payload


@api.websocket("/live")
async def live(ws: WebSocket) -> None:
    await feed.serve(ws)


app.mount("/api", api)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


# The built SPA, when there is one. Mounted last so it cannot shadow /api or /health.
if (UI_DIST / "index.html").exists():
    app.mount("/assets", StaticFiles(directory=UI_DIST / "assets"), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa(full_path: str) -> FileResponse:
        candidate = (UI_DIST / full_path).resolve()
        if (full_path and candidate.is_file()
                and candidate.is_relative_to(UI_DIST.resolve())):
            return FileResponse(candidate)
        return FileResponse(UI_DIST / "index.html")  # client-side routing
else:
    @app.get("/", include_in_schema=False)
    def not_built() -> JSONResponse:
        return JSONResponse({
            "message": "The dashboard API is running, but the UI is not built.",
            "build": "cd ui && npm install && npm run build",
            "api_docs": "/api/docs",
        })
