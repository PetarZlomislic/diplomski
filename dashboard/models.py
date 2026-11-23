"""Pydantic models for the dashboard API."""

from pydantic import BaseModel, Field


class ServiceStatus(BaseModel):
    """What one compute service has left right now."""
    service: str = Field(description="'kaggle' or 'hf'")
    available: bool = Field(description="Can take a job right now")
    reason: str | None = Field(None, description="Why not, when unavailable")
    hours_left: float | None = Field(None, description="GPU hours left (Kaggle only)")
    refreshes_at: str | None = Field(None, description="When the quota refills (Kaggle only)")
    session_cap_h: float | None = Field(None, description="Longest single session (Kaggle only)")
    # The Hub exposes no credit balance: a job either runs or is refused with 402. Say so
    # rather than invent a number.
    balance_known: bool = Field(True, description="False when the service hides its balance")
    note: str | None = Field(None, description="Extra context for the card")


class HardwareOption(BaseModel):
    """One flavor a job can run on, with its live price."""
    name: str
    service: str
    price_per_hour: float
    vcpu: int
    gpu: str | None = None
    disk_gb: float
    ram_gb: float


class ComputeStatus(BaseModel):
    services: list[ServiceStatus]
    hardware: list[HardwareOption]


class JobSubmitRequest(BaseModel):
    """A job to submit. Mirrors the CLI: an entrypoint plus Hydra overrides."""
    entry: str = Field("train", description="train, evaluate, exp1_run or prepare_data")
    service: str = Field("auto", description="auto, hf or kaggle")
    overrides: list[str] = Field(default_factory=list,
                                 description="Hydra overrides, e.g. ['model=opt', 'seed=0']")
    data: list[str] = Field(default_factory=list, description="Extra <owner>/<dataset> repos")
    timeout: str | None = Field(None, description="e.g. '4h'; auto picks one when omitted")
    time_value: float = Field(1.0, description="auto: $ an hour of waiting is worth")
    allow_dirty: bool = Field(False, description="Submit even with a dirty working tree")
    dry_run: bool = Field(False, description="Print the command instead of submitting")


class Submission(BaseModel):
    """A submission the dashboard started, and what became of it."""
    submission_id: str
    entry: str
    service: str
    overrides: list[str]
    state: str = Field(description="submitting, submitted, failed or finished")
    dry_run: bool = False
    job_ids: list[str] = Field(default_factory=list, description="Remote ids, once known")
    submitted_at: str
    finished_at: str | None = None
    exit_code: int | None = None
    error: str | None = None
    log: str = Field("", description="Captured stdout/stderr of the submit command")


class JobStatus(BaseModel):
    """Live state of one remote job, as the watch dashboard reports it."""
    job_id: str
    label: str
    stage: str = "?"
    phase: str = ""
    flavor: str = ""
    epoch: int | None = None
    step: int | None = None
    max_steps: int | None = None
    samples_per_s: float | None = None
    data_wait_frac: float | None = None
    val_f1: float | None = None
    test_f1: float | None = None
    running_seconds: float = 0.0
    estimated_cost: float = 0.0
    free: bool = Field(False, description="Runs inside a free quota, so cost is not a number")
    note: str = ""


class JobListResponse(BaseModel):
    jobs: list[JobStatus]
    total_estimated_cost: float
    submissions: list[Submission] = Field(default_factory=list)


class CostOption(BaseModel):
    """One option as `submit.py auto` ranks it."""
    name: str
    service: str
    hours: float
    cost: float
    score: float = Field(description="cost + time_value x hours, what auto minimises")
    gpu: str | None = None
    vcpu: int = 0
    loader_bound: bool = Field(False, description="Data loading, not the GPU, sets the pace")
    tags: list[str] = Field(default_factory=list, description="pick, pareto, cheapest, fastest")
    why_not: str | None = None


class CostEstimate(BaseModel):
    """What a job would cost, before submitting it."""
    options: list[CostOption]
    jobs: int
    runs: int
    train_samples: int
    gpu: bool
    data_gb: float
    modelled: bool = Field(description="False when no speed model fits the entry: "
                                       "it is then priced at the timeout")
    hint: str | None = Field(None, description="e.g. num_workers below the flavor's vCPUs")


class ResultsRow(BaseModel):
    """One row of an evaluation's results CSV."""
    run_id: str = ""
    model: str = ""
    degradation: str = ""
    severity: float | None = None
    split: str = ""
    seed: int | None = None
    f1_macro: float | None = None
    f1_micro: float | None = None
    accuracy: float | None = None


class EvaluationResults(BaseModel):
    run_dir: str
    rows: list[ResultsRow]


class HistoryItem(BaseModel):
    """A past run found on disk.

    A run.jsonl holds one run_end for the training and one more per evaluation, so training
    time and evaluation time are reported apart rather than collapsed into one number.
    """
    run_id: str
    run_dir: str
    model: str | None = None
    seed: int | None = None
    status: str = "?"
    started_at: str | None = None
    train_seconds: float | None = None
    eval_seconds: float | None = None
    evaluations: int = 0
    val_f1: float | None = None
    has_results: bool = False


class HistoryResponse(BaseModel):
    items: list[HistoryItem]
    total: int
    limit: int
    offset: int


# ---------------------------------------------------------------- analysis

class RunGroup(BaseModel):
    """Runs from one commit, which is the unit a comparison may be drawn over.

    Runs built from different code are never merged into one comparison; `load_results` alone
    would not stop that.
    """
    git_sha: str
    short_sha: str
    data_uri: str | None = None
    runs: int
    models: list[str]
    seeds: int
    newest: float = Field(description="mtime of the newest run, epoch seconds")
    run_dirs: list[str]


class CurvePoint(BaseModel):
    """One run at one severity. Seeds are kept apart, as src.analysis.curves returns them."""
    run_id: str
    model: str
    seed: int | None = None
    degradation: str
    severity: float
    f1: float
    clean: float
    retention: float = Field(description="R(s) = F1(s) / F1(0)")


class SeriesPoint(BaseModel):
    """One arm at one severity, aggregated over seeds: mean with a min-max band."""
    model: str
    severity: float
    f1: float
    f1_min: float
    f1_max: float
    r: float
    r_min: float
    r_max: float


class Table1Row(BaseModel):
    """A row of src.analysis.table1: an arm against one degradation."""
    model: str
    degradation: str
    n_seeds: int | None = None
    n_severities: int | None = None
    clean_mean: float | None = None
    clean_min: float | None = None
    clean_max: float | None = None
    AUDC_mean: float | None = None
    AUDC_min: float | None = None
    AUDC_max: float | None = None
    AUDC_rel_mean: float | None = None
    AUDC_rel_min: float | None = None
    AUDC_rel_max: float | None = None
    params: float | None = None
    flops: float | None = None
    latency_ms: float | None = None
    rank_AUDC: int | None = None
    rank_AUDC_rel: int | None = None


class OrderingRow(BaseModel):
    degradation: str
    order_AUDC: str | None = None
    order_AUDC_rel: str | None = None
    disagree: bool | None = None


class HypothesisRow(BaseModel):
    hypothesis: str
    scope: str | None = None
    verdict: str | None = None
    evidence: str | None = None
    action: str | None = None


class AnalysisPayload(BaseModel):
    git_sha: str
    short_sha: str
    metric: str
    models: list[str]
    degradations: list[str]
    colors: dict[str, str] = Field(description="arm -> hex, from src.analysis.model_colors, so "
                                               "the web curves match the report figures")
    seeds: int
    curves: list[CurvePoint]
    series: dict[str, list[SeriesPoint]] = Field(description="degradation -> aggregated points")
    table1: list[Table1Row]
    orderings: list[OrderingRow]
    hypotheses: list[HypothesisRow]
