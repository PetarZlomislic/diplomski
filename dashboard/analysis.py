"""Degradation curves and the cross-arm comparison, straight out of src/analysis.py.

Nothing here computes a metric. `src.analysis` already produces every number the reports quote,
and its data functions are pure, so the dashboard calls them and serialises the result -- which
is what keeps the dashboard and reports/.../review.md from ever disagreeing. The orchestrators
`aggregate()` and `analyse()` are deliberately *not* used: both write CSVs and render PNGs as a
side effect of computing.

Runs are grouped by git_sha (and data_uri), because `load_results` would otherwise happily
merge runs from different code into one comparison.
"""
import threading
from pathlib import Path

from .bridge import ROOT
from .jobs import _config
from .models import (AnalysisPayload, CurvePoint, HypothesisRow, OrderingRow, RunGroup,
                     SeriesPoint, Table1Row)

OUTPUTS = ROOT / "outputs"

_lock = threading.Lock()
_cache: dict[tuple[str, float], AnalysisPayload] = {}


def _run_dirs() -> list[Path]:
    """Every run directory that has at least one results CSV."""
    return sorted({p.parent.parent for p in OUTPUTS.rglob("results/*.csv")})


def groups() -> list[RunGroup]:
    """Runs grouped by the commit that produced them, newest first."""
    found: dict[tuple[str, str], dict] = {}
    for run_dir in _run_dirs():
        meta, cfg = _config(run_dir)
        sha = str(meta.get("git_sha") or "unknown")
        data_uri = str((cfg.get("data") or {}).get("data_uri") or "")
        g = found.setdefault((sha, data_uri), {"runs": [], "models": set(), "seeds": set(),
                                               "mtime": 0.0})
        g["runs"].append(run_dir)
        if model := meta.get("model"):
            g["models"].add(str(model))
        if (seed := cfg.get("seed")) is not None:
            g["seeds"].add(str(seed))
        g["mtime"] = max(g["mtime"], run_dir.stat().st_mtime)

    out = [
        RunGroup(git_sha=sha, short_sha=sha[:8], data_uri=data_uri or None,
                 runs=len(g["runs"]), models=sorted(g["models"]), seeds=len(g["seeds"]),
                 newest=g["mtime"],
                 run_dirs=[d.relative_to(ROOT).as_posix() for d in g["runs"]])
        for (sha, data_uri), g in found.items()
    ]
    return sorted(out, key=lambda r: r.newest, reverse=True)


def _group(sha: str) -> RunGroup | None:
    return next((g for g in groups() if g.git_sha == sha or g.short_sha == sha), None)


def analysis(sha: str, metric: str = "f1_macro") -> AnalysisPayload | None:
    """Curves, Table 1, orderings and hypothesis verdicts for one commit's runs."""
    group = _group(sha)
    if group is None:
        return None
    dirs = [ROOT / d for d in group.run_dirs]
    stamp = max((p.stat().st_mtime for d in dirs for p in d.rglob("results/*.csv")), default=0.0)
    key = (group.git_sha, stamp)
    with _lock:
        if (hit := _cache.get(key)) is not None:
            return hit

    import pandas as pd

    from src import analysis as A

    frames = [A.load_results(d) for d in dirs]
    df = pd.concat(frames, ignore_index=True).drop_duplicates(
        subset=["run_id", "degradation", "severity", "ckpt_kind", "threshold"], keep="last")
    cv = A.curves(df, metric)
    runs = A.per_run(df, cv, metric)
    t1 = A.table1(df, runs)

    payload = AnalysisPayload(
        git_sha=group.git_sha, short_sha=group.short_sha, metric=metric,
        models=sorted(set(cv["model"].dropna())) if len(cv) else [],
        degradations=A.panel_degradations(cv) if len(cv) else [],
        colors=A.model_colors(sorted(set(cv["model"].dropna()))) if len(cv) else {},
        seeds=group.seeds,
        curves=_curves(cv),
        series=_series(cv),
        table1=[Table1Row(**_row(r, Table1Row)) for r in t1.to_dict("records")],
        orderings=[OrderingRow(**_row(r, OrderingRow))
                   for r in A.orderings(t1).to_dict("records")],
        hypotheses=[HypothesisRow(**_row(r, HypothesisRow))
                    for r in A.hypotheses(runs).to_dict("records")],
    )
    with _lock:
        _cache.clear()  # only the newest state of a group is worth keeping
        _cache[key] = payload
    return payload


def _row(record: dict, model) -> dict:
    """Keep the fields the response model declares, dropping pandas' NaN and NA."""
    import pandas as pd

    out = {}
    for k, v in record.items():
        if k not in model.model_fields:
            continue
        out[k] = None if v is None or (not isinstance(v, str) and pd.isna(v)) else v
    return out


def _curves(cv) -> list[CurvePoint]:
    """Every run's own curve: one row per (run, degradation, severity), seeds kept apart.

    curves() renames the chosen metric to "F1", whichever metric was asked for.
    """
    import pandas as pd

    return [CurvePoint(run_id=str(r["run_id"]), model=str(r["model"]),
                       seed=None if pd.isna(r["seed"]) else int(r["seed"]),
                       degradation=str(r["degradation"]), severity=float(r["severity"]),
                       f1=float(r["F1"]), clean=float(r["clean"]), retention=float(r["R"]))
            for r in cv.to_dict("records")]


def _series(cv) -> dict[str, list[SeriesPoint]]:
    """What the charts draw: per degradation, the seed mean and min-max band per arm.

    Uses src.analysis.band so the web curves and the report figures are the same aggregation.
    """
    from src import analysis as A

    out: dict[str, list[SeriesPoint]] = {}
    for deg in A.panel_degradations(cv):
        d = cv[cv["degradation"] == deg]
        absolute = A.band(d, "F1").rename(
            columns={"mean": "f1", "min": "f1_min", "max": "f1_max"})
        relative = A.band(d, "R").rename(
            columns={"mean": "r", "min": "r_min", "max": "r_max"})
        merged = absolute.merge(relative, on=["model", "severity"])
        out[deg] = [SeriesPoint(model=str(r["model"]), severity=float(r["severity"]),
                                f1=float(r["f1"]), f1_min=float(r["f1_min"]),
                                f1_max=float(r["f1_max"]), r=float(r["r"]),
                                r_min=float(r["r_min"]), r_max=float(r["r_max"]))
                    for r in merged.sort_values(["model", "severity"]).to_dict("records")]
    return out
