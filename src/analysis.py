"""Results analysis.

  python -m src.analysis aggregate outputs   # merged CSV + one degradation-curve plot each
  python -m src.analysis exp1 outputs        # Experiment 1 tables, verdicts and figures

`aggregate`: every <run>/results/*.csv merged into results_all.csv, plus a curve per
degradation (mean over seeds, min-max band).

`exp1` (docs/experiments/exp1-preanalysis.md §3-§5, §9): results dir -> Table 1 (clean,
AUDC, AUDC_rel, cost), Table 2 (hypothesis verdicts), ordering disagreements, Figures 1-3.

Conventions, fixed before any result (see the plan's deviations log):
  * F1(0) for every degradation is the run's clean `none` row; a sweep need not include 0.
  * R(s) = F1(s) / F1(0) per run; AUDC = trapezoid area of F1 over severity scaled to [0, 1]
    (s / max s of that degradation's grid), AUDC_rel the same for R, over the grid INCLUDING
    s = 0, computed per run and then summarised over seeds. (Before 2026-12-22 these were
    plain means over the grid points, which weights an unevenly spaced grid wrongly.)
  * Regimes: a run trained with `train_aug` probabilities > 0 is R1, otherwise R0. Every
    table is computed within one regime; H8 compares them.
  * "Exceeds the seed spread" = the two configs' seed ranges do not overlap
    (min of one > max of the other). With fewer than 2 seeds a verdict is "inconclusive".
  * H5 "correlates" = |Spearman rho| >= 0.8 between params and mean AUDC across configs.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from src.evaluate import FIELDNAMES, RESULTS_DIR, RUN_CONFIG  # noqa: E402

CONFIGS = ("opt", "sar", "early", "late", "gate_global", "gate_spatial")
FUSION = ("early", "late", "gate_global", "gate_spatial")
GATES = ("gate_global", "gate_spatial")
DEGRADATIONS = ("cloud", "speckle", "drop_optical", "drop_sar", "cross_modal_conflict",
                "zero_optical")
OPTICAL_DEGRADATIONS = ("cloud", "drop_optical")
H5_RHO = 0.8
CLOUD_TRAINED_MAX = 0.5   # R1 trains on cloud up to this fraction; above is held out
METRIC = "f1_macro"
METRICS = ["f1_macro", "f1_micro", "accuracy", "map_macro"]
# Validated categorical palette (light surface), assigned in fixed order, never cycled.
SERIES_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100",
                 "#e87ba4", "#008300", "#4a3aa7", "#e34948"]
SURFACE, INK, INK_MUTED, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def load_results(root: Path) -> pd.DataFrame:
    files = sorted(p for p in root.rglob("*.csv") if p.parent.name == RESULTS_DIR)
    if not files:
        raise FileNotFoundError(f"no results/*.csv under {root}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df.reindex(columns=FIELDNAMES)  # files from before a column was added: NaN
    df["regime"] = df["run_id"].map({f.parent.parent.name: _regime(f.parent.parent) for f in files})
    # Re-evaluating the same checkpoint supersedes earlier rows instead of double-counting.
    key = ["run_id", "degradation", "severity", "ckpt_kind", "threshold"]
    df = df.sort_values("timestamp").drop_duplicates(key, keep="last")
    return df.sort_values(["model", "degradation", "severity"], ignore_index=True)


def _regime(run_dir: Path) -> str:
    """R1 if the run trained with degradation augmentation, else R0 (also for runs that
    predate the `train_aug` config group)."""
    try:
        from omegaconf import OmegaConf

        t = OmegaConf.load(run_dir / RUN_CONFIG).cfg.get("train_aug") or {}
        on = sum(float(t.get(k, 0) or 0) for k in ("p_cloud", "p_drop_optical", "p_drop_sar"))
        return "R1" if on > 0 else "R0"
    except Exception:
        return "R0"


def model_colors(models: list[str]) -> dict[str, str]:
    """Color follows the model name (sorted), not its rank in a given figure."""
    names = sorted(set(models))
    if len(names) > len(SERIES_COLORS):
        raise ValueError(f"{len(names)} models > {len(SERIES_COLORS)} colors: facet instead")
    return dict(zip(names, SERIES_COLORS))


# ---------------------------------------------------------------- per-run quantities

def clean_scores(df: pd.DataFrame, metric: str = METRIC) -> pd.Series:
    """run_id -> clean test metric (the `none` row)."""
    clean = df[(df["degradation"] == "none") & (df["severity"] == 0.0)]
    return clean.drop_duplicates("run_id", keep="last").set_index("run_id")[metric]


def curves(df: pd.DataFrame, metric: str = METRIC) -> pd.DataFrame:
    """One row per (run, degradation, severity) with F1 and R, the clean point inserted at
    s = 0 for every degradation a run was swept on."""
    clean = clean_scores(df, metric)
    meta = df.drop_duplicates("run_id", keep="last").set_index("run_id")[["model", "seed"]]
    swept = df[df["degradation"] != "none"][["run_id", "degradation", "severity", metric]]
    zero = (swept[["run_id", "degradation"]].drop_duplicates()
            .assign(severity=0.0, **{metric: lambda d: d["run_id"].map(clean)}))
    have_zero = swept[swept["severity"] == 0.0][["run_id", "degradation"]]
    zero = zero.merge(have_zero, how="left", indicator=True)
    zero = zero[zero["_merge"] == "left_only"].drop(columns="_merge")
    out = pd.concat([swept, zero], ignore_index=True).dropna(subset=[metric])
    out = out.join(meta, on="run_id")
    out["clean"] = out["run_id"].map(clean)
    out["R"] = out[metric] / out["clean"]
    return out.rename(columns={metric: "F1"}).sort_values(
        ["degradation", "model", "seed", "severity"], ignore_index=True)


def per_run(df: pd.DataFrame, cv: pd.DataFrame, metric: str = METRIC) -> pd.DataFrame:
    """(run, degradation) -> clean, AUDC, AUDC_rel, n_severities. Every run also gets a
    degradation="none" row (AUDC = clean, AUDC_rel = 1), so clean-only runs count too."""
    rows = []
    for (rid, model, seed, deg), g in cv.groupby(["run_id", "model", "seed", "degradation"]):
        g = g.sort_values("severity")
        x = g["severity"].to_numpy(dtype=float)
        rows.append({"run_id": rid, "model": model, "seed": seed, "degradation": deg,
                     "clean": g["clean"].iloc[0], "AUDC": audc(x, g["F1"].to_numpy()),
                     "AUDC_rel": audc(x, g["R"].to_numpy()), "n_severities": len(x),
                     "held_out_F1": _held_out(deg, x, g["F1"].to_numpy())})
    swept = pd.DataFrame(rows, columns=["run_id", "model", "seed", "degradation", "clean",
                                        "AUDC", "AUDC_rel", "n_severities", "held_out_F1"])
    meta = df.drop_duplicates("run_id", keep="last").set_index("run_id")[["model", "seed"]]
    clean = clean_scores(df, metric).rename("clean").to_frame().join(meta).reset_index()
    clean = clean.assign(degradation="none", AUDC=clean["clean"], AUDC_rel=1.0,
                         n_severities=1, held_out_F1=np.nan)
    return pd.concat([clean[swept.columns], swept], ignore_index=True)


def audc(severity: np.ndarray, y: np.ndarray) -> float:
    """Trapezoid area under y(severity) with severity scaled to [0, 1] (divided by the grid's
    maximum), so grids of different length and spacing are comparable. One point: its value."""
    severity = np.asarray(severity, dtype=float)
    y = np.asarray(y, dtype=float)
    top = severity.max() if len(severity) else 0.0
    if len(severity) < 2 or top <= 0:
        return float(y[0]) if len(y) else float("nan")
    x = severity / top
    return float(np.sum((x[1:] - x[:-1]) * (y[1:] + y[:-1]) / 2))


def _held_out(deg: str, severity: np.ndarray, y: np.ndarray) -> float:
    """Mean F1 over the part of the grid R1 never trained on: cloud above CLOUD_TRAINED_MAX,
    all of speckle and cross_modal_conflict; NaN for the types R1 trains on."""
    if deg == "cloud":
        m = severity > CLOUD_TRAINED_MAX
        return float(np.mean(y[m])) if m.any() else float("nan")
    if deg in ("speckle", "cross_modal_conflict"):
        m = severity > 0
        return float(np.mean(y[m])) if m.any() else float("nan")
    return float("nan")


# ---------------------------------------------------------------- Table 1

def _band(s: pd.Series) -> dict[str, float]:
    return {"mean": s.mean(), "min": s.min(), "max": s.max()}


def table1(df: pd.DataFrame, runs: pd.DataFrame) -> pd.DataFrame:
    clean_rows = df[(df["degradation"] == "none") & (df["severity"] == 0.0)]
    cost = clean_rows.groupby("model").agg(params=("params", "first"),
                                           flops=("flops", "mean"),
                                           latency_ms=("latency_ms", "mean"))
    rows = []
    for (model, deg), g in runs.groupby(["model", "degradation"]):
        row = {"model": model, "degradation": deg, "n_seeds": g["seed"].nunique(),
               "n_severities": int(g["n_severities"].max())}
        for q in ("clean", "AUDC", "AUDC_rel"):
            row.update({f"{q}_{k}": v for k, v in _band(g[q]).items()})
        rows.append(row)
    t = pd.DataFrame(rows).join(cost, on="model")
    for col in ("AUDC_mean", "AUDC_rel_mean"):
        # Nullable: AUDC_rel is undefined (NaN) for a config whose clean F1 is 0, and an
        # undefined score gets no rank instead of crashing the analysis.
        t[f"rank_{col.removesuffix('_mean')}"] = (
            t.groupby("degradation")[col].rank(ascending=False, method="min").astype("Int64"))
    return t.sort_values(["degradation", "rank_AUDC_rel"], ignore_index=True)


def orderings(t1: pd.DataFrame) -> pd.DataFrame:
    """Per degradation: config order by absolute AUDC vs by AUDC_rel. A disagreement is a
    reported finding (§3), not something to resolve."""
    rows = []
    for deg, g in t1.groupby("degradation"):
        if deg == "none":  # AUDC_rel is 1 for everyone there: its "order" is just ties
            continue
        a = g.sort_values("AUDC_mean", ascending=False)["model"].tolist()
        r = g.sort_values("AUDC_rel_mean", ascending=False)["model"].tolist()
        rows.append({"degradation": deg, "order_AUDC": " > ".join(a),
                     "order_AUDC_rel": " > ".join(r), "disagree": a != r})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- Table 2

def _vals(runs: pd.DataFrame, model: str, deg: str | None, col: str) -> np.ndarray:
    g = runs[runs["model"] == model]
    if deg is not None:
        g = g[g["degradation"] == deg]
    else:  # clean: one value per run
        g = g.drop_duplicates("run_id")
    return g[col].to_numpy(dtype=float)


def beats(a: np.ndarray, b: np.ndarray) -> bool | None:
    """a exceeds b by more than the seed spread (ranges disjoint); None if undecidable."""
    if len(a) < 2 or len(b) < 2:
        return None
    return bool(a.min() > b.max())


def _fmt(name: str, v: np.ndarray) -> str:
    if len(v) == 0:
        return f"{name} n/a"
    if len(v) == 1:
        return f"{name} {v[0]:.3f}"
    return f"{name} {v.mean():.3f} [{v.min():.3f}-{v.max():.3f}]"


def _verdict(held: bool, rejected: bool, undecided: bool) -> str:
    if rejected:
        return "rejected"
    if undecided:
        return "inconclusive"
    return "held" if held else "inconclusive"


def _ci(v: np.ndarray) -> str:
    return _fmt("", v).strip()


def hypotheses(runs: pd.DataFrame, regime: str = "R0",
               other: pd.DataFrame | None = None) -> pd.DataFrame:
    """Stage 2 hypotheses H1-H3, H5-H8 of docs/plan/final-work-plan.md for ONE regime's runs
    (H4 needs the probe dumps, see `h4_probe`). `other` is the other regime's runs, for H8.
    "Differ" = seed ranges disjoint; with fewer than 2 seeds on either side the verdict is
    "inconclusive", never held or rejected."""
    models, degs = set(runs["model"]), set(runs["degradation"])
    fusion = [f for f in FUSION if f in models]
    out = []

    def add(h, scope, verdict, evidence, action=""):
        out.append({"hypothesis": h, "regime": regime, "scope": scope, "verdict": verdict,
                    "evidence": evidence, "action": action})

    def best(deg, col, pool):
        """The pool member with the highest mean of `col` (and its values)."""
        vals = {m: _vals(runs, m, deg, col) for m in pool if m in models}
        vals = {m: v for m, v in vals.items() if len(v)}
        if not vals:
            return None, np.array([])
        m = max(vals, key=lambda k: float(np.nanmean(vals[k])))
        return m, vals[m]

    # H1 clean: best fusion beats opt by >= 0.01 with disjoint ranges.
    if "opt" in models and fusion:
        opt = _vals(runs, "opt", None, "clean")
        f, fv = best(None, "clean", fusion)
        win = beats(fv, opt)
        if win is None:
            verdict = "inconclusive"
        else:
            verdict = "held" if win and fv.mean() - opt.mean() >= 0.01 else "rejected"
        add("H1", "clean macro-F1: best fusion vs opt", verdict,
            f"{_fmt(f, fv)}; {_fmt('opt', opt)}",
            "pilot predicted rejection" if verdict == "rejected" else "")

    # H2 per degradation: best fusion AUDC above max(opt, sar).
    if fusion and {"opt", "sar"} <= models:
        for deg in [d for d in DEGRADATIONS if d in degs]:
            f, fv = best(deg, "AUDC", fusion)
            o, s_ = _vals(runs, "opt", deg, "AUDC"), _vals(runs, "sar", deg, "AUDC")
            top = o if o.mean() >= s_.mean() else s_
            win, rev = beats(fv, top), beats(top, fv)
            verdict = ("inconclusive" if win is None
                       else "held" if win else "rejected")
            add("H2", f"AUDC under {deg}: best fusion vs best unimodal", verdict,
                f"{_fmt(f, fv)}; {_fmt('opt', o)}; {_fmt('sar', s_)}",
                "order reversed" if rev else "")

    # H3 (R1 only) under cloud: input-conditioned gates beat the fixed late weights.
    if regime == "R1" and "late" in models and set(GATES) & models and "cloud" in degs:
        g, gv = best("cloud", "AUDC_rel", GATES)
        late = _vals(runs, "late", "cloud", "AUDC_rel")
        win = beats(gv, late)
        add("H3", "AUDC_rel under cloud: best gate vs late",
            "inconclusive" if win is None else "held" if win else "rejected",
            f"{_fmt(g, gv)}; {_fmt('late', late)}",
            "input-conditioned gating gives no advantage even with a training signal"
            if win is False else "")
    elif regime == "R0":
        add("H3", "untestable under R0 by design", "n/a", "gates see no degraded data")

    # H5 parameter count: |Spearman(params, AUDC)| across arms, any degradation.
    t = runs[runs["degradation"] != "none"].groupby(
        ["model", "degradation"], as_index=False)["AUDC"].mean()
    params = runs.attrs.get("params", {})
    if params and t["model"].nunique() >= 3:
        rhos = {}
        for deg, g in t.groupby("degradation"):
            g = g[g["model"].isin(params)]
            if len(g) >= 3:
                p = g["model"].map(params).astype(float)
                rhos[deg] = p.rank().corr(g["AUDC"].rank())
        rejected = any(abs(r) >= H5_RHO for r in rhos.values() if not np.isnan(r))
        add("H5", f"|Spearman(params, AUDC)| < {H5_RHO}",
            "rejected" if rejected else ("held" if rhos else "inconclusive"),
            "; ".join(f"{d} rho={r:.2f}" for d, r in rhos.items()),
            "capacity confound: parameter-match or claim on AUDC_rel only" if rejected else "")

    # H6 interaction: spatial > global under cloud, global >= spatial elsewhere.
    if set(GATES) <= models and "cloud" in degs:
        others = [d for d in ("speckle", "drop_optical", "drop_sar") if d in degs]
        d = {x: (_vals(runs, "gate_spatial", x, "AUDC_rel"),
                 _vals(runs, "gate_global", x, "AUDC_rel")) for x in ["cloud", *others]}
        few = any(len(a) < 2 or len(b) < 2 for a, b in d.values())
        signs = {x: (a.mean() > b.mean()) if x == "cloud" else (b.mean() >= a.mean())
                 for x, (a, b) in d.items()}
        sep = {x: (beats(a, b) if x == "cloud" else beats(b, a)) for x, (a, b) in d.items()}
        if few:
            verdict = "inconclusive"
        elif not all(signs.values()):
            verdict = "rejected"
        elif all(sep.values()):
            verdict = "held"
        else:
            verdict = "partially supported"
        add("H6", "AUDC_rel: spatial>global under cloud and global>=spatial elsewhere",
            verdict, "; ".join(f"{x}: " + _fmt("spatial", a) + " vs " + _fmt("global", b)
                               for x, (a, b) in d.items()),
            "headline: carry gate_spatial to Ch. 5/6" if verdict == "held" else "")

    # H7 graceful fallback: every fusion arm >= SAR-only - 0.02 macro-F1 at drop_optical.
    if "sar" in models and "drop_optical" in degs:
        sar = _vals(runs, "sar", None, "clean")
        for f in fusion:
            fv = _f1_at_full(
                runs, f, "drop_optical")
            if len(fv) < 2 or len(sar) < 2:
                verdict = "inconclusive"
            else:
                verdict = "held" if fv.mean() >= sar.mean() - 0.02 else "rejected"
            add("H7", f"F1 at drop_optical vs SAR-only clean: {f}", verdict,
                f"{_fmt(f, fv)}; {_fmt('sar', sar)}",
                "interventions 1 then 2" if verdict == "rejected" and regime == "R1" else "")

    # H8 out-of-type generalisation: R1 > R0 on a held-out type for gated arms.
    if regime == "R1" and other is not None and len(other):
        rows, any_win, all_lose, unknown = [], False, True, False
        for g in [x for x in GATES if x in models and x in set(other["model"])]:
            for deg in ("cloud", "speckle", "cross_modal_conflict"):
                a = _vals(runs, g, deg, "held_out_F1")
                b = _vals(other, g, deg, "held_out_F1")
                a, b = a[~np.isnan(a)], b[~np.isnan(b)]
                if not len(a) or not len(b):
                    continue
                w = beats(a, b)
                unknown |= w is None
                any_win |= bool(w)
                all_lose &= a.mean() <= b.mean()
                rows.append(f"{g}/{deg}: R1 {_ci(a)} vs R0 {_ci(b)}")
        if rows:
            verdict = ("held" if any_win else "rejected" if all_lose and not unknown
                       else "inconclusive")
            add("H8", "held-out F1, R1 vs R0, gated arms", verdict, "; ".join(rows),
                "intervention 7 (clean-teacher distillation)" if verdict == "rejected" else "")
    return pd.DataFrame(out, columns=["hypothesis", "regime", "scope", "verdict", "evidence",
                                      "action"])


SAR_PROBE_MIN = 0.8   # plan: fusion SAR pathway < 0.8 x SAR-only triggers intervention 1


def sar_pathway(runs: pd.DataFrame) -> pd.DataFrame:
    """E3: macro-F1 of each fusion arm with optical blanked (`zero_optical`, and `drop_optical`
    where swept) as a fraction of the SAR-only arm's clean macro-F1, per arm. A ratio under
    SAR_PROBE_MIN means the fusion model has not learned to use SAR on its own: modality
    imbalance, the trigger for the auxiliary-head intervention."""
    cv = runs.attrs.get("curves")
    if cv is None or "sar" not in set(runs["model"]):
        return pd.DataFrame(columns=["model", "probe", "n_seeds", "F1_mean", "F1_min",
                                     "F1_max", "sar_only", "ratio", "below_threshold"])
    sar = _vals(runs, "sar", None, "clean")
    rows = []
    for probe in ("zero_optical", "drop_optical"):
        for m in [f for f in FUSION if f in set(runs["model"])]:
            v = _f1_at_full(runs, m, probe)
            if not len(v):
                continue
            ratio = float(v.mean() / sar.mean()) if len(sar) and sar.mean() > 0 else np.nan
            rows.append({"model": m, "probe": probe, "n_seeds": len(v), "F1_mean": v.mean(),
                         "F1_min": v.min(), "F1_max": v.max(), "sar_only": float(sar.mean()),
                         "ratio": ratio, "below_threshold": bool(ratio < SAR_PROBE_MIN)})
    return pd.DataFrame(rows)


def _f1_at_full(runs: pd.DataFrame, model: str, deg: str) -> np.ndarray:
    """F1 at the degradation's maximum severity, one value per run (for binary dropout: the
    value with the modality gone). Read from the retained curve table in `runs.attrs`."""
    cv = runs.attrs.get("curves")
    if cv is None:
        return np.array([])
    g = cv[(cv["model"] == model) & (cv["degradation"] == deg)]
    g = g[g["severity"] == g.groupby("run_id")["severity"].transform("max")]
    return g["F1"].to_numpy(dtype=float)


def separable(runs: pd.DataFrame) -> bool | None:
    """False when NO pair of configs separates (beyond seed spread) on clean F1 or on any
    degradation's AUDC_rel: the §5 hard stop. None if seeds are too few to tell."""
    tests = [("clean", None)] + [("AUDC_rel", d) for d in sorted(set(runs["degradation"]))]
    models = sorted(set(runs["model"]))
    seen_none = False
    for col, deg in tests:
        for a in models:
            for b in models:
                if a == b:
                    continue
                r = beats(_vals(runs, a, deg, col), _vals(runs, b, deg, col))
                if r:
                    return True
                seen_none |= r is None
    return None if seen_none else False


# ---------------------------------------------------------------- figures

def _spread_labels(ends: list[list], min_gap: float) -> list[list]:
    """Nudge end-label y positions apart so converging lines keep readable labels."""
    ends = sorted(ends, key=lambda e: e[0])
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + min_gap)
    return ends


def _save(fig, path: Path, **layout) -> None:
    fig.tight_layout(**layout)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=SURFACE)
    plt.close(fig)


def _style(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.tick_params(colors=INK_MUTED, labelsize=8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def band(cv: pd.DataFrame, col: str) -> pd.DataFrame:
    """Seed mean and min-max band of `col` per (model, severity).

    The figures and any other reader (the dashboard draws the same curves) must agree, so this
    aggregation lives here rather than inside the plotting code.
    """
    return cv.groupby(["model", "severity"])[col].agg(["mean", "min", "max"]).reset_index()


def panel_degradations(cv: pd.DataFrame) -> list[str]:
    """The degradations to show, in the canonical order, unknown ones last."""
    return [d for d in DEGRADATIONS if d in set(cv["degradation"])] + sorted(
        set(cv["degradation"]) - set(DEGRADATIONS))


def plot_panels(cv: pd.DataFrame, col: str, ylabel: str, title: str, path: Path,
                colors: dict[str, str], ylim: tuple[float, float] | None = None) -> None:
    """One panel per degradation, one line per config: seed mean, seed min-max band."""
    degs = panel_degradations(cv)
    fig, axes = plt.subplots(1, len(degs), figsize=(3.4 * len(degs) + 0.6, 3.6), dpi=150,
                             squeeze=False)
    fig.patch.set_facecolor(SURFACE)
    for ax, deg in zip(axes[0], degs):
        d = cv[cv["degradation"] == deg]
        s = band(d, col)
        ends = []
        for model, g in s.groupby("model"):
            g = g.sort_values("severity")
            ax.fill_between(g["severity"], g["min"], g["max"], color=colors[model],
                            alpha=0.15, linewidth=0, zorder=2)
            ax.plot(g["severity"], g["mean"], color=colors[model], linewidth=2, marker="o",
                    markersize=5, markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3,
                    clip_on=False, label=model)
            ends.append([g["mean"].iloc[-1], model, g["severity"].iloc[-1]])
        if ylim:
            ax.set_ylim(*ylim)
        lo, hi = ax.get_ylim()
        for y, model, x in _spread_labels(ends, min_gap=(hi - lo) * 0.06):
            ax.annotate(model, (x, y), xytext=(6, 0), textcoords="offset points",
                        va="center", fontsize=7, color=INK_MUTED, annotation_clip=False)
        sev = sorted(d["severity"].unique())
        ax.set_xticks(sev)
        ax.set_xlim(min(sev), max(sev) + (max(sev) - min(sev) or 1) * 0.35)
        ax.set_title(deg, color=INK, loc="left", fontsize=10)
        ax.set_xlabel("severity" if deg != "cross_modal_conflict" else "grid steps", color=INK_MUTED,
                      fontsize=8)
        _style(ax)
    axes[0][0].set_ylabel(ylabel, color=INK_MUTED)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=8, labelcolor=INK_MUTED,
               loc="upper right", ncol=len(labels))
    fig.suptitle(title, color=INK, x=0.01, ha="left", fontsize=11)
    _save(fig, path, rect=(0, 0, 1, 0.9))


def plot_h4(runs: pd.DataFrame, path: Path, colors: dict[str, str]) -> None:
    """AUDC_rel of gate_global vs gate_spatial per degradation: seed mean dot, min-max bar."""
    degs = [d for d in DEGRADATIONS if d in set(runs["degradation"])]
    fig, ax = plt.subplots(figsize=(1.3 * len(degs) + 2.5, 3.6), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    for k, model in enumerate(GATES):
        g = runs[runs["model"] == model]
        for i, deg in enumerate(degs):
            v = g[g["degradation"] == deg]["AUDC_rel"]
            if v.empty:
                continue
            x = i + (k - 0.5) * 0.25
            ax.vlines(x, v.min(), v.max(), color=colors[model], linewidth=2, zorder=2)
            ax.plot(x, v.mean(), "o", color=colors[model], markersize=8,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=3,
                    label=model if i == 0 else None)
    ax.set_xticks(range(len(degs)), degs)
    ax.set_ylabel("AUDC_rel (mean retention)", color=INK_MUTED)
    ax.set_title("H4: gate granularity x degradation structure", color=INK, loc="left",
                 fontsize=11)
    _style(ax)
    ax.legend(frameon=False, fontsize=8, labelcolor=INK_MUTED, loc="lower right",
              bbox_to_anchor=(1.0, 1.0), ncol=2, borderaxespad=0.2)
    _save(fig, path)


# ---------------------------------------------------------------- entrypoint

def metric_disagreement(df: pd.DataFrame, a: str = "f1_macro", b: str = "map_macro") -> pd.DataFrame:
    """E1: per degradation, the order of configs by mean AUDC under metric `a` and under `b`.
    `disagree` flags a degradation where the two orders differ: report it, do not resolve it.
    Empty when `b` was not logged (pilot rows)."""
    if b not in df or df[b].isna().all():
        return pd.DataFrame(columns=["degradation", f"order_{a}", f"order_{b}", "disagree"])
    orders = {}
    for m in (a, b):
        d = df[df[m].notna()]
        cv = curves(d, m)
        t = per_run(d, cv, m).groupby(["degradation", "model"], as_index=False)["AUDC"].mean()
        orders[m] = {deg: " > ".join(g.sort_values("AUDC", ascending=False)["model"])
                     for deg, g in t.groupby("degradation") if deg != "none"}
    rows = [{"degradation": deg, f"order_{a}": oa, f"order_{b}": orders[b].get(deg, ""),
             "disagree": oa != orders[b].get(deg, "")} for deg, oa in orders[a].items()]
    return pd.DataFrame(rows)


def _tables(df: pd.DataFrame, cv: pd.DataFrame, runs: pd.DataFrame, regime: str,
            other: pd.DataFrame | None, out: Path, metric: str) -> dict[str, Path]:
    out.mkdir(parents=True, exist_ok=True)
    runs.attrs["params"] = (df.drop_duplicates("model").set_index("model")["params"]
                            .dropna().to_dict())
    runs.attrs["curves"] = cv
    t1, t2 = table1(df, runs), hypotheses(runs, regime, other)
    sar_pathway(runs).to_csv(out / "sar_pathway.csv", index=False)
    metric_disagreement(df).to_csv(out / "metric_rank_disagreement.csv", index=False)
    files = {"table1": out / "table1.csv", "table2": out / "table2_hypotheses.csv",
             "orderings": out / "orderings.csv", "per_run": out / "per_run.csv",
             "curves": out / "curves.csv"}
    t1.to_csv(files["table1"], index=False)
    t2.to_csv(files["table2"], index=False)
    orderings(t1).to_csv(files["orderings"], index=False)
    runs.to_csv(files["per_run"], index=False)
    cv.to_csv(files["curves"], index=False)
    colors = model_colors(df["model"].tolist())
    if not cv.empty:
        files["fig1"] = out / "fig1_absolute.png"
        files["fig2"] = out / "fig2_retention.png"
        plot_panels(cv, "F1", metric, f"Figure 1 - absolute {metric} under degradation ({regime})",
                    files["fig1"], colors)
        plot_panels(cv, "R", "R(s) = F1(s) / F1(0)",
                    f"Figure 2 - relative retention ({regime})", files["fig2"], colors)
        if set(GATES) <= set(runs["model"]):
            files["fig3"] = out / "fig3_h4_interaction.png"
            plot_h4(runs, files["fig3"], colors)
    sep = separable(runs)
    (out / "summary.txt").write_text(
        f"regime: {regime}  runs: {df['run_id'].nunique()}  configs: {sorted(df['model'].unique())}\n"
        f"degradations: {sorted(cv['degradation'].unique()) if not cv.empty else []}\n"
        f"configs separable beyond seed spread: {sep}"
        + ("  ** HARD STOP (§5): degradation protocol too weak **" if sep is False else "")
        + "\n\n" + t2.to_string(index=False) + "\n")
    files["summary"] = out / "summary.txt"
    return files


def analyse(root: Path, out: Path, metric: str = METRIC) -> dict[str, Path]:
    """One set of tables per training regime (R0, R1): directly in `out` when only one
    regime is present, else in out/R0 and out/R1 (R1's H8 compares against R0)."""
    df = load_results(root)
    cv = curves(df, metric)
    runs = per_run(df, cv, metric)
    regime_of = df.drop_duplicates("run_id").set_index("run_id")["regime"]
    runs["regime"] = runs["run_id"].map(regime_of)
    regimes = sorted(set(regime_of))
    files: dict[str, Path] = {}
    for reg in regimes:
        sub_df, sub_runs = df[df["regime"] == reg], runs[runs["regime"] == reg].copy()
        sub_cv = cv[cv["run_id"].isin(sub_runs["run_id"])]
        other = runs[runs["regime"] != reg] if len(regimes) > 1 else None
        dest = out if len(regimes) == 1 else out / reg
        f = _tables(sub_df, sub_cv, sub_runs, reg, other, dest, metric)
        files.update({k if len(regimes) == 1 else f"{reg}/{k}": v for k, v in f.items()})
    if len(regimes) > 1:
        files["summary"] = out / "summary.txt"
        files["summary"].write_text("\n".join(files[f"{r}/summary"].read_text()
                                              for r in regimes))
    return files


def _auroc(truth: np.ndarray, score: np.ndarray) -> float:
    """Area under the ROC curve via the rank-sum (ties get average ranks); NaN if one class."""
    pos = int(truth.sum())
    neg = truth.size - pos
    if pos == 0 or neg == 0:
        return float("nan")
    r = pd.Series(score).rank().to_numpy()
    return float((r[truth].sum() - pos * (pos + 1) / 2) / (pos * neg))


def h4_probe(probe_files: list[Path]) -> pd.DataFrame:
    """H4 (gates track reliability, R1 only) from E2 probe dumps, one file per run, on the
    held-out cloud severities (> CLOUD_TRAINED_MAX):
      global gate  Spearman(w_optical, clear fraction) per sample >= 0.6
      spatial gate AUROC of (1 - w_optical) for tokens with cloud fraction >= 0.5   >= 0.75
    Returns one row per (file, gate kind, severity); the verdict needs >= 2 seeds so it is
    made by the caller across files."""
    rows = []
    for f in probe_files:
        z = np.load(f, allow_pickle=False)
        mods = [str(m) for m in z["modalities"]]
        if "optical" not in mods:
            continue
        k_opt = mods.index("optical")
        for k, sev in enumerate(z["severities"]):
            if sev <= CLOUD_TRAINED_MAX or f"cloud_frac_s{k}" not in z:
                continue
            clear = 1.0 - z[f"cloud_frac_s{k}"].mean(axis=(1, 2))
            if f"gate_map_s{k}" in z:
                w = z[f"gate_map_s{k}"][:, k_opt]                      # (n, h, w)
                truth = (z[f"cloud_frac_s{k}"] >= 0.5).ravel()
                auc = _auroc(truth, (1 - w).ravel())
                rows.append({"file": str(f), "gate": "spatial", "severity": float(sev),
                             "metric": "token_auroc", "value": float(auc), "threshold": 0.75})
            if f"gate_w_s{k}" in z:
                rho = pd.Series(z[f"gate_w_s{k}"][:, k_opt]).rank().corr(pd.Series(clear).rank())
                rows.append({"file": str(f), "gate": "global/mean", "severity": float(sev),
                             "metric": "spearman_w_clear", "value": float(rho),
                             "threshold": 0.6})
    t = pd.DataFrame(rows, columns=["file", "gate", "severity", "metric", "value", "threshold"])
    if len(t):
        t["meets"] = t["value"] >= t["threshold"]
    return t


def aggregate(root: Path, out: Path, metric: str = METRIC) -> tuple[pd.DataFrame, list[Path]]:
    df = load_results(root)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "results_all.csv", index=False)
    colors = model_colors(df["model"].tolist())
    plots = []
    for deg in sorted(set(df["degradation"]) - {"none"}):
        plots.append(out / f"curve_{deg}_{metric}.png")
        plot_panels(df[df["degradation"] == deg], metric, metric, f"{metric} by severity",
                    plots[-1], colors, ylim=(0, 1))
    return df, plots


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["aggregate", "exp1"])
    ap.add_argument("root", type=Path, help="directory searched for <run>/results/*.csv")
    ap.add_argument("--out", type=Path, default=None,
                    help="default: <root>/aggregate or <root>/analysis")
    ap.add_argument("--metric", default=METRIC, choices=METRICS)
    args = ap.parse_args()
    if args.command == "aggregate":
        df, plots = aggregate(args.root, args.out or args.root / "aggregate", args.metric)
        print(f"{len(df)} rows; plots: {', '.join(str(p) for p in plots) or 'none'}")
        return
    files = analyse(args.root, args.out or args.root / "analysis", args.metric)
    print(files["summary"].read_text())
    print("\n".join(f"{k}: {v}" for k, v in files.items()))


if __name__ == "__main__":
    main()
