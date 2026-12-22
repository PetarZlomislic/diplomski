"""Experiment 1 analysis on constructed results whose verdicts are known in advance."""
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest

from src.analysis import analyse, beats, curves, hypotheses, per_run, separable
from src.evaluate import ResultsRow, append_rows

GRIDS = {"cloud": [0.25, 0.5, 0.75, 1.0], "speckle": [0.25, 0.5, 0.75, 1.0],
         "drop_optical": [1.0], "drop_sar": [1.0], "cross_modal_conflict": [1, 2, 4, 8]}
CLEAN = {"opt": 0.70, "sar": 0.45, "early": 0.70, "late": 0.70,
         "gate_global": 0.70, "gate_spatial": 0.70}
PARAMS = {"opt": 21, "sar": 21, "early": 40, "late": 11, "gate_global": 30, "gate_spatial": 12}
# Retention at severity 1 per (config, degradation): the "true" story H1-H6 all hold.
SLOPE = {
    "cloud": {"opt": .2, "sar": 1, "early": .3, "late": .5, "gate_global": .6,
              "gate_spatial": .8},
    "speckle": {"opt": 1, "sar": .5, "early": .9, "late": .92, "gate_global": .94,
                "gate_spatial": .94},
    "drop_optical": {"opt": .2, "sar": 1, "early": .3, "late": .6, "gate_global": .7,
                     "gate_spatial": .7},
    "drop_sar": {"opt": 1, "sar": .2, "early": .9, "late": .95, "gate_global": .96,
                 "gate_spatial": .96},
    "cross_modal_conflict": {"opt": 1, "sar": .6, "early": .85, "late": .86, "gate_global": .85,
                 "gate_spatial": .85},
}


def _rows(seeds=(0, 1, 2), slope=SLOPE) -> list[ResultsRow]:
    base = ResultsRow(run_id="", git_sha="x", config_hash="h", timestamp="", model="",
                      data="d", degradation="none", severity=0.0, seed=0, split="test",
                      ckpt_kind="best", threshold=0.5, f1_macro=0.0, f1_micro=0.0,
                      accuracy=0.0, ece=None, params=0, latency_ms=1.0, flops=100.0)
    rows = []
    for model, clean in CLEAN.items():
        for seed in seeds:
            jitter = 0.002 * (seed - 1)
            rid = f"{model}-{seed}"
            r = replace(base, run_id=rid, model=model, seed=seed, params=PARAMS[model],
                        timestamp=f"2026-01-01T00:00:{seed:02d}")
            rows.append(replace(r, f1_macro=clean + jitter))
            for deg, grid in GRIDS.items():
                top = max(grid)
                for s in grid:
                    ret = 1 - (1 - slope[deg][model]) * s / top
                    rows.append(replace(r, degradation=deg, severity=float(s),
                                        f1_macro=(clean + jitter) * ret))
    return rows


def _runs(rows, params=PARAMS) -> pd.DataFrame:
    from src.evaluate import FIELDNAMES

    df = pd.DataFrame([r.__dict__ for r in rows])[FIELDNAMES]
    cv = curves(df)
    runs = per_run(df, cv)
    runs.attrs["params"] = params
    runs.attrs["curves"] = cv
    return runs


def _verdicts(runs, regime="R1") -> dict[str, list[str]]:
    t = hypotheses(runs, regime)
    return t.groupby("hypothesis")["verdict"].apply(list).to_dict()


def test_beats_needs_disjoint_ranges_and_two_seeds() -> None:
    import numpy as np

    assert beats(np.array([3.0, 4.0]), np.array([1.0, 2.0])) is True
    assert beats(np.array([2.0, 4.0]), np.array([1.0, 2.5])) is False
    assert beats(np.array([3.0]), np.array([1.0, 2.0])) is None


def test_curves_insert_clean_point_and_retention() -> None:
    from src.evaluate import FIELDNAMES

    df = pd.DataFrame([r.__dict__ for r in _rows()])[FIELDNAMES]
    cv = curves(df)
    c = cv[(cv["run_id"] == "gate_spatial-1") & (cv["degradation"] == "cloud")]
    assert c["severity"].tolist() == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert c["R"].iloc[0] == 1.0 and c["R"].iloc[-1] == pytest.approx(0.8)


def test_stage2_verdicts_on_the_constructed_story() -> None:
    v = _verdicts(_runs(_rows()))
    assert v["H1"] == ["rejected"]            # fusion = opt on clean data
    # H2 per degradation (cloud, speckle, drop_optical, drop_sar, conflict): fusion only beats
    # both unimodal arms where each unimodal arm has a collapse to exploit.
    assert v["H2"] == ["held", "rejected", "held", "rejected", "rejected"]
    assert v["H3"] == ["held"]                # gates beat late under cloud (R1)
    assert v["H5"] == ["held"]
    assert v["H6"] == ["partially supported"]  # spatial>global under cloud; ties elsewhere
    # H7 at drop_optical: early and late fall more than 0.02 below SAR-only, the gates do not.
    assert v["H7"] == ["rejected", "rejected", "held", "held"]


def test_h3_is_untestable_under_r0() -> None:
    assert _verdicts(_runs(_rows()), "R0")["H3"] == ["n/a"]


def test_h6_sign_flip_is_a_rejection() -> None:
    slope = {d: dict(m) for d, m in SLOPE.items()}
    slope["drop_optical"]["gate_spatial"] = 0.9   # spatial clearly above global at dropout
    assert _verdicts(_runs(_rows(slope=slope)))["H6"] == ["rejected"]


def test_h8_compares_regimes_on_held_out_types() -> None:
    r1, r0 = _runs(_rows()), _runs(_rows())
    r1 = r1[r1["model"].isin(["gate_global", "gate_spatial"])].copy()
    r0 = r0[r0["model"].isin(["gate_global", "gate_spatial"])].copy()
    r1["held_out_F1"] += 0.05  # R1 generalises better to the held-out types
    full = _runs(_rows())
    full = full.assign(held_out_F1=full["held_out_F1"] + 0.05)
    t = hypotheses(full, "R1", other=r0)
    assert t[t["hypothesis"] == "H8"]["verdict"].tolist() == ["held"]
    worse = hypotheses(full.assign(held_out_F1=full["held_out_F1"] - 0.1), "R1", other=r0)
    assert worse[worse["hypothesis"] == "H8"]["verdict"].tolist() == ["rejected"]


def test_h5_rejected_when_params_track_audc() -> None:
    params = {"opt": 30, "sar": 11, "early": 12, "late": 40, "gate_global": 21,
              "gate_spatial": 21}  # temporal: Spearman rho 0.89
    assert _verdicts(_runs(_rows(), params))["H5"] == ["rejected"]


def test_single_seed_is_inconclusive_not_held() -> None:
    v = _verdicts(_runs(_rows(seeds=(0,))))
    assert v["H1"] == ["inconclusive"] and v["H6"] == ["inconclusive"]
    assert set(v["H2"]) == {"inconclusive"} and v["H3"] == ["inconclusive"]


def test_hard_stop_when_nothing_separates() -> None:
    flat = {d: {m: 1.0 for m in CLEAN} for d in SLOPE}
    rows = [replace(r, f1_macro=0.5 + 0.01 * r.seed) for r in _rows(slope=flat)]
    assert separable(_runs(rows)) is False
    assert separable(_runs(_rows())) is True


def test_analyse_writes_tables_and_figures(tmp_path: Path) -> None:
    rows = _rows()
    for rid in {r.run_id for r in rows}:
        append_rows([r for r in rows if r.run_id == rid], tmp_path / rid / "results" / "e.csv")
    files = analyse(tmp_path, tmp_path / "analysis")
    for k in ("table1", "table2", "orderings", "fig1", "fig2", "fig3", "summary"):
        assert files[k].exists() and files[k].stat().st_size > 0, k
    t1 = pd.read_csv(files["table1"])
    assert set(t1["degradation"]) == {"none", *GRIDS}
    assert (t1["n_seeds"] == 3).all()
    assert "HARD STOP" not in files["summary"].read_text()


def test_config_with_zero_clean_f1_gets_no_rank_instead_of_crashing() -> None:
    from src.analysis import table1

    rows = [replace(r, f1_macro=0.0) if r.model == "sar" else r for r in _rows()]
    df = pd.DataFrame([r.__dict__ for r in rows])
    t = table1(df, _runs(rows))
    cloud = t[t["degradation"] == "cloud"].set_index("model")
    assert pd.isna(cloud.loc["sar", "rank_AUDC_rel"])  # retention 0/0 is undefined
    assert cloud.drop("sar")["rank_AUDC_rel"].notna().all()


def test_audc_is_trapezoid_on_severity_scaled_to_unit_interval() -> None:
    import numpy as np

    from src.analysis import audc

    # Uneven grid: a plain mean of the points would give (1 + .9 + .2 + 0) / 4 = 0.525.
    assert audc(np.array([0, 1, 2, 8]), np.array([1.0, 0.9, 0.2, 0.0])) == pytest.approx(
        ((1 + .9) / 2 * 1 + (.9 + .2) / 2 * 1 + (.2 + 0) / 2 * 6) / 8)
    assert audc(np.array([0.0, 1.0]), np.array([0.6, 0.4])) == pytest.approx(0.5)
    assert audc(np.array([0.0]), np.array([0.6])) == 0.6


def test_none_ordering_is_not_reported(tmp_path: Path) -> None:
    rows = _rows()
    for rid in {r.run_id for r in rows}:
        append_rows([r for r in rows if r.run_id == rid], tmp_path / rid / "results" / "e.csv")
    files = analyse(tmp_path, tmp_path / "analysis")
    assert "none" not in set(pd.read_csv(files["orderings"])["degradation"])


def test_h4_probe_reads_gate_maps_and_cloud_truth(tmp_path: Path) -> None:
    import numpy as np

    from src.analysis import h4_probe

    rng = np.random.default_rng(0)
    cloud = rng.random((40, 4, 4))                    # per-token cloud fraction
    good = 1 - cloud                                   # a gate that tracks reliability
    np.savez(tmp_path / "p.npz", modalities=np.array(["optical", "sar"]),
             severities=np.array([0.0, 0.75]),
             gate_map_s1=np.stack([good, 1 - good], 1),
             gate_w_s1=np.stack([good.mean((1, 2)), 1 - good.mean((1, 2))], 1),
             cloud_frac_s1=cloud)
    t = h4_probe([tmp_path / "p.npz"])
    assert set(t["metric"]) == {"token_auroc", "spearman_w_clear"} and t["meets"].all()


def test_sar_pathway_ratio_against_sar_only() -> None:
    from src.analysis import sar_pathway

    t = sar_pathway(_runs(_rows()))
    d = t[t["probe"] == "drop_optical"].set_index("model")
    # SAR-only clean = 0.45; gates keep 0.7 * 0.7 = 0.49 at drop_optical, early 0.7 * 0.3.
    assert d.loc["gate_global", "ratio"] == pytest.approx(0.49 / 0.45, rel=0.01)
    assert not d.loc["gate_global", "below_threshold"] and d.loc["early", "below_threshold"]


def test_metric_disagreement_flags_a_different_order() -> None:
    from src.analysis import metric_disagreement
    from src.evaluate import FIELDNAMES

    rows = _rows()
    # mAP orders gate_global above gate_spatial under cloud although F1 does the opposite.
    rows = [replace(r, map_macro=(1.0 - r.f1_macro) if r.model == "opt" else r.f1_macro)
            for r in rows]
    df = pd.DataFrame([r.__dict__ for r in rows])[FIELDNAMES]
    t = metric_disagreement(df).set_index("degradation")
    assert bool(t.loc["cloud", "disagree"])
    assert metric_disagreement(df.assign(map_macro=float("nan"))).empty
