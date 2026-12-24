# Stage 0 status log

Backlog: `docs/plan/stage0-backlog.md`; plan: `docs/plan/final-work-plan.md`. Last updated 2026-12-24.
Stage 0 is NOT passed: the full degradation sweep, A1, A2, B2, B3/B4 on real shards, C1-C3, E2 on a
real checkpoint, F2 timing and F3 have not been run. First GPU runs exist (see "First GPU results").
Remote jobs run the pushed HEAD (`submit.py` refuses an unpushed or dirty HEAD). The SSL4EO weights
are git-ignored and reach the job from the Hub dataset repo `WEIGHTS_REPO` (`peroz1/ssl4eo-vits16`),
or from `WEIGHTS_DIR` / a Kaggle dataset (`src/vit.py::resolve_weights`).

## Done (code + unit tests; GPU/real-data checks still listed under "Partly done")

| Item | What | Verified by | Commit |
|---|---|---|---|
| A3 | Clear error for a missing tier manifest | unit test | c1f7f8e |
| B1 | Speckle dB physics checked (was already additive in dB) | unit tests | c1f7f8e |
| B5 | `temporal` renamed `cross_modal_conflict` (shard keys unchanged) | full suite | c1f7f8e |
| D1 | ViT-S/16 encoder, SSL4EO adaptation; all six arms build and forward with `model/encoder=vit_s16` | `tests/test_vit.py`, manual forward on all arms | 02bff15 |
| D3 | R1 regime `train_aug=r1` (`src/augment.py`): cloud <= 0.5 per sample, drop_optical/drop_sar per batch, dropout cap 0.25, held-out types never trained on, arm-aware | `tests/test_augment.py` | 02bff15 |
| E1 | `map_macro` metric in `make_metrics`, `ResultsRow`, `--metric` | `tests/test_metrics.py` | 02bff15 |
| E2 | `src/probe.py`: 512-sample probe, per-token gate map, class-token attention, cloud truth | `tests/test_probe.py` | 8a83f43 |
| E3 | `ModalityZero` + `zero_optical` degradation, `sar_pathway()` table (ratio vs SAR-only, threshold 0.8) | `tests/test_analysis.py`, `test_degradations.py` | uncommitted |
| E4 | Trapezoid AUDC on severity scaled to [0,1]; per-regime tables; `none` ordering dropped; H1-H3, H5-H8 per plan; `h4_probe` (global Spearman >= 0.6, token AUROC >= 0.75, severities > 0.5); single seed = inconclusive | `tests/test_analysis.py` | uncommitted |
| G2 | Deviation rows #17-#26 (append only, no existing row touched) | `git diff`: 10 insertions, 0 deletions | next commit |
| D2 | Global gate = mean of patch tokens (decision, deviation #24) | - | next commit |
| B3, B4 (disk part) | `src/groundtruth.py`: per-sample seeds, per-token cloud fraction, packed pixel masks, boundary-token share (0.1 to 0.9) saved per severity | `tests/test_groundtruth.py` | next commit |
| D4 | `interventions.*` config stubs; enabling one raises NotImplementedError | `tests/test_smoke.py` | next commit |
| E1 | rank-disagreement table F1-AUDC vs mAP-AUDC (`metric_rank_disagreement.csv`) | `tests/test_analysis.py` | next commit |
| G3 | `docs/plan/corrections.md` (also in the Claude project as `claude/corrections.md`) + addendum to `exp1-preanalysis.md`; the older project docs `pretrained-models.md`, `thesis-plan.md`, `exp1-preanalysis.md` still contain the stale claims and point here | - | next commit |
| G4 | `submit.py` refuses a HEAD that is on no remote branch (besides refusing a dirty tree) | `tests/test_submit.py` | next commit |
| E5 | `src/visualise.py`: gate-map/attention grid and trust-vs-damage curve | `tests/test_visualise.py` | uncommitted |

Full suite: 215 passed in the container copy (209 on the user's machine before the last commit), 1 skipped (+1 `test_submit` failure that only occurs in the cloud container copy, `No module named 'plan'`).

## First GPU results (2026-12-24, HF Jobs, HEAD 4059f90)

`+experiment=exp1_vit data.data_uri=peroz1/reben-sweep trainer.max_epochs=2`, seed default, 15% tier,
clean test set only (no degradation sweep). Single seed, 2 epochs: a sanity check, not a result.

| Arm | macro-F1 | micro-F1 | macro-mAP | best val F1 | train s | samples/s | data_wait |
|---|---|---|---|---|---|---|---|
| sar | 0.376 | 0.562 | 0.498 | 0.369 | 154 | 560 | 0.31 |
| opt | 0.520 | 0.691 | 0.617 | 0.544 | 190 | 530 | 0.31 to 0.62 |
| early | 0.534 | 0.697 | 0.624 | 0.552 | 194 | 523 | 0.32 |
| late | 0.508 | 0.690 | 0.625 | 0.518 | 197 | 459 | 0.12 |
| gate_global | 0.526 | 0.694 | 0.631 | 0.536 | 198 | 458 | 0.12 |
| gate_spatial (a10g-small) | 0.526 | 0.694 | 0.627 | 0.544 | 222 | 449 | 0.13 |
| gate_spatial (l4x1) | 0.527 | 0.694 | 0.628 | 0.545 | 277 | 310 to 326 | 0.06 |
| gate_spatial, random init (l4x1) | 0.482 | 0.648 | 0.545 | 0.483 | 279 | 299 | 0.06 |

- D1 closed: pretrained beats random init (+0.045 F1, +0.083 mAP); weights download from the Hub repo works in a job.
- SAR-only is far below `opt` (0.376 vs 0.520), the denominator of `sar_pathway()`.
- Fusion arms lie within 0.026 F1 of each other; with one seed this is not a ranking.
- Same `gate_spatial` on l4x1 and a10g-small differs by 0.001 F1 / 0.001 mAP (one pair only).
- Clean evaluation takes 48 to 52 s per run; the 41.5 GB tier downloads in 85 s or 256 s depending on the node.
- `sar` and `early` are mildly input-bound at 4 workers (data_wait 0.29 to 0.32); `opt` up to 0.62 in one run.
- Run ids: opt 20261224-104955-2ddc8c, sar 20261224-104754-40fc82, early 20261224-104538-fbd94e,
  late 20261224-104816-a94bd4, gate_global 20261224-104746-5768fb, gate_spatial 20261224-104652-b06718 (a10g)
  and 20261224-102827-da7aa1 (l4x1), random init 20261224-105126-1f9538. Checkpoints in bucket `peroz1/diplomski`, `/ckpt/<run_id>`.
- First attempt on Kaggle failed: `+experiment=exp1_pilot` forces CNN-only `model.encoder.width`/`pretrained` onto the ViT.
  Use `+experiment=exp1_vit` for ViT runs (test `test_exp1_vit_experiment_builds_every_arm`).

## Partly done

| Item | Done | Still open |
|---|---|---|
| B2 [GATE] | Looks grid L = inf,64..1 (severity = index 0..7) | SAR-only retention check (GPU) |
| B3 | Per-token cloud fraction, saved to disk by `groundtruth.py`, boundary share reported | run on real shards |
| B4 [GATE] | Seeding per (patch_id, severity); masks and seeds saved | check on real shards (two arms byte-identical) |
| D1 | see above | (closed 2026-12-24, see First GPU results) |
| F1 [GATE] | all six arms trained and evaluated clean on real data | degradation sweep for all six arms |
| E2 [GATE] | probe code | run on a real checkpoint (`src.probe` is not a `submit.py` entry yet); probe also for `gate_global` class-token variant |
| E5 | two figures | band-importance (Ch. 5) and reliability diagrams (Ch. 6) need models that do not exist yet |

## Not started

A1 [GATE], A2 [GATE], C1, C2 [GATE], C3, F2 [GATE] (only clean-eval and train timing known), F3, G1 [GATE].

## Notes and open issues

- `zero_optical` is added to the `full` grid in `configs/evaluate.yaml` and to preflight; pilot grid unchanged.
- D2 decided: global gate pools mean patch tokens, not class tokens (deviation #24).
- D1: 120 px input is bilinearly resized to 128 px inside the encoder.
- G2 done: deviation rows #17-#26 appended to `exp1-deviations.md` (backbone, R1, speckle grid, rename, mAP, trapezoid AUDC, H1-H8, mean-pooled gate, 120->128 resize, zero_optical).
- `analysis.py` semantics changed (AUDC, hypotheses): pilot tables under `reports/exp1-pilot-2026-10-27/` were produced by the old definitions and are not reproducible with this code.
