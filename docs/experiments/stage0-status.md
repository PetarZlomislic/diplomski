# Stage 0 status log

Backlog: `docs/plan/stage0-backlog.md`; plan: `docs/plan/final-work-plan.md`. Last updated 2026-12-22.
Stage 0 is NOT passed: no [GATE] item that needs a GPU or real data has been run.
Remote jobs run the pushed HEAD, and the SSL4EO weights are git-ignored, so a GPU run needs
(1) `git push` from the user's machine and (2) the weights reachable in the job (not solved yet).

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

Full suite: 207 passed, 1 skipped (+1 `test_submit` failure that only occurs in the cloud container copy, `No module named 'plan'`).

## Partly done

| Item | Done | Still open |
|---|---|---|
| B2 [GATE] | Looks grid L = inf,64..1 (severity = index 0..7) | SAR-only retention check (GPU) |
| B3 | Per-token cloud fraction, saved to disk by `groundtruth.py`, boundary share reported | run on real shards |
| B4 [GATE] | Seeding per (patch_id, severity); masks and seeds saved | check on real shards (two arms byte-identical) |
| D1 | see above | Forward pass on a real batch; loss below random init |
| E2 [GATE] | probe code | run on a real checkpoint; probe also for `gate_global` class-token variant |
| E5 | two figures | band-importance (Ch. 5) and reliability diagrams (Ch. 6) need models that do not exist yet |

## Not started

A1 [GATE], A2 [GATE], C1, C2 [GATE], C3, F1 [GATE], F2 [GATE], F3, G1 [GATE].

## Notes and open issues

- `zero_optical` is added to the `full` grid in `configs/evaluate.yaml` and to preflight; pilot grid unchanged.
- D2 decided: global gate pools mean patch tokens, not class tokens (deviation #24).
- D1: 120 px input is bilinearly resized to 128 px inside the encoder.
- G2 done: deviation rows #17-#26 appended to `exp1-deviations.md` (backbone, R1, speckle grid, rename, mAP, trapezoid AUDC, H1-H8, mean-pooled gate, 120->128 resize, zero_optical).
- `analysis.py` semantics changed (AUDC, hypotheses): pilot tables under `reports/exp1-pilot-2026-10-27/` were produced by the old definitions and are not reproducible with this code.
