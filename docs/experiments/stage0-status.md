# Stage 0 status log

Backlog: `stage0-backlog.md`; plan: `final-work-plan.md`. Last updated 2026-12-22.
Stage 0 is NOT passed: no [GATE] item that needs a GPU or real data has been run.

## Done

| Item | What | Verified by | Commit |
|---|---|---|---|
| A3 | Clear error for a missing tier manifest | unit test | c1f7f8e |
| B1 | Speckle dB physics checked (was already additive in dB) | unit tests | c1f7f8e |
| B5 | `temporal` renamed `cross_modal_conflict` (shard keys unchanged) | full suite | c1f7f8e |

Full suite at c1f7f8e: 171 passed.

## Partly done

| Item | Done | Still open |
|---|---|---|
| B2 [GATE] | Looks grid L = inf,64..1 (severity = index 0..7) | SAR-only retention check (GPU) |
| B3 | Per-token cloud fraction; mask kept in memory; median blob >= 2 tokens tested | Saving to disk; separate boundary-token reporting |
| B4 [GATE] | Seeding per (patch_id, severity) | Saving masks/parameters; check on real shards (synthetic/dummy only so far) |
| D1 (uncommitted) | `src/vit.py`, `encoder/vit_s16.yaml`, `tests/test_vit.py` (8 passed); S1/S2 checkpoints in `weights/` (git-ignored) | Forward pass on a real batch; loss below random init; check inside FusionNet arms; full suite; commit |

## Not started

A1 [GATE], A2 [GATE], C1, C2 [GATE], C3, D2, D3, D4, E1, E2 [GATE], E3, E4, E5,
F1 [GATE], F2 [GATE], F3, G1 [GATE], G2, G3, G4.

## Notes and open issues

- `analysis.py` averages over severities; the plan asks for a trapezoid on severity scaled to [0,1].
- `analysis.py` H6 still has the old meaning, not the plan's (E4).
- D2: `ViTEncoder` returns patch tokens only; the plan puts the global gate on class tokens.
- D1: 120 px input is bilinearly resized to 128 px inside the encoder.
- Deviation rows (G2) for the speckle grid and the rename are not written yet.
