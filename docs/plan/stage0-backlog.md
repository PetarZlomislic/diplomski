# Stage 0 backlog: preflight before any ViT run

Goal: nothing in Stage 1 starts until every **gate** below passes. Budget: about 5 GPU-hours plus local work, roughly weeks 1 to 2.

Legend: **[GATE]** must pass to proceed. **[LOCAL]** no GPU needed. **[GPU]** needs a Kaggle or HF run. Sizes: S under 2 h, M half a day, L a day or more.

Status of each item starts as `todo`. Items marked *verify* are my reading of the pilot review, not of the code, so check the current state first.

---

## A. Trust the numbers (do first, they decide everything else)

**A1. Re-evaluate the BIFOLD reBEN checkpoint with your own pipeline** [GATE] [GPU, about 0.3 h] (S)
- Download the BIFOLD ViT-B/8 reBEN model (model card: macro-F1 0.609, macro-AP 0.670).
- Run it through your loader and your metric code on the test split.
- Pass: within 0.01 of the model card. Fail means an evaluation or data bug, and the pilot's 0.10 gap is not a training problem.
- Why first: it tells you whether everything you measured so far is trustworthy.

**A2. Run the two preflight checks the pilot skipped** [GATE] [GPU] (S)
- Tensor-level severity-0 identity, and degradation seed independence from training seed. The pilot review says these were never run (the preflight crashed on a missing `reben-sweep/manifest.json`).
- Run `python -m src.preflight` where the shards exist (Kaggle or HF), with the reference scores.
- Pass: both checks green, output saved next to the results.

**A3. Fix the preflight's data lookup** [LOCAL] (S)
- It looked for `data/peroz1/reben-sweep/manifest.json` locally. Make it resolve the tier the same way training does, or fail with a clear message.

---

## B. Make the simulation correct

**B1. Speckle: correct the physics** [GATE] [LOCAL] (M)
- Speckle is multiplicative in linear intensity, so in dB it is additive noise of 10·log10(Gamma(L, 1/L)). Write a unit test that checks this against a known case.
- *verify* how `degradations.py` currently applies it. The pilot applied it "in dB on standardised SAR".

**B2. Recalibrate the speckle severity grid** [GATE] [GPU, small] (M)
- Use looks L in {inf, 64, 32, 16, 8, 4, 2, 1}. reBEN S1 is already multi-looked, so the grid is relative to that.
- Pass: SAR-only retention falls monotonically, and the half-way point lands between severity levels 3 and 6. The pilot's grid collapsed to 0.021 retention at the first non-zero point, so it measured nothing.

**B3. Cloud: record per-token cloud fraction** [LOCAL] (S)
- Save the occluded fraction for every token (64 per image), not just per image. Needed for H4 and for all of Chapter 6.
- Fix the blob-size distribution up front so the median blob spans at least 2 tokens. Report boundary tokens (cloud fraction between 0.1 and 0.9) separately later.

**B4. Seed degradations per sample and save the ground truth** [GATE] [LOCAL] (M)
- Seed per (sample, severity) so every arm sees identical corruptions. Save masks and parameters.
- Pass: two arms evaluated on the same sample receive byte-identical degraded inputs.

**B5. Rename `temporal` to `cross_modal_conflict`** [LOCAL] (S)
- Config, code, tables, and docs. Record it as a deviation row, since it changes a pre-registered name. Docs-updater should do the paperwork; the code rename is yours or the runner's.
- Not adding a sub-patch shift condition (your decision).

---

## C. Make the data loader fast enough

**C1. Measure where time goes** [LOCAL or GPU] (S)
- The pilot spent 45 to 61% of each step waiting for data, with the same throughput for models of very different size. Confirm the cause (`num_workers=10` on 4 vCPUs was the review's suspect).

**C2. Pack the tiers into a fast format** [GATE] [GPU, CPU job] (L)
- Pre-decode to uint8 or float16 memmap or LMDB, with per-band standardisation precomputed, and publish as a private Kaggle dataset.
- Pass: GPU utilisation at least 85%, data wait at most 10% of step time.
- Related risk: ConfigILM (the only reBEN loader) is 531 days stale, so do not depend on it.

**C3. Check the Kaggle private-dataset quota fits the 15% tier (~18 GB)** [LOCAL] (S)
- Still unverified from earlier. If it does not fit, the fallback is HF Jobs for data-heavy runs.

---

## D. Build the transformer arms

**D1. Load the SSL4EO-S12 ViT-S/16 weights, S1 and S2** [LOCAL] (M)
- Same pretraining family for both streams (S2-MAE and S1-MAE). Confirm the weight licence (CC-BY-4.0 was reported) and the exact checkpoint names.
- Drop the B10 channel from the S2 patch embedding, because reBEN is L2A with 12 bands.
- Interpolate the position embedding from 14x14 to 8x8 for 128 px input.
- Pass: a forward pass on a real batch runs, and with the pretrained weights the loss starts clearly below random initialisation.

**D2. Implement the six arms on the ViT** [LOCAL] (L)
- opt, sar, early (14-channel patch embedding, initialised by concatenating the pretrained kernels, each scaled by 0.5), late (one softmax weight per modality at the logit level), gate_global (per sample, on the class tokens), gate_spatial (per token).
- Keep parameter counts of the two gates identical by construction, as in the pilot.
- Pass: existing contract tests still hold (a missing modality must not crash), plus one new test per arm.

**D3. Training regime R1 (degradation-augmented)** [LOCAL] (M)
- Per sample, with probability 0.5, apply one of: cloud (severity at most 0.5), drop_optical, drop_sar. Cap modality dropout at 0.25 each. Unimodal arms only receive corruptions of their own modality.
- Held out from training by design: cloud above 0.5, all speckle, conflict.
- Pass: a test that confirms held-out corruptions never appear in training batches.

**D4. Optional hooks for later interventions** [LOCAL] (S each, do not build yet)
- Unimodal auxiliary heads, masked attention with modality tokens. Only stub the config switches. Build them when a result triggers them.

---

## E. Measure the right things

**E1. Add macro-mAP next to macro-F1** [LOCAL] (S)
- Compute AUDC on both. Flag any arm where the two rankings disagree.

**E2. Gate and attention logging on a fixed probe set** [GATE] [LOCAL] (M)
- Save per-token gate weights and last-layer attention for a fixed 512-sample probe set at every severity.
- This is what makes H4 and the "inside the model" visuals possible. The pilot could only log mean weights, which cannot show whether the spatial gate found the clouds.

**E3. SAR-pathway probe** [LOCAL] (S)
- For every fusion model, also score it with optical zeroed and compare with the SAR-only model. This is H7.

**E4. Make the analysis obey the pre-registered rule** [LOCAL] (S)
- Single-seed verdicts must read "inconclusive" (deviation 6). Fix `analysis.py:hypotheses`, and stop flagging the `none` row in orderings as a disagreement (it is a tie). Needs your go-ahead, as the review noted.
- Add the new hypotheses (H4 as written, H7, H8) with their numeric rules.

**E5. Visualisation scripts** [LOCAL] (M)
- Gate-weight maps over an image, attention maps, trust-versus-damage curves, band importance chart, reliability diagrams.
- Do these now against the pilot data or synthetic data so they are ready, even though most only become meaningful in Chapters 5 and 6.

---

## F. Timing and smoke tests

**F1. 1% smoke test of all six arms** [GATE] [GPU, about 5 h] (M)
- Five epochs each, one seed. The goal is that nothing crashes and the loss goes down, not good scores.

**F2. Timing probe** [GATE] [GPU] (S)
- Measure real GPU-hours per run for a single-stream and a two-stream arm, with and without the sweep.
- This replaces every estimate in the plan. Recompute the budget from it, and decide at that point whether Stage 2 fits.

**F3. Seed-spread measurement** [GPU, about 4 h] (M)
- Three seeds of two arms at the 15% tier. The spread tells you whether 36k is enough to separate methods, which is the number the whole data question rests on.

---

## G. Paperwork (docs-updater)

**G1. Pre-register Stage 2** [GATE]
- Dated, write-once file with hypotheses H1 to H8, the numeric rejection rules, the R1 held-out list, the two-tier carrier rule (two best plus a close third), and the primary metric.
- Must be committed before the first Stage 2 run.

**G2. New deviation rows** for: ViT backbone, R1 regime, speckle correction and new grid, the rename, added metric. Append-only.

**G3. Fold the research corrections into the docs**
- The unsourced 86.4 mAP claim, the wrong "DAGR is a degradation-curve template" claim, and the MCCF overlap with Chapter 6.

**G4. Git clean state before any remote submit** (S)
- The job runs the pushed commit, so the tree must be clean and pushed.

---

## Suggested order

1. A1, A3, then A2 (find out whether the pilot numbers can be trusted)
2. B1, B2, B3, B4, B5 (simulation)
3. C1, C2, C3 (loader), in parallel with D1
4. D2, D3, E1 to E4
5. F1, F2, then F3
6. G1 to G4, ending with the pre-registration

D and E can run alongside C, since the loader work is mostly waiting.

## Exit criteria for Stage 0

All **[GATE]** items pass, the real timing is in hand, and the pre-registration is committed. If A1 fails, stop and fix evaluation before anything else. If F2 shows Stage 2 does not fit the budget, apply the plan's drop order (fewer seeds is never the first cut: it is Stage 4, then the DOFA baseline).

## Decisions this backlog depends on

- Carry forward the two best methods plus a close third (decided).
- Macro-F1 primary with macro-mAP reported (decided).
- No sub-patch shift condition (decided).
- Paying for full-tier runs on HF Jobs: open.
