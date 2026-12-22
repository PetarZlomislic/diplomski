# Final work plan: ViT-based SAR/optical fusion robustness (Ch. 4-6)

Status: planning. Supersedes the CNN-era scaffolding in `exp1-preanalysis.md` where they conflict. Pre-registration of Stage 2 happens before any Stage 2 run.

## 0. Decisions fixed by this plan

1. **Backbone: ViT-S/16 per stream, SSL4EO-S12 initialisation** (CC-BY-4.0). Same pretraining family for both modalities (S2-MAE + S1-MAE). Drop the B10 channel from S2 patch-embedding weights (reBEN is L2A, 12 bands). Never mix /14 and /16 checkpoints across arms.
2. **Input 128 px, patch 16, 64 tokens per modality.** Position embedding interpolated 14x14 -> 8x8.
3. **Full finetuning** is the default. If budget forces PEFT, the same LoRA (rank 8-16, qkv/proj) on every encoder in every arm, with fusion modules, heads and position embeddings trained fully. No frozen-backbone linear probe as main protocol.
4. **Data tier for experiments: `reben-sweep` (15%, ~36k training patches)**. Full tier (`reben-full`) only for final confirmation of the top two arms. Metric: macro-F1 at 0.5 (pre-registered primary) plus macro-mAP (threshold-free); rank-disagreement between them is reported.
5. **Chapter 4 selection rule (two-tier):** the *carrier* is the highest AUDC_rel under cloud among extensible mechanisms (early, gate_global, gate_spatial, MBT). The *robustness reference* is the overall winner, possibly late fusion. Only the carrier is extended into Ch. 5-6.
6. **Chapter 5 framing: sensitivity and reallocation analysis**, plus one narrow cross-modal substitution test. Not an arbitrary-band capability claim (DOFA, SMARTIES, AOM, THOR, FlexiMo already claim that).
7. **Ch. 4 Stage 2 is a 6 x 2 factorial**: six mechanisms x two training regimes (R0 clean, R1 degradation-augmented). H3/H4 are testable only under R1.
8. **"Temporal" is renamed "cross-modal conflict"** (SAR taken from a different location is content conflict, not misregistration). A true sub-patch shift is an optional separate condition (mosaic 2x2 S1 patches, offsets k in {1,2,4,8,16} px).

## 1. Corrections to record (from research and this session)

- The "supervised ViT-B/16 reaches 86.4 mAP beating every RS foundation model" claim **could not be sourced** and is contradicted by Copernicus-Bench (supervised ViT-B/16 = 80.1 mAP on BigEarthNet-S2; SoftCon 83.6, TerraFM 84.4). Do not cite.
- arXiv 2601.21670 is **not** a degradation-curve template (it is DAGR-style geometric regularisation). Curve style comes from arXiv 2503.18445 and MuteBench.
- MCCF (arXiv 2608.07183) already covers binary modality absence with evidential heads, MBT and conformal calibration. Chapter 6's surviving novelty is narrower (see Ch. 6).
- The McKinzie "MAE initialisation fails under swaps" claim was not verified; the concern applies only to early fusion and shared band-token spaces.
- Earlier statements that "the 15% tier is enough for the pilot" were overconfident: at 36k, two classes were still at F1 = 0.

## 2. Stage 0: pre-flight (weeks 1-2, ~5 GPU-h)

Gate: all must pass before Stage 1.

- **Evaluation check:** download BIFOLD ViT-B/8 reBEN checkpoint (macro-F1 0.609, macro-AP 0.670), evaluate with the repo's loader and metrics. Match within 0.01, or it is an evaluation bug.
- **Loader:** pre-pack tiers to uint8/float16 memmap or LMDB, precompute per-band standardisation. Gate: GPU utilisation >= 85%, data wait <= 10%.
- **Speckle:** speckle is multiplicative in linear intensity, additive in dB as 10·log10(Gamma(L,1/L)). Unit-test. Recalibrate the grid in looks, L in {inf, 64, 32, 16, 8, 4, 2, 1}. Gate: SAR-only retention monotone, midpoint between severity levels 3 and 6 (current grid saturates at 0.021 by s=0.5).
- **Determinism:** seed every degradation per (sample, severity); save masks and offsets for exact ground truth.
- **Per-token logging:** save gate maps and last-layer attention on a fixed 512-sample probe set at every severity.
- **Timing probe:** measure real GPU-h per run to replace the FLOP-scaled estimates below.

## 3. Experiment 1 (Ch. 4): fusion mechanisms under degradation

**Variables.** Mechanism (6 levels): opt, sar, early, late, gate_global, gate_spatial. Training regime (2 levels): R0 clean; R1 degradation-augmented (per sample, p=0.5 one of {cloud s<=0.5, drop_optical, drop_sar}; unimodal arms get only their own modality's corruptions). Held out from R1: cloud s>0.5, all speckle, conflict, shift.

**Evaluation.** Sweeps without retraining: cloud, speckle, drop_optical/drop_sar, cross-modal conflict. Metrics: macro-F1 and macro-mAP at each severity; AUDC and AUDC_rel (trapezoid, severity normalised to [0,1]); gate statistics; SAR-pathway probe (fusion model with optical zeroed vs SAR-only); mechanism x degradation rank table.

**Run matrix.**

| Stage | Content | Seeds | Runs | Est. T4-h |
|---|---|---|---|---|
| 0 | Pre-flight + 1% smoke, 6 arms x R0 | 1 | 6 | 5 |
| 1-ViT | 6 arms x R0, 15%, 15 epochs | 1 | 6 | 6 |
| 2 (core) | 6 arms x {R0, R1}, 15% | 3 | 36 (incl. Stage 1-ViT seed 1 of R0) | ~36 |
| 3 (triggered) | MBT and/or interventions | 3 | <= 18 | 15-25 |
| 4 (confirm) | Top-2 carriers + late, full tier | 1-2 | 3-6 | 18-36 |

Per-run estimates (T4, AMP, packed loader): single-stream 0.4-0.7 h; two-stream 0.7-1.2 h. Calibrate in Stage 0.

**Hypotheses and rejection rules.** "Differ" means 3-seed ranges disjoint.

- **H1** clean: best fusion > opt by >= 0.01 with disjoint ranges. Pilot predicts rejection.
- **H2** robustness: per degradation, best fusion AUDC > max(AUDC_opt, AUDC_sar). Rejected per degradation if ranges overlap or order reverses.
- **H3** input-conditioned beats fixed (R1 only): under cloud, max(AUDC_rel gates) > AUDC_rel late. Rejected if late >= both or ranges overlap. Untestable under R0 by design.
- **H4** gates track reliability (R1 only): global gate Spearman(w_opt, clear fraction) >= 0.6; spatial gate token-level AUROC of (1-w_opt,i) for cloud fraction >= 0.5 is >= 0.75. Held-out severities above 0.5.
- **H5** parameter count: rejected if |Spearman| >= 0.8 between params and AUDC across arms, any degradation.
- **H6** interaction (headline): spatial > global under cloud AND global >= spatial under speckle and both dropouts, disjoint ranges, in both regimes. Sign flip = rejected; signs hold with overlap = "partially supported".
- **H7** graceful fallback: at drop_optical every fusion arm >= SAR-only - 0.02 macro-F1. Rejected per arm otherwise.
- **H8** out-of-type generalisation: R1 > R0 on at least one held-out type for gated arms. Rejected if R1 <= R0 on all held-out types.

**Decision rules.**
- H3 still rejected under R1: report that input-conditioned gating gives no advantage over a constant even with a training signal. Carry MBT and evidential late into Ch. 6.
- H4 rejected, H3 holds: gates help without tracking reliability. Run interventions 4-5, retest H4.
- H7 fails under R1: apply intervention 1, then 2. If still failing, report modality imbalance as primary finding.
- H8 fails: apply intervention 7.
- F1 and mAP rankings disagree for an arm: attribute to threshold miscalibration; pass to Ch. 6 as motivation.

**Late-fusion risk.** If late wins: (a) carrier selection as above; (b) extend late as evidential late fusion (per-branch Dirichlet, uncertainty-weighted combination), which doubles as the Ch. 6 baseline (~3 GPU-h); (c) if late beats every extensible mechanism by disjoint ranges, report the break explicitly, run Ch. 5 on the carrier as sensitivity analysis, and frame Ch. 6 as "does a token-level trust signal calibrate better than branch-level evidence?"

**Intervention menu (triggered, ranked).**

| # | Intervention | Trigger | T4-h (3 seeds) | Source |
|---|---|---|---|---|
| 1 | Unimodal auxiliary CE heads (weight 0.5-1) | SAR probe < 0.8 x SAR-only, or H7 fails | ~12 rerun | Data Remixing lineage, 2506.11550 |
| 2 | Data Remixing (KL-to-uniform modality selection) | H7 fails after #1 | ~20 | arXiv 2506.11550 |
| 3 | Masked self-attention with learnable modality tokens | drop_* collapse in token-sharing arms | ~6 | arXiv 2605.12031 |
| 4 | Attention-logit reliability bias (add log r_i to keys) | H4 fails while pooled score improves | ~6 | thesis design, inspired by 2603.20811 |
| 5 | Discrepancy cue per token (DCHF-style) | spatial gate token AUROC < 0.75 | ~6 | arXiv 2603.20811 |
| 6 | MBT bottleneck (B=4, from layer 8) | mandatory if late wins; otherwise Stage 3 | ~10 | arXiv 2107.00135 |
| 7 | Clean-teacher to degraded-student distillation (CLS, patch, attention) | H8 fails | ~12 | arXiv 2604.22529 (lambda values unverified) |
| 8 | MASD + WiSE-FT | R1 costs > 0.01 clean macro-F1 | ~8 | arXiv 2304.04385 |
| 9 | MLA (alternating adaptation + test-time fusion) | late wins, want input-conditioned late | ~25 | arXiv 2311.10707 |
| 10 | OGM-GE | only if #1-2 fail, two-encoder arms | ~12 | CVPR 2022 |
| 11 | DAGR geometric regulariser | SAR tokens collapse (low effective rank) | ~12 | arXiv 2601.21670 |
| 12 | Despeckling front-end | only if SAR curve stays steep after grid fix and P=8 vs P=16 ablation | 5-10 | deSpeckNet 2012.03066 (not re-verified) |
| 13 | Missing-pattern experts (MaMOL) | drop_* still below unimodal after #1-3 | ~10 | arXiv 2511.11460 |
| 14 | Shared/specific latent split (CBC-SLP) | R1 trades away full-modality accuracy | ~12 | arXiv 2604.15856 |

Dropout cap: p <= 0.25 per modality in R1 (Dai et al., CVPR 2024, arXiv 2403.04245, modality bias).

## 4. Experiment 2 (Ch. 5): band-level sensitivity and cross-modal reallocation

**Question.** Which bands carry the load, and does the Ch. 4 carrier shift weight onto SAR when optical bands are removed?

**Model.** Band-group tokens: six groups from reBEN presets (S2 RGB, red-edge, NIR, SWIR; S1 VV, VH) = 384 tokens. Learned group-identity embeddings, initialised from the pretrained patch-kernel slices. Random group dropout p=0.3 (at least one group kept) plus R1 corruptions. Full per-band tokens (896) only if budget allows, with factorised attention.

| Model | Purpose | Seeds | T4-h each |
|---|---|---|---|
| M-full (carrier + group dropout) | main | 3 | 3-5 |
| M-nodrop | isolates dropout's effect | 1 | 3-5 |
| M-A (SWIR never dropped; test without SWIR) | cross-modal substitution test | 2 | 3-5 |
| DOFA baseline (optional) | positioning | 1 | 2-3 |

Evaluation over all 63 group subsets is forward-only, ~1 GPU-h per model.

**Hypotheses.**
- **S1** load concentration: top-2 groups hold >= 60% of clean gain over chance (Shapley over 63 subsets). Rejected if < 40%.
- **S2** reallocation: Spearman(removed group importance, SAR-share increase) >= 0.6. Rejected if < 0.3 or negative.
- **S3** substitution: M-A recovers >= 50% of the gap between M-full and "no-SWIR, SAR zeroed". Rejected below 25%.
- **S4** dropout cost: M-full loses <= 0.01 clean macro-F1 vs M-nodrop. Rejected above 0.02.

**Pre-flight.** Band-identity linear probe >= 95%. M-full within 0.02 of carrier clean score. Dropped groups are removed by masked attention, not zeroed.

**Interventions.** If all-groups score is >0.02 below carrier: initialise from THOR or SMARTIES (5-10 h). If S4 rejected: MASD-style subset consistency (~8 h). If S2 null because attention is dominated by high-norm tokens: 4 register tokens (Darcet et al., ICLR 2024, arXiv 2309.16588).

**Decision.** S2 holds: Ch. 6 uses per-group importance as a prior. S2 null: report that the mechanism does not reallocate; Ch. 6 must supply the reallocation signal explicitly.

## 5. Experiment 3 (Ch. 6): calibrated, spatial reliability

**Prior-work boundary.** TMC (arXiv 2204.11423) already does per-view evidential trust, but implicitly and per sample. arXiv 2309.05919 learns constant per-modality, per-class reliability. MCCF (arXiv 2608.07183) covers binary absence with conformal calibration. EDC/DCHF (2603.20811) and CloudLULC-Net (2606.17713) produce optical reliability maps, shown only qualitatively in what I could access.

**Surviving contribution (narrowed):**
- (a) reliability supervised and calibrated against graded, experimenter-controlled severity, with "helpfulness" as the target;
- (b) quantitative token-level agreement with cloud masks, including calibration (not found in what I reviewed; treat as "not found", not "proven absent");
- (c) S1/S2 multi-label setting on reBEN (setting, not method).

**Definition.** Head emits r_opt, r_sar per sample and r_opt,i per token; reads carrier's gate logits or bottleneck tokens; warm-started from Ch. 4 R1, finetuned 5 epochs.
- **T-sev:** r = 1 - severity (can the network read degradation).
- **T-help:** r_m = P(m helpful), helpful = removing m increases fused per-sample BCE under the frozen carrier. This is the target that makes "0.3 means unhelpful 70% of the time" testable with ECE.
- Spatial target: per-token clear fraction from saved masks.

**Hypotheses.**
- **C1** helpfulness calibration: ECE(r_help) <= 0.05 in-distribution, and >= 0.02 better than TMC-vacuity reliability, disjoint ranges.
- **C2** severity reading: Spearman(r_opt, cloud severity) <= -0.8 and Spearman(r_sar, speckle severity) <= -0.8. Rejected if either > -0.6.
- **C3** out-of-type calibration: ECE <= 0.10 on held-out types. Rejected above 0.15.
- **C4** spatial correctness: token AUROC of r_opt,i vs clouded/clear >= 0.85; per-token ECE <= 0.08. Rejected if AUROC < 0.75. Boundary tokens reported separately; baselines are the Ch. 4 unsupervised gate map and a DCHF-style discrepancy map.
- **C5** utility: fusing with r improves AUDC over the carrier, disjoint ranges. If C1-C4 hold and C5 fails: "calibrated but not useful" is still reportable.
- **C6** conformal: Mondrian conformal keyed on severity bin keeps >= 89% coverage at 90% target in every bin, while marginal conformal under-covers high-severity bins.

**Run matrix.** Carrier + head (3 seeds, ~1.5 T4-h); evidential late fusion (3 seeds, ~3); temperature scaling and Mondrian conformal (post hoc); deep ensemble = Ch. 4 seeds; spatial P=8/12 ablation (2 seeds, ~6); optional distillation-trained carrier (~4). Total ~15-20 T4-h.

**Pre-flight.** T-help between 10% and 90% positives per severity bin. Calibration, conformal and test splits disjoint (calibrate on validation). Synthetic left-half cloud gives exactly 0 clear fraction on left tokens (unit test).

## 6. Data

- **Tiers:** `reben-sweep` (15%, ~36k train patches, 18 GB) for Stage 2; `reben-full` (238k train, 118 GB) for Stage 4 only; `reben-dev` (1%) for smoke tests.
- **Sample sizes (from the pilot's measured throughput):** train 36k at 15%. Calibration split >= 1,500, ideally 5,000+ (for ECE with 15 bins and conformal). Test split: grow it before training data if effects are small (~250 samples for a 5-point effect at p~0.8; ~1,600 for 2 points).
- **Floor:** ~20k train patches with macro-F1; ~12k if macro-mAP is primary. Below ~12k the rare-class tail is gone. Pilot showed two zero-F1 classes at 36k, so the tail is already marginal.
- **Seeds beat data** for comparison power: 12k x 9 seeds ~ 36k x 3 seeds in cost, and tighter ranges. Confirm top two at full tier for credibility.
- **From-scratch ViT is not feasible** at any tier here (needs ~1M images). Pretraining substitutes for data, and the pretraining set is essentially SSL4EO-S12 itself.

## 7. Compute and sequencing

Weeks: 1-2 Stage 0 (gate); 2-3 Stage 1-ViT (6 runs; pre-register 1.3, 1.7, R1 holdouts as dated PDF); 3-5 Stage 2 (36 runs); week 6 Stage 3 (triggered only) and carrier choice; 6-8 Ch. 5; 8-9 Ch. 6; week 10 Stage 4 full tier on HF Jobs if Kaggle quota is spent.

| Block | T4-h |
|---|---|
| Stage 0 + Stage 1-ViT | ~11 |
| Ch. 4 Stage 2 | ~36 |
| Ch. 4 Stage 3 | 15-25 |
| Ch. 4 Stage 4 | 18-36 |
| Ch. 5 | 25-35 |
| Ch. 6 | 15-20 |
| Contingency (~15%) | ~20 |
| **Total** | **~140-185** |

Kaggle quota: ~30 GPU-h/week (2x T4 option), so 5-6 weeks. Session cap in this plan 9 h (conservative). Stage 4 on HF Jobs: about 18-36 T4-h, roughly $10-20; A10G $1.00/h per HF pricing docs; the t4-small $0.40/h figure is unverified.

**Drop order if budget runs out:** (1) Stage 4 to one seed; (2) DOFA baseline; (3) M-nodrop; (4) spatial P=8/12 ablation; (5) MBT arm unless late wins; (6) M-A to one seed.
**Never drop:** 3 seeds in Ch. 4 Stage 2; R1 regime; Stage 0 checks.

## 8. Shared components (implement once)

Packed loader and seeded degradation library with saved masks; unified evaluation harness (F1/mAP AUDC, E-metrics, ECE, token AUROC, gate and attention dumps); unimodal auxiliary heads; masked-attention modality tokens; clean-teacher distillation; WiSE-FT interpolation; temperature and conformal calibration; per-band patch-embedding initialiser.

## 9. Open decisions (for the user)

1. Confirm Ch. 4 two-tier carrier rule before Stage 2 is pre-registered.
2. Confirm Ch. 5 framing: sensitivity analysis plus cross-modal substitution test (recommended) vs a capability claim.
3. Primary metric: macro-F1 at 0.5 (pre-registered, current) vs macro-mAP.
4. Whether to add the optional sub-patch shift condition (adds data-prep work).
5. Whether to run Stage 4 on HF Jobs (paid, ~$10-20).

## 10. Caveats

- All GPU-hour figures are FLOP-scaled estimates; Stage 0 re-measures them.
- Not verified: 2604.22529 lambda values; M3L's claim about all three base models; MAE-swap failure claim; current deSpeckNet/Speckle2Void details; SoftCon HF weight licence; whether THOR per-band projections can be separate tokens.
- Late-2026 literature search for Ch. 6 overlap was not exhaustive.
- Learning-curve extrapolations are order-of-magnitude only.
