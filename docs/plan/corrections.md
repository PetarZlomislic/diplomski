# Corrections to earlier planning documents

Recorded 2026-12-22 (backlog G3). The earlier documents are kept as written; where they disagree with this file, this file wins.

| Where the claim appears | Claim | Status |
|---|---|---|
| `pretrained-models.md` §1, readings 1 and 2; `exp1-preanalysis.md` §6 (Identical initialisation) | A plain supervised ViT-B/16 reaches 86.4 mAP on BigEarthNet-S2 and beats every foundation model, so pretraining choice is low-stakes | **Not sourced.** Copernicus-Bench reports 80.1 mAP for supervised ViT-B/16 on BigEarthNet-S2 (SoftCon 83.6, TerraFM 84.4). Do not cite 86.4. The conclusion that a generic shared init is defensible still stands, but not on this evidence. |
| `thesis-plan.md`, Ch. 4 prior work | arXiv 2601.21670 (DAGR) is "the degradation-curve presentation to imitate" | **Wrong.** It is a DAGR-style geometric regularisation paper, not a degradation-curve template. Curve style comes from arXiv 2503.18445 and MuteBench. |
| `thesis-plan.md`, Ch. 6 | Conformal / evidential per-modality trust is open ground | **Narrowed.** MCCF (arXiv 2608.07183) already covers binary modality absence with evidential heads, MBT and conformal calibration. Ch. 6's surviving novelty: calibration against known ground-truth degradation levels, spatial per-token reliability checked against the cloud mask, SAR/optical setting. |
| `thesis-plan.md`, McKinzie 2023 | MAE initialisation fails under modality swaps | **Not verified.** The concern applies only to early fusion and shared band-token spaces. |
| earlier chat statements | the 15% tier (~36k patches) is enough for the pilot | **Overconfident.** At 36k two classes were still at F1 = 0. |
| `exp1-preanalysis.md` §2.2, §4 | `temporal` degradation; H1 to H6 as defined there; AUDC = mean over grid | **Superseded** by `docs/plan/final-work-plan.md` and deviation rows #17 to #26 (`cross_modal_conflict`, H1 to H8, trapezoid AUDC). |
