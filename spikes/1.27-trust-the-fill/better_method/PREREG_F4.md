# Pre-Registration: Stage D (F4) Feature-Aware Sigma Growth on Correlated Gaps

Strictly offline side study (`0` blind server calls). Does not modify or replace the blind-scored method (`stack_gp_pnp_drunet` @ `54aa81b`).

## 1. Hypothesis & Motivation (Claude Finding F4)
Under random (MAR) masks, self-supervised holdout calibration (`_build_mask_matched_holdout`) places held-out gaps at random positions inside observed pixels (`~mask`). When missing pixels coincide with high-gradient image features (MNAR), residuals inside the gap are systematically larger than on random observed patches, causing 90% intervals to under-cover (`Cov90 ~ 0.57–0.69` on `topography` and `afm_height`).

Adding a second self-supervised holdout drawn strictly from the highest-gradient observed pixels (top 3% Sobel gradient magnitude inside `~mask`, dilated by 2 px) and fitting a monotone per-EDT-depth-bin multiplier `m(d)` (bins: `1`, `2`, `3–4`, `5–8`, `>8` px) on the union of MAR and feature-correlated holdouts should raise MNAR `Cov90` toward `0.90` while preserving MAR accuracy (`0.0` mean change) and keeping MAR CRPS within `+1%`.

## 2. Method Specification (`better_method/f4_mnar_cal.py`)
- **Base prediction:** Unchanged `stack_gp_pnp_drunet` `(mu, sd)` (zero change to mean prediction `mu`).
- **Two self-supervised holdouts (strictly inside `~mask`, zero test-mask truth):**
  1. Standard mask-matched MAR holdout `cal_mar` from `stack_gp` Stage 1 (`stage1_bridge.run_stage1_bundle`).
  2. Feature-correlated holdout `cal_feat`: top 3% of observed Sobel gradient magnitude inside `~mask` (eroded 1 px from original mask to avoid boundary artifacts), dilated by 2 px and intersected with `~mask` (capped at `<= 25%` of observed pixels).
- **Monotone depth-bin multiplier `m(d)`:** Compute holdout residuals on `cal_mar` (from `stack_gp` OOF/Stage-1 bundle) and on `cal_feat` (from `stack_gp` on `mask | cal_feat`). For EDT-depth bins `[(0,1], (1,2], (2,4], (4,8], (8,inf)]`, compute the 90th-percentile standardized error `q90(|err| / sd) / 1.645` on the union `cal_mar ∪ cal_feat` (with equal weight per holdout so small `cal_feat` is not drowned out by `cal_mar`), apply Pool-Adjacent-Violators (isotonic non-decreasing regression across depth bins), clip to `[1.0, 3.0]`, and scale `sd_f4 = sd * m(edt(mask))`.

## 3. Frozen Evaluation Sets (0 Server Calls)
1. **Frozen 396-case MAR offline set:** `sha256 = 5140730264f16b9afffbba78d7a5a75ff1aa1d9967801470ad82210eeea76421` (`local_val.build_val_cases`, 81 sources, 30 cells).
2. **Deterministic High-Gradient MNAR Stress Set (`mnar_f4_25`):** 25 lowest-missing-fraction source images (5 per modality: `afm_height`, `pfm_amplitude`, `topography`, `kpfm`, `stem`), masking the top 3% observed Sobel-gradient pixels dilated by 2 px (matching Claude F4 E-13 protocol; evaluated strictly on newly masked originally-observed pixels).

## 4. Pre-Registered Pass / Fail Bars
- **P1 (MNAR Coverage):** On `mnar_f4_25`, mean `Cov90 >= 0.85` on BOTH `topography` AND `afm_height`.
- **P2 (MAR CRPS Guard):** On the frozen 396-case MAR offline set, macro CRPS change vs baseline `stack_gp_pnp_drunet` is `<= +1.0%` (`CRPS_f4 / CRPS_base - 1 <= +0.01`).
- **Verdict:** **PASS** iff both P1 and P2 clear; otherwise **FAIL**. Regardless of verdict, `0` blind server calls are spent, the blind-scored method is untouched, and if FAIL the scope limit (*"σ is calibrated for random gaps; it under-covers when missing pixels are the features"*) is retained explicitly in judge text.

---

## Erratum (2026-12-17)

Under Rubric v2, all 122-image hidden-truth server passes referenced above are **`development`** (not confirmatory or clean held-out) because the same 122 server images accumulated `130` historical calls; see root `BLIND_LOOKS.md`.
