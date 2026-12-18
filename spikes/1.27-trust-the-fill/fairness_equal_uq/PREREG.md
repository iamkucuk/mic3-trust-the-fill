# Pre-registration: equal-footing uncertainty control (fairness audit fix #3)

Written and committed **before** any offline or server run of this control. Branch
`fairness-127-equal-uq`, branched from `pkg-127-submission` at `56c2fd6`. Nothing outside
`spikes/1.27-trust-the-fill/fairness_equal_uq/` is edited.

## Question

Tier 1 `trust_the_fill` (29.77 dB) and Tier 2 `pnp_drunet` (30.20 dB) beat the committed
calibrated baselines on 9/9 macro metrics. Those baselines use a simple 1-parameter
calibrated std (EDT distance or Kalman variance). How many of the wins remain when the two
strongest baseline fills get **our own** spatial uncertainty head?

## Methods under test (fixed; no tuning)

| Name | Mean (unchanged) | Std |
|---|---|---|
| `biharmonic_spatial_uq` | `backbone.biharmonic_norm_core(x, mask, clip_obs=True)`, the fill of `biharmonic` / `biharmonic_cal` | Tier-1 head |
| `kalman_rts_fixed_spatial_uq` | `backbone.kalman_rts_fixed_norm(x, mask)[0]` (p00 = 25.0), the fill of `kalman_rts_fixed` | Tier-1 head |

"Tier-1 head", implemented in `equal_uq.py` from read-only imports:

1. Holdout `cal` inside the observed pixels: `method._build_mask_matched_holdout`
   (method.py:168-259), same mask-kind classifier and seed as Tier 1.
2. Uncertainty basis fields `feats_cal` / `feats_full`: exactly Tier 1's, bit for bit
   (`method._compute_unc_features` as called inside Tier 1, obtained through the read-only
   `drunet_fwsp/stage1_bridge.run_stage1_bundle`). No feature is added, removed or recomputed.
3. Fit: `method._fit_unc_weights_and_scale` (method.py:566-664), called unchanged.
4. Std assembly: `s * max(u + c0 * mean(u[mask]), 1e-12)`, 0 on observed pixels
   (method.py:746-750, 773).

The **only** change from Tier 1: the residuals the head is fitted to are
`|x - baseline_fill(x, mask | cal)|` on `cal` (after Tier 1's own clip to the observed range,
method.py:731), instead of Tier 1's ensemble residuals.

Decisions fixed here:
- **Features stay Tier 1's.** They include the spread of Tier 1's physics candidates and a
  signal proxy built from Tier 1's mean. This gives the baselines the full head; it is the
  generous reading of "same head, zero extra features". The other reading (features rebuilt
  from the baseline alone) would need a new `base_std` for biharmonic and would drop two
  features, which is a modification of the head.
- **Fallback.** If `cal.sum() < 40`, Tier 1 has no residuals to fit and uses its fixed
  fallback std (method.py:751-769). The control then returns that same Tier-1 std. The number
  of such images is reported.

## Step 1: one offline pass, 396 local_val cases (0 server calls)

`run_offline_396.py --data-dir <dir>`, run once. Integrity checks; any failure stops the
experiment before the server pass:
1. 396 cases built by `local_val.build_val_cases`.
2. Equal-UQ means bit-identical to the committed baseline functions (max |diff| == 0.0).
3. Head invariance: the head fitted to Tier 1's own residuals reproduces Tier 1's std
   (max |diff| == 0.0) on all 396 cases.
4. Missing-pixel poisoning on all 396 cases: masked pixels NaN vs 0.0 vs +1e6 give identical
   mean and std (max |diff| == 0.0).
5. All outputs finite, std >= 0.
6. The committed ledgers `../logs/server_query_log.json` (SHA-256 `18cce5be...`) and
   `../drunet_fwsp/logs/server_query_log_pnp.json` (`ea4985f6...`) unchanged.

Offline metric values are reported but are **not** a gate. Nothing is changed after seeing them.

## Step 2: one blind server pass (10 calls)

`run_server_once.py --data-dir <dir>`: all 244 predictions (2 methods x 122 images) inferred
and validated with `scoring_client.pack_predictions` first; then exactly one
`scoring_client.check` per (method, modality), `maps_per_group=0`, 1 attempt, no retry. A
failed call is logged and the run stops; it is reported, not repeated. Verbatim responses go to
`logs/server_<ds>_<method>.json`, a 10-row ledger to `logs/server_query_log_equal_uq.json`.

## Step 3: comparison (fixed rule)

- Sources: the 10 new responses; Tier 1 `../logs/server_<ds>_trust_the_fill.json`; Tier 2
  `../drunet_fwsp/logs/server_<ds>_pnp_drunet.json` (5 each, SHA-256 pinned).
- Macro value = mean over the 5 modalities of each response's `overall` value (as in the
  committed README tables). 9 metrics: PSNR, SSIM, NRMSE, NMAE, Pearson, CRPS, CalErr, Cov90, `u_r`.
- Win rule (same as `drunet_fwsp/eval_server_pnp.py`): strictly better at full precision;
  higher PSNR/SSIM/Pearson/`u_r`, lower NRMSE/NMAE/CRPS/CalErr, Cov90 closer to 0.90; exact
  equality is a tie.
- Reported for each of 4 pairings (Tier 1 or Tier 2 vs each equal-UQ baseline) and "vs both":
  k of 9 macro metrics won, and n of 30 `(modality x mask)` CRPS cells won (headline), plus
  30-cell counts for the other 8 metrics.
- Consistency check: mean-only metrics (PSNR, SSIM, NRMSE, NMAE, Pearson) of each equal-UQ
  method should equal the committed `biharmonic_cal` / `kalman_rts_fixed` responses, since the
  means are identical. A difference is disclosed, not re-run.

Whatever comes out is reported as is, including losses.

---

## Erratum (2026-12-17)

Under Rubric v2, all 122-image hidden-truth server passes referenced above are **`development`** (not confirmatory or clean held-out) because the same 122 server images accumulated `130` historical calls; see root `BLIND_LOOKS.md`.
