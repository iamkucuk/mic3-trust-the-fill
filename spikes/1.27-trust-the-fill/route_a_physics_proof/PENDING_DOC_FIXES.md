# Pending Documentation Fixes (Deferred Until Tier-2 SHIP)

Audit conducted read-only against commit `924aaa3`. Per the packaging freeze rule, **none** of the protected files below were edited on branch `route-a-127-physics-proof`. Apply these exact diffs only at Tier-2 SHIP.

---

## 1. `spikes/1.27-trust-the-fill/RESULTS.md` Line 12 (Stale `"9/9"` Claim & `"fair holdout-calibrated"` Label)

**Finding:** `RESULTS.md` lines 5–8 add a manual caveat explaining `8 of 9` (`u_r` is a statistical tie) and `7 of 9` against equal-footing baselines, **but line 12 inside `<!-- BEGIN:HEADLINE_PROSE -->` still claims `wins **9/9 official macro metrics**` and labels the 1-parameter scale-calibrated baselines `fair holdout-calibrated`.**

**Coupling note:** Line 12 is generated and verified verbatim by `spikes/1.27-trust-the-fill/replay.py::render_headline_prose` (lines 245–294). Editing `RESULTS.md` line 12 alone will cause `replay.py --replay` to fail unless `replay.py` is updated in tandem and `python3 spikes/1.27-trust-the-fill/replay.py --write-tables` is run.

### Exact diff needed in `spikes/1.27-trust-the-fill/replay.py` (lines 276–283)

```diff
--- a/spikes/1.27-trust-the-fill/replay.py
+++ b/spikes/1.27-trust-the-fill/replay.py
@@ -274,8 +274,9 @@ def render_headline_prose(
     off_v3_ur = float(v2v3_sum["methods"]["trust_the_fill_v3"]["macro"]["unc_err_corr"])
     off_wins = int(v2v3_sum["v2_to_v3_summary"]["v3_modality_ur_wins_vs_baselines"])
     return (
-        f"`trust_the_fill` (V3) wins **{macro_wins}/9 official macro metrics** over all 5 committed baselines "
-        f"(3 legacy + 2 fair holdout-calibrated: `biharmonic_cal` and `kalman_rts_fixed`): "
+        f"`trust_the_fill` (V3) leads **{macro_wins}/9 official macro metrics numerically** "
+        f"(**8/9 strictly**; `u_r` is a statistical tie at `{ur_margin:+.4f}`) over all 5 committed baselines "
+        f"(3 legacy + 2 scale-calibrated: `biharmonic_cal` and `kalman_rts_fixed`; **7/9** under equal-footing UQ): "
         f"PSNR `{ttf['psnr']:.2f} dB` (`+{ttf['psnr'] - kfix['psnr']:.2f} dB` vs `kalman_rts_fixed`), "
```

### Resulting diff in `spikes/1.27-trust-the-fill/RESULTS.md` (line 12)

```diff
--- a/spikes/1.27-trust-the-fill/RESULTS.md
+++ b/spikes/1.27-trust-the-fill/RESULTS.md
@@ -9,7 +9,7 @@
 **Tier 1 Headline Verdict (Official Blind Hidden-Truth Server, 122 Real Images Across 5 Modalities × 6 Masks; generated from `logs/` by `replay.py`, so its call counts cover the Tier-1 ledger only):**
 <!-- BEGIN:HEADLINE_PROSE -->
-`trust_the_fill` (V3) wins **9/9 official macro metrics** over all 5 committed baselines (3 legacy + 2 fair holdout-calibrated: `biharmonic_cal` and `kalman_rts_fixed`): PSNR `29.77 dB` (`+1.18 dB` vs `kalman_rts_fixed`), SSIM `0.7128`, NRMSE `0.0541`, NMAE `0.0410`, Pearson `0.7843`, CRPS `0.0298` (`-14.7%` vs `kalman_rts_fixed`), CalErr `0.0403`, Cov90 `0.9011`, and macro `u_r` `0.2925` (vs `kalman_rts_fixed` `0.2497`, `kalman_rts_guarded` `0.2896`, thin margin `+0.0029`). By modality: **5/5 on PSNR, NRMSE, NMAE, Pearson, CRPS, and Cov90**, **4/5 on CalErr**, **3/5 on SSIM**, and **2/5 strictly on `u_r`** (`4/5` vs `kalman_rts_fixed`, `3/5` vs `kalman_rts_guarded`). By `(modality × mask)` cell: **30/30 strict CRPS wins vs `kalman_rts_fixed` and `kalman_rts_guarded`** (`28/30` vs all 5 baselines; `biharmonic_cal` edges `afm_height/lakes` and `topography/lakes` by `<= 0.0005`). V3 is our **2nd blind method pass per dataset**, designed offline after V2 (`logs/v2/`, `0/5` modality `u_r` wins); `logs/local_val_v2_vs_v3.json` reproduces the `396`-case offline comparison at HEAD (`u_r` `0.2557 -> 0.2902`, `4/5` wins; zero server tuning). The ledger (`logs/server_query_log.json`) records **35 calls** (`25` baseline + `10` milestone = `5` archived V2 + `5` final V3; `maps_per_group=0`, zero pre-trained weights, deterministic pure CPU), following an earlier **35-call pre-milestone zero-shot triage sweep** (**70** total historical project calls).
+`trust_the_fill` (V3) leads **9/9 official macro metrics numerically** (**8/9 strictly**; `u_r` is a statistical tie at `+0.0029`) over all 5 committed baselines (3 legacy + 2 scale-calibrated: `biharmonic_cal` and `kalman_rts_fixed`; **7/9** under equal-footing UQ): PSNR `29.77 dB` (`+1.18 dB` vs `kalman_rts_fixed`), SSIM `0.7128`, NRMSE `0.0541`, NMAE `0.0410`, Pearson `0.7843`, CRPS `0.0298` (`-14.7%` vs `kalman_rts_fixed`), CalErr `0.0403`, Cov90 `0.9011`, and macro `u_r` `0.2925` (vs `kalman_rts_fixed` `0.2497`, `kalman_rts_guarded` `0.2896`, thin margin `+0.0029`). By modality: **5/5 on PSNR, NRMSE, NMAE, Pearson, CRPS, and Cov90**, **4/5 on CalErr**, **3/5 on SSIM**, and **2/5 strictly on `u_r`** (`4/5` vs `kalman_rts_fixed`, `3/5` vs `kalman_rts_guarded`). By `(modality × mask)` cell: **30/30 strict CRPS wins vs `kalman_rts_fixed` and `kalman_rts_guarded`** (`28/30` vs all 5 baselines; `biharmonic_cal` edges `afm_height/lakes` and `topography/lakes` by `<= 0.0005`). V3 is our **2nd blind method pass per dataset**, designed offline after V2 (`logs/v2/`, `0/5` modality `u_r` wins); `logs/local_val_v2_vs_v3.json` reproduces the `396`-case offline comparison at HEAD (`u_r` `0.2557 -> 0.2902`, `4/5` wins; zero server tuning). The ledger (`logs/server_query_log.json`) records **35 calls** (`25` baseline + `10` milestone = `5` archived V2 + `5` final V3; `maps_per_group=0`, zero pre-trained weights, deterministic pure CPU), following an earlier **35-call pre-milestone zero-shot triage sweep** (**70** total historical project calls).
 <!-- END:HEADLINE_PROSE -->
```

---

## 2. Modality-Inaccurate `"shot noise"` Phrasing (`RESULTS.md` Lines 54–55, `README.md` Line 71, `SUMMARY_2PAGE.md` Line 16)

**Finding:** `sqrt_mu = sqrt(max(mu - p2_obs, 0) + 0.05)` is described without modality qualification as a `"signal-dependent Poisson shot-noise proxy"` / `"shot noise"` feature. On the 122 real masked micrographs (`route_a_physics_proof/logs/raw_122_physics.csv`), Poisson counting physics applies only to HAADF-STEM (`19/122` images, bright/dark 8-bin noise variance ratio `1.22x`). On the `103/122` scanning-probe images, bright/dark noise variance is flat or decreasing on `afm_height` (`1.05x`), `kpfm` (`1.00x`), and `topography` (`0.85x`), and strongly multiplicative (`5.78x`) on `pfm_amplitude`. Offline ablation across all 396 fixed cases (`route_a_physics_proof/RESULTS.md`, Proof 4) confirms removing `sqrt_mu` changes macro CRPS by `+0.00003` (`< 0.1%`) and `u_r` by `-0.0025`.

### Exact diff needed in `spikes/1.27-trust-the-fill/RESULTS.md` (lines 54–55)

```diff
--- a/spikes/1.27-trust-the-fill/RESULTS.md
+++ b/spikes/1.27-trust-the-fill/RESULTS.md
@@ -51,8 +51,8 @@
     - **Non-cutoff masks (`blobs`, `lakes`, `random_lines`, `dropped_pixels`, `scan_lines`):** Combines `biharmonic` (2nd-order C² thin-plate spline, optimal on smooth high-SNR AFM/topography), `screened_harmonic_spde` (`(-Δ + κ²)u = 0` with SNR-scaled observation fidelity `~ 1/sig_n^2`, corresponding to a Gaussian Markov random field conditional mean), `kalman_rts_fixed`, and `lockin_spde` (when periodic).
     - **Cutoff mask (`cutoff`):** Anisotropic Poisson-kernel / 2D Whittle-Matérn SPDE half-plane continuation in horizontal Fourier space `k_x` (`atten(dy, kx) = exp(-dy * sqrt(kappa^2 + beta^2 * kx^2))`) across 3 correlation-length scales (`0.60×`, `1.0×`, `1.65×` empirical `L_y`) paired with a heuristic spectral variance model (fraction of horizontal PSD explained + boundary roughness + column variance scaling), plus `lockin_wm` when periodic. Eliminates biharmonic's runaway overshoot and beats `kalman_rts_guarded`'s un-damped hold by **`+0.5` to `+3.3 dB`** across the 5 modalities (`afm_height +0.48`, `pfm_amplitude +2.01`, `kpfm +2.50`, `stem +3.28`, `topography +3.34 dB`).
     - **Self-Supervised Observed-Pixel Holdout (`cal` strictly inside `~mask`) & Physics Spatial Uncertainty Field:** Punches a deterministic mask-matched holdout strictly inside observed pixels, fits MSE-relative ridge convex simplex weights across the physics candidates, and combines strictly observable, modality-blind spatial uncertainty fields via ridge-regularized nonnegative least squares (NNLS):
-      - *Non-cutoff masks (8 features):* heuristic RTS/GPA std (`ana`), inter-predictor spread (`std(cands)` and `|mu_bih - mu_spde|`), single-LU 2D screened-Poisson geometric exit time `sqrt(T)` (`(-Δ + κ²) T = 1` on `mask`, `0` on `~mask`) and heteroscedastic diffusion variance `sqrt(V)` (`(-Δ + κ²) V = g1_obs²`), observed-pixel local gradient `g1_s2 * sqrt(T)`, signal-dependent Poisson shot-noise proxy `sqrt(max(mu - p2_obs, 0))`, and local observed high-pass texture energy `hp_s6`.
-      - *Cutoff mask (5 features):* pure 1D Whittle-Matérn vertical saturation `sqrt(1 - exp(-2*dy/L_y))`, heuristic spectral/GPA std (`ana`), boundary-band observed roughness, cutoff decay-variant spread, and shot-noise proxy.
+      - *Non-cutoff masks (8 features):* heuristic RTS/GPA std (`ana`), inter-predictor spread (`std(cands)` and `|mu_bih - mu_spde|`), single-LU 2D screened-Poisson geometric exit time `sqrt(T)` (`(-Δ + κ²) T = 1` on `mask`, `0` on `~mask`) and heteroscedastic diffusion variance `sqrt(V)` (`(-Δ + κ²) V = g1_obs²`), observed-pixel local gradient `g1_s2 * sqrt(T)`, signal-amplitude noise proxy `sqrt(max(mu - p2_obs, 0))` (models Poisson shot noise on HAADF-STEM and empirical amplitude-coupled variance on PFM; near-inert on AFM height, topography, and KPFM — see `route_a_physics_proof/RESULTS.md`), and local observed high-pass texture energy `hp_s6`.
+      - *Cutoff mask (5 features):* pure 1D Whittle-Matérn vertical saturation `sqrt(1 - exp(-2*dy/L_y))`, heuristic spectral/GPA std (`ana`), boundary-band observed roughness, cutoff decay-variant spread, and signal-amplitude noise proxy.
```

### Exact diff needed in `spikes/1.27-trust-the-fill/README.md` (lines 38 and 71)

```diff
--- a/spikes/1.27-trust-the-fill/README.md
+++ b/spikes/1.27-trust-the-fill/README.md
@@ -35,7 +35,7 @@
 - **Result:** Tier 1 wins **7 of 9 macro metrics and 28 of 30 CRPS cells** against both equal-footing baselines; Tier 2 wins **7 of 9 and 29 of 30**. The 5 accuracy metrics are unchanged because the baselines keep their own fill.
 - **Lost:** `u_r` against both (`0.3797` biharmonic, `0.3423` Kalman vs Tier 1 `0.2925`, Tier 2 `0.2941`), and CalErr against Kalman (`0.0373` vs `0.0403` / `0.0393`).
 - **Narrow:** the Cov90 win (Tier 1 `0.0011` from 0.90 vs `0.0024` and `0.0032`); Tier 1 wins only 13 to 14 of 30 Cov90 cells.
-- **Meaning:** the CRPS lead comes mostly from the better fill; the earlier `u_r` and CalErr leads came from the uncertainty head. A possible reason, not tested: baseline errors are larger and grow more regularly with distance from observed pixels, which the head's geometric features predict, while our more accurate fills leave smaller, less regular errors.
+- **Meaning:** the CRPS lead comes mostly from the better fill; the earlier `u_r` and CalErr leads came from the uncertainty head. Verified offline (`route_a_physics_proof/RESULTS.md`, 396 fixed cases): 54.6% (biharmonic) and 63.5% (Kalman) of the baselines' `u_r` lead comes from 3 features borrowed from Tier 1's candidate fills, and the remaining gap is structural residual whitening; blind CalErr vs Kalman-UQ is a 30-cell paired bootstrap tie (Tier 1 `+0.0030`, 95% CI `[-0.0016, +0.0079]`, 12/18; Tier 2 `+0.0020`, `[-0.0030, +0.0072]`, 15/15).
 - **Disclosure:** the head's feature fields are Tier 1's own (including the spread of Tier 1's physics candidates); only the residuals it is fitted to come from the baseline fill. This favours the baselines.
```

```diff
--- a/spikes/1.27-trust-the-fill/README.md
+++ b/spikes/1.27-trust-the-fill/README.md
@@ -68,7 +68,7 @@
 1. **Scale-Invariant Affine Normalization:** Standardizes strictly observed pixels so picometer-scale `pfm_amplitude` (`1.37e-10` range) never clips, mapping `(mean, std)` back to native SI units.
 2. **Intersection-Safe 2D Kalman-RTS + Multi-Modal Physics Ensemble:** Fixes diffuse `p00 = 1e12` cancellation (`p00 = 25.0`) and `random_lines` intersection collapse; blends `biharmonic`, `screened_harmonic_spde`, `kalman_rts_fixed`, and 2D Whittle-Matérn SPDE half-plane continuation on `cutoff` (`+0.48` to `+3.34 dB` over `kalman_rts_guarded`).
 3. **Bragg-Gated 2D GPA Lock-In Lattice Extrapolation:** Fires on `16/19` real STEM scans (`16/16` crystalline, `0/3` amorphous) and `0/103` SPM scans (`100%` precision), adding `+0.18 dB` PSNR and `+0.0210` SSIM on 57 offline STEM cases.
-4. **Self-Supervised Physics Spatial UQ:** Combines single-LU screened-Poisson exit time `sqrt(T)`, heteroscedastic diffusion variance `sqrt(V)`, inter-predictor spread, local gradient, shot-noise proxy, and 2-fold out-of-fold affine calibration strictly inside observed pixels (`~mask`).
+4. **Self-Supervised Physics Spatial UQ:** Combines single-LU screened-Poisson exit time `sqrt(T)`, heteroscedastic diffusion variance `sqrt(V)`, inter-predictor spread, local gradient, signal-amplitude noise proxy (shot noise on STEM, amplitude-coupled variance on PFM, near-inert on AFM/topography/KPFM), and 2-fold out-of-fold affine calibration strictly inside observed pixels (`~mask`).
```

### Exact diff needed in `spikes/1.27-trust-the-fill/submission_pack/SUMMARY_2PAGE.md` (lines 16 and 34)

```diff
--- a/spikes/1.27-trust-the-fill/submission_pack/SUMMARY_2PAGE.md
+++ b/spikes/1.27-trust-the-fill/submission_pack/SUMMARY_2PAGE.md
@@ -13,7 +13,7 @@
 1. **Scale-Invariant Normalization:** Observed pixels are standardized; `(mean, std)` maps back to native SI units.
 2. **Physics Ensemble & Cutoff Continuation:** A mask-only classifier routes each image; its thresholds (and Bragg `p2 > 35.0`) were set on the 122 masked inputs and manifest labels (no ground truth), so its `122/122` match is not independent. Interior masks blend `biharmonic` splines, a screened-harmonic SPDE mean, and a 2D Kalman-RTS smoother that we stabilized (`p00 = 25.0`, intersection-safe), following **Reddy & Kalinin (2026)**. On `cutoff`, 2D Whittle-Matérn half-plane continuation beats `kalman_rts_guarded` by `+0.48` to `+3.34 dB`.
 3. **Bragg-Gated 2D GPA Lock-In:** A Bragg detector fires on `16/16` crystalline STEM scans, `0/3` amorphous ones and `0/103` SPM scans, then extrapolates the lattice with phase-coherence damping and phase-diffusion variance.
-4. **Screened-Poisson & Diffusion Spatial UQ:** On a holdout inside observed pixels, ridge-NNLS fits a std field from exit time, diffusion variance, ensemble spread, gradient, shot noise and texture; two-fold cross-fitting calibrates its scale (`u_r`: Pearson correlation of `std` with `|error|`).
+4. **Screened-Poisson & Diffusion Spatial UQ:** On a holdout inside observed pixels, ridge-NNLS fits a std field from exit time, diffusion variance, ensemble spread, gradient, a signal-amplitude noise proxy (shot noise on STEM; amplitude-coupled on PFM; near-inert on AFM/topography/KPFM) and texture; two-fold cross-fitting calibrates its scale (`u_r`: Pearson correlation of `std` with `|error|`).
```

```diff
--- a/spikes/1.27-trust-the-fill/submission_pack/SUMMARY_2PAGE.md
+++ b/spikes/1.27-trust-the-fill/submission_pack/SUMMARY_2PAGE.md
@@ -31,7 +31,7 @@
 | **Tier 1 `trust_the_fill`** | **`29.77`** | **`0.7128`** | **`0.0541`** | **`0.0410`** | **`0.7843`** | **`0.0298`** | `0.0403` | **`0.9011`** | `0.2925` |
 | **Tier 2 `pnp_drunet`** | **`30.20`** | **`0.7170`** | **`0.0530`** | **`0.0402`** | **`0.7878`** | **`0.0292`** | `0.0393` | **`0.9014`** | `0.2941` |
 
-**Equal footing (pre-registered, 10 blind calls):** the "+ our UQ head" rows keep their own fill but get our unchanged Tier-1 uncertainty head and its feature fields (favouring them). Tier 1 wins **7 of 9 macro metrics and 28 of 30 CRPS cells** against both; Tier 2 **7 of 9 and 29 of 30**. Both lose `u_r`, and CalErr to Kalman; the Cov90 win is narrow. The CRPS lead comes from the fill; the old `u_r` lead came from the head. Untested hypothesis: larger baseline errors grow regularly with gap distance, which the head's geometric features predict.
+**Equal footing (pre-registered, 10 blind calls):** the "+ our UQ head" rows keep their own fill but get our unchanged Tier-1 uncertainty head and its feature fields (favouring them). Tier 1 wins **7 of 9 macro metrics and 28 of 30 CRPS cells** against both; Tier 2 **7 of 9 and 29 of 30**. Both lose `u_r`; blind CalErr vs Kalman is a 30-cell statistical tie (Tier 1 `+0.0030`, 95% CI `[-0.0016, +0.0079]`; Tier 2 `+0.0020`, `[-0.0030, +0.0072]`, 15/15); the Cov90 win is narrow. Offline proof (`route_a_physics_proof/RESULTS.md`, 396 fixed cases): 54.6% (biharmonic) and 63.5% (Kalman) of the baselines' `u_r` lead comes from 3 features borrowed from Tier 1's candidate fills, and the rest is structural residual whitening.
```

---

## 3. Verification Note

- `spikes/1.27-trust-the-fill/submission_pack/VIDEO_SCRIPT_120S.md` was checked: it contains **0** stale `"9/9"` claims (line 36 already says `"eight of nine macro metrics ... with uncertainty correlation a statistical tie ... still lose seven of nine metrics"`) and **0** `"shot noise"` mentions. No edit needed.

---

## Erratum (2026-12-17)

Historical diff archive from commit `924aaa3` (superseded by v4 and `better_method`). Under Rubric v2, all 122-image server passes quoted above are **`development`** (not confirmatory or clean held-out) because the same 122 server images accumulated `130` historical calls; see root `BLIND_LOOKS.md`.
