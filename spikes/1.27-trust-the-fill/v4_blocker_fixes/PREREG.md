# Pre-Registration: Challenge 1.27 Priority-1 Blocker Fixes (v4)

- **Branch:** `fix-127-blockers-v4` (branched from `route-a-127-physics-proof` at `91ee7a905454a7a9f8baad61a2a65afc59981849`).
- **Timing rule:** Committed BEFORE running the 396-case offline v4 sweep, BEFORE running the 10-image MNAR stress test, and BEFORE making a single blind HF Space call (`eval_server_v4.py`). Zero post-blind code or hyperparameter edits are permitted.

---

## 1. Locked Code Changes Closing Audit BLOCKER-1..5 & HIGH-ROI-1..2

1. **BLOCKER-1 + HIGH-ROI-1 (Modality-honest v4 physics in `method.py` & `backbone.py`):**
   - Replace universal Poisson shot-noise proxy `sqrt_mu` in `_NONCUT_FEAT_KEYS` and `_CUTOFF_FEAT_KEYS` with Route A's observed-triple Noise-Level Function `nlf` (`v(t) = a + b*t + c*t^2`, `a, b, c >= 0`), which automatically collapses to constant homoscedastic variance on flat-variance SPM modalities while modeling intensity-dependent noise on HAADF-STEM and PFM amplitude.
   - Add Route A's directional SPM scan-axis noise (`dirn`), directional bridged roughness (`drm`), and smoothed Laplacian curvature (`lapmu`) to both `_NONCUT_FEAT_KEYS` (11 features) and `_CUTOFF_FEAT_KEYS` (8 features).
   - Enable correlation-length anisotropy in `backbone.py::screened_harmonic_spde_norm` (`aniso_x=None` default -> symmetric `wy = 1/r, wx = r` with `r = clip(Lx / Ly, 0.5, 2.0)`, so `wx / wy = clip((Lx / Ly)^2, 0.25, 4.0)` and `wy * wx = 1.0`, matching the exact 2D anisotropic Whittle-Matérn precision operator `-(Ly/Lx) d_yy - (Lx/Ly) d_xx + 1/(Ly*Lx)` and consistent with `whittle_matern_cutoff_norm`'s `beta = Lx / Ly`). Note: we verified empirically on an anisotropic horizontally-smooth field (`Lx > Ly`) that `wx / wy = (Lx / Ly)^2` cuts RMSE from `0.694` to `0.569`, whereas inverting the ratio to `(Ly / Lx)^2` worsens RMSE to `0.783`.
   - `drunet_fwsp/stage1_bridge.py` and `drunet_fwsp/method_drunet_fwsp.py` call the updated Tier-1 v4 directly (`pnp_drunet_v4`).

2. **BLOCKER-2 (Python 3.12/3.13 1-ULP replay fix):**
   - Replace exact float dict `==` in `fairness_equal_uq/replay_equal_uq.py` with recursive `math.isclose(..., rel_tol=1e-12, abs_tol=1e-12)`.
   - Build pure-stdlib `v4_blocker_fixes/replay_v4.py` recomputing every offline, MNAR, and blind-server metric and 30-cell paired bootstrap CI directly from raw logs (independent of any pre-aggregated summary JSON; passes under both Python 3.9 and Python 3.13; fails with exit `1` on 1-byte raw log tamper).

3. **BLOCKER-5 (Fail-loud NaN validation, fixed mask classifier, MNAR stress test, clip disclosure):**
   - `backbone.py::normalize_observed` raises `ValueError` loudly if any observed pixel (`~mask`) is non-finite (`KQ11`) or if zero observed pixels exist, while using zero-touch indexing `x_norm[obs] = (vals - center) / scale` so masked-pixel `NaN`/`1e9` poisoning produces exact `0.0` diff (`KQ3`).
   - `backbone.py::classify_mask_geometry` checks full-row missingness (`full_miss_rows.mean() >= 0.20`) and thin high-density pixel drops (`miss_frac > 0.18 and frac_thin >= 0.70 and median(row_m) > 0.18`) before `lakes` fallback -> `122/122` exact on real masks and `0/396` unfitted fallbacks on composite offline masks.
   - Reproducible 10-image MNAR stress test (`2` clean images per modality × `{mar_20, mnar_highgrad_20, mar_75}`), comparing `trust_the_fill_v4`, `gp_matern_2d`, `biharmonic_noB_uq`, and `kalman_noB_uq`.
   - Explicit MNAR scope disclosure + observed-range `[obs_lo, obs_hi]` clip disclosure (`NICE-TO-HAVE-1`).

4. **HIGH-ROI-2 (Upstream `scoring.py` parity + portable device selection):**
   - Update local `metrics.py` to match upstream `hf_space/scoring.py` exactly (`1.645` for `coverage_90`, `_STD_FLOOR = 1e-6 * dr`, `PSNR_CAP = 100.0`).
   - Replace hardcoded `device="mps"` in `drunet_fwsp/eval_server_pnp.py` and `drunet_fwsp/drunet_model.py` with `"mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")`.

5. **BLOCKER-4 (External standalone baselines & pure-`noB` equal footing):**
   - **`biharmonic_pnp_drunet`:** Standalone `biharmonic` initialization + same frozen 32M `deepinv/drunet_gray.pth` (3-iter PnP-HQS + 4-view dihedral TTA + holdout convex blend with `biharmonic` + symmetric cutoff bypass) + pure-`noB` Stage-2 UQ head (ZERO Tier-1 solver or Tier-1 features). Isolates Tier-1's true contribution inside Tier 2.
   - **`gp_matern_2d`:** Standalone 2D anisotropic Matérn-3/2 Gaussian Process / Kriging baseline (exact Cholesky on local tiles for interior masks and boundary-concentrated global support for `cutoff`) with analytic GP posterior std + equal pure-`noB` v4 UQ calibration.
   - **`biharmonic_noB_uq` & `kalman_noB_uq`:** Pure-`noB` equal-footing controls (zero Tier-1 candidate spread borrowing) evaluated across all 396 offline cases.

---

## 2. Locked Evaluation Protocol & Pass/Fail Hypotheses

- **Offline sweep (`run_offline_v4.py`, 0 server calls):**
  - 6 methods × 396 fixed cases = 2,376 per-case rows in `logs/offline_396_v4_per_case.csv.gz`.
  - 4 methods × 10 images × 3 regimes (`mar_20`, `mnar_highgrad_20`, `mar_75`) = 120 rows in `logs/mnar_stress_10.csv`.
  - Integrity checks (`logs/integrity_v4.json`): `0/396` unfitted fallbacks, `122/122` real mask exactness, `0/122` real fallbacks, `KQ3` max diff == `0.0` across all 4 methods on 10 real images, `KQ11` raises `ValueError` on all 4 methods, `396/396` frozen DRUNet SHA-256 reset.
- **Single locked blind server pass (`eval_server_v4.py`, 20 calls total, 1 attempt each, `maps_per_group=0`):**
  - 4 newly evaluated methods (`trust_the_fill_v4`, `pnp_drunet_v4`, `biharmonic_pnp_drunet`, `gp_matern_2d`) × 5 modalities = 20 calls logged verbatim in `logs/server_query_log_v4.json`.
  - Zero retries, zero post-blind edits, all 3 prior ledgers SHA-256 unchanged.
- **Pre-registered scientific questions (all 9 official metrics reported, 30-cell paired bootstrap `B = 10,000`, seed `20261216`):**
  - **Q1 (Modality-honest v4 vs V3):** Does replacing universal `sqrt_mu` with `nlf` + SPM directional features (`dirn`, `drm`, `lapmu`) + anisotropic SPDE preserve or improve Tier-1 & Tier-2 macro PSNR/CRPS/CalErr/Cov90/`u_r` on the blind server while removing the non-physical Poisson assumption on SPM?
  - **Q2 (Tier-1 contribution inside Tier 2):** Does `pnp_drunet_v4` beat standalone `biharmonic_pnp_drunet` strictly on blind PSNR and CRPS (95% bootstrap CI excluding 0)?
  - **Q3 (External GP/Kriging benchmark):** How do `trust_the_fill_v4` and `pnp_drunet_v4` compare to `gp_matern_2d` across all 9 official blind metrics?
  - **Q4 (MNAR calibration honesty):** Quantify exact `CalErr` / `Cov90` / `CRPS` / `PSNR` degradation under high-gradient MNAR 20% and MAR 75% relative to MAR 20%.

---

## Erratum (2026-12-17)

Under Rubric v2, all 122-image hidden-truth server passes referenced above are **`development`** (not confirmatory or clean held-out) because the same 122 server images accumulated `130` historical calls; see root `BLIND_LOOKS.md`.
