# Results: Challenge 1.27 Gate-2 Blocker Fixes (v4, v4.1, and v4.2)

Open BLOCKERs disclosed as limits: **E-6** (equal-wrapper `gp_mlfit_pnp_drunet` with analytic GP `ana_own` is now server-scored at frozen `ca68fc5` in `../better_method/RESULTS.md`; pure-`noB` Tier-1 equal-UQ controls remain offline-only) and **E-7** (Bragg `p2 > 35.0` and mask-classifier thresholds set transductively on the 122 masked inputs/manifests; `95` logged across 5 ledgers + `35` unlogged = `130` cumulative server calls and per-cell feedback selection for `side-127-better-method` mean server margins are optimistic by an unknown amount and not a clean held-out estimate; see `../../../BLIND_LOOKS.md`).

- **Pre-registrations (all committed BEFORE runs; frozen solvers untouched since `2da3ef1`):**
  - **v4** (`2da3ef1d63a1cf8c7634e7f8dbb1590a62997c5b`): [PREREG.md](PREREG.md), empirical signal-dependent variance feature + SPM scan-axis anisotropy in `method.py` / `backbone.py`, initial `baselines_v4.py`, `run_offline_v4.py`, `eval_server_v4.py`.
  - **v4.1** (`13b7d0ee410fb96bab6801ce39ae8b14a9b1e26d`): [PREREG_V4_1.md](PREREG_V4_1.md), bug-fixed rule-of-thumb `gp_matern_2d` (`sig_n >= 1e-4`, `16×16` uniform tiles), `drunet_fwsp/requirements-tier2.txt`.
  - **v4.2** (`0b659e3a004499622861cbf86e63127b5c694d30`): [PREREG_V4_2.md](PREREG_V4_2.md), marginal-likelihood `gp_matern_2d_mlfit` (Kelley et al. 2020 `arXiv:2004.11817`; Ziatdinov et al. 2020 `10.1038/s41524-020-0289-6`), cutoff-parity `biharmonic_pnp_drunet_eqcut`, exact 122-image `== bound` Tier-1 + Tier-2 clip audit, 122-image single-threaded CPU timing, 396-case `constant_floor` + edge/interior Cov90 + 81-image clustered bootstrap, KQ9 doubled-noise sweep, and `requirements-lock.txt`. **Zero edits** to `method.py`, `backbone.py`, `stem_lockin.py`, or `drunet_fwsp/method_drunet_fwsp.py`, and **zero** new server calls for our own methods.
- **Development HF Space ledger (`logs/server_query_log_v4.json`; development / second look):** Exactly **35 calls** (`20` v4 + `5` v4.1 bug-fixed GP + `5` v4.2 `gp_matern_2d_mlfit` + `5` v4.2 `biharmonic_pnp_drunet_eqcut`, `1` attempt each, `maps_per_group = 0`, `122` real images per pass; all 3 prior ledgers SHA-256 unchanged; including the 5th ledger in `better_method/logs/server_query_log_better.json`, 5-ledger total = `35 + 5 + 10 + 35 + 10 = 95` logged calls + `35` untracked pre-milestone triage = `130` total historical calls).
- **Reproducibility:** Pure-stdlib `replay_v4.py --replay` (Python 3.9+ and 3.13+, `-O`-safe, zero third-party packages, zero network, `20.0–20.2 s` over 3 runs on an Apple M2 Max laptop CPU with `/usr/bin/python3` 3.9.6) recomputes every table, 30-cell server CI, 25 non-cutoff vs 5 cutoff split, and 81-image source-clustered offline CI directly from raw CSVs and verbatim server JSONs, AND verifies every headline number and word count inside `README.md`, `spikes/1.27-trust-the-fill/README.md`, `submission_pack/SUMMARY_2PAGE.md`, and `submission_pack/VIDEO_SCRIPT_120S.md`.

---

## Executive Summary (Closing Gemini E-1..E-4 & Claude F-1..F-13)

1. **Tier 1 v4 (`trust_the_fill_v4`, pure CPU, 0 neural weights) & empirical variance feature scope (E-3, F-7, F-10):**
   - Historical development-server `u_r` progression across our 3 scored Tier-1 versions (PSNR unchanged at `29.76–29.77 dB`): `V2 0.2677 -> V3 0.2925 -> V4 0.3080` (`+0.0155 [+0.0068, +0.0253]`, `20/0/10` cells vs V3).
   - Per-modality development-server `u_r` for `trust_the_fill_v4` (`0.3080` macro): **`afm_height` `0.439`, `pfm_amplitude` `0.373`, `topography` `0.413`, `kpfm` `0.249`, `stem` `0.067`** (STEM interior `u_r` is near-flat).
   - **Empirical signal-dependent variance feature (`fit_nlf`, `v(t) = a + b*t + c*t^2`, `a,b,c >= 0`):** Not a physical noise model for plane-levelled SPM channels. Across all 122 real images (`integrity_v4.json` `fit_nlf_audit_122`), it collapses to constant variance (`b=c=0`) on `8/21` `afm_height` (`median p95/p5 sigma = 1.072`, max `4.204` from surface curvature), `32/51` `topography`, `5/10` `kpfm`, `0/21` `pfm_amplitude` (zero noise floor `a=0` on `10/21` PFM and `2/51` topography images), and `0/19` `stem`.
   - **Physical-unit example (`spatial_uq_cases_v4.json`):** On near-median self-masked `afm_height_0008__cutoff` (`18.30 nm` scan range), Tier 1 v4 achieves `1.15 nm` RMSE (`0.88 nm` MAE), with row-mean predicted std growing from `0.74 nm` (row 1) to `1.08 nm` (row 77).
2. **Airtight external baselines: ML-fit GP (`gp_matern_2d_mlfit`, F-2, F-8) & cutoff-parity DRUNet (`biharmonic_pnp_drunet_eqcut`, E-1, F-9):**
   - **Marginal-likelihood GP (`gp_matern_2d_mlfit`; Kelley et al. 2020 `arXiv:2004.11817`; Ziatdinov et al. 2020 `10.1038/s41524-020-0289-6`):** Fitting `(Ly, Lx, sig_n)` per image lifts server GP PSNR by `+0.607 dB` (`29.45 -> 30.06 dB`, `25/0/5`, CRPS `0.0302`, CalErr `0.0370`, `u_r 0.3128`) at `2.82 s/image` single-threaded CPU (`~2.9x` slower than Tier 1 v4's `0.96 s/image` mean).
     * **Tier 1 `trust_the_fill_v4` vs `gp_matern_2d_mlfit` (development-server 30 cells):** **ties** on PSNR (`-0.300 dB [-0.699, +0.052]`, `16/0/14`), CRPS (`-0.00038 [-0.00112, +0.00025]`, `16/0/14`), CalErr (`+0.0017`, `16/0/14`), and `u_r` (`-0.0048`, `11/0/19`); **wins significantly** on **SSIM** (`+0.0065 [+0.0001, +0.0135]`, `18/0/12`) and on **5/5 cutoff cells** (`+0.452 dB [+0.102, +0.808]`, `-0.00172` CRPS), while running `~2.9x` faster on CPU. Offline clustered by `n=81` source images, Tier 1 v4 trails on PSNR (`-0.172 [-0.322, -0.028]`, `34/81`) and ties CRPS (`+0.00009`, `44/81`) and `u_r` (`-0.0096`, `30/81`).
     * **Tier 2 `pnp_drunet_v4` vs `gp_matern_2d_mlfit` (development-server 30 cells):** **ties** on PSNR (`+0.135 dB [-0.205, +0.420]`, `22/0/8`), CalErr (`+0.0027`, `12/0/18`), and `u_r` (`-0.0124 [-0.0255, +0.0023]`, `9/0/21`); **wins significantly** on **CRPS** (`-0.00098 [-0.00171, -0.00037]`, `23/0/7`), **SSIM** (`+0.0108 [+0.0043, +0.0181]`, `23/0/7`), and **NRMSE** (`-0.0022 [-0.0037, -0.0010]`, `24/0/6`).
   - **Cutoff-parity standalone neural baseline (`biharmonic_pnp_drunet_eqcut`, frozen 32M DRUNet + ML-fit GP on cutoff, 0 Tier-1):** Eliminates the strawman biharmonic cutoff (`28.89 -> 29.78 dB`, CRPS `0.0423 -> 0.0300`). `pnp_drunet_v4` still **beats it significantly across all 30 cells** (`+0.408 dB [+0.088, +0.852]`, `26/0/4`; CRPS `-0.00081 [-0.00146, -0.00031]`, `28/0/2`) — AND across **BOTH** regimes separately: **`+0.400 dB [+0.024, +0.914]` (`21/0/4`) / `-0.00063` CRPS (`23/0/2`) on the 25 non-cutoff cells** where DRUNet runs, and **`+0.452 dB [+0.102, +0.808]` (`5/0/0`) / `-0.00172` CRPS (`5/0/0`) on the 5 cutoff cells**. Pure-CPU `trust_the_fill_v4` ties `biharmonic_pnp_drunet_eqcut` (`-0.026 dB`, `13/0/17`; CRPS `-0.00021`, `14/0/16`) with zero neural weights; against the older biharmonic-cutoff `biharmonic_pnp_drunet`, Tier 1 v4's `+0.864 dB` / `-29.6%` CRPS macro edge comes from cutoff (`13/0/17` PSNR, `14/0/16` CRPS cells).
3. **Exact 122-image `== bound` clip audit (`integrity_v4.json`, closing F-3 & E-2):** Across all `122` real images (`1,655,409` missing pixels):
   - Tier-1 `bih_skimage_internal_clip_px` (`rec_z == 0` or `== 1` inside `skimage.restoration.inpaint_biharmonic`): **`304 / 1,655,409` (`0.0184%`)** (`151` `afm_height`, `3` `pfm_amplitude`, `148` `topography`, `2` `kpfm`, `0` `stem`).
   - Tier-1 `kalman_at_bound_px` (`== obs_lo` or `== obs_hi`): **`6 / 1,655,409`** (`5` `afm_height`, `1` `pfm_amplitude`, `0` others).
   - Tier-1 `tier1_final_at_bound_px` (final predictions exactly at observed min/max): **`9 / 1,655,409`** (`3` `afm_height`, `6` `topography`).
   - Tier-2 `pnp_drunet_v4` `[0, 1]` and final-bound hits: **`12` after PnP clip (`pnp_01`), `13` after TTA clip (`out_01`), `10` in final output** (`2` `afm_height`, `8` `topography`).
4. **Full 122-image single-threaded CPU timing (`cpu_timing_122`, closing F-13 & E-4):** Measured across all 122 real images (`OMP_NUM_THREADS=1`, single pass): **`median = 0.74 s/image`, `mean = 0.96 s/image`, `max = 3.52 s` (`117.7 s` total)** — per-modality means: `afm_height 0.65 s`, `pfm_amplitude 0.65 s`, `topography 0.65 s`, `kpfm 0.66 s`, `stem 2.66 s` (`median 3.11 s` on lattice images). Single-threaded `gp_matern_2d_mlfit` (15 images, 3/modality): `median 2.64 s`, `mean 2.82 s`, `max 4.32 s`.
5. **Honest calibration, `u_r`, edge/interior, MNAR & KQ9 limits (F-5, F-6, E-5):**
   - **Zero-skill constant floor (`Table 3`):** Constant observed-median fill + observed-std achieves `CalErr 0.0500` and `Cov90 0.8983` offline (`PSNR 18.58 dB`, `CRPS 0.0706`, `u_r 0.0000`), confirming marginal coverage alone without accuracy/CRPS/`u_r` is trivial.
   - **Source-image-clustered `u_r` (`Table 4`, `n=81`):** Under pure-`noB` equal footing clustered by unique source image (`n=81`), `trust_the_fill_v4` **trails `kalman_noB_uq` on `u_r` by `-0.0342 [-0.0544, -0.0151]` (`25/81`)** and `biharmonic_noB_uq` by `-0.0439 [-0.0703, -0.0152]` (`18/81`), while winning PSNR (`+1.711 dB`, `77/81`), CRPS (`-0.0100`, `76/81`), and CalErr (`-0.0095`, `61/81`).
   - **Edge vs interior Cov90 (`Table 5`, 396 offline cases):** The 90% interval is slightly conservative near mask boundaries (`<= 2 px`: `0.9408` on `lakes`, `0.9689` on `cutoff`) and **under-covers deep inside lost patches** (`> 2 px`: `0.8375` on `lakes`, `0.8435` on `scan_lines`, `0.8678` on `blobs`).
   - **MNAR & KQ9 doubled noise (`Tables 6–7`):** High-gradient MNAR breaks all self-supervised MAR holdouts (`Cov90 0.587–0.623`, `CalErr 0.269–0.302`). At `2x` added noise (`KQ9`), all 4 methods over-cover (`Cov90 0.974–0.981`, `CalErr 0.1065–0.1182`), and `gp_matern_2d_mlfit` slightly edges `trust_the_fill_v4` (`33.75 vs 33.34 dB`, `0.0188 vs 0.0193` CRPS) due to its explicit observation nugget.
   - **Integrity (`integrity_v4.json`):** `0/396` calibrated offline fallbacks, `122/122` real mask exact, `KQ3` `0.0` exact on `5/6` methods (and `0.0` on `0_vs_nan` & `0_vs_1e9` mean / `<= 3e-9` rel 1-ULP on reverse for L-BFGS-B `gp_matern_2d_mlfit`), `KQ11` raises `ValueError` on `6/6` methods.
6. **External OOD coverage & transfer limits (side study 1.27-B, `logs/ood_127b_per_case.csv`, `logs/ood_127b_split.json`, `Table 8`) & open baseline/design limits (E-6, E-7):**
   - **External disjoint split:** `34` external scans (`3` 512×512 DTMicroscope STM + `31` 200×300/256×256 EPFL SICM; `15/32` public DTMicroscope AFM/PFM channels had pixel or FFT NCC `>= 0.90` against the 122 challenge inputs and all `32` were excluded before evaluation).
   - **Zero-touch OOD MAR (`n=102`):** Raw `trust_the_fill_v4` reaches `Cov90 0.9137` (`CalErr 0.1121`, `PSNR 30.84 dB`, `CRPS 0.0221`, `u_r 0.6114`), with `0/136` `use_cal` fallbacks, `0/124` SICM Bragg false positives, and `12/12` STM Bragg recall. Against `kalman_noB_uq`, it wins `26/34` scans on `tilted_dropouts_35` and `26/34` on `elliptical_voids`, but loses on sloped `cutoff_22` (`13/34`, `23.22 vs 25.12 dB`; `15/34` on 3-MAR-mask per-scan mean) because Whittle-Matérn mean-reverts toward the global observed mean.
   - **OOD MNAR coverage failure (`mnar_sigmoid_20`, `n=30` non-crash):** Raw `trust_the_fill_v4` under-covers at **`Cov90 0.5856` (`CalErr 0.2692`; all 4 physics/learned methods `Cov90 0.4505–0.5856`, `CalErr 0.2692–0.3954`)**. Side study 1.27-B's gradient-propensity WCP wrapper (`wcp3`, killed and never merged) worsened OOD MNAR to `Cov90 0.4186` and crashed (`wcp.py:124`, `MIN_HOLDOUT_PX = 200`) on `4` meandering MNAR masks (`92–193 px`); the shipped candidate has no WCP wrapper and runs cleanly on those `4` masks (`91–184 px >= 40`).
   - **Open method/design limits (disclosed, not hidden):** (a) On the `side-127-better-method` branch (`../better_method/RESULTS.md`), the equal-wrapper `gp_mlfit_pnp_drunet` control (analytic GP `ana_own` restored, frozen `ca68fc5`) is evaluated both offline (`29.54396 dB`, `0.03068` CRPS) and on the 122-image server (`30.35 dB`, `0.0296` CRPS, `0.0353` CalErr; beaten by `stack_gp_pnp_drunet` `+0.181 dB`, `28/30`, CRPS `-0.00065`, `25/30`), while pure-`noB` Tier-1 equal-UQ controls (`biharmonic_noB_uq`, `kalman_noB_uq`) remain offline-only; (b) Bragg (`p2 > 35.0`) and mask-classifier geometry thresholds (`max_edt > 8.05`, `mean_comp_area >= 120.0`, `frac_thin >= 0.70`) were set transductively on the 122 masked evaluation inputs/manifests (no GT used), and because the challenge Space permitted unlimited checks (`95` logged across 5 ledgers + `35` untracked = `130` cumulative historical calls, with `stack_gp_pnp_drunet` chosen using per-cell server feedback), **server numbers are optimistic by an unknown amount and are not a clean held-out estimate**.

---

## Verbatim Recomputed Tables (Direct from Raw CSVs & Server JSONs)

<!-- tables generated by replay_v4.py --build; checked verbatim by --replay -->

**Table 1. Official Development-Server Macro Results (122 Real Images, 5 Modalities x 6 Masks, All 9 Official Metrics; Development / 130 Cumulative Calls)**

| Method | Category | PSNR | SSIM | NRMSE | NMAE | Pearson | CRPS | CalErr | Cov90 | u_r |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `linear` | Baseline floor: 1D vertical linear + uncalibrated EDT | 26.95 | 0.6603 | 0.0708 | 0.0530 | 0.7165 | 0.2842 | 0.1864 | 0.9903 | 0.1974 |
| `trust_the_fill_v4` | Tier 1 v4 (empirical variance feature + SPM aniso, pure CPU) | 29.76 | 0.7128 | 0.0541 | 0.0410 | 0.7844 | 0.0298 | 0.0387 | 0.9037 | 0.3080 |
| `pnp_drunet_v4` | Tier 2 v4 (Tier 1 v4 + frozen DRUNet) | 30.19 | 0.7170 | 0.0530 | 0.0402 | 0.7880 | 0.0292 | 0.0397 | 0.9023 | 0.3004 |
| `gp_matern_2d_mlfit` | External spatial baseline: ML-fit 2D Matern-3/2 GP (Kelley/Ziatdinov 2020 lineage) | 30.06 | 0.7062 | 0.0552 | 0.0417 | 0.7662 | 0.0302 | 0.0370 | 0.9055 | 0.3128 |
| `biharmonic_pnp_drunet_eqcut` | External neural baseline: Biharmonic + frozen DRUNet + ML-fit GP cutoff (0 T1) | 29.78 | 0.7101 | 0.0548 | 0.0414 | 0.7684 | 0.0300 | 0.0389 | 0.9040 | 0.3074 |
| `gp_matern_2d` | External spatial baseline: untuned v4.1 2D Matern-3/2 GP (rule-of-thumb) | 29.45 | 0.7019 | 0.0558 | 0.0422 | 0.7642 | 0.0305 | 0.0380 | 0.9053 | 0.3271 |
| `biharmonic_pnp_drunet` | External neural baseline: Biharmonic + frozen DRUNet + Biharmonic cutoff (0 T1) | 28.89 | 0.7120 | 0.0761 | 0.0594 | 0.7522 | 0.0423 | 0.0438 | 0.8982 | 0.3412 |
| `gp_matern_2d_v4_buggy` | Archived v4 GP baseline (before E-1 tile/nugget bug fix) | 27.76 | 0.6899 | 0.0593 | 0.0441 | 0.7515 | 0.0319 | 0.0376 | 0.9035 | 0.4017 |
| `trust_the_fill` | Prior Tier 1 V3 (committed) | 29.77 | 0.7128 | 0.0541 | 0.0410 | 0.7843 | 0.0298 | 0.0403 | 0.9011 | 0.2925 |
| `pnp_drunet` | Prior Tier 2 V3 (committed) | 30.20 | 0.7170 | 0.0530 | 0.0402 | 0.7878 | 0.0292 | 0.0393 | 0.9014 | 0.2941 |
| `biharmonic_spatial_uq` | Equal-UQ Biharmonic (borrows T1 features) | 28.09 | 0.6963 | 0.0806 | 0.0629 | 0.7357 | 0.0451 | 0.0498 | 0.8976 | 0.3797 |
| `kalman_rts_fixed_spatial_uq` | Kalman-RTS — Reddy & Kalinin 2026, arXiv:2609.10638, re-implementation (+ T1 UQ head) | 28.59 | 0.6942 | 0.0633 | 0.0478 | 0.7456 | 0.0345 | 0.0373 | 0.9032 | 0.3423 |
| `kalman_rts_fixed` | Kalman-RTS — Reddy & Kalinin 2026, arXiv:2609.10638, re-implementation (1-param scale) | 28.59 | 0.6942 | 0.0633 | 0.0478 | 0.7456 | 0.0349 | 0.0521 | 0.8779 | 0.2497 |
| `biharmonic_cal` | Committed Biharmonic (1-param scale) | 28.09 | 0.6963 | 0.0806 | 0.0629 | 0.7357 | 0.0469 | 0.0725 | 0.8707 | 0.2106 |

**Table 1b. Development-Server Per-Mask Cov90 & CalErr for `trust_the_fill_v4` (122 Real Images, 5-Modality Mean & Min–Max; Offline Zero-Skill `constant_floor` in Table 3 gets CalErr 0.0500 / Cov90 0.8983 at 18.58 dB, u_r 0.0000)**

| Mask Kind | Dev-Server Cov90 Mean | Dev-Server Cov90 Min–Max | Dev-Server CalErr Mean |
|---|---:|---:|---:|
| `blobs` | 0.9044 | 0.8885–0.9294 | 0.0364 |
| `cutoff` | 0.9303 | 0.8970–0.9534 | 0.0668 |
| `dropped_pixels` | 0.8978 | 0.8911–0.9032 | 0.0100 |
| `lakes` | 0.8844 | 0.7928–0.9333 | 0.0668 |
| `random_lines` | 0.8971 | 0.8809–0.9079 | 0.0252 |
| `scan_lines` | 0.9080 | 0.8990–0.9125 | 0.0266 |

**Table 2. Development-Server Paired 30-Cell Bootstrap 95% CIs (B=10,000, seed=20261216; diff = A - B)**

| Pairing (A vs B) | PSNR diff [95% CI] (W/T/L) | CRPS diff [95% CI] (W/T/L) | CalErr diff [95% CI] (W/T/L) | u_r diff [95% CI] (W/T/L) |
|---|---|---|---|---|
| `trust_the_fill_v4_vs_trust_the_fill` | -0.010 [-0.040, +0.009] (15/5/10) | -0.00002 [-0.00006, +0.00002] (20/0/10) | -0.0017 [-0.0039, +0.0005] (21/0/9) | +0.0155 [+0.0068, +0.0253] (20/0/10) |
| `pnp_drunet_v4_vs_pnp_drunet` | -0.012 [-0.039, +0.005] (13/5/12) | -0.00000 [-0.00003, +0.00003] (16/0/14) | +0.0004 [-0.0022, +0.0039] (17/0/13) | +0.0063 [-0.0014, +0.0151] (14/0/16) |
| `trust_the_fill_v4_vs_gp_matern_2d_mlfit` | -0.300 [-0.699, +0.052] (16/0/14) | -0.00038 [-0.00112, +0.00025] (16/0/14) | +0.0017 [-0.0029, +0.0068] (16/0/14) | -0.0048 [-0.0243, +0.0181] (11/0/19) |
| `pnp_drunet_v4_vs_gp_matern_2d_mlfit` | +0.135 [-0.205, +0.420] (22/0/8) | -0.00098 [-0.00171, -0.00037] (23/0/7) | +0.0027 [-0.0032, +0.0100] (12/0/18) | -0.0124 [-0.0255, +0.0023] (9/0/21) |
| `pnp_drunet_v4_vs_biharmonic_pnp_drunet_eqcut` | +0.408 [+0.088, +0.852] (26/0/4) | -0.00081 [-0.00146, -0.00031] (28/0/2) | +0.0008 [-0.0029, +0.0047] (14/0/16) | -0.0070 [-0.0225, +0.0060] (18/0/12) |
| `trust_the_fill_v4_vs_biharmonic_pnp_drunet_eqcut` | -0.026 [-0.375, +0.373] (13/0/17) | -0.00021 [-0.00101, +0.00051] (14/0/16) | -0.0003 [-0.0048, +0.0042] (14/0/16) | +0.0006 [-0.0176, +0.0173] (16/0/14) |
| `pnp_drunet_v4_vs_biharmonic_pnp_drunet` | +1.299 [+0.514, +2.257] (26/0/4) | -0.01312 [-0.02686, -0.00322] (28/0/2) | -0.0041 [-0.0104, +0.0017] (17/0/13) | -0.0408 [-0.0740, -0.0140] (14/0/16) |
| `trust_the_fill_v4_vs_biharmonic_pnp_drunet` | +0.864 [+0.028, +1.890] (13/0/17) | -0.01252 [-0.02645, -0.00252] (14/0/16) | -0.0051 [-0.0117, +0.0011] (17/0/13) | -0.0332 [-0.0684, -0.0029] (12/0/18) |
| `gp_matern_2d_mlfit_vs_gp_matern_2d` | +0.607 [+0.216, +1.025] (25/0/5) | -0.00038 [-0.00132, +0.00092] (23/0/7) | -0.0010 [-0.0056, +0.0034] (14/0/16) | -0.0143 [-0.0391, +0.0067] (13/0/17) |
| `trust_the_fill_v4_vs_gp_matern_2d` | +0.308 [-0.015, +0.645] (24/0/6) | -0.00077 [-0.00154, +0.00015] (24/0/6) | +0.0007 [-0.0025, +0.0042] (17/0/13) | -0.0191 [-0.0377, -0.0027] (9/0/21) |
| `pnp_drunet_v4_vs_gp_matern_2d` | +0.742 [+0.322, +1.167] (25/0/5) | -0.00136 [-0.00235, -0.00029] (25/0/5) | +0.0017 [-0.0034, +0.0072] (16/0/14) | -0.0267 [-0.0495, -0.0075] (7/0/23) |
| `trust_the_fill_v4_vs_kalman_rts_fixed_spatial_uq` | +1.167 [+0.812, +1.564] (30/0/0) | -0.00475 [-0.00766, -0.00243] (30/0/0) | +0.0013 [-0.0040, +0.0072] (15/0/15) | -0.0342 [-0.0597, -0.0091] (9/0/21) |
| `pnp_drunet_v4_vs_kalman_rts_fixed_spatial_uq` | +1.602 [+1.199, +2.054] (30/0/0) | -0.00534 [-0.00816, -0.00309] (30/0/0) | +0.0024 [-0.0037, +0.0098] (16/0/14) | -0.0418 [-0.0659, -0.0171] (7/0/23) |
| `trust_the_fill_v4_vs_biharmonic_spatial_uq` | +1.665 [+0.883, +2.595] (26/0/4) | -0.01532 [-0.02924, -0.00515] (28/0/2) | -0.0111 [-0.0202, -0.0033] (22/0/8) | -0.0716 [-0.1190, -0.0307] (11/0/19) |

**Table 2b. Development-Server Regime Split: 25 Non-Cutoff Cells vs 5 Cutoff Cells (Closing E-1)**

| Split Pairing (A vs B) | PSNR diff [95% CI] (W/T/L) | CRPS diff [95% CI] (W/T/L) | u_r diff [95% CI] (W/T/L) |
|---|---|---|---|
| `pnp_drunet_v4_vs_biharmonic_pnp_drunet_eqcut__noncut25` | +0.400 [+0.024, +0.914] (21/0/4) | -0.00063 [-0.00125, -0.00015] (23/0/2) | -0.0113 [-0.0279, +0.0029] (14/0/11) |
| `pnp_drunet_v4_vs_biharmonic_pnp_drunet_eqcut__cutoff5` | +0.452 [+0.102, +0.808] (5/0/0) | -0.00172 [-0.00365, -0.00035] (5/0/0) | +0.0142 [-0.0055, +0.0390] (4/0/1) |
| `pnp_drunet_v4_vs_biharmonic_pnp_drunet__noncut25` | +0.400 [+0.024, +0.914] (21/0/4) | -0.00063 [-0.00125, -0.00015] (23/0/2) | -0.0113 [-0.0279, +0.0029] (14/0/11) |
| `pnp_drunet_v4_vs_biharmonic_pnp_drunet__cutoff5` | +5.792 [+4.255, +7.956] (5/0/0) | -0.07556 [-0.12028, -0.04332] (5/0/0) | -0.1881 [-0.2708, -0.1243] (0/0/5) |
| `trust_the_fill_v4_vs_gp_matern_2d_mlfit__noncut25` | -0.450 [-0.901, -0.064] (11/0/14) | -0.00011 [-0.00086, +0.00053] (11/0/14) | -0.0086 [-0.0313, +0.0184] (7/0/18) |
| `trust_the_fill_v4_vs_gp_matern_2d_mlfit__cutoff5` | +0.452 [+0.102, +0.808] (5/0/0) | -0.00172 [-0.00365, -0.00035] (5/0/0) | +0.0142 [-0.0055, +0.0390] (4/0/1) |
| `pnp_drunet_v4_vs_gp_matern_2d_mlfit__noncut25` | +0.071 [-0.327, +0.395] (17/0/8) | -0.00083 [-0.00159, -0.00019] (18/0/7) | -0.0177 [-0.0321, -0.0017] (5/0/20) |
| `pnp_drunet_v4_vs_gp_matern_2d_mlfit__cutoff5` | +0.452 [+0.102, +0.808] (5/0/0) | -0.00172 [-0.00365, -0.00035] (5/0/0) | +0.0142 [-0.0055, +0.0390] (4/0/1) |

**Table 3. Offline 396-Case Fixed-Classifier Macro Results (Row 1 = Zero-Skill Constant Floor; 0/396 Calibrated Fallbacks)**

| Method | PSNR | SSIM | NRMSE | NMAE | Pearson | CRPS | CalErr | Cov90 | u_r |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `constant_floor` | 18.58 | 0.4190 | 0.1263 | 0.0967 | 0.0000 | 0.0706 | 0.0500 | 0.8983 | 0.0000 |
| `trust_the_fill_v4` | 29.23 | 0.7050 | 0.0557 | 0.0424 | 0.7719 | 0.0307 | 0.0455 | 0.8945 | 0.3000 |
| `pnp_drunet_v4` | 29.57 | 0.7086 | 0.0548 | 0.0417 | 0.7749 | 0.0302 | 0.0487 | 0.8874 | 0.2912 |
| `gp_matern_2d_mlfit` | 29.31 | 0.6970 | 0.0567 | 0.0432 | 0.7488 | 0.0312 | 0.0469 | 0.8965 | 0.3116 |
| `biharmonic_pnp_drunet_eqcut` | 29.34 | 0.7024 | 0.0573 | 0.0437 | 0.7531 | 0.0315 | 0.0446 | 0.8916 | 0.2954 |
| `gp_matern_2d` | 28.72 | 0.6963 | 0.0574 | 0.0436 | 0.7588 | 0.0315 | 0.0446 | 0.8978 | 0.3144 |
| `biharmonic_pnp_drunet` | 28.49 | 0.7049 | 0.0751 | 0.0587 | 0.7475 | 0.0424 | 0.0567 | 0.8849 | 0.3223 |
| `biharmonic_noB_uq` | 27.89 | 0.6931 | 0.0788 | 0.0616 | 0.7341 | 0.0445 | 0.0589 | 0.8956 | 0.3376 |
| `kalman_noB_uq` | 28.00 | 0.6820 | 0.0649 | 0.0492 | 0.7267 | 0.0368 | 0.0571 | 0.9003 | 0.3146 |

**Table 4. Offline Source-Image-Clustered (n=81 Unique Images) Paired Bootstrap 95% CIs (Closing F-5)**

| Pairing (A vs B) | PSNR diff [95% CI] (W/81) | CRPS diff [95% CI] (W/81) | CalErr diff [95% CI] (W/81) | u_r diff [95% CI] (W/81) |
|---|---|---|---|---|
| `trust_the_fill_v4_vs_kalman_noB_uq` | +1.711 [+1.434, +1.999] (77/81) | -0.00999 [-0.01263, -0.00754] (76/81) | -0.0095 [-0.0182, -0.0004] (61/81) | -0.0342 [-0.0544, -0.0151] (25/81) |
| `trust_the_fill_v4_vs_biharmonic_noB_uq` | +1.666 [+1.142, +2.139] (75/81) | -0.01962 [-0.02592, -0.01342] (74/81) | -0.0221 [-0.0324, -0.0128] (61/81) | -0.0439 [-0.0703, -0.0152] (18/81) |
| `trust_the_fill_v4_vs_gp_matern_2d_mlfit` | -0.172 [-0.322, -0.028] (34/81) | +0.00009 [-0.00097, +0.00117] (44/81) | +0.0022 [-0.0022, +0.0077] (42/81) | -0.0096 [-0.0214, +0.0015] (30/81) |
| `pnp_drunet_v4_vs_gp_matern_2d_mlfit` | +0.116 [-0.026, +0.253] (48/81) | -0.00027 [-0.00134, +0.00084] (50/81) | +0.0032 [-0.0018, +0.0091] (39/81) | -0.0153 [-0.0267, -0.0044] (26/81) |
| `pnp_drunet_v4_vs_biharmonic_pnp_drunet_eqcut` | +0.139 [+0.028, +0.247] (54/81) | -0.00055 [-0.00167, +0.00060] (51/81) | +0.0070 [+0.0027, +0.0122] (35/81) | -0.0009 [-0.0121, +0.0095] (41/81) |
| `trust_the_fill_v4_vs_gp_matern_2d` | +0.320 [+0.070, +0.570] (55/81) | +0.00056 [-0.00117, +0.00268] (48/81) | +0.0030 [-0.0031, +0.0097] (38/81) | -0.0081 [-0.0219, +0.0062] (34/81) |

**Table 5. Offline 396-Case Cov90 Split by Edge (<= 2 px) vs Interior (> 2 px) for `trust_the_fill_v4` (Closing F-6)**

| Mask Kind | Cases | Cov90 All | Cov90 Edge (<= 2 px) | Cov90 Interior (> 2 px) | Interior Pixels |
|---|---:|---:|---:|---:|---:|
| `blobs` | 63 | 0.9068 | 0.9233 | 0.8678 | 19309 |
| `cutoff` | 81 | 0.8877 | 0.9689 | 0.8852 | 1404502 |
| `dropped_pixels` | 63 | 0.9110 | 0.9110 | 0.8889 | 10 |
| `lakes` | 63 | 0.8672 | 0.9408 | 0.8375 | 73223 |
| `random_lines` | 63 | 0.9134 | 0.9134 | 0.9375 | 12 |
| `scan_lines` | 63 | 0.9014 | 0.9065 | 0.8435 | 141938 |

**Table 6. Reproducible 10-Image MNAR & High-Missingness Stress Test (2 Clean Images per Modality)**

| Regime | Method | PSNR | CRPS | CalErr | Cov90 | u_r |
|---|---|---:|---:|---:|---:|---:|
| `mar_20` | `constant_floor` | 17.67 | 0.0742 | 0.0254 | 0.8975 | 0.0000 |
| `mar_20` | `trust_the_fill_v4` | 34.82 | 0.0162 | 0.0383 | 0.9241 | 0.2502 |
| `mar_20` | `gp_matern_2d_mlfit` | 36.09 | 0.0152 | 0.0377 | 0.9217 | 0.2541 |
| `mar_20` | `gp_matern_2d` | 33.32 | 0.0173 | 0.0241 | 0.9173 | 0.3250 |
| `mar_20` | `biharmonic_noB_uq` | 34.39 | 0.0181 | 0.0311 | 0.9205 | 0.2726 |
| `mar_20` | `kalman_noB_uq` | 33.37 | 0.0178 | 0.0342 | 0.9247 | 0.2731 |
| `mnar_highgrad_20` | `constant_floor` | 16.26 | 0.0912 | 0.1331 | 0.7829 | 0.0000 |
| `mnar_highgrad_20` | `trust_the_fill_v4` | 26.75 | 0.0362 | 0.2692 | 0.6230 | 0.2581 |
| `mnar_highgrad_20` | `gp_matern_2d_mlfit` | 26.89 | 0.0354 | 0.2969 | 0.5978 | 0.2924 |
| `mnar_highgrad_20` | `gp_matern_2d` | 26.41 | 0.0373 | 0.2854 | 0.5973 | 0.2796 |
| `mnar_highgrad_20` | `biharmonic_noB_uq` | 26.74 | 0.0365 | 0.2954 | 0.5875 | 0.2400 |
| `mnar_highgrad_20` | `kalman_noB_uq` | 24.65 | 0.0420 | 0.3024 | 0.5925 | 0.3235 |
| `mar_75` | `constant_floor` | 17.68 | 0.0741 | 0.0251 | 0.8978 | 0.0000 |
| `mar_75` | `trust_the_fill_v4` | 31.44 | 0.0203 | 0.0170 | 0.9022 | 0.2339 |
| `mar_75` | `gp_matern_2d_mlfit` | 31.62 | 0.0201 | 0.0263 | 0.9075 | 0.2624 |
| `mar_75` | `gp_matern_2d` | 31.03 | 0.0208 | 0.0164 | 0.9026 | 0.2616 |
| `mar_75` | `biharmonic_noB_uq` | 31.01 | 0.0223 | 0.0176 | 0.9029 | 0.2485 |
| `mar_75` | `kalman_noB_uq` | 28.76 | 0.0247 | 0.0166 | 0.9074 | 0.3680 |

**Table 7. Reproducible 10-Image KQ9 Doubled-Noise Stress Test (Clean vs +sqrt(3)*sig_n_obs; Closing F-6 & E-5)**

| Noise Level | Method | PSNR | CRPS | CalErr | Cov90 | u_r |
|---|---|---:|---:|---:|---:|---:|
| `clean` | `trust_the_fill_v4` | 34.86 | 0.0161 | 0.0368 | 0.9247 | 0.2456 |
| `clean` | `gp_matern_2d_mlfit` | 36.11 | 0.0152 | 0.0358 | 0.9208 | 0.2529 |
| `clean` | `gp_matern_2d` | 33.32 | 0.0173 | 0.0203 | 0.9134 | 0.3278 |
| `clean` | `kalman_noB_uq` | 33.41 | 0.0177 | 0.0232 | 0.9186 | 0.2726 |
| `noise_2x` | `trust_the_fill_v4` | 33.34 | 0.0193 | 0.1124 | 0.9791 | 0.1550 |
| `noise_2x` | `gp_matern_2d_mlfit` | 33.75 | 0.0188 | 0.1182 | 0.9810 | 0.1586 |
| `noise_2x` | `gp_matern_2d` | 32.35 | 0.0200 | 0.1065 | 0.9740 | 0.2516 |
| `noise_2x` | `kalman_noB_uq` | 32.54 | 0.0207 | 0.1137 | 0.9788 | 0.2029 |

**Table 8. Side Study 1.27-B Zero-Touch External OOD Coverage & Transfer Limits (34 Disjoint Scans: 3 STM + 31 SICM; raw unwrapped methods)**

| Split | Method | n | PSNR | CRPS | CalErr | Cov90 | u_r |
|---|---|---:|---:|---:|---:|---:|---:|
| `ood_mar (3 regimes)` | `trust_the_fill_v4` | 102 | 30.84 | 0.0221 | 0.1121 | 0.9137 | 0.6114 |
| `ood_mar (3 regimes)` | `gp_matern_2d_mlfit` | 102 | 30.01 | 0.0271 | 0.1187 | 0.9101 | 0.5596 |
| `ood_mar (3 regimes)` | `kalman_noB_uq` | 102 | 30.90 | 0.0196 | 0.1251 | 0.8924 | 0.5767 |
| `ood_mar (3 regimes)` | `kalman_rts_fixed` | 102 | 30.90 | 0.0188 | 0.1577 | 0.8740 | 0.5389 |
| `ood_mar (3 regimes)` | `constant_floor` | 102 | 19.70 | 0.0767 | 0.1352 | 0.8887 | 0.0000 |
| `ood_cutoff_22` | `trust_the_fill_v4` | 34 | 23.22 | 0.0531 | 0.1507 | 0.9660 | 0.7002 |
| `ood_cutoff_22` | `gp_matern_2d_mlfit` | 34 | 22.26 | 0.0667 | 0.1553 | 0.9257 | 0.5485 |
| `ood_cutoff_22` | `kalman_noB_uq` | 34 | 25.12 | 0.0443 | 0.1743 | 0.9044 | 0.5914 |
| `ood_cutoff_22` | `kalman_rts_fixed` | 34 | 25.12 | 0.0420 | 0.1980 | 0.8000 | 0.4199 |
| `ood_cutoff_22` | `constant_floor` | 34 | 23.53 | 0.0861 | 0.2262 | 0.8413 | 0.0000 |
| `ood_mnar_sigmoid_20` | `trust_the_fill_v4` | 30 | 26.69 | 0.0236 | 0.2692 | 0.5856 | 0.5269 |
| `ood_mnar_sigmoid_20` | `gp_matern_2d_mlfit` | 30 | 28.33 | 0.0177 | 0.2890 | 0.5612 | 0.3787 |
| `ood_mnar_sigmoid_20` | `kalman_noB_uq` | 30 | 26.36 | 0.0257 | 0.2841 | 0.5656 | 0.5217 |
| `ood_mnar_sigmoid_20` | `kalman_rts_fixed` | 30 | 26.36 | 0.0260 | 0.3954 | 0.4505 | 0.6029 |
| `ood_mnar_sigmoid_20` | `constant_floor` | 30 | 13.71 | 0.1294 | 0.1950 | 0.6790 | 0.0000 |

---

## Pure-Stdlib Offline Verification (Python 3.9 & 3.13)

```bash
# Pure stdlib (0 third-party packages, -O-safe, zero network; checks logs + tables + judge docs):
env -i PATH=/usr/bin:/bin /usr/bin/python3 -O spikes/1.27-trust-the-fill/v4_blocker_fixes/replay_v4.py --replay

# Plus live synthetic V4 CPU parity (PSNR, CRPS, u_r; requires requirements.txt):
python3 -O spikes/1.27-trust-the-fill/v4_blocker_fixes/replay_v4.py --replay --with-parity
```
