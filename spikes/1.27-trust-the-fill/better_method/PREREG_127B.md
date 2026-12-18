# Pre-Registration: Disjoint External Held-Out Evaluation (`1.27-B` 34-Scan OOD Split)

**Branch:** `side-127-better-method`  
**Committed before any Stage-2 / `stack_gp_pnp_drunet` / `gp_mlfit_pnp_drunet` evaluation on the 34 external scans.**

---

## 1. Purpose and Why This Run Exists

Tier 2 round-2 referees (Claude F1, Gemini E-1; `Baseline Fairness` Grade D) flagged that the 122-image Challenge 1.27 server split has been queried 130 times cumulatively (95 logged calls across 5 ledgers + 35 unlogged pre-milestone calls), that `stack_gp_pnp_drunet` was selected using per-cell server feedback, and that 81 of the 122 challenge images overlap the 396-case offline set.

To provide a genuinely disjoint, zero-touch, first-look held-out comparison with equal footing and zero hidden-truth server calls, this pre-registration freezes a single evaluation pass of the unchanged branch candidate `stack_gp_pnp_drunet`, the unchanged equal-wrapper control `gp_mlfit_pnp_drunet` (with restored `ana_own = gp_sd`), and 6 equal-footing reference baselines on the 34 external microscopy scans of side study `1.27-B`.

**Single-look rule:** Run **once**. Record the single pass in root `BLIND_LOOKS.md` and `better_method/BLIND_LOOKS.md`. Report **win, tie, or loss** per metric honestly. **No method code, threshold, or hyperparameter may be changed after viewing the results.**

---

## 2. Frozen Method and Control Commits

All solver code is strictly frozen prior to this evaluation (identical to HEAD `635bbd6fd68da92f20fa1f795eeda6cfa113664e`):

- **Branch candidate (`stack_gp_pnp_drunet`):** Solver frozen at `54aa81b` (`stage1_bridge.py`, `method_drunet_fwsp.py`, `method.py`, `stem_lockin.py`), plus the fail-loud zero-variance guard added in `backbone.py:64` at `635bbd6` (verified 0 triggers on all real images; bit-identical outputs on non-constant inputs).
- **Equal-wrapper control (`gp_mlfit_pnp_drunet`):** Restored analytic GP uncertainty (`ana_own = gp_sd`, `has_ana_own = True`, `v4_blocker_fixes/baselines_v4.py:812-867`) frozen at `ca68fc5` / `635bbd6`, using the identical frozen DRUNet weights (`drunet_gray.pth`, SHA-256 `ebafe4afd74c74bdea135380fa1ee6a5e5f24f6260f9dbd4feddb067498ec156`, `verify_reset_sha=True`) and Stage-2 UQ recalibration wrapper.
- **Additional equal-footing baselines (all frozen at `635bbd6`, same 136 cases, same challenge scorer):**
  1. `pnp_drunet_v4` (Tier 2 v4 without GP stacking, frozen DRUNet + Stage-2 UQ)
  2. `trust_the_fill_v4` (Tier 1 v4 pure CPU, 0 NN)
  3. `gp_matern_2d_mlfit` (pure ML-fit anisotropic Matérn-3/2 GP; Kelley et al. 2020 / Ziatdinov et al. 2020)
  4. `kalman_rts_fixed` (my re-implementation of Kalman-RTS, Reddy and Kalinin (2026), `arXiv:2609.10638`)
  5. `kalman_noB_uq` (my re-implementation of Reddy and Kalinin (2026) Kalman-RTS + pure-noB equal-footing UQ head)
  6. `constant_floor` (trivial observed-median fill + global observed-std constant uncertainty floor)

### Per-Method Configuration Table (Equal Footing)

| Method | Role | Mean Solver | Uncertainty Head | Frozen Weights / External Data | Cutoff Handling |
|---|---|---|---|---|---|
| `stack_gp_pnp_drunet` | Branch candidate | GP-stacked Tier 1 + 3-step PnP-HQS DRUNet | Stage-2 2-fold OOF NNLS + gap-depth IW (`power=1.25`) + `(s_cal, c0)` | `drunet_gray.pth` (`ebafe4af...`, `eval()`, reset SHA checked) | Tier-1 Whittle-Matérn / Bragg lock-in |
| `gp_mlfit_pnp_drunet` | Equal-wrapper control | ML-fit Matérn-3/2 GP + 3-step PnP-HQS DRUNet | Identical Stage-2 wrapper with `ana_own = gp_sd`, `has_ana_own = True` | Same `drunet_gray.pth` (`ebafe4af...`, reset SHA checked) | Pure ML-fit GP extrapolation |
| `pnp_drunet_v4` | Tier 2 v4 baseline | Tier 1 v4 (no GP stack) + 3-step PnP-HQS DRUNet | Identical Stage-2 wrapper | Same `drunet_gray.pth` (`ebafe4af...`, reset SHA checked) | Tier-1 Whittle-Matérn / Bragg lock-in |
| `trust_the_fill_v4` | Tier 1 v4 CPU baseline | Whittle-Matérn + biharmonic + Kalman + Bragg lock-in | Tier-1 2-fold OOF NNLS + `(s_cal, c0)` | None (0 NN) | Whittle-Matérn / Bragg lock-in |
| `gp_matern_2d_mlfit` | Pure external GP baseline | Anisotropic Matérn-3/2 GP with L-BFGS-B ML `(Ly, Lx, sig_n)` | Native GP posterior std + per-image scalar calibration | None (0 NN) | Pure ML-fit GP extrapolation |
| `kalman_rts_fixed` | Reddy and Kalinin (2026) baseline (my re-impl.) | 2D anisotropic Kalman-RTS (`arXiv:2609.10638`, `p00=25`) | Native RTS posterior std + 1-param calibration | None (0 NN) | Kalman-RTS extrapolation |
| `kalman_noB_uq` | Equal-UQ Reddy and Kalinin (2026) baseline | Same 2D Kalman-RTS mean | Pure-noB equal-footing UQ head (0 borrowed T1 features) | None (0 NN) | Kalman-RTS extrapolation |
| `constant_floor` | Trivial floor | Observed median | Constant observed std | None (0 NN) | Constant observed median |

---

## 3. Disjoint External Scan Set, Pre-Stated Duplicate Threshold, and Masks

**Source split specification:** `v4_blocker_fixes/logs/ood_127b_split.json` (SHA-256 `6c6915b7f3f7bb6dae691f9fb7e0e894bfbf9aa32778c18057faf1080b1f61e5`).  
**Pre-run disjointness audit log:** `better_method/logs/ood_127b_disjointness_check.csv` (committed in this same pre-registration commit, BEFORE any scoring run).

### Duplicate Exclusion Rule (Stated Before Scoring)
1. **Collection-level exclusion:** All 32 `pycroscopy/DTMicroscope` AFM/PFM channels are excluded in full because 15 of 32 exceed `NCC >= 0.90` against Challenge 1.27 inputs (up to `0.9805`) and visual inspection confirmed the collection overlaps Challenge 1.27 AFM/PFM scenes.
2. **Duplicate threshold against all 122 challenge images (including all 81 offline design images):** Any external scan with `max(max_pixel_ncc_122, max_fft_ncc_122) >= 0.90` over all 8 dihedral transforms (256×256 observed-pixel NCC and 128×128 zero-mean FFT cross-correlation peak) OR raw array SHA-256 match is excluded.
3. **Within-collection duplicate threshold:** Any EPFL SICM frame with `pixel NCC >= 0.98` to an earlier included SICM frame is excluded (`sicm_img_27` is excluded as an exact duplicate of `sicm_img_26`, `NCC = 1.000000`).

### Verified Included Scans (34 Scans; 0 Excluded Above 0.90 Threshold)
- **3 DTMicroscope STM scans** (`dtm_stm_0`, `dtm_stm_1`, `dtm_stm_2`; `512 × 512`, `Z` in meters; `pycroscopy/DTMicroscope` @ commit `17245ba6df4299aa3f13e2a8f33d9ba48a8000b4`, `data/STM/stm_datasets.h5` SHA-256 `892fe71a39154f1073ee690168a400b19b9096cd8821c54eb37ce18d8bca4db6`, MIT license). Max pixel NCC vs all 122 challenge images (and vs 81 design images): `0.860227` (`dtm_stm_1` vs `stem_0017`, periodic crystal lattice correlation); max FFT NCC: `0.747673`; 0 SHA matches.
- **31 EPFL SICM scans** (`sicm_img_00`..`sicm_img_26`, `sicm_img_28`..`sicm_img_31`; 16 scans at `200 × 300` and 15 scans at `256 × 256`; Zenodo 24306933 via `replay_test_pack.npz` SHA-256 `5ee0c414d84936a09e70eee9a31d1c40e148ce671413198836b4b1238bc5ec42`, CC-BY-SA-4.0). Max pixel NCC vs 122 challenge images: `0.8234`; max FFT NCC: `0.821085`; 0 SHA matches.

### Deterministic Masks and Seeds (4 Masks × 34 Scans = 136 Cases)
Every mask is generated deterministically at native scan shape with `seed = int(sha256("ood127b:<scan_id>:<mask_kind>")[:8], 16)` and verified bit-for-bit against all 170 SHA-256 hashes (34 truths + 136 masks) in `v4_blocker_fixes/logs/ood_127b_split.json`:
1. `tilted_dropouts_35` (MAR): tilted bands (5–25 deg from fast axis, width 1–6 px) until `>= 35%` missing.
2. `elliptical_voids` (MAR): random oriented ellipses (semi-axes `U[5, 14]` px) until `>= 25%` missing.
3. `cutoff_22` (MAR): bottom `round(0.22 * H)` rows missing.
4. `mnar_sigmoid_20` (MNAR stress): steep-slope missingness `P(miss) = sigmoid(beta * (|grad z_n| - c))`, `beta = 8 / (q90 - q50)`, mean `P = 0.20`.

- **MAR evaluation subset:** `34 scans × 3 MAR masks = 102 cases` (primary comparison regime, matching the MAR scope of the method).
- **MNAR stress subset:** `34 scans × 1 MNAR mask = 34 cases` (out-of-scope stress regime; reported separately and alongside `constant_floor`).
- **All-4-masks aggregate:** `34 scans × 4 masks = 136 cases`, plus group breakdowns (`SICM n=31` and `STM n=3`) and per-mask breakdowns (`4` masks).

---

## 4. Metrics, Challenge Scorer, Paired Statistic, and Win / Tie / Loss Rules

### Metrics (Challenge's 9 Metrics via Challenge Scoring Code)
Every `(case, method)` prediction is scored directly using the challenge's `scoring.py` `score_one(mu[mask], sd[mask], truth, mask)` from `adityaraghavan98/mic-hackathon-1.27-scoring` @ commit `fc49f390ab65199c0d0c8f90909cdc878e2318a9` (SHA-256 `2bee22fc14e705e2ca66b0d639fd414814cb3f605b985a8837e5e0f4c4b2076f`, asserted before scoring), returning all 9 official metrics:
- Accuracy / point fill: `psnr` (↑), `ssim` (↑), `pearson` (↑), `nrmse` (↓), `nmae` (↓)
- Combined accuracy + UQ: `crps` (↓)
- Uncertainty calibration & localization: `calib_error` (↓), `coverage_90` (target `0.90`, evaluated by `|Cov90 - 0.90|` ↓), `unc_err_corr` (`u_r`, ↑)

The runner also cross-checks `max |organizer_scoring.score_one - metrics.score_image| <= 1e-12` on every row and fails loudly if any mismatch, crash, or non-finite output occurs.

### Paired Statistic and 95% Confidence Interval
- **Cluster unit:** Independent external scan (`N = 34` scans; within each scan, cases in the target subset are averaged first so every scan has equal weight `1/34`).
- **Bootstrap:** Paired cluster bootstrap over the `N = 34` scans (`B = 10,000` resamples, `seed = 20261217`), taking the `[2.5%, 97.5%]` percentile interval of the paired difference `mean(A_s - B_s)`.
- **Per-metric Win / Tie / Loss definition (for `A` vs `B`):**
  - For higher-is-better metrics (`psnr`, `ssim`, `pearson`, `unc_err_corr`): **WIN** if `CI_lo > 0`; **LOSS** if `CI_hi < 0`; **TIE** if `CI_lo <= 0 <= CI_hi`.
  - For lower-is-better metrics (`nrmse`, `nmae`, `crps`, `calib_error`): **WIN** if `CI_hi < 0`; **LOSS** if `CI_lo > 0`; **TIE** if `CI_lo <= 0 <= CI_hi`.
  - For `coverage_90`: compute `delta = |Cov90_A - 0.90| - |Cov90_B - 0.90|` per scan; **WIN** if `CI_hi < 0`, **LOSS** if `CI_lo > 0`, **TIE** if `CI_lo <= 0 <= CI_hi` (raw `Cov90_A` and `Cov90_B` are also reported directly).
- **Also reported:** Exact case-level W/T/L counts (out of 102 MAR cases, 34 MNAR cases, and 136 total cases), scan-level W/T/L counts (out of 34 scans), non-cutoff MAR subset (`68 cases = 34 × 2`), cutoff subset (`34 cases`), and SICM-only (`n=31`) / STM-only (`n=3`) means.

### Primary Headline Decision Bar (`stack_gp_pnp_drunet` vs `gp_mlfit_pnp_drunet` on 102 Disjoint MAR Cases)
- **PASS (held-out generalization confirmed):** `stack_gp_pnp_drunet` achieves a **WIN** (34-scan 95% CI excluding 0) on MAR `psnr` OR MAR `crps` against equal-wrapper `gp_mlfit_pnp_drunet`, with **no LOSS** on MAR `calib_error`.
- **MIXED / TIE / LOSS:** Reported verbatim if the bar is not met; no post-hoc re-tuning, no method edits, no second run on the 1.27-B split.

---

## 5. Execution Limits & Output Artifact
- Zero network access (`gradio_client` and `socket.connect` blocked at import time).
- Executed on remote CPU host (`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1`, `<= 12` workers, CPU `torch.set_num_threads(1)`).
- Raw per-case output committed to `spikes/1.27-trust-the-fill/better_method/logs/ood_127b_better_per_case.csv.gz` and pinned in `better_method/logs/SHA256SUMS.json`.
- Single look recorded in `BLIND_LOOKS.md` and `spikes/1.27-trust-the-fill/better_method/BLIND_LOOKS.md`.

---

## 6. Pre-Completion Bug-Fix Addendum (Non-Square `200×300` TTA Shape Dispatch)

During the initial launch of `run_ood_127b_better.py` at commit `dae9224`, the frozen Stage-2 `_run_pnp_hqs_core` (`drunet_fwsp/method_drunet_fwsp.py:160`) raised `ValueError: all input arrays must have the same shape` on the first non-square `200×300` EPFL SICM scan (`sicm_img_00..15`, 16 of 34 scans), because `np.stack([x0, x0[:, ::-1], x0[::-1, :], x0.T], axis=0)` assumed `H == W`. Zero aggregate OOD metrics were computed or inspected prior to the crash (only 1 progress line on STM had printed).

**Strictly shape-dispatch fix applied before re-running (zero algorithmic change):**
- In `drunet_fwsp/method_drunet_fwsp.py:159-174`, keep the **exact unchanged 4-image batch** when `x0.shape[0] == x0.shape[1]` (`0.000e+00` diff on all 122 challenge images, all 396 offline cases, and all 18 square OOD scans), and when `x0.shape[0] != x0.shape[1]` run `[x0, x0[:, ::-1], x0[::-1, :]]` and `[x0.T]` in separate batches before computing the identical 4-view dihedral average and std.
- Because all three Stage-2 arms (`stack_gp_pnp_drunet`, `gp_mlfit_pnp_drunet`, `pnp_drunet_v4`) share `_run_pnp_hqs_core`, all arms remain on exact equal footing. Results will be reported for both the full 34-scan (`136`-case) pre-registered set and the 18-scan square-only (`72`-case) subset where the `H == W` branch runs untouched `54aa81b` code.

---

## 7. Erratum (2026-12-17) — Executed OOD Baseline UQ Heads & Prior Row-18 Look

1. **§2 Per-Method Configuration Table correction (rows `gp_matern_2d_mlfit` and `kalman_rts_fixed`):**
   - `kalman_rts_fixed`: Actual OOD execution in `better_method/run_ood_127b_better.py:56,170-171` (and later `better_method/run_cutrts.py:211,250-251`) called **uncalibrated** `backbone.kalman_rts_fixed(img_in, mask)` (native RTS posterior std without 1-param holdout calibration — unlike the 122-image development-server pass in `eval_server.py:78`, which applied 1-param holdout RMS calibration). The equal-UQ holdout-calibrated Kalman baseline on this OOD split is the separate `kalman_noB_uq` row (`kalman_noB_uq_reconstruct`, pure-`noB` spatial UQ head).
   - `gp_matern_2d_mlfit`: Actual OOD execution in `better_method/run_ood_127b_better.py:59,169` called `gp_matern_2d_mlfit_reconstruct` (`v4_blocker_fixes/baselines_v4.py:643-647`), which pairs the ML-fit Matérn-3/2 GP mean with the pure-`noB` spatial UQ head (`ana_own = gp_sd`), rather than scalar-only calibration.
2. **Prior row-18 scoring disclosure:** `BLIND_LOOKS.md` row 18 (`495eaa3`, `v4_blocker_fixes/logs/ood_127b_per_case.csv`) scored `trust_the_fill_v4`, `gp_matern_2d_mlfit`, `kalman_rts_fixed`, and `constant_floor` on these same 34 scans roughly 4 hours before this pre-registration was committed at `dae9224`. Both primary arms (`stack_gp_pnp_drunet` frozen at `54aa81b` before row 18, and externally mandated `gp_mlfit_pnp_drunet` frozen at `ca68fc5`) were evaluated on these 34 scans here for the first time with zero method, threshold, or hyperparameter edits.
