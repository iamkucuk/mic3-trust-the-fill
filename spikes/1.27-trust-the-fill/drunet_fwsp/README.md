# Challenge 1.27 ("Trust the Fill") — Isolated Stage-2 `drunet_fwsp` Sub-Track

Open BLOCKERs disclosed as limits: **E-6** (equal-wrapper `gp_mlfit_pnp_drunet` with analytic GP `ana_own` is now server-scored at frozen `ca68fc5` in `../better_method/RESULTS.md`; pure-`noB` Tier-1 equal-UQ controls remain offline-only) and **E-7** (Bragg `p2 > 35.0` and mask-classifier thresholds set transductively on the 122 masked inputs/manifests; `95` logged across 5 ledgers + `35` unlogged = `130` cumulative server calls and per-cell feedback selection for `side-127-better-method` mean server margins are optimistic by an unknown amount and not a clean held-out estimate; see `../../../BLIND_LOOKS.md`).

Strictly isolated neural + analytic FWSP Stage-2 offline evaluation branch (`feat-127-drunet-fwsp`, branched off Opus V4.2 PASS commit `7eb3504`).

- **Strict Isolation**: All files live inside `spikes/1.27-trust-the-fill/drunet_fwsp/`. Zero edits to `7eb3504` (`method.py`, `backbone.py`, `stem_lockin.py`, `replay.py`, `logs/*`).
- **Server Calls**: the offline benchmark below uses **0 server calls** on all **396 self-masked local validation cases** (`local_val.py`, 5 modalities × 6 mask kinds = 30 cells). After a cross-family pre-server audit, frozen `pnp_drunet` (commit `24358c3`) received **exactly one development-server pass: 5 calls (one per modality), 1 attempt each, no tuning, no retries** (Section 6), logged in a separate 5-row ledger `logs/server_query_log_pnp.json`. The 7eb3504 ledger `../logs/server_query_log.json` remains untouched at **25 entries** (SHA-256 `5df1bdd186692c0d0ea57ef95fbc1349664a6253b17be658063d17c6b3c11e56`). On `pkg-127-submission` that file has 35 rows: the same 25 rows plus 10 later Stage-1 calibrated-baseline calls (`biharmonic_cal`, `kalman_rts_fixed`). `replay_drunet_fwsp.py` pins the 35-row file and checks that its first 25 rows re-serialise to the SHA-256 above. It also checks the `kalman_rts_fixed` source logs, which are now in `../logs/`.
- **Development-Server Result (122 real images, mean over 5 modalities; development / second look)**: `pnp_drunet` **30.203 dB** PSNR vs `trust_the_fill` 29.767 dB (`+0.436 dB`) and `kalman_rts_fixed` 28.590 dB; better than `trust_the_fill` on 8 of 9 macro metrics. Cov90 `0.9014` is `0.0002` further from 0.90 than `trust_the_fill` `0.9011`. `u_r` `0.2941` vs `0.2925` (`+0.0016`), a margin smaller than the offline noise (±0.004). On the 30 cells, `pnp_drunet` wins PSNR and CRPS in 24 (5 `cutoff` ties, 1 loss) but loses CalErr in 14 of 30 and `u_r` in 11 of 30.
- **Kill-Test Verdict (offline only, 0 server calls)**: **`pnp_drunet`: `ALL_BARS_PASS = True`; `drunet_fwsp`: `ALL_BARS_PASS = False`** (fails only `zero_ur_regression`, `-0.0007`).
  - Both variants: PSNR **+0.382 / +0.386 dB** (95% CI > 0, 25 wins / 5 ties / 0 losses over 30 cells), CRPS `0.0310 -> 0.0303`, CalErr `0.0643 -> 0.0532 / 0.0534`, Cov90 `0.8809 -> 0.8845 / 0.8840` (closer to 0.90), `396/396` weight resets, `15/15` NaN/+1e6 poison `max |diff| == 0.0`.
  - **`u_r` is a statistical tie with Stage-1, not a win**: `pnp_drunet` `0.2906` vs `0.2902` (`+0.0004`, 95% CI `[-0.0037, +0.0050]`); `drunet_fwsp` `0.2895` (`-0.0007`, CI `[-0.0050, +0.0039]`). The two disjoint source-image halves disagree (`pnp_drunet`: `-0.0027` / `+0.0011`). The uncertainty head was chosen on these same 396 cases, so the `+0.0004` pass is inside the noise. The `+0.005` stretch target was not reached.
  - **What the `pnp_drunet` pass rests on**: the power `1.25` on the uncertainty field was chosen on these scored cases (power `1.0` gives `-0.0004`). The new head also moves Cov90 from `0.8928` (previous head) to `0.8845`; its bootstrap interval vs Stage-1 now includes 0 (`-0.0007` to `+0.0078`).
  - **Development-server pass**: not decided here. Expected server `u_r` change is about `0 ± 0.004`. Local-val masks are the source image's own mask plus a synthetic one, which server masks are not, so the holdout-geometry effect (Section 3.5, finding 2) may be smaller on the server.
  - **Unmet items**: `drunet_fwsp` `ALL_BARS_PASS = False`; `+0.005` `u_r` margin not reached; CPU runtime `572 s` per 122 images vs the `420 s` target (`558 s` before this change); 2 HQS steps rejected (Section 3.5, finding 5).

---

## 1. Pretrained Foundation Checkpoint & License

| Field | Value |
|---|---|
| Checkpoint | `deepinv/drunet_gray` (1-channel noise-level-aware DRUNet, 4 scales `(64, 128, 256, 512)`, 4 bias-free ResBlocks/scale) |
| License | **BSD-3-Clause** (`deepinv/drunet`; architecture from `cszn/DPIR`, MIT License) |
| Exact Weights URL | `https://huggingface.co/deepinv/drunet/resolve/main/drunet_gray.pth?download=true` |
| File Size | 125 MB (fp32; 130.55 MB allocated on Mac MPS) |
| File SHA-256 | `e27fb29456732c604c8ee3ac3e92ecadd2a7a4e36a8be675e92ebbf93a240de4` |
| Frozen `state_dict` SHA-256 | `ebafe4afd74c74bdea135380fa1ee6a5e5f24f6260f9dbd4feddb067498ec156` |

Implementation: pure PyTorch (`drunet_model.py`, `strict=True` weight load, zero external `deepinv` runtime dependency).

---

## 2. Zero-Leakage Stage-2 Architecture

Reuses the exact `7eb3504` Stage-1 physics fill `(mu_s1, sd_s1)` and its internal mask-matched observed holdout `cal` (`stage1_bridge.py`, verified bit-exact `max |diff| == 0.0` vs `method.trust_the_fill_reconstruct`). Missing pixels are immediately zeroed (`_sanitize_masked_input`) before any scaling or computation, and per-image `[0, 1]` affine scaling uses strictly observed pixels (`~mask`). On one-sided 77-row `cutoff` extrapolations (where a local CNN denoiser lacks a far boundary), Stage-2 preserves Stage-1 `(mu_s1, sd_s1)` unchanged.

1. **Variant 1 — Plug-and-Play HQS + Dihedral TTA DRUNet (`pnp_drunet`)**:
   - Runs 3 iterations of Plug-and-Play HQS starting from Stage-1 `mu_s1` with geometrically decaying noise level `sigma_k = clip(alpha * decay^k * rms(u_hat_01[mask]), 0.002, 0.25)` (`alpha=1.0`, `decay=0.65`) estimated strictly from Stage-1 calibrated uncertainty `u_hat`, with exact observed-pixel projection `x[obs] = y_obs_01` after every step, followed by a 4-view dihedral symmetry average (identity, flipH, flipV, transpose) on the final pass.
   - Fits a single convex blend weight `w in [0, 1]` with Stage-1 strictly on the internal observed holdout `cal` (using a strictly observed row/pixel holdout fallback when Stage-1's `cal` had `< 40` pixels on dense `scan_lines` unions), with an exact do-no-harm gate (`w = 0` if `cal` MSE does not strictly decrease).
   - Frozen weights are never modified.

2. **Variant 2 — DRUNet + Per-Image Zero-DC Null-Space-Protected Analytic FWSP (`drunet_fwsp`)**:
   - Builds on `pnp_drunet` with up to 2 closed-form analytic edits `Δw` to the linear `3x3` readout layer `m_tail.weight` (`1 x 64 x 3 x 3 = 576` parameters).
   - **Null-space protection (AlphaEdit / FWSP-inspired)**: computes uncentered preservation covariance `K_0 = (1/N_keep) Phi_keep Phi_keep^T` over observed background features (`~comb`), explicit DC-null projector `K_dc = mu_keep mu_keep^T`, and centered holdout gap normal equations `(C_fit + gamma * K_0 + 100 * gamma * K_dc + lam * I) Δw = g_fit` (`gamma=10.0`, `lam=0.15`, trust-region cap `||Δw|| <= 0.12 ||w_0||`).
   - **Strict 2-fold spatial CV do-no-harm gate**: splits `cal` spatially into disjoint folds `(cal_f1, cal_f2)` and accepts a step **only if both out-of-sample folds strictly improve MSE by >= 0.5%** (`gate_factor = 0.995`).
   - **Exact per-image reset**: unconditionally restores `m_tail.weight` to frozen `w_0` in a `try ... finally` block and asserts full-model `state_dict_sha256 == ebafe4afd74c74bd...` before and after every single image.

3. **Stage-2 Spatial Uncertainty Recalibration**:
   - Re-fits Stage-1's ridge-NNLS spatial uncertainty + 2-fold out-of-fold `(s_cal, c0)` calibration on out-of-fold Stage-2 residuals `|y_cal - mu_s2_oof|`, augmenting Stage-1's physics basis with 9 strictly observed Stage-2 features: propagated observed-pixel DRUNet residual (`r_obs_s2`, `r_obs_edt`), smoothed DRUNet-vs-Stage-1 disagreement (`dis_s1`), sharp 3×3 local observed std and DRUNet residual (`obs_std_3`, `r_box_3`), smoothed Stage-2 Laplacian curvature (`lap_s2_sm`), and **direction-aware observed roughness** (`dir_rough_min`, `drm_edt`, `drm_edt8`).
   - `dir_rough_min`: for each of 4 directions, the smoothed mean `|y(q+d) - y(q)|` over pairs of observed pixels; each gap pixel takes the smallest value among the directions it can be bridged along (observed pixels on both sides within 3 steps). A 1-px horizontal line can only be bridged vertically, so it inherits the row-to-row roughness (e.g. AFM scan-line offsets). `drm_edt` / `drm_edt8` multiply it (smoothing sigma 4 / 8 px) by `sqrt(gap depth)`.
   - **Gap-depth importance weights** on `cal` for the NNLS feature-weight fit only: Stage-1 picks its holdout shape from its mask classifier, which labels 41 of 63 local `random_lines` and 41 of 63 `dropped_pixels` cases as `blobs`/`lakes` (the local mask is the source image's own mask plus the synthetic one). Each `cal` pixel is weighted by `p_mask(depth bin) / p_cal(depth bin)` (clipped at 5× the mean), using mask geometry only.
   - The fitted field is raised to the power `1.25` before the `(s, c0)` calibration (Pearson `u_r` is invariant to `s` and `c0`; only the field's shape moves it).

---

## 3. Full 396-Case Offline Benchmark Results (0 Server Calls)

Case counts by modality: `afm_height=69`, `pfm_amplitude=69`, `topography=164`, `kpfm=37`, `stem=57` (`total=396` across 30 modality×mask cells).

### 3.1 Macro Summary & Uncertainty Ablation

| Method | Mean PSNR (dB) | Median PSNR (dB) | PSNR-of-Mean-MSE (dB) | SSIM | NRMSE | CRPS | CalErr | Cov90 | `u_r` | 30-Cell Wins (PSNR / CRPS) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `stage1_7eb3504` (Baseline) | 29.110 | 28.774 | 26.417 | 0.7035 | 0.0561 | 0.0310 | 0.0643 | 0.8809 | 0.2902 | — |
| `pnp_drunet_s1unc` (S1 unc) | 29.492 | 29.040 | 26.713 | **0.7080** | 0.0550 | 0.0304 | 0.0633 | 0.8913 | 0.2700 | 25-5-0 / 25-5-0 |
| `pnp_drunet` (S2 unc) | 29.492 | 29.040 | 26.713 | **0.7080** | 0.0550 | **0.0303** | **0.0532** | 0.8845 | **0.2906** | 25-5-0 / 25-5-0 |
| `drunet_fwsp_s1unc` (S1 unc) | **29.496** | **29.045** | **26.715** | **0.7080** | **0.0550** | 0.0304 | 0.0634 | 0.8914 | 0.2689 | 25-5-0 / 25-5-0 |
| `drunet_fwsp` (S2 unc) | **29.496** | **29.045** | **26.715** | **0.7080** | **0.0550** | **0.0303** | 0.0534 | 0.8840 | 0.2895 | 25-5-0 / 25-5-0 |

*(30-cell counts are `wins-ties-losses`; the 5 ties are the 5 `cutoff` cells intentionally held at Stage-1.)* Previous head (commit `84da49c`): `pnp_drunet` CalErr `0.0529`, Cov90 `0.8928`, `u_r` `0.2827`; `drunet_fwsp` `u_r` `0.2820`. The new head trades `0.0003` CalErr and `0.008` Cov90 (still closer to 0.90 than Stage-1) for `+0.0079` / `+0.0075` `u_r`.

### 3.2 Stratified Paired Bootstrap 95% CIs vs `stage1_7eb3504` (2,000 resamples)

| Metric | `pnp_drunet - stage1` (95% CI) | `drunet_fwsp - stage1` (95% CI) |
|---|---:|---:|
| Mean PSNR (dB) | **+0.382** `[+0.346, +0.417]` | **+0.386** `[+0.349, +0.424]` |
| Median PSNR (dB) | **+0.329** `[+0.095, +0.754]` | **+0.334** `[+0.097, +0.755]` |
| PSNR-of-Mean-MSE (dB) | **+0.306** `[+0.262, +0.362]` | **+0.309** `[+0.265, +0.367]` |
| SSIM | **+0.0044** `[+0.0038, +0.0051]` | **+0.0044** `[+0.0038, +0.0051]` |
| NRMSE | **-0.0011** `[-0.0013, -0.0009]` | **-0.0011** `[-0.0013, -0.0009]` |
| CRPS (lower better) | **-0.00070** `[-0.00081, -0.00061]` | **-0.00071** `[-0.00081, -0.00061]` |
| CalErr (lower better) | **-0.0112** `[-0.0146, -0.0077]` | **-0.0110** `[-0.0145, -0.0075]` |
| Cov90 (target 0.90) | +0.0036 `[-0.0007, +0.0078]` | +0.0032 `[-0.0012, +0.0075]` |
| `u_r` (higher better; bootstrap mean, point delta +0.0004 / -0.0007) | +0.0005 `[-0.0037, +0.0050]` | -0.0007 `[-0.0050, +0.0039]` |
| `u_r`, source-image half 0 / half 1 (196 / 200 cases) | -0.0027 / +0.0011 | -0.0045 / +0.0009 |

### 3.3 Per-Modality Breakdown (`stage1_7eb3504 -> pnp_drunet -> drunet_fwsp`)

| Modality (`n`) | PSNR (dB) | CRPS | CalErr | Cov90 | `u_r` |
|---|---:|---:|---:|---:|---:|
| `afm_height` (69) | 37.694 → 38.170 → 38.170 | 0.0146 → 0.0143 → 0.0143 | 0.0812 → 0.0685 → 0.0690 | 0.8885 → 0.8828 → 0.8813 | 0.3812 → 0.3799 → 0.3749 |
| `pfm_amplitude` (69) | 26.494 → 26.900 → 26.905 | 0.0351 → 0.0339 → 0.0339 | 0.0542 → 0.0409 → 0.0412 | 0.8891 → 0.8898 → 0.8895 | 0.3442 → 0.3368 → 0.3363 |
| `topography` (164) | 32.964 → 33.465 → 33.481 | 0.0212 → 0.0209 → 0.0208 | 0.0711 → 0.0628 → 0.0630 | 0.9092 → 0.9007 → 0.9001 | 0.3735 → 0.3822 → 0.3820 |
| `kpfm` (37) | 26.035 → 26.390 → 26.390 | 0.0313 → 0.0305 → 0.0305 | 0.0515 → 0.0507 → 0.0507 | 0.8607 → 0.8789 → 0.8789 | 0.2131 → 0.2195 → 0.2195 |
| `stem` (57) | 22.363 → 22.535 → 22.536 | 0.0526 → 0.0518 → 0.0518 | 0.0634 → 0.0430 → 0.0430 | 0.8569 → 0.8704 → 0.8704 | 0.1388 → 0.1346 → 0.1346 |

### 3.4 Per-Mask Deltas vs Stage-1 (macro across 5 modalities)

| Mask Kind | `ΔPSNR` (dB) `pnp` / `fwsp` | `ΔCRPS` | `Δu_r` `pnp` / `fwsp` | `Δu_r` previous head (`84da49c`, `pnp`) |
|---|---:|---:|---:|---:|
| `dropped_pixels` | +1.104 / +1.149 | -0.00126 | -0.0004 / -0.0030 | -0.0103 |
| `blobs` | +0.427 / +0.428 | -0.00083 | **+0.0037** / **+0.0038** | +0.0017 |
| `random_lines` | +0.338 / +0.340 | -0.00072 | **+0.0108** / **+0.0108** | -0.0238 |
| `scan_lines` | +0.332 / +0.310 | -0.00112 | -0.0021 / -0.0066 | -0.0058 |
| `lakes` | +0.091 / +0.091 | -0.00030 | -0.0093 / -0.0092 | -0.0066 |
| `cutoff` | 0.000 / 0.000 | 0.00000 | 0.0000 / 0.0000 | 0.0000 |

### 3.5 Key Scientific Findings

1. **Frozen PnP-DRUNet drives 99% of the accuracy gain** (`+0.382 dB`; `+1.104 dB` on `dropped_pixels`). Per-image analytic FWSP adds `+0.004 dB` macro (67 / 396 images edited, 129 accepted steps, `396/396` exact SHA-256 resets; the previous README said 70 steps, but the `84da49c` JSON already recorded 129, so that was a README typo — FWSP was not changed). FWSP lowers `scan_lines` PSNR gain (`+0.310` vs `+0.332 dB` for `pnp_drunet`) and `scan_lines` `u_r` (`-0.0066` vs `-0.0021`), which bears on which variant goes forward.
2. **Why the old head lost `u_r` on `random_lines` / `dropped_pixels`**: (a) Stage-2 errors on thin gaps depend on the direction a gap can be bridged along (horizontal lines inherit row-to-row roughness), which no earlier feature measured; (b) the holdout used to fit feature weights was blob-shaped for 41 / 63 cases of each kind, so the fit favoured gap-depth features. Direction-aware roughness plus gap-depth importance weights move `random_lines` from `-0.0238` to `+0.0108`.
3. **What did not help** (tested on cached Stage-2 outputs of the 315 non-cutoff cases, 0 server calls; the exploration scripts were scratch files and are not committed, so these numbers are not reproducible from this repo): adding 4-view TTA spread, `|grad mu_s2|`, local 3×3/5×5 std of `mu_s2`, 3×3/5×5 observed range, cross-gap jump, or unsmoothed `|mu_s2 - mu_s1|` each lowered `u_r` on `random_lines` + `dropped_pixels` (by 0.0006–0.005), and the cross-gap jump lowered the full macro by 0.001; out-of-fold per-image feature-set gating, pooled global weights, a mask-shifted geometry-matched holdout (same `u_r`, `-0.005 dB` PSNR, +1 s/img), and averaging with Stage-1 `sd` were all equal or worse. The additive floor `c0` and scale `s` cannot change Pearson `u_r`.
4. **Remaining loss sits in `lakes` (`-0.009`)**: even Stage-1's own `sd`, scored against Stage-2 errors, loses there (`-0.006`). Closing it would need holding deep-gap pixels at Stage-1, which changes the mean and costs PSNR; not done here.
5. **2 vs 3 HQS steps** (75 non-cutoff cases, 3 per kind per modality): 2 steps keep only `+0.368 dB` of the `+0.504 dB` on that subset (73% of the gain; scaled to the full benchmark this is about `+0.28 dB`, an estimate, not measured) and save 9% CPU time (`14.6` vs `16.0 s/img`, 1 thread, 3 cases), so 3 steps are kept.

---

## 4. Mandatory Audits & Runtime

| Audit | Result |
|---|---|
| Per-image weight SHA-256 reset (`396/396`) | **PASS (396/396, 100%)** — exact `ebafe4afd74c74bd...` before and after every single image |
| NaN & `+1e6` missing-pixel poisoning (`15` cases, all 5 modalities × 6 masks) | **PASS (15/15, 100%)** — `max_abs_diff_nan == 0.0`, `max_abs_diff_pos1e6 == 0.0` for both `mu` and `sd` |
| Scoring server ledger untouched | **PASS** — 0 server calls, `../logs/server_query_log.json` unchanged at 25 entries |
| MPS runtime per 122 server images | **124.6 s** (4-worker Stage-1 + Mac MPS Stage-2, `0.760 s/img`, 130.6 MB VRAM) or **220.3 s** (1-thread Stage-1 + MPS) |
| Pure CPU runtime per 122 server images | **572.0 s** (~9.5 min on 4 workers, `17.71 s/img` 1-thread Stage-2 + `1.05 s/img` Stage-1; `2288.0 s` on 1 core). Above the 7-min (420 s) target. |
---

## 5. Reproduction & Offline Judge Replay

```bash
# 1. Pure-stdlib CPU offline replay & SHA-256 tamper verification (< 0.1 s, exit 0 on pass, exit 1 on tamper):
python3 -O spikes/1.27-trust-the-fill/drunet_fwsp/replay_drunet_fwsp.py --replay

# 2. Full 396-case offline re-run (requires local Challenge 1.27 raw data; 0 server calls):
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 spikes/1.27-trust-the-fill/drunet_fwsp/eval_offline_396.py \
  --data-dir /path/to/data/raw/1.27 --workers 4 --device mps
```

---

## 6. One Development-Server Pass: Frozen `pnp_drunet` (5 Calls, 0 Retries; Development / Second Look)

Run once with `drunet_fwsp/eval_server_pnp.py` (method code byte-identical to commit `24358c3`; scoring Space `adityaraghavan98/mic-hackathon-1.27-scoring`, `scoring_version` `2026-12-11`; `show_maps=False`, `maps_per_group=0`). All 122 predictions were computed and validated before the first call; the full-model `state_dict` SHA-256 equalled `ebafe4afd74c74bd...` before and after each of the 122 images (244 checks). Calls at `2026-12-16T00:36:15Z`–`00:36:26Z`, 1 attempt each. Comparison references: 7eb3504 `trust_the_fill` (`../logs/server_<ds>_trust_the_fill.json`) and `kalman_rts_fixed` (server logs read from git commit `0d9fb81`, branch `pkg-127-submission`; blob SHA-256s recorded in `logs/server_pnp_drunet_comparison.json`).

### 6.1 Official Development-Server Macro Metrics (mean over 5 modalities; each modality = mean over its 6 mask groups)

| Method | PSNR (dB) ↑ | SSIM ↑ | NRMSE ↓ | NMAE ↓ | Pearson ↑ | CRPS ↓ | CalErr ↓ | Cov90 (→0.90) | `u_r` ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `kalman_rts_fixed` | 28.5896 | 0.6942 | 0.0633 | 0.0478 | 0.7456 | 0.0349 | 0.0521 | 0.8779 | 0.2497 |
| `trust_the_fill` (7eb3504) | 29.7667 | 0.7128 | 0.0541 | 0.0410 | 0.7843 | 0.0298 | 0.0403 | **0.9011** | 0.2925 |
| **`pnp_drunet` (server)** | **30.2029** | **0.7170** | **0.0530** | **0.0402** | **0.7878** | **0.0292** | **0.0393** | 0.9014 | **0.2941** |

### 6.2 30-Cell Wins / Ties / Losses of `pnp_drunet` (5 modalities × 6 masks)

A win is a strictly better cell value (Cov90: closer to 0.90). The 5 ties vs `trust_the_fill` are the 5 `cutoff` cells, where Stage-2 returns Stage-1 unchanged.

| Reference | PSNR | SSIM | NRMSE | NMAE | Pearson | CRPS | CalErr | Cov90 | `u_r` |
|---|---|---|---|---|---|---|---|---|---|
| vs `trust_the_fill` | 24/5/1 | 22/5/3 | 24/5/1 | 23/5/2 | 24/5/1 | 24/5/1 | 11/5/14 | 12/5/13 | 14/5/11 |
| vs `kalman_rts_fixed` | 30/0/0 | 28/0/2 | 30/0/0 | 30/0/0 | 30/0/0 | 30/0/0 | 20/0/10 | 21/0/9 | 22/0/8 |

### 6.3 Per-Modality (`trust_the_fill` → `pnp_drunet`)

| Modality (images) | PSNR (dB) | CRPS | CalErr | Cov90 | `u_r` |
|---|---:|---:|---:|---:|---:|
| `afm_height` (21) | 40.409 → 40.967 | 0.0142 → 0.0140 | 0.0598 → 0.0559 | 0.8982 → 0.8930 | 0.4139 → 0.3953 |
| `pfm_amplitude` (21) | 27.263 → 27.685 | 0.0304 → 0.0292 | 0.0318 → 0.0288 | 0.9010 → 0.9042 | 0.3663 → 0.3559 |
| `topography` (51) | 32.933 → 33.569 | 0.0227 → 0.0223 | 0.0525 → 0.0478 | 0.9025 → 0.8979 | 0.3909 → 0.4032 |
| `kpfm` (10) | 25.417 → 25.853 | 0.0347 → 0.0337 | 0.0242 → 0.0272 | 0.9010 → 0.9061 | 0.2259 → 0.2451 |
| `stem` (19) | 22.812 → 22.941 | 0.0471 → 0.0467 | 0.0334 → 0.0368 | 0.9031 → 0.9058 | 0.0658 → 0.0710 |

### 6.4 Per-Mask (mean over 5 modalities, `trust_the_fill` → `pnp_drunet`)

| Mask kind | PSNR (dB) | CRPS | CalErr | Cov90 | `u_r` |
|---|---:|---:|---:|---:|---:|
| `blobs` | 29.864 → 30.481 | 0.0271 → 0.0256 | 0.0369 → 0.0348 | 0.9050 → 0.9090 | 0.3114 → 0.3146 |
| `cutoff` | 19.220 → 19.220 | 0.0643 → 0.0643 | 0.0657 → 0.0657 | 0.9264 → 0.9264 | 0.1813 → 0.1813 |
| `dropped_pixels` | 36.379 → 37.576 | 0.0182 → 0.0170 | 0.0154 → 0.0147 | 0.8860 → 0.8883 | 0.2971 → 0.2771 |
| `lakes` | 25.629 → 25.732 | 0.0338 → 0.0336 | 0.0651 → 0.0669 | 0.8877 → 0.8898 | 0.3925 → 0.3972 |
| `random_lines` | 33.979 → 34.460 | 0.0162 → 0.0156 | 0.0267 → 0.0263 | 0.8939 → 0.8954 | 0.2390 → 0.2622 |
| `scan_lines` | 33.529 → 33.748 | 0.0192 → 0.0190 | 0.0323 → 0.0274 | 0.9078 → 0.8994 | 0.3340 → 0.3321 |

### 6.5 All 30 Cells: `pnp_drunet - trust_the_fill`

PSNR (dB):

| Modality | blobs | cutoff | dropped_pixels | lakes | random_lines | scan_lines |
|---|---:|---:|---:|---:|---:|---:|
| `afm_height` | +0.454 | 0.000 | +1.805 | +0.073 | +0.549 | +0.467 |
| `pfm_amplitude` | +1.212 | 0.000 | +0.582 | +0.103 | +0.412 | +0.223 |
| `topography` | +0.881 | 0.000 | +1.758 | -0.007 | +0.928 | +0.255 |
| `kpfm` | +0.523 | 0.000 | +1.692 | +0.007 | +0.305 | +0.089 |
| `stem` | +0.019 | 0.000 | +0.147 | +0.339 | +0.208 | +0.063 |

`u_r`:

| Modality | blobs | cutoff | dropped_pixels | lakes | random_lines | scan_lines |
|---|---:|---:|---:|---:|---:|---:|
| `afm_height` | +0.0284 | 0.0000 | -0.0696 | -0.0034 | -0.0442 | -0.0225 |
| `pfm_amplitude` | -0.0510 | 0.0000 | -0.0024 | -0.0133 | +0.0101 | -0.0059 |
| `topography` | +0.0298 | 0.0000 | +0.0286 | -0.0145 | +0.0264 | +0.0034 |
| `kpfm` | +0.0003 | 0.0000 | -0.0553 | +0.0473 | +0.1149 | +0.0079 |
| `stem` | +0.0089 | 0.0000 | -0.0015 | +0.0077 | +0.0087 | +0.0075 |

CRPS (lower better):

| Modality | blobs | cutoff | dropped_pixels | lakes | random_lines | scan_lines |
|---|---:|---:|---:|---:|---:|---:|
| `afm_height` | -0.0004 | 0.0000 | -0.0001 | -0.0002 | -0.0003 | -0.0001 |
| `pfm_amplitude` | -0.0046 | 0.0000 | -0.0010 | -0.0003 | -0.0008 | -0.0003 |
| `topography` | -0.0005 | 0.0000 | -0.0007 | -0.0000 | -0.0007 | -0.0004 |
| `kpfm` | -0.0016 | 0.0000 | -0.0036 | +0.0001 | -0.0007 | -0.0002 |
| `stem` | -0.0001 | 0.0000 | -0.0004 | -0.0008 | -0.0006 | -0.0002 |

The full 9-metric values of all 30 cells for all three methods are in `logs/server_pnp_drunet_comparison.json`.

### 6.6 Reading the Development-Server Result

1. **Accuracy gain holds on hidden truth**: `+0.436 dB` macro PSNR over `trust_the_fill` (offline estimate `+0.382 dB`), with 24/25 non-`cutoff` cells better (only `topography/lakes`, `-0.007 dB`). The largest cell gains are `dropped_pixels` (`+1.81 / +1.76 / +1.69 dB` on `afm_height` / `topography` / `kpfm`).
2. **Uncertainty is mixed**: CRPS improves in 24 of 25 non-`cutoff` cells, but CalErr is worse in 14 of 30 cells and per-modality worse on `kpfm` and `stem`, and `u_r` is worse on `afm_height` and `pfm_amplitude` (`-0.019` / `-0.010`) and in 11 of 30 cells. Macro `u_r` `+0.0016` is within the offline noise (±0.004) and should be read as a tie. `dropped_pixels` `u_r` is lower (`0.2971 -> 0.2771`), while `random_lines` is higher (`0.2390 -> 0.2622`).
3. **Cov90 is not better**: `0.9014` vs `0.9011` (both within 0.0015 of 0.90).
4. **Reproduction**: `python3 drunet_fwsp/eval_server_pnp.py --compare` rebuilds the comparison JSON from the stored logs (no server calls); the server pass itself refuses to run again while its logs exist. `replay_drunet_fwsp.py --replay` verifies all 7 server-pass files by SHA-256 and re-derives the macro metrics and cell counts.

