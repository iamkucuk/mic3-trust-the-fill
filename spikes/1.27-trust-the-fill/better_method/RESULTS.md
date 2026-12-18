# Results: Challenge 1.27 Better-Method Side Study (`side-127-better-method`)

Open BLOCKERs disclosed as limits: **E-6** (equal-wrapper `gp_mlfit_pnp_drunet` with analytic GP `ana_own` is server-scored on all 122 images at frozen `ca68fc5` using the 3-step anchor HQS wrapper and held-out-scored on all 34 disjoint external 1.27-B scans; the promoted 8-step `dpir_hqs8` default in §11 has not yet been re-run on `gp_mlfit_pnp_drunet`; pure-`noB` Tier-1 equal-UQ controls remain offline-only; server rows for non-Stage-2 baselines pair different UQ heads) and **E-7** (Bragg `p2 > 35.0` and mask-classifier thresholds were set transductively on the 122 masked inputs/manifests; `100` logged + `35` unlogged early triage calls [no raw record exists; variants and dates unknown] = `135` cumulative historical server calls [95 anchor/baseline + 5 promoted `dpir_hqs8`], plus design-stage motivation for stacking `gp_matern_2d_mlfit` from logged v4.2 per-cell JSONs, mean 122-image server scores are not a clean held-out estimate and server margins are optimistic by an unknown amount; see `../../../BLIND_LOOKS.md`).

**Headline scope (better fill, equally calibrated σ):** On the 122-image development server, all 6 significant wins of `stack_gp_pnp_drunet` over equal-wrapper control `gp_mlfit_pnp_drunet` are accuracy metrics (PSNR, SSIM, NRMSE, NMAE, Pearson, CRPS); CalErr, Cov90, and overall `u_r` are statistical ties, `u_r` loses to pure `gp_matern_2d_mlfit`, and offline CalErr (`0.0493`) sits near the `0.0500` zero-skill constant floor. On the disjoint 34-scan external held-out 1.27-B split (`first look`, `0` server calls, §6), `stack_gp_pnp_drunet` passes its pre-registered MAR bar against `gp_mlfit_pnp_drunet` (`7` wins, `2` ties, `0` losses across 9 metrics), while tying `kalman_rts_fixed` on MAR PSNR, losing MAR CRPS to `kalman_rts_fixed` on sloped SICM cutoffs, and losing MNAR PSNR/CRPS to `gp_mlfit_pnp_drunet`.

- **Pre-registration & frozen commits:** `54aa81be24192f8bf7cf381884b474c8ad606b4c` (`PREREG.md` and candidate solver); `ca68fc54641a8efb3da4dc98bd51edaffa20deee` (equal-wrapper control `ana_own=gp_sd`); `635bbd6` (zero-variance fail-loud guard, 0 triggers); `dae9224` (`PREREG_127B.md` pre-registered before disjoint 1.27-B scoring); `e1e905e` (non-square `H!=W` TTA shape-dispatch fix, `0.0` diff on square images).
- **Offline replay command (pure Python 3.9 stdlib, `env -i` safe, zero summary-JSON dependency):**
  ```sh
  env -i PATH=/usr/bin:/bin /usr/bin/python3 -O spikes/1.27-trust-the-fill/better_method/replay_better.py --replay
  ```

## 1. Pre-Registered Candidate Verdicts (396 Offline Cases, 81 Sources)

Evaluated strictly on the frozen 396-case offline set (`sha256=5140730264f16b9afffbba78d7a5a75ff1aa1d9967801470ad82210eeea76421`, 0 server calls; note 81/81 offline source images are a subset of the 122 challenge inputs; raw per-case logs `logs/offline_396_better_per_case.csv.gz` and Stage B `logs/offline_396_gp_control_ana_per_case.csv.gz`; stdlib stratified 81-source clustered bootstrap `B=10,000, seed=20261217`):

- **Candidate 1 (`stack_gp`) — `FAIL`** (4/5 bars; not killed): beats `gp_matern_2d_mlfit` by `+0.2270` dB (`29/30` cells) and `-0.000896` CRPS (`28/30` cells), but fails P4 on `afm_height/lakes` (`-0.4769` dB) vs `trust_the_fill_v4` (worse than the `-0.10` dB floor).
- **Candidate 2 (`stack_gp_pnp_drunet` vs control `gp_mlfit_pnp_drunet`) — `PASS`** (4/4 bars): beats initial `gp_mlfit_pnp_drunet` (`ana_own=None`) by `+0.1853` dB (`[+0.1269, +0.2456]`, `27/30`) PSNR and `-0.000713` (`[-0.001023, -0.000399]`, `27/30`) CRPS; after Stage B restored analytic GP `ana_own=gp_sd` (`logs/offline_396_gp_control_ana_per_case.csv.gz`, control CRPS `0.03070 -> 0.03068`, CalErr `0.04727 -> 0.04570`, Cov90 `0.88883 -> 0.89164`, `u_r 0.29157 -> 0.30154`), `stack_gp_pnp_drunet` still beats it on PSNR (`+0.1853` dB, `27/30`) and CRPS `-0.000688` (`[-0.000999, -0.000373]`, `26/30`), while trailing on offline CalErr (`+0.00359`), Cov90 (`-0.00741`), and `u_r` (`-0.00883`). Also beats `gp_matern_2d_mlfit` by `+0.4195` dB (`30/30`), and clears Cov90 (`0.88423`) and CalErr (`+0.00063` vs Tier 2 v4).
- **Candidate 3 (`tier1_depthcal`) — `FAIL`** (3/4 bars; not killed): deep-interior Cov90 (> 2 px) reaches lakes `0.8878`, scan_lines `0.8544` (fails P1 on `scan_lines < 0.87`), while reducing macro CalErr by `-0.00761` and CRPS by `-0.224%`.
- **Candidates 4 and 5:** not run per study scope.

## 2. Offline 396-Case Tables (Recomputed from `logs/offline_396_better_per_case.csv.gz`)

| Arm | PSNR (dB) | SSIM | NRMSE | NMAE | Pearson | CRPS | CalErr | Cov90 | u_r | sec/case |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `trust_the_fill_v4` | 29.22680 | 0.70496 | 0.05574 | 0.04243 | 0.77185 | 0.03068 | 0.04547 | 0.89453 | 0.29996 | 3.51 |
| `pnp_drunet_v4` | 29.56510 | 0.70862 | 0.05483 | 0.04173 | 0.77493 | 0.03017 | 0.04866 | 0.88740 | 0.29121 | 4.69 |
| `gp_matern_2d_mlfit` | 29.30975 | 0.69698 | 0.05672 | 0.04318 | 0.74881 | 0.03118 | 0.04693 | 0.89647 | 0.31164 | 14.53 |
| `kalman_noB_uq` | 28.00117 | 0.68205 | 0.06489 | 0.04916 | 0.72669 | 0.03683 | 0.05715 | 0.90031 | 0.31460 | 0.70 |
| `biharmonic_pnp_drunet_eqcut` | 29.33844 | 0.70244 | 0.05735 | 0.04373 | 0.75313 | 0.03153 | 0.04455 | 0.89164 | 0.29538 | 4.89 |
| `stack_gp` | 29.53673 | 0.70853 | 0.05510 | 0.04188 | 0.77334 | 0.03028 | 0.04561 | 0.89213 | 0.30523 | 14.24 |
| `stack_gp_pnp_drunet` | 29.72924 | 0.71105 | 0.05453 | 0.04145 | 0.77553 | 0.02999 | 0.04929 | 0.88423 | 0.29272 | 15.40 |
| `gp_mlfit_pnp_drunet` | 29.54396 | 0.70153 | 0.05587 | 0.04256 | 0.75453 | 0.03070 | 0.04727 | 0.88883 | 0.29157 | 15.59 |
| `tier1_depthcal` | 29.22680 | 0.70496 | 0.05574 | 0.04243 | 0.77185 | 0.03061 | 0.03785 | 0.89277 | 0.30090 | 5.03 |
| `gp_mlfit_depthcal` | 29.30975 | 0.69698 | 0.05672 | 0.04318 | 0.74881 | 0.03108 | 0.04120 | 0.88763 | 0.31032 | 14.30 |

| Pair (A − B) | ΔPSNR dB [95% CI] | PSNR Wins | ΔCRPS [95% CI] | CRPS Wins | Worst PSNR Cell |
|---|---:|---:|---:|---:|---|
| `stack_gp - gp_matern_2d_mlfit` | +0.2270 [+0.1633, +0.2926] | 29/30 | -0.000896 [-0.001218, -0.000573] | 28/30 | `topography/blobs` (-0.0616 dB) |
| `stack_gp - trust_the_fill_v4` | +0.3099 [+0.2377, +0.3890] | 21/30 | -0.000395 [-0.000485, -0.000305] | 22/30 | `afm_height/lakes` (-0.4769 dB) |
| `stack_gp_pnp_drunet - gp_mlfit_pnp_drunet` | +0.1853 [+0.1269, +0.2456] | 27/30 | -0.000713 [-0.001023, -0.000399] | 27/30 | `afm_height/lakes` (-0.1206 dB) |
| `stack_gp_pnp_drunet - gp_matern_2d_mlfit` | +0.4195 [+0.3302, +0.5119] | 30/30 | -0.001189 [-0.001608, -0.000798] | 30/30 | `topography/cutoff` (+0.0209 dB) |
| `stack_gp_pnp_drunet - pnp_drunet_v4` | +0.1641 [+0.1082, +0.2246] | 19/30 | -0.000181 [-0.000271, -0.000100] | 18/30 | `afm_height/lakes` (-0.4707 dB) |
| `gp_mlfit_pnp_drunet - pnp_drunet_v4` | -0.0211 [-0.1128, +0.0718] | 11/30 | +0.000532 [+0.000192, +0.000874] | 9/30 | `afm_height/random_lines` (-0.7712 dB) |
| `tier1_depthcal - trust_the_fill_v4` | +0.0000 [+0.0000, +0.0000] | 0/30 | -0.000069 [-0.000109, -0.000030] | 18/30 | `afm_height/blobs` (+0.0000 dB) |
| `gp_mlfit_depthcal - gp_matern_2d_mlfit` | +0.0000 [+0.0000, +0.0000] | 0/30 | -0.000102 [-0.000147, -0.000063] | 18/30 | `afm_height/blobs` (+0.0000 dB) |

## 3. Official 122-Image Development Server (`second look`, Selected with Hidden-Truth Feedback; 10 Calls in Better-Method Ledger, 130 Cumulative Calls)

*(Not a clean held-out estimate: `95` logged calls across 5 ledgers + `35` unlogged early triage calls with no raw record = `130` historical calls; candidate choice used v4.2 per-cell server feedback so margins below are optimistic by an unknown amount. The challenge mask generator script is server-private.)*

1. **Candidate 2 (`stack_gp_pnp_drunet` @ `54aa81b`):** 5 calls (`maps_per_group=0`, 1 attempt each, `2026-12-17T01:31:46Z`–`01:31:56Z`; rows 1–5 of `logs/server_query_log_better.json`, `better_method/BLIND_LOOKS.md`, root `BLIND_LOOKS.md` row 19). Committed predictions: `preds_122/{ds}_stack_gp_pnp_drunet.npz`.
2. **Stage B Equal-Wrapper Control (`gp_mlfit_pnp_drunet` w/ analytic GP `ana_own` @ `ca68fc5`):** 5 calls (`maps_per_group=0`, 1 attempt each, `2026-12-17T03:53:08Z`–`03:53:18Z`; rows 6–10 of `logs/server_query_log_better.json`, `better_method/BLIND_LOOKS.md`, root `BLIND_LOOKS.md` row 20). Zero post-tuning. Committed predictions: `preds_122_gp_control/{ds}_gp_mlfit_pnp_drunet.npz`.

Paired 30-cell bootstrap uses `B=10,000, seed=20261216` matching `v4_blocker_fixes/replay_v4.py`:

- **Candidate 2 macro metrics (122 images, 30 cells):** PSNR `30.52759` dB, CRPS `0.02899`, Cov90 `0.90053`, CalErr `0.03820`, `u_r` `0.29306`.
- **Equal-wrapper control `gp_mlfit_pnp_drunet` macro metrics:** PSNR `30.34635` dB, CRPS `0.02964`, CalErr `0.03527` (lowest CalErr across all 12 server-scored methods), Cov90 `0.90317`, `u_r` `0.30043`.
- **Candidate 2 vs equal-wrapper control `gp_mlfit_pnp_drunet`:** Non-cutoff stacking effect (25 non-cutoff cells) is `+0.1271` dB (`23/25`) / `-0.00044` CRPS (`20/25`); the 5 cutoff cells (`+0.4518` dB `5/5`, `-0.00172` CRPS `5/5`, where candidate uses Tier-1 Whittle-Matérn and control uses GP extrapolation) contribute `0.075` dB of the 30-cell macro lead of `+0.18124` dB (`[+0.09349, +0.28274]`, `28/30` cells) and CRPS `-0.00065` (`[-0.00120, -0.00024]`, `25/30` cells). Ties CalErr (`+0.00293`), Cov90 (`-0.00264`), and overall `u_r` (`-0.00737`, losing non-cutoff `u_r` `-0.01169` `8/25`).
- **vs `gp_matern_2d_mlfit`:** PSNR `+0.47094` dB (`[+0.33649, +0.60848]`, `29/30` cells), CRPS `-0.00117` (`[-0.00179, -0.00065]`, `29/30` cells); 25 non-cutoff cells `+0.4748` dB (`24/25`), 5 cutoff cells `+0.4518` dB (`5/5`). Loses `u_r` (`-0.01973`, `6/30`).
- **vs `pnp_drunet_v4` (shipped Tier 2):** PSNR `+0.33625` dB (`[+0.09015, +0.65289]`, `19/30` cells), CRPS `-0.00019` (`[-0.00037, -0.00002]`, `21/30` cells); 25 non-cutoff cells `+0.4035` dB (`18/25`), 5 cutoff cells identical.
- **vs `kalman_rts_fixed_spatial_uq` (my re-implementation of Reddy and Kalinin (2026) Kalman-RTS `arXiv:2609.10638` + equal UQ head):** PSNR `+1.93796` dB (`30/30` cells), loses `u_r` (`-0.04920`, `6/30`).
- **122-image inference runtime & exact bound-clip audit (`logs/infer_122_per_image.csv`, 8 workers + CUDA on remote GPU host):** mean `7.229` s/img (median `7.443` s, max `18.225` s, sum `881.93` s); `13` / `1,655,409` missing pixels (`5` AFM, `8` topography) at `[obs_lo, obs_hi]`; `122/122` `use_cal=1` and `reset_ok=1`.

| Method | PSNR (dB) | SSIM | NRMSE | NMAE | Pearson | CRPS | CalErr | Cov90 | u_r |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `stack_gp_pnp_drunet` | 30.52759 | 0.71939 | 0.05274 | 0.03988 | 0.78907 | 0.02899 | 0.03820 | 0.90053 | 0.29306 |
| `gp_mlfit_pnp_drunet` | 30.34635 | 0.71048 | 0.05434 | 0.04100 | 0.77189 | 0.02964 | 0.03527 | 0.90317 | 0.30043 |
| `pnp_drunet_v4` | 30.19134 | 0.71700 | 0.05303 | 0.04016 | 0.78797 | 0.02917 | 0.03971 | 0.90227 | 0.30041 |
| `gp_matern_2d_mlfit` | 30.05665 | 0.70624 | 0.05525 | 0.04167 | 0.76617 | 0.03015 | 0.03697 | 0.90548 | 0.31279 |
| `trust_the_fill_v4` | 29.75682 | 0.71279 | 0.05411 | 0.04099 | 0.78437 | 0.02977 | 0.03866 | 0.90366 | 0.30801 |
| `biharmonic_pnp_drunet_eqcut` | 29.78288 | 0.71008 | 0.05485 | 0.04142 | 0.76844 | 0.02998 | 0.03892 | 0.90397 | 0.30744 |
| `kalman_rts_fixed_spatial_uq` | 28.58964 | 0.69420 | 0.06334 | 0.04778 | 0.74562 | 0.03452 | 0.03734 | 0.90324 | 0.34226 |
| `kalman_rts_fixed` | 28.58964 | 0.69420 | 0.06334 | 0.04778 | 0.74562 | 0.03491 | 0.05207 | 0.87794 | 0.24969 |

**Challenge-floor calibration reference (`constant_floor`, 396 offline cases, development — not submitted to the 122-image server) & per-mask dev-server Cov90 (`stack_gp_pnp_drunet` vs `gp_mlfit_pnp_drunet`):** Offline zero-skill `constant_floor` reaches `CalErr 0.0500` / `Cov90 0.8983` at `18.58 dB` (`u_r 0.0000`, `v4_blocker_fixes/RESULTS.md` Table 3), confirming marginal 90% coverage alone is trivial. Per-mask dev-server Cov90 & CalErr (recomputed directly from `logs/server_*_stack_gp_pnp_drunet.json` and `logs/server_*_gp_mlfit_pnp_drunet.json`):

| Mask Kind | `stack_gp_pnp_drunet` Cov90 Mean (Min–Max) | `stack_gp_pnp_drunet` CalErr | `gp_mlfit_pnp_drunet` Cov90 Mean (Min–Max) | `gp_mlfit_pnp_drunet` CalErr |
|---|---:|---:|---:|---:|
| `blobs` | 0.8996 (0.8822–0.9052) | 0.0290 | 0.8975 (0.8912–0.9058) | 0.0321 |
| `cutoff` | 0.9303 (0.8970–0.9534) | 0.0668 | 0.9327 (0.8987–0.9615) | 0.0580 |
| `dropped_pixels` | 0.8887 (0.8751–0.9036) | 0.0161 | 0.8926 (0.8790–0.9048) | 0.0149 |
| `lakes` | 0.8817 (0.7862–0.9312) | 0.0664 | 0.8919 (0.8362–0.9375) | 0.0526 |
| `random_lines` | 0.9023 (0.8908–0.9192) | 0.0262 | 0.9053 (0.8941–0.9176) | 0.0275 |
| `scan_lines` | 0.9005 (0.8931–0.9106) | 0.0246 | 0.8990 (0.8847–0.9195) | 0.0264 |

| Pair (A − B) | ΔPSNR dB [95% CI] (W/30) | ΔCRPS [95% CI] (W/30) | ΔCalErr [95% CI] | Δu_r [95% CI] |
|---|---:|---:|---:|---:|
| `stack_gp_pnp_drunet - gp_mlfit_pnp_drunet` | +0.18124 [+0.09349, +0.28274] (28/30) | -0.00065 [-0.00120, -0.00024] (25/30) | +0.00293 [-0.00106, +0.00752] | -0.00737 [-0.01642, +0.00219] |
| `stack_gp_pnp_drunet - gp_matern_2d_mlfit` | +0.47094 [+0.33649, +0.60848] (29/30) | -0.00117 [-0.00179, -0.00065] (29/30) | +0.00123 [-0.00390, +0.00720] | -0.01973 [-0.02943, -0.00949] |
| `stack_gp_pnp_drunet - pnp_drunet_v4` | +0.33625 [+0.09015, +0.65289] (19/30) | -0.00019 [-0.00037, -0.00002] (21/30) | -0.00151 [-0.00392, +0.00072] | -0.00735 [-0.01838, +0.00036] |
| `stack_gp_pnp_drunet - trust_the_fill_v4` | +0.77077 [+0.42215, +1.17430] (25/30) | -0.00078 [-0.00121, -0.00042] (25/30) | -0.00046 [-0.00362, +0.00259] | -0.01496 [-0.03582, +0.00139] |
| `stack_gp_pnp_drunet - biharmonic_pnp_drunet_eqcut` | +0.74471 [+0.26603, +1.36866] (28/30) | -0.00100 [-0.00165, -0.00046] (27/30) | -0.00072 [-0.00500, +0.00358] | -0.01438 [-0.03624, +0.00304] |
| `stack_gp_pnp_drunet - kalman_rts_fixed_spatial_uq` | +1.93796 [+1.41875, +2.50242] (30/30) | -0.00553 [-0.00831, -0.00328] (30/30) | +0.00086 [-0.00491, +0.00732] | -0.04920 [-0.07543, -0.02285] |
| `stack_gp_pnp_drunet - kalman_rts_fixed` | +1.93796 [+1.41875, +2.50242] (30/30) | -0.00593 [-0.00881, -0.00359] (30/30) | -0.01388 [-0.02169, -0.00530] | +0.04337 [+0.01442, +0.07239] |
| `gp_mlfit_pnp_drunet - pnp_drunet_v4` | +0.15501 [-0.12327, +0.49391] (13/30) | +0.00046 [-0.00005, +0.00111] (12/30) | -0.00444 [-0.01036, +0.00065] | +0.00002 [-0.01226, +0.01144] |
| `pnp_drunet_v4 - gp_matern_2d_mlfit` | +0.13469 [-0.20545, +0.42020] (22/30) | -0.00098 [-0.00171, -0.00037] (23/30) | +0.00274 [-0.00320, +0.00996] | -0.01238 [-0.02551, +0.00235] |

| Server Cell | `gp_matern_2d_mlfit` | `pnp_drunet_v4` | `stack_gp_pnp_drunet` | Cand 2 − GP | Cand 2 − Tier 2 |
|---|---:|---:|---:|---:|---:|
| `afm_height/scan_lines` | 56.71 | 53.79 | 56.86 | +0.15 | +3.07 |
| `afm_height/blobs` | 43.57 | 41.31 | 44.14 | +0.57 | +2.83 |
| `afm_height/dropped_pixels` | 56.51 | 55.99 | 57.42 | +0.91 | +1.43 |
| `afm_height/lakes` | 31.39 | 31.50 | 31.52 | +0.13 | +0.02 |
| `pfm_amplitude/blobs` | 25.37 | 26.81 | 26.78 | +1.41 | -0.03 |
| `stem/cutoff` | 17.92 | 18.99 | 18.99 | +1.07 | -0.00 |

## 4. Stage C Audits (Fail-Loud, Noise-Level Feature, Thread Determinism, CPU-vs-CUDA Parity, Timing)

1. **Zero-variance fail-loud & quiet-fallback audit (`backbone.py:64`, `logs/fallback_audit_122_blind.csv`, `logs/fallback_audit_396_offline.csv.gz`):** `normalize_observed` raises `ValueError` on zero-variance observed pixels. Across all `122` server images and `396` offline cases, **0** images reach any quiet fallback (`norm_std_zero`, `norm_iqr_zero`, `norm_zero_var`, `slsqp_fail_fallback`, `slsqp_sum_zero`, `dir_noise_both_none`, `dir_noise_one_none`, `gp_chol_fail` all `0`), and `normalize_observed` parity is exact (`max|diff| = 0.000e+00`).
2. **Offline `nlf=0` confirming check on `afm_height`, `topography`, `kpfm` (`logs/offline_stage_c_nlf_zero_per_case.csv.gz`, 270 cases; server-scored method unchanged):** Forcing `nlf` weight to `0` on those three modalities changes 5-modality macro CRPS by `-0.000001` (`trust_the_fill_v4`) and `-0.000002` (`stack_gp_pnp_drunet`, both 95% CIs straddling 0), while slightly worsening CalErr (`+0.00079` / `+0.00049`) and Cov90 (`-0.00065` / `-0.00110`). Disclosed as an empirical variance feature rather than a physical SPM noise model.
3. **Thread determinism & CPU-vs-CUDA σ platform sensitivity (`logs/thread_determinism_and_cpu_parity.csv`, 5 images across all 5 modalities):** Re-running `stack_gp_pnp_drunet` on `afm_height_0000`, `pfm_amplitude_0000`, `topography_0002`, `kpfm_0003`, and `stem_0001` at 1 vs 1 repeat and 1 vs 8 threads (`OMP/MKL/OPENBLAS/NUMEXPR/torch = 1` vs `8`) gave **`max|diff| = 0.000e+00`** across `s1_mu`, `s1_sd`, `mu`, and `sd` on all 5 images. Comparing Apple M2 Max CPU vs committed remote-GPU CUDA `preds_122/*.npz` reproduces Claude R2 F5: `pfm_amplitude_0000` σ has per-pixel CPU/CUDA ratio **`0.8399–1.3203`** (discrete `(s, c0)` grid argmin switching at `method_drunet_fwsp.py:521-533` on float32 rounding), while the other 4 modalities agree to `0.9933–1.0069`.
4. **Raw per-image single-threaded `gp_matern_2d_mlfit` CPU timing (`logs/gp_mlfit_cpu_timing_15img.csv`, 15 images, 3/modality, Apple M2 Max `OMP_NUM_THREADS=1`):** `median 2.26 s`, `mean 2.41 s`, `min 1.57 s`, `max 3.65 s` (`~2.5x` slower than Tier 1 v4's `0.96 s` mean).

## 5. Stage D (F4) Offline Side Study: Feature-Aware Depth Sigma Calibration — `FAIL`

Pre-registered at `PREREG_F4.md` (commit `1095a09`, strictly offline, `0` server calls; raw logs `logs/offline_mnar_f4_25_per_case.csv` and `logs/offline_396_f4_per_case.csv.gz`; server-scored method untouched). Adding a second top-3% observed-gradient holdout (dilated 2 px) and fitting isotonic per-EDT-depth multipliers `m(d) in [1.0, 3.0]` improved 25-case MNAR macro Cov90 (`0.7123 -> 0.7580`), CalErr (`0.1745 -> 0.1336`), CRPS (`0.03930 -> 0.03850`), and `u_r` across all 5 modalities, and raised MAR deep-interior Cov90 (`lakes 0.8243 -> 0.9575`, `scan_lines 0.8565 -> 0.9333`), **but FAILED both pre-registered bars**:
- **P1 (`MNAR Cov90 >= 0.85` on `afm_height` and `topography`) — `FAIL`:** `afm_height` `0.6870 -> 0.7422`, `topography` `0.6491 -> 0.6921` (below `0.85` because unobserved top-3% features are steeper than remaining observed gradients).
- **P2 (`MAR 396-case CRPS change <= +1.0%`) — `FAIL`:** MAR CRPS increased by `+2.005%` (`0.029989 -> 0.030590`, CalErr `0.04929 -> 0.06427`, Cov90 `0.88423 -> 0.92105`; PSNR unchanged at `29.729245`).

**Disclosed scope limit (retained per `PREREG_F4.md`):** σ is calibrated for random gaps; it under-covers when missing pixels are the features (25-case MNAR Cov90 `0.649–0.778` across modalities; `0.649` topography, `0.687` AFM height; on `mnar_stress_10.csv`, zero-skill `constant_floor` achieves `Cov90 0.7829 / CalErr 0.1331`, better calibrated than every tested physics/learned method at `Cov90 0.587–0.623 / CalErr 0.269–0.302`).

## 6. Disjoint 34-Scan External Held-Out Evaluation (`1.27-B`, `first look`, `0` Server Calls) — `PASS` on Pre-Registered MAR Bar

Pre-registered at `PREREG_127B.md` (commit `dae9224` BEFORE scoring; disjointness log `logs/ood_127b_disjointness_check.csv`; raw 1,088-row log `logs/ood_127b_better_per_case.csv.gz` scored directly via challenge `scoring.py` SHA-256 `2bee22fc...`, `max |challenge scoring.py - local metrics.py| = 5.551e-17`; zero method edits after viewing results; recorded in `BLIND_LOOKS.md` row 21).

- **Disjointness (`0.90` NCC threshold vs all 122 challenge & 81 design images):** All 32 DTMicroscope AFM/PFM channels excluded (`15/32 >= 0.90` up to `0.9805`) and duplicate `sicm_img_27` dropped (`NCC 1.0000`). Included **34 external scans** (`3` 512×512 DTMicroscope STM + `31` EPFL SICM: `16` at `200×300`, `15` at `256×256`; max pixel NCC `0.8602` vs 122/81 on periodic STM, `0.8234` on SICM; max FFT NCC `0.8211`; 0 SHA matches; all 170 truth+mask SHA-256 hashes verified against `ood_127b_split.json`).
- **Pre-completion bug discovery:** Frozen `_run_pnp_hqs_core` (`method_drunet_fwsp.py:160`) crashed on non-square `200×300` SICM scans (`np.stack([..., x0.T])`); fixed strictly by `if x0.shape[0] == x0.shape[1]` shape dispatch at `e1e905e` (`0.0` diff on square images). All `136/136` cases (including all `34/34` MNAR masks and the 4 meandering masks where killed WCP crashed in `ood_127b_per_case.csv`) ran cleanly with `0` crashes across all 8 arms.

### 6.1 Primary MAR Held-Out Results (34 Disjoint Scans × 3 MAR Masks = 102 Cases; Equal Weight per Scan)

| Method | PSNR (dB) | SSIM | NRMSE | NMAE | Pearson | CRPS | CalErr | Cov90 | u_r |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `stack_gp_pnp_drunet` | 31.03704 | 0.85974 | 0.04447 | 0.02909 | 0.82458 | 0.02174 | 0.11596 | 0.90945 | 0.59714 |
| `gp_mlfit_pnp_drunet` | 30.25091 | 0.84538 | 0.05195 | 0.03582 | 0.77355 | 0.02655 | 0.11923 | 0.90865 | 0.52831 |
| `pnp_drunet_v4` | 30.94946 | 0.85913 | 0.04473 | 0.02919 | 0.82423 | 0.02183 | 0.11481 | 0.91359 | 0.59419 |
| `trust_the_fill_v4` | 30.84344 | 0.85703 | 0.04493 | 0.02949 | 0.82394 | 0.02206 | 0.11211 | 0.91369 | 0.61137 |
| `gp_matern_2d_mlfit` | 30.00831 | 0.83942 | 0.05248 | 0.03645 | 0.77260 | 0.02706 | 0.11872 | 0.91005 | 0.55965 |
| `kalman_rts_fixed` | 30.89887 | 0.90152 | 0.04263 | 0.02212 | 0.84116 | 0.01881 | 0.15769 | 0.87399 | 0.53889 |
| `kalman_noB_uq` | 30.89887 | 0.90152 | 0.04263 | 0.02212 | 0.84116 | 0.01962 | 0.12511 | 0.89241 | 0.57668 |
| `constant_floor` | 19.70300 | 0.67684 | 0.13504 | 0.09160 | 0.00000 | 0.07671 | 0.13520 | 0.88871 | 0.00000 |

*(OOD UQ-head disclosure: on this 34-scan OOD split, `kalman_rts_fixed` runs **native uncalibrated RTS std** from `backbone.kalman_rts_fixed` — unlike §3 development-server `eval_server.py:78`, which applies 1-param holdout calibration — while `kalman_noB_uq` is the equal-UQ pure-`noB` Kalman control and `gp_matern_2d_mlfit` uses the pure-`noB` spatial UQ head; see `PREREG_127B.md` §7 Erratum.)*

### 6.2 Primary Paired 34-Scan Clustered Bootstrap (`stack_gp_pnp_drunet − gp_mlfit_pnp_drunet`, MAR 102 Cases, `B=10,000, seed=20261217`)

| Metric | `stack_gp_pnp_drunet` | `gp_mlfit_pnp_drunet` | Paired Diff [95% CI] | Verdict | Scans W/T/L | Cases W/T/L |
|---|---:|---:|---:|---|---:|---:|
| `psnr` | 31.03704 | 30.25091 | +0.78613 [+0.27538, +1.35433] | **WIN** | 21/0/13 | 58/0/44 |
| `ssim` | 0.85974 | 0.84538 | +0.01437 [+0.00609, +0.02251] | **WIN** | 24/0/10 | 65/0/37 |
| `nrmse` | 0.04447 | 0.05195 | -0.00748 [-0.01364, -0.00211] | **WIN** | 20/0/14 | 58/0/44 |
| `nmae` | 0.02909 | 0.03582 | -0.00674 [-0.01240, -0.00192] | **WIN** | 19/0/15 | 62/0/40 |
| `pearson` | 0.82458 | 0.77355 | +0.05103 [+0.02562, +0.07881] | **WIN** | 24/0/10 | 63/0/39 |
| `crps` | 0.02174 | 0.02655 | -0.00482 [-0.00877, -0.00145] | **WIN** | 24/0/10 | 64/0/38 |
| `calib_error` | 0.11596 | 0.11923 | -0.00327 [-0.01393, +0.00617] | **TIE** | 16/0/18 | 48/2/52 |
| `coverage_90` (`|Cov-0.90|`) | 0.90945 | 0.90865 | -0.00856 [-0.01863, +0.00175] | **TIE** | 21/0/13 | 43/8/51 |
| `unc_err_corr` (`u_r`) | 0.59714 | 0.52831 | +0.06884 [+0.03850, +0.10029] | **WIN** | 27/0/7 | 72/0/30 |

- **Subsets & honest OOD losses (`stack_gp_pnp_drunet` vs baselines):**
  - **Non-cutoff MAR (68 cases, 34 scans) vs `gp_mlfit_pnp_drunet`:** PSNR `+0.70130 dB [+0.27710, +1.18694]` (**WIN**, `21/34`), CRPS `-0.00044 [-0.00068, -0.00022]` (**WIN**, `22/34`), CalErr/Cov90/`u_r` **TIE**.
  - **Cutoff MAR (34 cases, 34 scans) vs `gp_mlfit_pnp_drunet`:** PSNR `+0.95579 dB [+0.08821, +1.84996]` (**WIN**, `21/34`), CRPS `-0.01358 [-0.02523, -0.00369]` (**WIN**, `22/34`), `u_r +0.15172` (**WIN**, `27/34`).
  - **Square-only MAR (18 scans, 54 cases — untouched `54aa81b` code path) vs `gp_mlfit_pnp_drunet`:** PSNR `+1.02974 dB [+0.10022, +1.99931]` (**WIN**), CRPS `-0.00817 [-0.01456, -0.00246]` (**WIN**, `12/18`), Cov90 **WIN**, `u_r` **WIN**, CalErr **TIE**.
  - **vs `pnp_drunet_v4` (MAR):** PSNR `+0.08759 dB [+0.02679, +0.15086]` (**WIN**, `27/34`), CRPS `-0.00009 [-0.00016, -0.00003]` (**WIN**, `24/34`), CalErr/Cov90/`u_r` **TIE**.
  - **vs `kalman_rts_fixed` (native uncalibrated RTS std) / `kalman_noB_uq` (equal-UQ pure-`noB` control) (MAR — honest tie/loss on sloped SICM cutoffs):** PSNR **TIE** (`+0.13818 dB [-0.61129, +0.81688]`, `20/34` scans, `78/102` cases); **LOSES CRPS vs raw uncalibrated `kalman_rts_fixed`** (`+0.00293 [+0.00065, +0.00536]`, `13/34` scans; **TIE** vs equal-UQ `kalman_noB_uq` `+0.00211 [-0.00014, +0.00450]`) due to Whittle-Matérn mean-reversion on sloped SICM `cutoff_22` (`23.22 vs 25.12 dB`), while winning interior non-cutoff MAR (`34.95 vs 33.79 dB`). On UQ metrics, `stack_gp_pnp_drunet` wins CalErr (`-0.04173 [-0.07611, -0.01476]`), Cov90 (`-0.04873 [-0.09458, -0.01292]`), and `u_r` (`+0.05826 [+0.03304, +0.08241]`) vs raw uncalibrated `kalman_rts_fixed`, whereas against equal-UQ `kalman_noB_uq` it **WINS** CalErr (`-0.00915 [-0.01823, -0.00140]`) and **TIES** Cov90 (`-0.00967 [-0.02504, +0.00371]`) and `u_r` (`+0.02046 [-0.00662, +0.04900]`).
  - **34-scan MNAR stress (`mnar_sigmoid_20`, 34 cases — honest loss on accuracy, all methods under-cover):** `stack_gp_pnp_drunet` **LOSES** PSNR (`26.574 vs 28.070 dB`, `-1.49642 dB [-2.20307, -0.84305]`, `8/34`) and CRPS (`0.02246 vs 0.01758`, `+0.00487 [+0.00246, +0.00769]`, `13/34`) to `gp_mlfit_pnp_drunet`, while winning CalErr (`0.1720 vs 0.2587`), Cov90 (`0.6977 vs 0.5951`), and `u_r` (`0.4596 vs 0.3191`). Every method severely under-covers on OOD MNAR (`trust_the_fill_v4` `0.5773`, `gp_mlfit_pnp_drunet` `0.5951`, `stack_gp_pnp_drunet` `0.6977`, `pnp_drunet_v4` `0.7121`).
  - **All 4 masks combined (136 cases, 34 scans):** `stack_gp_pnp_drunet` vs `gp_mlfit_pnp_drunet` is a **TIE** on PSNR (`+0.21549 dB [-0.26918, +0.73128]`, `17/34`) and CRPS (`-0.00240 [-0.00561, +0.00042]`, `17/34`), and a **WIN** on CalErr (`-0.02415`), Cov90 (`0.85652 vs 0.83027`), and `u_r` (`+0.08675`).

## 7. KQ9 Noise-Scaling Calibration Limit (`logs/kq9_better_noise_sweep.csv` & External Review Note)

Evaluated on the 10-image KQ9 set (`noise_in_truth` construction: smoothed base + `k * sig * eps` for `k in {0.5, 1.0, 2.0}`, 150 rows scored with challenge `scoring.py`):
- **`k=0.5`:** `stack_gp_pnp_drunet` `33.02 dB / 0.02112 CRPS / 0.0555 CalErr / 0.9215 Cov90` vs `gp_mlfit_pnp_drunet` `32.99 dB / 0.02113 CRPS / 0.0421 CalErr / 0.9093 Cov90` (PSNR/CRPS/CalErr ties).
- **`k=1.0`:** `stack_gp_pnp_drunet` `31.31 dB / 0.02488 CRPS / 0.0652 CalErr` vs `gp_mlfit_pnp_drunet` `31.42 dB / 0.02406 CRPS / 0.0516 CalErr` (**loses CRPS `+0.0008 [+0.0001, +0.0017]`** vs control and **loses CalErr `+0.0220 [+0.0013, +0.0464]`** vs `gp_matern_2d_mlfit` `0.0432`).
- **`k=2.0` (doubled noise):** `stack_gp_pnp_drunet` `29.03 dB / 0.02925 CRPS / 0.0313 CalErr / 0.8981 Cov90` vs `gp_mlfit_pnp_drunet` `29.24 dB / 0.02870 CRPS / 0.0360 CalErr / 0.9055 Cov90` (**loses PSNR `-0.2125 dB [-0.4598, -0.0266]`** vs control; CalErr ties `-0.0047 [-0.0367, +0.0175]`).
- **Independent external review KQ9 note:** An independent external review's small-sample (`n=8`) `×2` noise-in-truth check also reported calibration degradation for `stack_gp_pnp_drunet` relative to `gp_mlfit_pnp_drunet` and `gp_matern_2d_mlfit` (no raw per-image CSV was saved in this repository for that external check, so its summary figures are omitted to keep every reported number backed by a committed raw log). Both observations confirm that under synthetic white-noise perturbations, `stack_gp_pnp_drunet` loses its advantage over pure GP+DRUNet and can lose calibration accuracy.

## 8. Scope and Trade-Off Disclosures

1. **Claim scope & selection bias (F1/E-1):** Candidate 2 stacks `gp_matern_2d_mlfit` into Tier 1 before frozen PnP-DRUNet. The supported claim is that the stack beats `gp_matern_2d_mlfit`, `pnp_drunet_v4`, and equal-wrapper `gp_mlfit_pnp_drunet` on accuracy/CRPS under MAR — not that a pure non-GP prior beats GP-mlfit, and not that σ calibration improves over the control. Because 122-image candidate design used v4.2 per-cell server feedback (`95` logged + `35` unlogged early triage calls with no raw record = `130` cumulative historical calls), 122-image server margins are optimistic by an unknown amount and are not a clean held-out estimate; the clean held-out proof is the disjoint 34-scan 1.27-B evaluation in §6.
2. **UQ head parity, `u_r` loss, offline CalErr vs floor & runtime:** Against equal-wrapper `gp_mlfit_pnp_drunet` (`ana_own=gp_sd`, same Stage-2 UQ head), `stack_gp_pnp_drunet` wins 6/9 server macro metrics (all accuracy/CRPS) and ties CalErr (`0.03820 vs 0.03527`), Cov90 (`0.90053 vs 0.90317`), and overall `u_r` (`0.29306 vs 0.30043`, losing non-cutoff `u_r` `-0.01169` `8/25`). Comparisons against non-Stage-2 baselines pair different UQ heads (`gp_matern_2d_mlfit` pure-`noB` UQ); server `u_r` loses vs `gp_matern_2d_mlfit` (`-0.01973 [-0.02943, -0.00949]`, `6/30`; STEM `0.0705`). Offline CalErr (`0.04929`) sits near zero-skill `constant_floor` (`0.0500`, `trust_the_fill_v4` `0.04547`). Mean 122-image inference time is `7.229` s/img (8 workers + CUDA) because GP-mlfit runs twice per non-cutoff image.

## 9. Side Study `cutrts`: Kalman-RTS as a Selectable Cutoff Stack Member (`development`, Default-Off Flag) — Verdict: **`KEEP`**

**Evidence level:** **`development`** (extra development row; the frozen headline `stack_gp_pnp_drunet` with `cutoff_rts=False` and all sections §1–§8 above remain unchanged byte-for-byte; `0` hidden-truth server calls). Pre-registered at `PREREG_CUTRTS.md` (commit `26ec16a`, `2026-12-17T09:02:27Z`, preceding all per-case log timestamps `09:16:11Z`–`11:10:36Z`). Executed on the remote CPU host (`<= 6` workers, single-threaded BLAS/torch, challenge `scoring.py` SHA-256 `2bee22fc...`, `max|challenge scoring.py - local metrics.py| = 4.163e-17`) and verified by pure-stdlib `replay_cutrts.py`.

**Disclosure (member inclusion):** `stack_gp_pnp_drunet_cutrts` includes `kalman_rts_fixed_norm` (my re-implementation of the Reddy and Kalinin (2026) method) as candidate `"rts_cut"` inside the cutoff branch (`cutoff_rts=True`, default `False`), with name-keyed cutoff simplex prior `0.10` (`rel_ridge=0.06`). Closing the cutoff CRPS gap against `kalman_rts_fixed` therefore means the holdout stack chooses it per image when its holdout score is better (`rts_cut` mean weight `0.3997`, median `0.3339` on 34-scan `cutoff_22` vs mean `0.1404`, median `0.0450` on 81 offline server-style cutoffs).

### 9.1 Pre-Registered Keep Bars (`PREREG_CUTRTS.md`, `B=10,000, seed=20261217`)

| Bar | Result | Measured Value [95% CI] (`development`) | Raw Log |
|---|---|---|---|
| K0 identity | **PASS** | `max|d_mu| = 0.000e+00`, `max|d_sd| = 0.000e+00` (`30` offline + `68` 34-scan non-cutoff) | `logs/cutrts_k0_identity.csv` |
| K1 offline cutoff | **PASS** | PSNR `+0.0294` dB `[-0.0418, +0.1059]` (min cell `-0.1160` dB); CRPS `-0.666%` `[-1.598%, +0.184%]` | `logs/cutrts_offline_cutoff_per_case.csv.gz` |
| K2 Kalman-RTS CRPS | **PASS** | Variant − `kalman_rts_fixed` `-0.00017` `[-0.00185, +0.00169]` (TIE) vs frozen `+0.00293` `[+0.00065, +0.00536]` | `logs/cutrts_ood_mar_per_case.csv.gz` |
| K3 vs control | **PASS** | `8 WIN / 1 TIE / 0 LOSS` across 9 MAR metrics (PSNR `+1.09276` dB, CRPS `-0.00792`) | `logs/cutrts_ood_mar_per_case.csv.gz` |
| K4 crashes/fallbacks | **PASS** | `0` crashes, `0` variant fallbacks (`0` across all 7 arms), `max|org-loc| = 4.163e-17` | `logs/cutrts_offline_cutoff_per_case.csv.gz`, `logs/cutrts_ood_mar_per_case.csv.gz` |

### 9.2 Equal-Footing 34-Scan MAR Comparison (`development`, 102 Cases, Same CPU Run)

| Arm (`development`, same CPU run) | PSNR (dB) | SSIM | NRMSE | NMAE | Pearson | CRPS | CalErr | Cov90 | u_r |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `stack_gp_pnp_drunet` | 31.03704 | 0.85974 | 0.04447 | 0.02909 | 0.82458 | 0.02174 | 0.11596 | 0.90945 | 0.59714 |
| `gp_mlfit_pnp_drunet` | 30.25091 | 0.84538 | 0.05195 | 0.03582 | 0.77355 | 0.02655 | 0.11923 | 0.90865 | 0.52831 |
| `kalman_rts_fixed` | 30.89887 | 0.90152 | 0.04263 | 0.02212 | 0.84116 | 0.01881 | 0.15769 | 0.87399 | 0.53889 |
| `kalman_noB_uq` | 30.89887 | 0.90152 | 0.04263 | 0.02212 | 0.84116 | 0.01962 | 0.12511 | 0.89241 | 0.57668 |
| `trust_the_fill_v4` | 30.84344 | 0.85703 | 0.04493 | 0.02949 | 0.82394 | 0.02206 | 0.11211 | 0.91369 | 0.61137 |
| `stack_gp_pnp_drunet_cutrts` | 31.34367 | 0.86909 | 0.04066 | 0.02452 | 0.84029 | 0.01863 | 0.11474 | 0.90969 | 0.58108 |
| `gp_mlfit_pnp_drunet_cutrts` | 30.78881 | 0.85979 | 0.04317 | 0.02668 | 0.82463 | 0.02040 | 0.11696 | 0.91761 | 0.55292 |

*(Note: in §9.2, `kalman_rts_fixed` uses **native uncalibrated RTS std** from `backbone.kalman_rts_fixed`, whereas `kalman_noB_uq` is the equal-UQ pure-`noB` Kalman control.)*

### 9.3 Offline 396-Set Cutoff Cells (`development`, 5 Cells, 81 Cases / 81 Sources)

| Offline Cutoff Cell (`development`) | Frozen PSNR | Variant PSNR | Diff (dB) | Frozen CRPS | Variant CRPS |
|---|---:|---:|---:|---:|---:|
| `afm_height` | 21.8443 | 22.0450 | +0.2008 | 0.04932 | 0.04803 |
| `kpfm` | 18.8951 | 18.8810 | -0.0140 | 0.06340 | 0.06340 |
| `pfm_amplitude` | 18.7397 | 18.6236 | -0.1160 | 0.06697 | 0.06738 |
| `stem` | 16.5890 | 16.7472 | +0.1582 | 0.09851 | 0.09622 |
| `topography` | 18.5907 | 18.5086 | -0.0820 | 0.06738 | 0.06824 |
| **5-cell macro** | **18.9317** | **18.9611** | **+0.0294** | **0.06912** | **0.06866** |

- **Variant vs frozen (34-scan MAR, `development`):** `stack_gp_pnp_drunet_cutrts` improves MAR PSNR by `+0.30663` dB (`[+0.03498, +0.59814]`, WIN, `17/34` scans) and MAR CRPS by `-0.00310` (`[-0.00527, -0.00126]`, WIN, `23/34` scans; driven by `cutoff_22` `+0.91989` dB / `-0.00930` CRPS), ties CalErr and Cov90, and slightly lowers `u_r` (`-0.01606 [-0.03600, -0.00041]`, `0.58108` vs `0.59714`).
- **Variant vs Reddy and Kalinin (2026) method (34-scan MAR, `development`):** Against raw uncalibrated `kalman_rts_fixed` (native uncalibrated RTS std), CRPS `-0.00017` (`[-0.00185, +0.00169]`, **TIE**, `18/34` scans), PSNR `+0.44481` dB (`[-0.30033, +1.11707]`, **TIE**), while winning CalErr (`-0.04294 [-0.07819, -0.01512]`, **WIN**), Cov90 (`-0.05129 [-0.09759, -0.01467]`, **WIN**), and `u_r` (`+0.04220 [+0.01540, +0.06767]`, **WIN**). Against equal-UQ `kalman_noB_uq`, PSNR (`+0.44481` dB `[-0.30033, +1.11707]`, **TIE**) and CRPS (`-0.00099 [-0.00225, +0.00034]`, **TIE**) remain ties, CalErr is a **WIN** (`-0.01037 [-0.02068, -0.00131]`), and **Cov90 (`-0.01223 [-0.02735, +0.00064]`, TIE) and `u_r` (`+0.00440 [-0.01817, +0.02909]`, TIE) are TIEs**.
- **Optional control with cutoff choice (`gp_mlfit_pnp_drunet_cutrts`, `development`):** Adding the same cutoff choice to the control also closes its MAR CRPS gap against `kalman_rts_fixed` to `+0.00159` (`[-0.00085, +0.00452]`, **TIE**; improving control MAR PSNR `+0.53789` dB and offline cutoff PSNR `+0.22156` dB), confirming part of the gain comes from adding Kalman-RTS to cutoff. Against that upgraded control, `stack_gp_pnp_drunet_cutrts` still wins MAR PSNR (`+0.55487` dB `[+0.17771, +0.94120]`, `24/34`), CRPS (`-0.00176 [-0.00404, -0.00015]`, `22/34`), Cov90 (`-0.01010`), and `u_r` (`+0.02817`), with CalErr TIE (`-0.00221`).

## 10. Side Study `sigma-gp`: Restore `gp_sd` / `gp_gap` in Stage-2 σ Head (`development`, `KEEP`, `0` Server Calls)

Pre-registered at `PREREG_SIGMAGP.md` (commit `449b436` committed strictly before any code edit or scored run; default-off flag `use_gp_unc_feats=False` in `drunet_fwsp/method_drunet_fwsp.py` committed at `05c792c`; same-host remote CPU runs executed with `<= 6` thread-pinned workers and GPU disabled; `0` hidden-truth server calls, `1` `development / second look` `BLIND_LOOKS.md` row for §10.2's 34-scan MAR scoring — root `BLIND_LOOKS.md` row 23 & `better_method/BLIND_LOOKS.md` row 5; `cutrts` §9.2 recorded at root row 22 & local row 4). **All numbers in this section are strictly `development`**; the frozen headline method (`stack_gp_pnp_drunet` @ `649bfaa`) and its committed numbers in §§1–8 remain unchanged byte-for-byte.

### 10.1 Primary Same-Host Remote CPU Evaluation (Frozen 396-Case Offline Set, `logs/offline_396_sigmagp_per_case.csv.gz`, `development`)

Evaluated across all `396` cases (`81` sources, `30` cells = `25` non-cutoff + `5` cutoff; stratified 81-source clustered bootstrap `B=10,000, seed=20261217`):

| Arm (`development`, same-host CPU) | PSNR (dB) | CRPS | CalErr | Cov90 | u_r (30 cells) | u_r (25 non-cutoff) | Lakes Deep-Int Cov90 (>2 px) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `stack_gp_pnp_drunet` | 29.72920 | 0.02999 | 0.04910 | 0.88422 | 0.29272 | 0.30974 | 0.82500 |
| `stack_gp_pnp_drunet_sigmagp` | 29.72920 | 0.02995 | 0.04740 | 0.88466 | 0.29951 | 0.31789 | 0.83271 |

- **Pre-registered Keep Bars (`PREREG_SIGMAGP.md`, `development`) — Verdict: `KEEP`** (5/5 bars pass):
  - **B0 (`max |Δμ| = 0` on every case):** **PASS** — `0.0e+00` across all `396` offline cases (`logs/offline_396_sigmagp_per_case.csv.gz`) and `0.0e+00` across all `102` 34-scan MAR cases (`logs/ood_34_mar_sigmagp_per_case.csv.gz`; independent-call parity check `0.0e+00` across all 5 modalities + cutoff).
  - **B1 (396 set, non-cutoff `u_r` variant − frozen > 0, 95% CI > 0):** **PASS** — `0.31789` vs `0.30974`, paired diff `+0.00815` (`[+0.00618, +0.01024]`, `19/25` non-cutoff cells; 30-cell macro `+0.00679 [+0.00515, +0.00854]`).
  - **B2 (396 set, macro CRPS change <= +0.5%):** **PASS** — `0.02995` vs `0.02999`, relative change `-0.113%` (`-0.000034 [-0.000051, -0.000018]`).
  - **B3 (396 set, macro CalErr change <= +0.002):** **PASS** — `0.04740` vs `0.04910`, paired diff `-0.00170` (`[-0.00291, -0.00035]`).
  - **B4 (396 set, `lakes` deep-interior Cov90 `> 2 px` does not fall):** **PASS** — `0.83271` vs same-host frozen `0.82500`, paired diff `+0.00771` (`[+0.00062, +0.01548]`, `n = 63` lakes cases; committed `v4_blocker_fixes/logs/edge_interior_cov90_396.csv` for `trust_the_fill_v4` is `0.83753`).
- **Matched same-host control subset (`250/396` non-cutoff cases across `54` sources; stopped cleanly before the quiet window — reported as a subset):** `gp_mlfit_pnp_drunet` completed `250` non-cutoff cases (`55` AFM, `55` PFM, `130` topography, `10` KPFM) in `logs/offline_396_sigmagp_per_case.csv.gz`. Across these `250` matched cases:

| Arm (`development`, 250/396 non-cutoff subset) | PSNR (dB) | CRPS | CalErr | Cov90 | u_r |
|---|---:|---:|---:|---:|---:|
| `stack_gp_pnp_drunet` | 36.04945 | 0.01385 | 0.05368 | 0.88839 | 0.40182 |
| `stack_gp_pnp_drunet_sigmagp` | 36.04945 | 0.01380 | 0.05085 | 0.89003 | 0.41431 |
| `gp_mlfit_pnp_drunet` | 35.93319 | 0.01399 | 0.05205 | 0.89661 | 0.41691 |

### 10.2 Secondary `development` Row: 34 External Scans MAR (`102` Cases, `logs/ood_34_mar_sigmagp_per_case.csv.gz`)

All three arms completed `102/102` MAR cases (`34` scans × `3` MAR masks) on the same remote CPU host (`B=10,000, seed=20261217`; exact parity cross-check against `logs/ood_127b_better_per_case.csv.gz`: `max |diff| <= 4.163e-17` on frozen and control):

| Arm (`development`, 34-scan MAR 102 cases) | PSNR (dB) | CRPS | CalErr | Cov90 | u_r |
|---|---:|---:|---:|---:|---:|
| `stack_gp_pnp_drunet` | 31.03704 | 0.02174 | 0.11596 | 0.90945 | 0.59714 |
| `stack_gp_pnp_drunet_sigmagp` | 31.03704 | 0.02173 | 0.11407 | 0.91167 | 0.59827 |
| `gp_mlfit_pnp_drunet` | 30.25091 | 0.02655 | 0.11923 | 0.90865 | 0.52831 |

- **`stack_gp_pnp_drunet_sigmagp − stack_gp_pnp_drunet` (34-scan MAR `102` cases, `development`):** `u_r +0.00113 [-0.00129, +0.00364]` (**TIE**, `18/0/16` scans), `Cov90` `0.91167` vs `0.90945` (`Δ|Cov90 - 0.90| = -0.00224 [-0.00423, -0.00042]`, **WIN**, `21/0/13` scans), `CRPS -0.00001 [-0.00002, +0.00000]` (**TIE**), `CalErr -0.00189 [-0.00426, +0.00032]` (**TIE**), `PSNR +0.00000` (`0.0e+00` max `|Δμ|`).
- **Non-cutoff MAR (`68` cases, `34 × 2`, `development`):** `stack_gp_pnp_drunet_sigmagp` reaches `u_r 0.54728` vs frozen `0.54559` (`+0.00169 [-0.00194, +0.00547]`, **TIE**) and `Cov90 0.88452` vs frozen `0.88119` (`Δ|Cov90 - 0.90| = -0.00328 [-0.00649, -0.00025]`, **WIN**); vs control `gp_mlfit_pnp_drunet` (`u_r 0.51820`), `variant − control` `u_r` is `+0.02909 [+0.00004, +0.05727]` (**WIN**, `24/0/10` scans, vs frozen − control `+0.02740 [-0.00283, +0.05655]` **TIE**).

## 11. Promoted Default: DPIR 8-Step Noise-Aware HQS + PGSE (`hqs_mode="dpir_hqs8"`, `development`, `KEEP`, 5 Server Calls)

Pre-registered at `PREREG_NEXT.md` (commit `466ea7d` before code or scored runs; implementation in `drunet_fwsp/method_drunet_fwsp.py` frozen at `3af262c` / `890c790`; promoted to default `hqs_mode="dpir_hqs8"` on `promote-127-hqs8` after owner approval on 17 Dec 2026; `0` 34-scan OOD calls — confirmatory look spent). Replaces the 3-step hard-projection HQS loop with Zhang et al. (2021) DPIR-faithful 8-step log-spaced noise-aware soft data fidelity (`rho_k = 0.23 * sig_obs_01^2 / sigma_k^2`, `sig_obs_01` estimated strictly from observed pixels) and periodic D4 dihedral PGSE (`k % 8`, cutoff branch bypassed identically with `0.000e+00` diff). Verified by pure-stdlib `next_dpir_hqs/replay_next_dpir_hqs.py --replay`.

### 11.1 Offline 396-Case Keep-Bar Evaluation (`next_dpir_hqs/logs/offline_396_dpir_hqs8_per_case.csv.gz`, `development`)

| Arm (`development`, 396 offline cases) | PSNR (dB) | SSIM | NRMSE | NMAE | Pearson | CRPS | CalErr | Cov90 | u_r |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `anchor_stack_gp_pnp_drunet` (`hqs_mode="anchor"`) | 29.72924 | 0.71105 | 0.05453 | 0.04145 | 0.77553 | 0.02999 | 0.04929 | 0.88423 | 0.29272 |
| `stack_gp_pnp_drunet_dpir_hqs8` (`hqs_mode="dpir_hqs8"`) | 29.79520 | 0.71230 | 0.05433 | 0.04132 | 0.77686 | 0.02989 | 0.04812 | 0.88508 | 0.28914 |

- **Pre-registered Keep Bars (`PREREG_NEXT.md`, 81-source clustered bootstrap `B=10,000, seed=20261217`, `development`) — Verdict: `KEEP` (5/5 pass):**
  - **K0 (anchor repro `<= 1e-6`):** PASS (`max |diff| = 0.000e+00` across `396 × 9`).
  - **K1 (30-cell macro PSNR 95% CI lo > 0):** PASS (`+0.06595 dB [+0.04272, +0.09245]`, `21W/5T/4L`; 25 non-cutoff `+0.07914 dB [+0.05126, +0.11094]`).
  - **K2 (30-cell macro CRPS 95% CI hi <= 0):** PASS (`-0.000104 [-0.000181, -0.000045]`, `17W/5T/8L`).
  - **K3 (no cell worse than `-0.20 dB`):** PASS (`worst = kpfm/dropped_pixels -0.12032 dB`; `best = topography/blobs +0.24500 dB`).
  - **K4 (integrity):** PASS (`reset_ok = 396/396` both arms, `cutoff_max_diff = 0.000e+00`).
  - **Disclosed offline trade-off:** `unc_err_corr` (`u_r`) decreases `-0.00357 [-0.00574, -0.00145]` (`0.29272 -> 0.28914`).

### 11.2 Official 122-Image Development Server Evaluation (`next_dpir_hqs/logs/server_query_log_dpir_hqs8.json`, `development / second look`, 5 Calls, `BLIND_LOOKS.md` Row 24)

5 calls (`2026-12-17T15:51:12Z`–`15:51:22Z`, `maps_per_group=0`, `1` attempt each, frozen `890c790`, `122/122` `reset_ok=1` and `use_cal=1`; `next_dpir_hqs/logs/infer_122_dpir_hqs8_per_image.csv`: mean `6.889` s/img, median `7.340` s, max `11.193` s, sum `840.47` s on remote GPU host; `11` / `1,655,409` missing pixels at `[obs_lo, obs_hi]`). Paired 30-cell bootstrap uses `B=10,000, seed=20261216`:

| Method (122-img dev server, `development`) | PSNR (dB) | SSIM | NRMSE | NMAE | Pearson | CRPS | CalErr | Cov90 | u_r |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `stack_gp_pnp_drunet_dpir_hqs8` (promoted default) | 30.59490 | 0.72121 | 0.05252 | 0.03975 | 0.79226 | 0.02890 | 0.03902 | 0.90155 | 0.28662 |
| `stack_gp_pnp_drunet` (prior 3-step anchor) | 30.52759 | 0.71939 | 0.05274 | 0.03988 | 0.78907 | 0.02899 | 0.03820 | 0.90053 | 0.29306 |
| `gp_mlfit_pnp_drunet` (3-step GP control) | 30.34635 | 0.71048 | 0.05434 | 0.04100 | 0.77189 | 0.02964 | 0.03527 | 0.90317 | 0.30043 |

- **`stack_gp_pnp_drunet_dpir_hqs8 − stack_gp_pnp_drunet` (30 cells, `development`):** PSNR `+0.06731` dB (`[+0.01042, +0.13382]`, `16W/5T/9L`; 25 non-cutoff `+0.08077 [+0.01400, +0.16067]`, 5 cutoff `0.000e+00`), NRMSE `-0.00022` (`[-0.00049, -0.00001]`, `15W/5T/10L`), Pearson `+0.00318` (`[+0.00010, +0.00762]`, `14W/5T/11L`), SSIM `+0.00183` (`[-0.00020, +0.00450]`), NMAE `-0.00012` (`[-0.00034, +0.00004]`), CRPS `-0.00008` (`[-0.00022, +0.00003]`, `13W/5T/12L`), CalErr `+0.00082` (`[-0.00110, +0.00337]`), Cov90 `+0.00102` (`[-0.00099, +0.00322]`), and **`u_r` loss `-0.00644` (`[-0.01096, -0.00248]`, `8W/5T/17L`)**. Worst cell: `kpfm/dropped_pixels` (`-0.12665` dB); best cell: `pfm_amplitude/blobs` (`+0.60588` dB).
- **`stack_gp_pnp_drunet_dpir_hqs8 − gp_mlfit_pnp_drunet` (30 cells, `development`; unequal-wrapper disclosure — control uses 3-step `anchor` HQS):** PSNR `+0.24855` dB (`[+0.14345, +0.36278]`, `25/30` cells; 25 non-cutoff `+0.20789 [+0.10570, +0.31904]`, `20/25`; 5 cutoff `+0.45182`, `5/5`), CRPS `-0.00074` (`[-0.00129, -0.00031]`, `22/30`), SSIM `+0.01073` (`[+0.00545, +0.01683]`, `24/30`), NRMSE `-0.00182`, NMAE `-0.00125`, Pearson `+0.02036`, CalErr tie (`+0.00376 [-0.00093, +0.00991]`), Cov90 tie (`-0.00162 [-0.00729, +0.00292]`), and **`u_r` loss `-0.01381` (`[-0.02247, -0.00459]`, `9/30`)**. Re-scoring `gp_mlfit_pnp_drunet` with 8-step `dpir_hqs8` is required to restore strict equal-wrapper parity.
