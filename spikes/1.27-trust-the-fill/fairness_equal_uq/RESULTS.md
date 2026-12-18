# Results: equal-footing uncertainty control (fairness audit fix #3)

Open BLOCKERs disclosed as limits: **E-6** (equal-wrapper `gp_mlfit_pnp_drunet` with analytic GP `ana_own` is now server-scored at frozen `ca68fc5` in `../better_method/RESULTS.md`; pure-`noB` Tier-1 equal-UQ controls remain offline-only; server rows for non-Stage-2 baselines use different UQ heads) and **E-7** (per-cell server feedback informed `stack_gp_pnp_drunet` selection; Bragg `p2 > 35.0` and mask-classifier thresholds set transductively on the 122 masked inputs/manifests; `95` logged + `35` unlogged = `130` cumulative server calls mean 122-image development-server numbers are not a clean held-out estimate; see `../../../BLIND_LOOKS.md`).

Protocol: [PREREG.md](PREREG.md), committed before any run (commit `f0ed825`). One offline
396-case pass, then one development-server pass of 10 calls (2 methods x 5 modalities, 1 attempt
each, 0 retries, 0 failures, `maps_per_group = 0`; development / second look). Nothing was tuned after any result.

## Answer

Two baseline fills were given our own Tier-1 spatial uncertainty head, unchanged:
`biharmonic_spatial_uq` and `kalman_rts_fixed_spatial_uq` (Kalman-RTS with p00 = 25.0).

| Claim in the package | Against the committed baselines | Against the equal-footing baselines |
|---|---|---|
| Tier 1 `trust_the_fill`, macro metrics won | 9 of 9 | **7 of 9** vs both (8 of 9 vs biharmonic, 7 of 9 vs Kalman) |
| Tier 1, CRPS cells won (of 30) | 30 vs `kalman_rts_fixed`, 28 vs all | **28 of 30** vs both (28 vs biharmonic, 30 vs Kalman) |
| Tier 2 `pnp_drunet`, macro metrics won | 9 of 9 | **7 of 9** vs both (8 of 9 vs biharmonic, 7 of 9 vs Kalman) |
| Tier 2, CRPS cells won (of 30) | 30 vs `kalman_rts_fixed`, 28 vs all | **29 of 30** vs both (29 vs biharmonic, 30 vs Kalman) |

- **Lost under equal footing:** `u_r` (correlation of the predicted std with the actual
  error), against both baselines. With our head, the baselines reach macro `u_r` 0.3797
  (biharmonic) and 0.3423 (Kalman); Tier 1 has 0.2925 and Tier 2 0.2941.
- **Also lost:** CalErr (mean gap between nominal and actual coverage at 50/80/90/95 %)
  against the Kalman baseline: 0.0373 vs Tier 1 0.0403 and Tier 2 0.0393.
- **Kept:** the 5 accuracy metrics (PSNR, SSIM, NRMSE, NMAE, Pearson) are unchanged, because
  the means are identical; CRPS (the main probabilistic score); and Cov90 (share of pixels
  inside the 90 % interval, closest to 0.90 wins), on which Tier 1 is 0.9011, biharmonic
  0.8976 and Kalman 0.9032.
- **Small margin on Cov90:** Tier 1 is 0.0011 from 0.90 and the baselines 0.0024 and 0.0032.
  Per cell, Tier 1 wins only 14 and 13 of 30 Cov90 cells (Tier 2: 15 and 14). Treat the
  macro Cov90 win as narrow; the clear survivors are the 5 accuracy metrics and CRPS.
- **Lost CRPS cells:**
  - Tier 1 loses to `biharmonic_spatial_uq` on `afm_height/lakes` (0.01856 vs 0.01812) and
    `topography/blobs` (0.00783 vs 0.00780).
  - Tier 2 loses on `afm_height/lakes` (0.01834 vs 0.01812).
- **What this means:** the CRPS lead of Tier 1 and Tier 2 mostly comes from the better fill,
  since it remains in 28 to 30 of 30 cells when the baselines get the same head. The macro
  `u_r` lead and the CalErr lead over the Kalman baseline came from the uncertainty head, not
  the fill. Fed to the same head, baseline fills give a std that tracks their own errors better
  than Tier 1's std tracks Tier 1's errors.
  - A possible reason, *not tested here*: the baselines' errors are larger and grow more
    regularly with distance from observed pixels, which the head's geometric features predict.

## Disclosures

- **Features shared with Tier 1.** The head's feature fields are Tier 1's own, unchanged and
  bit-identical. They include the spread between Tier 1's physics candidates (biharmonic,
  screened-harmonic SPDE, Kalman-RTS, and on `cutoff` three Whittle-Matern variants) and a
  signal proxy built from Tier 1's mean. The baselines therefore receive information from
  Tier 1's candidate set through the std. This is the generous reading of "same head",
  agreed with the project lead before any run. Only the residuals the head is fitted to come
  from the baseline fill.
- **Small-holdout fallback.** When the observed-pixel holdout has fewer than 40 pixels, Tier 1
  uses a fixed fallback std, and the control returns that same Tier-1 std.
  - Server: 0 of 122 images.
  - Offline: 80 of 396 cases. All are synthetic `dropped_pixels` or `scan_lines` masks
    which the mask classifier labels `lakes`; the `lakes` holdout then finds fewer than 40
    pixels. Why the classifier picks `lakes` on these cases was not checked.
- **One aborted offline launch.** The first offline launch was stopped by hand after about 10
  minutes. The machine had a load average near 240, and the job runner used here stops
  background jobs after 30 minutes. That launch wrote no file and no metric was read from it. It was relaunched once,
  detached, and this is the pass recorded in `logs/`.
- **Server calls on record for Challenge 1.27:** 35 in `../logs/server_query_log.json`, 5 in
  `../drunet_fwsp/logs/server_query_log_pnp.json`, and 10 here. That is 50 logged calls (85
  including the earlier 35-call triage sweep that is not in any ledger). Both earlier ledgers
  are byte-identical before and after this pass (SHA-256 checked).

## Frozen code

`PREREG.md`, `equal_uq.py`, `run_offline_396.py` and `run_server_once.py` are byte-identical
to the pre-registration commit `f0ed825` (`git diff f0ed825 -- <these 4 files>` is empty).
Files added after it: `README.md`, `RESULTS.md`, `replay_equal_uq.py`, `logs/`.

## Integrity checks

All passed. Values are max |difference| over all 396 offline cases.

| Check | Result |
|---|---|
| Equal-UQ means vs committed `biharmonic_cal` / `kalman_rts_fixed` means (offline) | 0.0 / 0.0 |
| Head fitted to Tier 1's own residuals vs Tier 1's std (offline) | 0.0 |
| Missing pixels NaN vs 0.0 vs +1e6, mean and std, both methods (offline) | 0.0 / 0.0 |
| Non-finite outputs or negative std (offline) | 0 cases |
| Holdout clip (method.py:731) changed any baseline holdout pixel | 0 pixels |
| Server: mean-only metrics vs committed `biharmonic_cal` / `kalman_rts_fixed` responses, all 30 cells + overall | 0.0 / 0.0 |

## Offline 396-case pass (self-masked, 0 server calls; macro over 5 modalities)

Reported for completeness; it was not a gate.

| Method | PSNR | CRPS | CalErr | Cov90 | u_r |
|---|---:|---:|---:|---:|---:|
| `biharmonic_cal` | 27.89 | 0.0472 | 0.1338 | 0.8124 | 0.1895 |
| `biharmonic_spatial_uq` | 27.89 | 0.0447 | 0.0788 | 0.8774 | 0.3431 |
| `kalman_rts_fixed` | 28.00 | 0.0363 | 0.0792 | 0.8688 | 0.2409 |
| `kalman_rts_fixed_spatial_uq` | 28.00 | 0.0357 | 0.0653 | 0.8800 | 0.3271 |
| `trust_the_fill` (Tier 1) | 29.11 | 0.0310 | 0.0643 | 0.8809 | 0.2902 |

## Development-server tables (122 images; development / second look)

Macro = mean over the 5 modalities of the server's `overall` value. Win = strictly better
at full precision: higher PSNR/SSIM/Pearson/`u_r`, lower NRMSE/NMAE/CRPS/CalErr, Cov90 closer
to 0.90. "vs both" = better than both equal-UQ baselines. `bih_uq` = `biharmonic_spatial_uq`,
`kal_uq` = `kalman_rts_fixed_spatial_uq`.

<!-- tables generated by replay_equal_uq.py --build; checked verbatim by --replay -->

**Table A. Macro means over 5 modalities, development server, 122 images (1/2: accuracy)**

| Method | What it is | PSNR | SSIM | NRMSE | NMAE |
|---|---|---:|---:|---:|---:|
| `biharmonic_cal` | biharmonic fill + 1-param EDT std (committed) | 28.09 | 0.6963 | 0.0806 | 0.0629 |
| `kalman_rts_fixed` | Kalman p00=25 fill + 1-param std (committed) | 28.59 | 0.6942 | 0.0633 | 0.0478 |
| `biharmonic_spatial_uq` | biharmonic fill + Tier-1 head (this control) | 28.09 | 0.6963 | 0.0806 | 0.0629 |
| `kalman_rts_fixed_spatial_uq` | Kalman p00=25 fill + Tier-1 head (this control) | 28.59 | 0.6942 | 0.0633 | 0.0478 |
| `trust_the_fill` | Tier 1 | 29.77 | 0.7128 | 0.0541 | 0.0410 |
| `pnp_drunet` | Tier 2 | 30.20 | 0.7170 | 0.0530 | 0.0402 |

**Table A (2/2: structure and uncertainty)**

| Method | Pearson | CRPS | CalErr | Cov90 | u_r |
|---|---:|---:|---:|---:|---:|
| `biharmonic_cal` | 0.7357 | 0.0469 | 0.0725 | 0.8707 | 0.2106 |
| `kalman_rts_fixed` | 0.7456 | 0.0349 | 0.0521 | 0.8779 | 0.2497 |
| `biharmonic_spatial_uq` | 0.7357 | 0.0451 | 0.0498 | 0.8976 | 0.3797 |
| `kalman_rts_fixed_spatial_uq` | 0.7456 | 0.0345 | 0.0373 | 0.9032 | 0.3423 |
| `trust_the_fill` | 0.7843 | 0.0298 | 0.0403 | 0.9011 | 0.2925 |
| `pnp_drunet` | 0.7878 | 0.0292 | 0.0393 | 0.9014 | 0.2941 |

**Table B. What survives equal footing (wins of ours over the equal-UQ baseline)**

| Pairing | Macro metrics won (of 9) | Macro metrics not won | CRPS cells W/T/L (of 30) |
|---|---:|---|---:|
| `trust_the_fill_vs_biharmonic_spatial_uq` | 8 | u_r | 28/0/2 |
| `trust_the_fill_vs_kalman_rts_fixed_spatial_uq` | 7 | CalErr, u_r | 30/0/0 |
| `trust_the_fill_vs_both` | 7 | CalErr, u_r | 28/0/2 |
| `pnp_drunet_vs_biharmonic_spatial_uq` | 8 | u_r | 29/0/1 |
| `pnp_drunet_vs_kalman_rts_fixed_spatial_uq` | 7 | CalErr, u_r | 30/0/0 |
| `pnp_drunet_vs_both` | 7 | CalErr, u_r | 29/0/1 |

**Table C. 30-cell wins of ours, all 9 metrics (wins of 30; ties and losses in the JSON)**

| Metric | Tier 1 vs bih_uq | Tier 1 vs kal_uq | Tier 2 vs bih_uq | Tier 2 vs kal_uq |
|---|---:|---:|---:|---:|
| PSNR | 26 | 30 | 28 | 30 |
| SSIM | 25 | 28 | 27 | 28 |
| NRMSE | 25 | 30 | 28 | 30 |
| NMAE | 28 | 30 | 28 | 30 |
| Pearson | 26 | 30 | 29 | 30 |
| CRPS | 28 | 30 | 29 | 30 |
| CalErr | 20 | 12 | 20 | 15 |
| Cov90 | 14 | 13 | 15 | 14 |
| u_r | 7 | 5 | 7 | 6 |

**Table D. CRPS by modality (server `overall`)**

| Modality | bih_uq | kal_uq | Tier 1 | Tier 2 |
|---|---:|---:|---:|---:|
| afm_height | 0.0197 | 0.0153 | 0.0142 | 0.0140 |
| pfm_amplitude | 0.0452 | 0.0337 | 0.0304 | 0.0292 |
| topography | 0.0321 | 0.0302 | 0.0227 | 0.0223 |
| kpfm | 0.0637 | 0.0398 | 0.0347 | 0.0337 |
| stem | 0.0648 | 0.0536 | 0.0471 | 0.0467 |

## Replay

```bash
env -i /usr/bin/python3 -O spikes/1.27-trust-the-fill/fairness_equal_uq/replay_equal_uq.py --replay
```

Pure stdlib. It checks the SHA-256 of every pinned file, re-derives every table above from
the verbatim server responses, and re-derives the offline macro values from the per-case CSV.
It exits 0 on success and 1 on any mismatch.
