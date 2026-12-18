# Experiment Record and Unadopted Ideas

This document tracks how Trust the Fill evolved across versions, summarizes all development-server queries, and records every variant that was tested and not adopted as the default.

## 1. Timeline and pre-hackathon preparation

Three early commits in the development repository predate the hackathon start (15 Dec 2026, 15:00 CET): the initial repository skeleton (14 Dec, 16:11 CET), the first pure-CPU Trust the Fill prototype with 2D GPA lock-in and calibrated uncertainty (15 Dec, 12:38 CET), and offline replay script fixes with citations (15 Dec, 13:03 CET).

## 2. Version progression (122-scan development benchmark)

Every score below is a **development** measurement on the 122-scan Challenge 1.27 scoring server (5 modalities averaged across 6 mask geometries). Complete timestamps, commits, and query logs are recorded in [BLIND_LOOKS.md](../BLIND_LOOKS.md).

| Version | Key change | PSNR (dB ↑) | CRPS (↓) | Calibration error (↓) | Uncertainty-error corr. (↑) |
|---|---|---:|---:|---:|---:|
| Tier 1 V3 (CPU) | Refined uncertainty head and Bragg lock-in | 29.77 | 0.0298 | 0.0403 | 0.2925 |
| Tier 1 v4 (CPU, shipped CPU tier) | Empirical variance feature + scan-axis directional roughness | 29.76 | 0.0298 | 0.0387 | 0.3080 |
| CPU physics + 3-step DRUNet (no GP) | Added frozen 3-step PnP-DRUNet on non-cutoff masks | 30.19 | 0.0292 | 0.0397 | 0.3004 |
| 3-step GPU (prior default) | Stacked ML-fit 2D Matérn GP into Tier 1 before 3-step DRUNet | 30.53 | 0.0290 | 0.0382 | 0.2931 |
| **8-step GPU (submitted default)** | Replaced 3-step hard projection with 8-step noise-aware DPIR HQS + periodic D4 symmetry | **30.59** | **0.0289** | 0.0390 | 0.2866 |

Across the three scored CPU Tier 1 milestones (V2 -> V3 -> v4), uncertainty-error correlation rose from 0.2677 to 0.2925 to 0.3080 while PSNR stayed steady (29.76 to 29.77 dB).

**Total development-server calls:** Across the main development line, 105 logged calls (7 committed ledgers) plus 35 unlogged early pre-milestone triage calls (no raw record exists; variants and dates unknown) total 140 historical calls. Including 10 logged calls for the 40-step side study committed on this branch and 10 logged calls on unmerged side branches brings the cross-branch total to 125 logged calls (160 historical calls total). Because of these repeated looks, 122-scan server scores are development estimates rather than a clean held-out estimate.

## 3. Ideas tried and not adopted

### 40-step two-network trajectory stack (not adopted; statistical tie with equal GP control)

Tested on two unmerged side branches with raw server logs committed for reproducibility (`replay_gp_ctl_hqs8.py --replay`). On non-cutoff masks, this wrapper runs 40 noise-aware HQS steps using two frozen grayscale DRUNet checkpoints (the standard checkpoint and DeepInverse's 26k fine-tuned grayscale checkpoint) and stacks intermediate trajectory horizons by out-of-fold validation; early cutoffs bypass the neural stage identically (`0.000e+00` difference).

- **Development-server result (122 scans, 0 external calls):** The 40-step stack reaches 30.69088 dB PSNR (0.02881 CRPS, 0.03984 calibration error, 0.90295 90% coverage, 0.28310 uncertainty-error correlation), gaining +0.09598 dB (+0.03872 to +0.16634 dB, 20 wins, 5 cutoff ties, 5 losses) and -0.000095 CRPS (-0.000185 to -0.000010) over the submitted 8-step method.
- **Why not adopted:** Running the standalone 2D Matérn GP inside the identical 40-step two-network wrapper (zero Tier 1 physics) reaches 30.60352 dB PSNR (0.02919 CRPS, 0.03520 calibration error, 0.90398 90% coverage, 0.29068 uncertainty-error correlation), a +0.14423 dB (+0.08136 to +0.22301 dB) lift over the 8-step GP control. Because the heavier wrapper lifted the no-physics GP control more than the physics stack, the equal-wrapper gap narrows to a statistical tie across all 30 cells (+0.08736 dB, 95% CI -0.00313 to +0.19527 dB, 23 wins, 7 losses; CRPS -0.000378, CI -0.000892 to +0.000002; uncertainty-error correlation -0.00758, CI -0.01596 to +0.00078) and worsens calibration error by +0.00465 (+0.00076 to +0.00951). On the 25 non-cutoff cells, PSNR (+0.01447 dB, CI -0.05202 to +0.06979 dB, 18 wins, 7 losses) and CRPS (-0.000109, CI -0.000478 to +0.000142) tie while uncertainty-error correlation drops by -0.01193 (-0.02003 to -0.00458, 5 wins, 20 losses); only the 5 cutoff cells keep their +0.45182 dB advantage. Runtime also increases to 9.7 s per image on GPU (9.749 s mean across 122 scans; 9.125 s for the GP control) and 362 s per image on 1 CPU core (362.046 s mean across 3 non-cutoff 256 x 256 scans, about 6 min per scan).

### Per-image analytic readout editing (FWSP; not adopted)

Tested offline on the 396-case validation set (`spikes/1.27-trust-the-fill/drunet_fwsp/README.md`). Applied up to 2 closed-form null-space-protected linear edits to the final 3 x 3 readout layer of DRUNet with exact per-image weight resets (396 of 396 resets verified). Added only +0.004 dB macro PSNR over frozen PnP-DRUNet (29.496 vs 29.492 dB) while slightly hurting scan-line PSNR (+0.310 vs +0.332 dB) and failing the zero-regression check on uncertainty-error correlation (-0.0007). Frozen PnP-DRUNet delivered 99% of the gain without editing any weights.

### Weighted conformal prediction wrapper for MNAR gaps (not adopted)

Tested on the 34 external scans during the early OOD study (`spikes/1.27-trust-the-fill/v4_blocker_fixes/RESULTS.md`). Instead of fixing missing-not-at-random under-coverage, it lowered external MNAR 90% coverage from 0.5856 to 0.4186 and crashed on 4 meandering MNAR masks that had fewer than 200 missing pixels (92 to 193 px). Removed and not shipped.

### MNAR uncertainty recalibration stage (not adopted)

Tested on a 25-case offline MNAR stress set (`spikes/1.27-trust-the-fill/better_method/RESULTS.md`). Degraded missing-at-random CRPS by +2.005%, failing its pre-registered pass bar, and was not shipped.

### Default-off cutoff Kalman-RTS member (not enabled by default)

Adds stabilized Kalman-RTS as a selectable member on early cutoffs (`0.0` difference when off; 0 server calls; verified by `replay_cutrts.py --replay`). On the 102 external random-gap cases (development look), it raises PSNR to 31.34 dB (+0.30663 dB over the frozen 3-step method) and brings CRPS to 0.01863 (tying Kalman-RTS at 0.01881, diff -0.00017, CI -0.00185 to +0.00169), at the cost of a -0.01606 drop in uncertainty-error correlation (0.58108 vs 0.59714). Across 81 offline cutoffs, it changes PSNR by +0.0294 dB and CRPS by -0.666%. Kept default-off because it was developed after viewing the 34 external scans.

### Default-off GP uncertainty features (not enabled by default)

Restores GP posterior standard deviation and gap features in the Stage 2 uncertainty head without changing the mean fill (`0.0` maximum fill difference; 0 server calls; verified by `replay_better.py --replay`). On the 396 offline cases (development look), it raises non-cutoff uncertainty-error correlation from 0.30974 to 0.31789 (+0.00815, 19 of 25 cells), shifts CRPS by -0.113%, shifts calibration error by -0.00170, and raises extended-void interior coverage from 0.82500 to 0.83271 (+0.00771). On the 102 external random-gap cases, uncertainty-error correlation (+0.00113), CRPS (-0.00001), and calibration error (-0.00189) tie while 90% coverage improves (0.91167 vs 0.90945). Kept default-off.

### Other offline stacking candidates (not adopted)

In the 396-case offline stacking screen (`replay_better.py --replay`), two alternative stacking candidates (Candidates 1 and 3) failed their pre-registered offline bars and were never sent to the development server; only Candidate 2 (GP stacked into Tier 1 before frozen DRUNet) passed and advanced.
