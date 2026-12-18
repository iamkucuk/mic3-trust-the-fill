# Trust the Fill: two-tier microscopy inpainting with self-supervised uncertainty

## 1. Problem, prior work, and method

Scanning probe microscopy and sparse scanning transmission electron microscopy (STEM; Nicholls et al., 2022) lose pixels to skipped lines, voids, and early cutoffs. Scanning fewer pixels lowers tip wear, dose, and scan time, yet microscopes still need calibrated native-unit uncertainty to separate interpolation from extrapolation. This benchmark evaluates mean and uncertainty maps across 122 real scans spanning five modalities—atomic force microscopy (AFM) height, piezoresponse force microscopy (PFM) amplitude, Kelvin probe force microscopy (KPFM), topography, and STEM—at 79.3% mean acquired.

Single-model baselines struggle across gap shapes: line-by-line Kalman-Rauch-Tung-Striebel (Kalman-RTS) smoothing (Reddy and Kalinin, 2026) smears lost bands, while standalone two-dimensional (2D) Matérn Gaussian process (GP) regression (Kelley et al., 2020; Ziatdinov et al., 2020) misses periodic lattices. I built Trust the Fill, a two-tier pipeline pairing a training-free CPU physics solver with an optional GPU stage and out-of-fold uncertainty (Figure 1). Pure-CPU Tier 1 routes by gap shape across spline, diffusion, Kalman-RTS, cutoff, and Bragg-gated geometric phase analysis (GPA) solvers (Hÿtch et al., 1998), calibrating uncertainty via two-fold spatial cross-fitting (Ye et al., 2025). The optional eight-step GPU headline blends 2D GP into Tier 1 before a frozen zero-shot DRUNet denoiser (Zhang et al., 2022), skipping cutoffs.

![**Figure 1.** Trust the Fill pairs a training-free CPU physics solver with an optional GPU stage against equal-mask baselines (**a**–**b**): CPU Tier 1 (green), GPU headline with 2D GP and eight-step DRUNet (blue), cutoff/CPU bypass (dashed green), and uncertainty (orange).](figures/fig1_system_diagram_127.png)

## 2. Speed, crystal routing, and real-scan evidence

On one CPU thread, Tier 1 runs in 0.74 s median (faster than standalone 2D Matérn GP; full timings in the README), while the eight-step GPU headline averages 6.89 s per scan on a remote GPU machine. Standardizing from observed pixels preserves native units and rejects malformed or constant inputs, and the gap router matches every development mask. The Bragg detector activates lattice lock-in on 16 of 19 STEM scans with zero probe-scan false triggers. On self-masked offline Tier 1 STEM cases, lock-in lifts peak signal-to-noise ratio (PSNR) from 22.18 to 22.36 dB (Figure 2).

![**Figure 2.** Real unmodified reconstructions on two pinned near-median self-masked development cases (zero server leakage); columns b to d share one colour scale per row, and the last two columns show the headline's predicted standard deviation (σ) and true error. In **a** and **g**, cyan marks hidden pixels that are scored and navy marks pixels missing from the original scan. Top (**a** to **f**): HAADF-STEM moiré early cutoff (rank 6/12): Kalman-RTS (16.88 dB, SSIM 0.108) smears stripes, while 2D GPA lock-in continues the lattice (19.67 dB vs 18.85 dB with lock-in off; SSIM 0.335; 90% coverage 0.913, calibration error 0.0178); the headline bypasses DRUNet on early cutoffs, so its fill equals Tier 1 exactly. Bottom (**g** to **l**): PFM amplitude with voids (rank 6/11; the only pinned case without an early cutoff, so DRUNet runs): Kalman-RTS 24.87 dB, Tier 1 25.22 dB, headline 25.33 dB (90% coverage 0.849, calibration error 0.0450). Scale bars: 64 px.](figures/fig2_side_by_side_127.png)

## 3. Benchmark accuracy and uncertainty calibration

On the 122-scan development server (development; chosen with server feedback), the eight-step GPU headline leads every baseline (Table 1, Figure 3). Against Kalman-RTS (Reddy and Kalinin, 2026), it gains +2.01 dB PSNR across all 30 modality-mask cells. It cuts continuous ranked probability score (CRPS) by 17.2% with 0.0390 calibration error.

**Table 1.** The eight-step GPU headline leads every baseline on the 122-scan development server (30 cells: five modalities × six masks; 79.3% acquired; development). Arrows show better direction; SSIM is structural similarity index; 90% coverage targets 0.90; gains are computed before rounding; full nine-metric tables are in the README.

| Method | PSNR (dB) ↑ | SSIM ↑ | CRPS ↓ | 90% coverage | Gain vs Kalman-RTS (dB) ↑ |
|---|---:|---:|---:|---:|---:|
| **Trust the Fill, 8-step GPU headline** | **30.59** | **0.7212** | **0.0289** | **0.9016** | **+2.01** |
| 8-step GP + DRUNet (no physics) | 30.46 | 0.7146 | 0.0294 | 0.9044 | +1.87 |
| Trust the Fill, 3-step GPU | 30.53 | 0.7194 | 0.0290 | 0.9005 | +1.94 |
| CPU physics + DRUNet (no GP ablation) | 30.19 | 0.7170 | 0.0292 | 0.9023 | +1.60 |
| Standalone 2D Matérn GP | 30.06 | 0.7062 | 0.0302 | 0.9055 | +1.47 |
| **Tier 1 (CPU physics, zero weights)** | 29.76 | 0.7128 | 0.0298 | 0.9037 | +1.17 |
| Kalman-RTS re-implementation (Reddy and Kalinin, 2026) | 28.59 | 0.6942 | 0.0349 | 0.8779 | 0.00 |

Adding physics beats an equal-depth eight-step GP and DRUNet control, raising PSNR by +0.14 dB overall and +0.452 dB on cutoffs (Table 2). Over standalone 2D Matérn GP, the headline adds +0.54 dB PSNR and cuts CRPS by 4.1%. Without neural weights, CPU Tier 1 beats Kalman-RTS on all 30 cells (+1.17 dB) and matches standalone GP (pairwise tables in README).

**Table 2.** Paired PSNR gains stay positive across baselines on 122 development scans (30 cells) and 34 external scans (pre-registered first look, 72.4% acquired). Bootstrap 95% intervals use 10,000 resamples; CRPS and nine-metric intervals live in the README.

| Comparison (method minus baseline) | Dataset | PSNR gain (dB) ↑ | 95% interval (dB) | Cases won |
|---|---|---:|---:|---:|
| **8-step GPU headline vs Kalman-RTS** | 122 development scans | **+2.01** | [+1.47, +2.59] | 30/30 |
| **8-step GPU headline vs standalone 2D Matérn GP** | 122 development scans | **+0.54** | [+0.37, +0.72] | 29/30 |
| **8-step GPU headline vs 8-step GP + DRUNet (no physics)** | 122 development scans | **+0.14** | [+0.05, +0.24] | 25/30 |
| **Tier 1 (CPU physics) vs Kalman-RTS** | 122 development scans | **+1.17** | [+0.81, +1.56] | 30/30 |
| **3-step GPU physics vs 3-step GP + DRUNet (no physics)** | 34 external scans | **+0.79** | [+0.28, +1.35] | 21/34 |

To preserve single-look integrity, the pre-registered external test locked the earlier three-step schedule on 34 scanning tunneling microscopy (STM) and scanning ion conductance microscopy (SICM) scans (72.4% acquired; eight-step was not re-scored there). Across those 102 random-gap cases, it reaches 31.04 dB PSNR and wins seven of nine metrics over the equal-depth no-physics control (Table 2, Figure 3). It cuts CRPS from 0.02655 to 0.02174 while keeping uncertainty coverage on target.

![**Figure 3.** Trust the Fill beats Kalman-RTS at every budget and improves over no-physics controls on development and external scans. **a**, PSNR gain over Kalman-RTS by budget and 30-cell mean for headline (blue) and Tier 1 (green); cutoffs match because DRUNet is bypassed. **b**, **c**, Paired PSNR gain and CRPS reduction with 95% bootstrap intervals (10,000 resamples) on 122 development and 34 external scans (pre-registered first look, orange).](figures/fig3_headline_comparison_127.png)

## 4. What this means for microscopists and verification

CPU workstations run Tier 1 directly for sub-second fills and native-unit uncertainty without neural weights; GPU labs can add 2D Matérn GP and eight-step frozen DRUNet (125 MB). Nine standard-library Python replay scripts in the MIT repository (https://github.com/iamkucuk/mic3-trust-the-fill) verify every logged metric and checksum offline.

**Citations:** Reddy and Kalinin (2026) arXiv:2609.10638; Kelley et al. (2020) arXiv:2004.11817; Ziatdinov et al. (2020) *npj Comput. Mater.* 6:127; Zhang et al. (2022) *IEEE TPAMI* 44(10):6360-6376; Nicholls et al. (2022) *Ultramicroscopy* 233:113451; Ye et al. (2025) arXiv:2507.14760; Hÿtch et al. (1998) *Ultramicroscopy* 74(3):131-146.
