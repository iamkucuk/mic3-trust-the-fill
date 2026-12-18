# Trust the Fill

Masked microscopy scan -> filled image and per-pixel uncertainty in native channel units.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](spikes/1.27-trust-the-fill/requirements.txt)
[![Hardware: Runs on CPU](https://img.shields.io/badge/Hardware-Runs%20on%20CPU-brightgreen.svg)](#reproduce)
[![Summary PDF](https://img.shields.io/badge/Summary-2--page%20PDF-orange.svg)](SUMMARY.pdf)

Scanning probe and scanning transmission electron microscopes (STEM) often lose pixels to skipped lines, local voids, or early scan cutoffs. Acquiring fewer pixels lowers tip wear and electron dose while speeding up scans, yet filling those gaps without a calibrated error bar leaves no way to tell interpolation from extrapolation. Single-model fills break across gap shapes: line-by-line smoothing smears wide bands, and standalone Gaussian process (GP) regression misses periodic atomic lattices.

I built Trust the Fill as a two-tier solver that outputs both the filled image and a calibrated per-pixel standard deviation. On the 122-scan Challenge 1.27 development benchmark (5 modalities, 6 gap shapes, 79.3% mean acquired), the 8-step GPU default reaches 30.59 dB peak signal-to-noise ratio (PSNR) and 0.0289 continuous ranked probability score (CRPS), beating a Kalman-Rauch-Tung-Striebel (Kalman-RTS) re-implementation (Reddy and Kalinin, 2026) by +2.01 dB PSNR averaged across all 30 modality-mask cells (winning 30 of 30) and cutting CRPS by 17.2%. A training-free CPU tier runs in 0.74 s median per scan and beats Kalman-RTS by +1.17 dB averaged across all 30 cells (winning 30 of 30).

**Beyond accuracy** (development benchmark; times are seconds per scan on one CPU thread):

- **No training and no GPU for the CPU tier (Tier 1).** It uses no trained weights. Over all 122 scans it takes 0.96 s mean per scan, 3.52 s for the slowest scan, and 117.7 s in total.
- **Faster than the marginal-likelihood 2D Matérn GP baseline.** On the same 15 scans, one thread each, Tier 1 takes 0.756 s median per scan against 2.262 s for the GP (about 3.0x faster by median) and is faster on 13 of the 15 scans. The two timings come from separate runs; the logs do not show whether both used the same machine.

![Real HAADF-STEM early cutoff and PFM void reconstructions comparing Kalman-RTS, Tier 1 CPU, and the 8-step GPU method alongside predicted standard deviation and true error](spikes/1.27-trust-the-fill/submission_pack/figures/fig2_side_by_side_127.png)

*Unmodified reconstructions on two pinned near-median self-masked scans (scale bars: 64 px; cyan marks hidden scored pixels and navy marks pixels already missing from the scan). Top (a to f): HAADF-STEM moiré early cutoff (rank 6 of 12). Kalman-RTS smears stripes (16.88 dB, SSIM 0.108), while 2D geometric phase lock-in continues the crystal lattice (19.67 dB vs 18.85 dB with lock-in off, SSIM 0.335, 90% coverage 0.913, calibration error 0.0178); early cutoffs skip the neural stage so the 8-step fill equals Tier 1. Bottom (g to l): PFM amplitude with voids (rank 6 of 11). Kalman-RTS scores 24.87 dB, Tier 1 scores 25.22 dB, and the 8-step method scores 25.33 dB (90% coverage 0.849, calibration error 0.0450).*

[Summary PDF](SUMMARY.pdf) · [Demo Video](https://github.com/iamkucuk/mic3-trust-the-fill/releases/download/v1.0-submission/trust-the-fill-video.mp4) · [Benchmark Data](https://huggingface.co/spaces/adityaraghavan98/mic-hackathon-1.27-scoring) · [Full Results](docs/results.md)

## Results

Every row below is a **development** score on the 122-scan Challenge 1.27 server (mean across 5 modalities and 6 gap geometries = 30 cells, 79.3% mean acquired). Because I used feedback from these scans during method selection, these numbers are not a clean held-out estimate. To print the headline rows straight from the committed logs, run the command in [Reproduce](#reproduce) (`python3 -O spikes/1.27-trust-the-fill/better_method/next2_hier_stack/replay_gp_ctl_hqs8.py --replay`). Full 15-method and 9-metric tables, per-mask coverage, and offline benchmarks live in [docs/results.md](docs/results.md).

| Method | PSNR (dB, higher better) | SSIM (0 to 1, higher better) | CRPS (lower better) | 90% coverage (target 0.90) |
|---|---:|---:|---:|---:|
| **Trust the Fill, 8-step GPU (submitted default)** | **30.59** | **0.7212** | **0.0289** | 0.9016 |
| 8-step GP + DRUNet control (no physics) | 30.46 | 0.7146 | 0.0294 | 0.9044 |
| Trust the Fill, 3-step GPU (prior version) | 30.53 | 0.7194 | 0.0290 | 0.9005 |
| CPU physics + DRUNet (no GP ablation) | 30.19 | 0.7170 | 0.0292 | 0.9023 |
| Standalone 2D Matérn GP (Kelley et al., 2020; Ziatdinov et al., 2020) | 30.06 | 0.7062 | 0.0302 | 0.9055 |
| **Trust the Fill, Tier 1 (CPU only, zero weights)** | 29.76 | 0.7128 | 0.0298 | 0.9037 |
| Kalman-RTS re-implementation (Reddy and Kalinin, 2026) | 28.59 | 0.6942 | 0.0349 | 0.8779 |
| Linear interpolation floor | 26.95 | 0.6603 | 0.2842 | 0.9903 |

SSIM is structural similarity index; CRPS measures calibrated predictive error on normalized scan intensities. Paired 95% intervals below come from 10,000-resample paired bootstraps over the 30 modality-mask cells on the 122 development scans, or over the 34 scans on the external test:

- Over Kalman-RTS (Reddy and Kalinin, 2026), the 8-step GPU default gains +2.01 dB PSNR averaged across all 30 cells (+1.47 to +2.59 dB, 30 of 30 cells won) and cuts CRPS by 17.2%, with 0.0390 calibration error. Pure-CPU Tier 1 gains +1.17 dB averaged across all 30 cells (+0.81 to +1.56 dB, 30 of 30 cells won).
- Over standalone 2D Matérn GP (Kelley et al., 2020; Ziatdinov et al., 2020), the 8-step GPU default adds +0.54 dB PSNR (+0.37 to +0.72 dB, 29 of 30 cells) and cuts CRPS by 4.1%. Pure-CPU Tier 1 ties standalone GP overall (-0.30 dB, -0.70 to +0.05 dB) while running about 3.0x faster by median on the same 15 scans, one CPU thread each.
- Over the equal-depth 8-step GP + DRUNet control (no physics), adding the CPU physics stack raises PSNR by +0.14 dB (+0.05 to +0.24 dB, 25 of 30 cells) and by +0.452 dB across all 5 early-cutoff cells, while uncertainty-error correlation ties.
- On 34 external STM and SICM scans (pre-registered first look, 0 server calls, 102 random-gap cases at 72.4% mean acquired), I locked the earlier 3-step GPU schedule so the set remained a single look; the 8-step schedule was not re-scored there. Across those 102 random-gap cases, the 3-step method reaches 31.04 dB PSNR, gaining +0.79 dB (+0.28 to +1.35 dB, 21 of 34 scans) over its 3-step no-physics control and cutting CRPS from 0.02655 to 0.02174. On 34 feature-targeted non-random masks over the same scans, it loses 1.496 dB PSNR to the no-physics control (full breakdown in [docs/results.md](docs/results.md)).

![PSNR gain over Kalman-RTS by acquisition budget and paired PSNR and CRPS gains on development and external scans](spikes/1.27-trust-the-fill/submission_pack/figures/fig3_headline_comparison_127.png)

*Panel a shows PSNR gain over the Kalman-RTS re-implementation across all 6 acquisition budgets and the 30-cell mean for the 8-step GPU default (blue) and CPU Tier 1 (green); early cutoffs match because the neural stage is skipped. Panels b and c show paired PSNR gain and CRPS reduction with 95% bootstrap intervals (10,000 resamples) on the 122 development scans and the 34 external scans (pre-registered first look, orange).*

## How Valency MCP (Bond) shaped this work

During development I used Bond, the literature-search tool of Valency MCP, for 11 lookups (10 filed under Challenge 1.27 and 1 filed as unclear, kept because the paper it returned is cited here). Bond was used only while building the method; the submitted solver does not call it at run time. Three lookup results changed concrete choices:

- **Reddy and Kalinin (2026)**, returned by 4 of the 11 lookups, led me to add the Kalman-RTS baseline: a linear-time 2D forward Kalman filter with a Rauch-Tung-Striebel backward smoother and a calibrated posterior variance.
- **Ye et al. (2025)**, returned by 2 of the 11 lookups, separates scalar calibration from spatially adaptive calibration. It led me to calibrate the uncertainty with an out-of-fold affine fit (one scale and one offset) over the physics-based spatial uncertainty basis, so 90% coverage stays near its target while the spatial ranking of errors improves.
- **Robinson et al. (2022)**, returned by 1 of the 11 lookups, treats periodic atomic-resolution STEM recovery as a different problem from smooth scanning probe topography. It led me to route each scan by a Bragg-peak detector: crystal scans go to a periodic lattice solver, all other scans to the non-periodic solvers.

**Worked example** (lookup 2 of the 11 in the call log):

- **Search question:** "uncertainty-aware inpainting of scanning probe or atomic force microscopy images with calibrated per-pixel uncertainty, Gaussian process or Bayesian reconstruction of missing scan lines".
- **Paper returned (first of 5):** Reddy and Kalinin (2026), *Physics-Informed Sequential Reconstruction of Scanning Probe Microscopy Images with Calibrated Uncertainty*, arXiv:2609.10638.
- **What I changed:** I re-implemented its approach as a baseline (a linear-time 2D forward Kalman filter, a Rauch-Tung-Striebel backward smoother and a calibrated posterior variance) and fixed the diffuse-start initialization and the row/column intersection collapse.
- **Effect on the results:** Kalman-RTS became the main baseline in this README. On the development scans, the 8-step GPU default beats it by +2.01 dB PSNR averaged across all 30 modality-mask cells and wins 30 of 30 cells.

Full record: [docs/valency-ledger.md](docs/valency-ledger.md) (papers and the decisions they informed) and [docs/valency/bond-calls.md](docs/valency/bond-calls.md) (every lookup with time, query and returned papers).

## Reproduce

CPU only, standard-library Python 3 (tested on Python 3.9 and 3.13, no package installs, no network access). Cloning takes about 4 s; checking the headline logs takes 1.20 s on Python 3.13 (2.50 s on macOS system Python 3.9.6).

```bash
git clone https://github.com/iamkucuk/mic3-trust-the-fill
cd mic3-trust-the-fill
python3 -O spikes/1.27-trust-the-fill/better_method/next2_hier_stack/replay_gp_ctl_hqs8.py --replay
```

Expected output (copied verbatim from a run on Python 3.13; the printed averages match the results table above):

```text
[hygiene] PASS: 0 forbidden strings across 26 files
[manifest] PASS: verified 14 pinned SHA-256 digests in SHA256SUMS_GP_CTL_HQS8.json (manifest=160d728b3f9b...)

== 8-Step Equal-Wrapper Control Macro Summary (122-img dev server, development) ==
  dpir_hqs8     : PSNR=30.59490 SSIM=0.72121 CRPS=0.02890 CalErr=0.03902 Cov90=0.90155 u_r=0.28662
  gp_ctl_hqs8   : PSNR=30.45928 SSIM=0.71457 CRPS=0.02939 CalErr=0.03553 Cov90=0.90442 u_r=0.29197
  gp_ctl_3step  : PSNR=30.34635 SSIM=0.71048 CRPS=0.02964 CalErr=0.03527 Cov90=0.90317 u_r=0.30043

== dpir_hqs8 - gp_ctl_hqs8 (8-step equal-wrapper) (B=10000, seed=20261216) ==
  psnr          : +0.13562 [+0.04985, +0.23848] (25W/0T/5L)
  ssim          : +0.00664 [+0.00215, +0.01213] (25W/0T/5L)
  nrmse         : -0.00130 [-0.00250, -0.00037] (26W/0T/4L)
  nmae          : -0.00090 [-0.00176, -0.00024] (24W/0T/6L)
  pearson       : +0.01206 [+0.00451, +0.02196] (26W/0T/4L)
  crps          : -0.00049 [-0.00103, -0.00008] (20W/0T/10L)
  calib_error   : +0.00349 [-0.00111, +0.00971] (14W/0T/16L)
  coverage_90   : -0.00287 [-0.00875, +0.00184] (14W/0T/16L)
  unc_err_corr  : -0.00535 [-0.01326, +0.00304] (13W/0T/17L)

== Control Runtime, Integrity & Judge-Pack Docs ==
  n=122 reset_ok=122/122 use_cal=122/122 mean=4.964s median=4.689s | at_bound=227/1,655,409
  cutoff_max_abs_diff (gp_ctl_hqs8 vs gp_ctl_3step) = 0.000e+00
  BLIND_LOOKS checks passed: 6/6 | judge-pack doc assertions passed: 6/6
...
REPLAY GP CTL HQS8 PASSED (1.16s, pure stdlib)
```

All 9 pure-stdlib verification scripts together take about 30 s on Python 3.13 (about 62 s on macOS system Python 3.9.6):

| Command | What it re-checks | Runtime (CPU, Python 3.13) |
|---|---|---:|
| `python3 -O spikes/1.27-trust-the-fill/better_method/next2_hier_stack/replay_gp_ctl_hqs8.py --replay` | 8-step default vs 8-step GP control, 40-step side study, SHA-256 digests | 1.20 s |
| `python3 -O spikes/1.27-trust-the-fill/better_method/next_dpir_hqs/replay_next_dpir_hqs.py --replay` | 8-step method offline and development-server intervals, runtime, clip counts | 3.82 s |
| `python3 -O spikes/1.27-trust-the-fill/better_method/replay_better.py --replay` | 3-step GPU vs 3-step GP control, 34-scan external test, GP uncertainty variant | 9.41 s |
| `python3 -O spikes/1.27-trust-the-fill/v4_blocker_fixes/replay_v4.py --replay` | Tier 1 CPU, ML-fit GP, cutoff-parity DRUNet, CPU timing, clips, noise, MNAR | 8.91 s |
| `python3 -O spikes/1.27-trust-the-fill/replay.py --replay` | Early Tier 1 logs, Bragg and mask routing, 57-case STEM lock-in ablation | 1.34 s |
| `python3 -O spikes/1.27-trust-the-fill/drunet_fwsp/replay_drunet_fwsp.py --replay` | 396-case offline neural benchmark, weight-reset checks, server pass | 0.06 s |
| `python3 -O spikes/1.27-trust-the-fill/fairness_equal_uq/replay_equal_uq.py --replay` | Equal-uncertainty control comparisons on 122 server scans and 396 offline cases | 0.07 s |
| `python3 -O spikes/1.27-trust-the-fill/route_a_physics_proof/replay_route_a.py --replay` | 396-case offline uncertainty ceiling proofs and 122-scan variance checks | 2.33 s |
| `python3 -O spikes/1.27-trust-the-fill/better_method/replay_cutrts.py --replay` | Default-off cutoff Kalman-RTS variant on 81 offline cutoffs and 34 external scans | 2.81 s |

For live CPU solver parity checks on synthetic scans (optional), install `pip install -r spikes/1.27-trust-the-fill/requirements.txt` and pass `--with-parity` to `replay.py` or `replay_v4.py`. No model training is needed because the optional GPU stage uses frozen pretrained weights; GPU setup (PyTorch and the 125 MB SHA-256-verified DRUNet download) is documented in [docs/method.md](docs/method.md#6-optional-gpu-stage-setup).

## How it works

![Two-tier pipeline architecture pairing pure-CPU physics Tier 1 with an optional GPU stage and two-fold spatial uncertainty calibration against three equal-mask baselines](spikes/1.27-trust-the-fill/submission_pack/figures/fig1_system_diagram_127.png)

*Trust the Fill pipeline (panel a) and equal-mask baselines (panel b). Tier 1 (green) runs on CPU with zero trained weights. The optional GPU stage (blue) stacks a 2D Matérn GP and 8-step frozen DRUNet on non-cutoff masks while early cutoffs take the dashed bypass. Two-fold spatial cross-fitting (orange) outputs per-pixel standard deviation in native channel units.*

I standardize every input strictly from observed pixels so one pipeline handles any physical scale, including piezoresponse amplitudes near `1.37e-10`, without knowing the channel unit. Non-finite or constant observed inputs raise an error instead of returning a silent fill. A geometry classifier labels the gap shape from the binary mask alone (122 of 122 development masks matched), and a 2D Bragg periodicity detector triggers crystal lock-in on 16 of 19 STEM scans with 0 false triggers across 103 scanning probe scans.

Tier 1 runs on CPU with zero neural weights. It routes by gap shape across biharmonic interpolation, an anisotropic screened harmonic solver, a stabilized 2D Kalman-RTS smoother, and Whittle-Matérn half-plane continuation for early cutoffs, blending candidates on an observed-only holdout. When the Bragg detector fires, 2D geometric phase analysis (Hÿtch et al., 1998) demodulates the crystal fringes and continues the lattice across gaps, lifting offline STEM PSNR from 22.18 to 22.36 dB across 57 cases. Across all 122 real scans on one CPU thread, Tier 1 takes 0.74 s median (0.96 s mean, 3.52 s max, 117.7 s total).

On non-cutoff masks, the optional GPU default stacks a marginal-likelihood 2D Matérn-3/2 GP (Kelley et al., 2020; Ziatdinov et al., 2020) into Tier 1, then runs 8 noise-aware half-quadratic splitting steps with a frozen grayscale DRUNet denoiser (Zhang et al., 2022) and periodic dihedral symmetry (6.89 s mean per scan on a remote GPU machine). I skip the neural stage on early cutoffs because local convolutional denoisers lack a far boundary. Finally, two-fold spatial cross-fitting (Ye et al., 2025) maps solver spread, gap depth, and direction-aware roughness to a calibrated per-pixel standard deviation in native channel units. Full method details live in [docs/method.md](docs/method.md).

## Data

| Dataset / asset | Source and licence | Size | How it is used |
|---|---|---|---|
| Challenge 1.27 development scans | [Challenge 1.27 scoring service](https://huggingface.co/spaces/adityaraghavan98/mic-hackathon-1.27-scoring); unstated dataset licence (fetched at runtime, never committed) | 122 real scans across 5 modalities (21 AFM height, 21 PFM amplitude, 51 topography, 10 KPFM, 19 STEM); 1,655,409 missing pixels (79.3% acquired) | Development evaluation and method selection; only verbatim metric logs are committed (58 MiB with code) |
| Self-masked offline validation | Constructed locally from 81 unique source scans inside the 122 masked inputs | 396 cases (0 server calls) | Offline development, ablations, and edge-versus-interior calibration checks |
| External evaluation scans | 3 STM scans (512 x 512, DTMicroscope) + 31 SICM scans (EPFL); screened disjoint at 0.90 NCC (all 32 public DTMicroscope AFM/PFM channels excluded) | 34 scans: 102 random-gap cases (72.4% acquired) + 34 feature-targeted non-random cases (0 server calls) | Pre-registered first-look evaluation of the locked 3-step GPU schedule |
| Frozen DRUNet weights (optional GPU stage) | [deepinv/drunet](https://huggingface.co/deepinv/drunet); BSD-3-Clause licence (fetched at runtime, SHA-256 verified, never committed) | 125 MB (`drunet_gray.pth`) | Frozen zero-shot denoiser prior; never fine-tuned |

Full dataset attributions and third-party terms live in [THIRD_PARTY.md](THIRD_PARTY.md).

## Repository layout

I kept the subdirectory names under `spikes/1.27-trust-the-fill/` unchanged so every SHA-256 manifest and replay command works verbatim on a fresh clone.

| Path | What it contains |
|---|---|
| `SUMMARY.pdf` | 2-page project summary matching the GitHub release asset |
| `docs/results.md` | Full 15-method and 9-metric tables, per-mask coverage, external scans, runtime and clip counts |
| `docs/method.md` | Full method description, uncertainty calibration features, optional GPU setup, literature notes |
| `docs/experiments.md` | Version progression, server call summary, and ideas tried and not adopted |
| `BLIND_LOOKS.md` | Complete ledger of every development-server and external-split evaluation |
| `THIRD_PARTY.md` | Licences and attributions for datasets, frozen DRUNet weights, and libraries |
| `docs/valency-ledger.md` | Literature notes linking cited microscopy and uncertainty papers to design choices |
| `spikes/1.27-trust-the-fill/` | Core Tier 1 CPU solver, Bragg crystal lock-in, scoring client, and `replay.py` |
| `spikes/1.27-trust-the-fill/drunet_fwsp/` | Frozen DRUNet wrapper, offline 396-case benchmark, and optional PyTorch requirements |
| `spikes/1.27-trust-the-fill/fairness_equal_uq/` | Equal-uncertainty control comparisons on 122 server scans and 396 offline cases |
| `spikes/1.27-trust-the-fill/route_a_physics_proof/` | Offline uncertainty ceiling analysis and variance checks |
| `spikes/1.27-trust-the-fill/v4_blocker_fixes/` | Standalone ML-fit 2D Matérn GP and cutoff-parity neural baselines, timing, clips, MNAR, and noise checks |
| `spikes/1.27-trust-the-fill/better_method/` | GP-stacked 3-step and 8-step GPU methods, equal-wrapper GP controls, 34-scan external logs, and side-study logs |
| `spikes/1.27-trust-the-fill/submission_pack/` | Source files for the 2-page summary, figures, and demo video script |

## Limits

- **Development-set feedback:** Candidate selection used feedback from the 122-scan development server (105 logged calls plus 35 unlogged early triage calls = 140 historical calls on the main line; 125 logged and 160 total across all branches; see [BLIND_LOOKS.md](BLIND_LOOKS.md)). Bragg and mask-router thresholds were also set on the 122 masked inputs. Because of this, 122-scan metrics are development estimates rather than a clean held-out score, and margins may be optimistic by an unknown amount.
- **External test scope and sloped cutoffs:** The 34-scan pre-registered external test locked the earlier 3-step GPU method; I did not re-score the 8-step method there. On sloped SICM early cutoffs, Whittle-Matérn continuation reverts toward the mean and trails Kalman-RTS on CRPS.
- **Gap interiors and non-random missingness:** Uncertainty is calibrated for random gaps. Marginal 90% coverage alone is easy to match: an offline zero-skill constant median fill with constant standard deviation gets 0.8983 coverage and 0.0500 calibration error at 18.58 dB PSNR. Deep inside wide gaps (more than 2 px from observed pixels), Tier 1 90% coverage drops to 0.8375 on extended voids and 0.8435 on skipped scan lines. When missing pixels systematically fall on high-gradient features (missing not at random), every tested method under-covers (0.440 to 0.712 coverage across the 8 tested methods on the 34 external scans), and the 3-step method loses 1.496 dB PSNR to the no-physics control.
- **Uncertainty correlation, noise, and hardware parity:** Better fills leave whiter residuals, which lowers uncertainty-error correlation (0.2866 for the 8-step default vs 0.3128 for standalone 2D Matérn GP; near flat at 0.067 on STEM for Tier 1). Under doubled input noise, all tested methods over-cover (0.974 to 0.981 coverage). Discrete calibration grid switching shifts predicted standard deviation by 0.8399x to 1.3203x between CPU and CUDA on one PFM scan while staying within 0.9933x to 1.0069x on the other four modalities.
- **Baseline heads and unadopted 40-step study:** On the server, the 8-step default and its 8-step GP + DRUNet control share an identical wrapper and uncertainty head; standalone non-neural server baselines use different uncertainty heads, and fully separate Tier 1 uncertainty controls ran offline only ([docs/results.md](docs/results.md)). A heavier 40-step two-network trajectory stack reached 30.69088 dB on the development server (9.7 s per scan on GPU, 362 s on 1 CPU core), but tied its own 40-step GP control (+0.08736 dB, 95% interval -0.00313 to +0.19527 dB), so I did not adopt it ([docs/experiments.md](docs/experiments.md)).

## Citation

If you use this code or results, please cite this repository:

```bibtex
@software{kucuk2026trustthefill,
  author = {Furkan K{\"u}{\c{c}}{\"u}k},
  title = {Trust the Fill: two-tier microscopy inpainting with self-supervised uncertainty},
  year = {2026},
  url = {https://github.com/iamkucuk/mic3-trust-the-fill},
  note = {Machine Learning for Microscopy Hackathon 3, Challenge 1.27}
}
```

Key prior work cited and compared against:

- Reddy and Kalinin (2026). *Physics-Informed Sequential Reconstruction of Scanning Probe Microscopy Images with Calibrated Uncertainty*. [arXiv:2609.10638](https://arxiv.org/abs/2609.10638)
- Kelley et al. (2020). *Fast scanning probe microscopy via machine learning: Non-rectangular scans with compressed sensing and Gaussian process optimization*. [arXiv:2004.11817](https://arxiv.org/abs/2004.11817)
- Ziatdinov et al. (2020). *npj Computational Materials* 6:127, doi:10.1038/s41524-020-0289-6.
- Zhang et al. (2022). *Plug-and-Play Image Restoration with Deep Denoiser Prior*. *IEEE TPAMI* 44(10):6360-6376.
- Nicholls et al. (2022). *Ultramicroscopy* 233:113451, doi:10.1016/j.ultramic.2021.113451.
- Ye et al. (2025). *QUTCC: Quantile Uncertainty Training and Conformal Calibration for Imaging Inverse Problems*. [arXiv:2507.14760](https://arxiv.org/abs/2507.14760)
- Hÿtch et al. (1998). *Ultramicroscopy* 74(3):131-146.
- Ayar et al. (2025). *Deep-Learning-Assisted SICM for Enhanced Real-Time Imaging of Nanoscale Biological Dynamics*. *Small Methods*, doi:10.1002/smtd.202501080.

## Licence

- **Code:** MIT License ([LICENSE](LICENSE)). The vendored scoring client from the Kalinin Group (UT Knoxville) is also MIT licensed.
- **Optional neural weights:** `deepinv/drunet_gray` is BSD-3-Clause licensed (downloaded at runtime, not committed).
- **Data:** Challenge 1.27 development scans are fetched at runtime from the external scoring service and carry an unstated dataset licence; raw images are not committed. Full third-party terms and attributions live in [THIRD_PARTY.md](THIRD_PARTY.md).

## Acknowledgements

Built by Furkan Küçük for the Machine Learning for Microscopy Hackathon 3, Challenge 1.27. Thanks to the DTMicroscope and EPFL SICM teams for the public scans used in the external first look, and to the DeepInverse team for the frozen DRUNet weights.
