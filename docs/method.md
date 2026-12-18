# Method Details

Trust the Fill reconstructs missing pixels in single-channel microscopy scans and estimates a per-pixel standard deviation in the scan's native units. It is structured as a fast CPU physics tier (zero neural weights) followed by an optional GPU refinement stage and two-fold spatial uncertainty calibration.

## 1. Observed-only scaling and fail-loud input checks

Every scan is normalized using only the observed pixels before reconstruction, then mapped back to native units at the end. Missing pixels are cleared immediately so arbitrary sentinel values (`NaN` or large constants inside the mask) have no effect on the output (exact `0.0` difference for 5 of 6 tested methods; at most `3e-9` relative difference for the sixth, which fits its parameters with an iterative optimizer). If observed pixels are non-finite or have zero variance, the solver raises `ValueError` rather than returning a silent fill. This allows one pipeline to handle any physical scale, including raw piezoresponse amplitudes near `1.37e-10`, without knowing the physical unit.

## 2. Mask routing and Bragg periodicity detection

Two lightweight detectors run on the masked input before solving:

- **Gap geometry classifier:** Inspects the binary mask alone (without metadata) to route between localized voids, extended voids, dropped pixels, random lines, skipped scan lines, and early cutoffs. It matches all 122 of 122 development masks exactly.
- **2D Bragg periodicity detector:** Checks the masked Fourier power spectrum for strong periodic peaks to separate atomic-resolution crystal scans from smooth scanning probe surfaces. On the 122 development scans, it activates lattice lock-in on 16 of 19 STEM scans with 0 false triggers across 103 scanning probe scans. On the 34 external scans, it activates on 12 of 12 STM cases and 0 of 124 SICM cases.

## 3. Tier 1: pure-CPU physics stack (zero neural weights)

Tier 1 runs deterministically on CPU with standard scientific Python packages (NumPy, SciPy, scikit-image) and no trained weights. Depending on the detected gap shape and periodicity, it combines:

1. **Biharmonic interpolation** for smooth interior gaps.
2. **Anisotropic screened harmonic solver** tuned for scanning probe fast-axis vs slow-axis correlations.
3. **Stabilized 2D Kalman-RTS smoother** inspired by Reddy and Kalinin (2026), with bounded initial covariance (`25.0` instead of diffuse `1e12`) and intersection-safe row and column fusion.
4. **Whittle-Matérn half-plane continuation** for one-sided early cutoffs where interior interpolators lack a far boundary.
5. **2D geometric phase analysis (GPA) lattice lock-in** (following Hÿtch et al., 1998 and Pofelski et al., 2021) whenever the Bragg detector fires. It locates up to 10 Bragg reflections, refines sub-pixel wavevectors on observed pixels, fits complex envelopes across gaps, and applies phase-coherence damping across wide voids and cutoffs. Across 57 offline STEM cases, lock-in lifts PSNR from 22.18 to 22.36 dB (SSIM from 0.6326 to 0.6536, CRPS from 0.0540 to 0.0526).

Candidate fills are combined using an internal mask-matched holdout drawn strictly from observed pixels.

## 4. Optional GPU stage (submitted 8-step default)

On non-cutoff gaps, the submitted GPU stage extends Tier 1 in two steps:

1. **Marginal-likelihood 2D Matérn-3/2 GP stacking:** Fits a 2D Matérn-3/2 Gaussian process (following Kelley et al., 2020 and Ziatdinov et al., 2020) and blends it into the Tier 1 holdout stack before neural refinement.
2. **8-step noise-aware half-quadratic splitting (HQS) with frozen DRUNet:** Runs 8 log-spaced noise-aware HQS steps (following Zhang et al., 2022) using the frozen 1-channel `deepinv/drunet_gray` denoiser with periodic 8-element dihedral symmetry (D4). The denoiser weights are never fine-tuned and are verified by SHA-256 checksum. A final 4-view dihedral average and holdout convex blend with Tier 1 guards against degradation.

**Early-cutoff bypass:** Local convolutional denoisers lack a far boundary on one-sided early cutoffs. On cutoff masks, I bypass DRUNet so the GPU stage outputs the Tier 1 fill and uncertainty identically (`0.000e+00` maximum difference).

## 5. Self-supervised per-pixel uncertainty calibration

Inspired by spatially adaptive calibration (Ye et al., 2025) and observed-only self-supervision (Pan and Scheuring, 2026), per-pixel standard deviation is calibrated on every image without external training pairs:

- **Spatial basis features:** Combines solver disagreement across the physics ensemble, distance to the nearest observed pixel (gap depth), an empirical signal-dependent local variance feature fitted on observed pixels, and scan-axis directional roughness (measuring roughness along the specific direction a thin gap can be bridged). Note that the signal-dependent variance feature is an empirical spatial predictor, not a physical noise model for plane-levelled SPM channels; across the 122 development scans it collapses to constant variance on 8 of 21 AFM, 32 of 51 topography, 5 of 10 KPFM, 0 of 21 PFM, and 0 of 19 STEM scans.
- **Two-fold spatial cross-fitting:** Fits non-negative ridge feature weights on out-of-fold residuals inside the observed holdout (with gap-depth importance weighting in the GPU stage) and selects an affine scale and floor `(s, c0)` to target 90% coverage while keeping spatial error ranking intact.

## 6. Optional GPU stage setup

Running the 9 verification scripts requires only standard-library Python 3 (zero installs, CPU only). No training is required at any stage because the optional DRUNet denoiser weights are frozen.

To run live CPU solver parity checks on synthetic scans:

```bash
pip install -r spikes/1.27-trust-the-fill/requirements.txt
python3 -O spikes/1.27-trust-the-fill/replay.py --replay --with-parity
python3 -O spikes/1.27-trust-the-fill/v4_blocker_fixes/replay_v4.py --replay --with-parity
```

To run optional GPU inference with the frozen DRUNet stage:

```bash
pip install -r spikes/1.27-trust-the-fill/drunet_fwsp/requirements-tier2.txt
```

On first GPU run, `spikes/1.27-trust-the-fill/drunet_fwsp/drunet_model.py` downloads `drunet_gray.pth` (125 MB, BSD-3-Clause licence) from `https://huggingface.co/deepinv/drunet` into the local PyTorch cache and rejects the file unless its SHA-256 matches `e27fb29456732c604c8ee3ac3e92ecadd2a7a4e36a8be675e92ebbf93a240de4`. Exact pinned package versions are recorded in `spikes/1.27-trust-the-fill/requirements-lock.txt`.

## 7. Literature grounding

Design choices and comparisons draw on the following published works (full reference notes in [docs/valency-ledger.md](valency-ledger.md)):

- **Sequential SPM reconstruction:** Reddy and Kalinin (2026, arXiv:2609.10638) motivated the stabilized 2D Kalman-RTS baseline and smoother member.
- **Sparse SPM Gaussian processes:** Kelley et al. (2020, arXiv:2004.11817) and Ziatdinov et al. (2020, *npj Comput. Mater.* 6:127) ground the standalone 2D Matérn-3/2 GP baseline and GP stacking member.
- **Plug-and-play denoising:** Zhang et al. (2022, *IEEE TPAMI* 44(10):6360-6376) grounds the noise-aware HQS schedule and frozen DRUNet prior.
- **Periodic crystal lattices:** Hÿtch et al. (1998, *Ultramicroscopy* 74(3):131-146), Pofelski et al. (2021, doi:10.1016/j.ultramic.2021.113426), Robinson et al. (2022, doi:10.1016/j.ultramic.2022.113625), and Nicholls et al. (2022, *Ultramicroscopy* 233:113451) ground the Bragg periodicity detector and 2D GPA lock-in solver.
- **Self-supervised uncertainty and SPM benchmarks:** Ye et al. (2025, arXiv:2507.14760), Pan and Scheuring (2026, doi:10.1038/s41467-026-76973-8), Ayar et al. (2025, doi:10.1002/smtd.202501080), Wei et al. (2026, arXiv:2603.14850), and Deveci et al. (2026, doi:10.1111/jmi.70160).
