# PREREG — 1.27 "Trust the Fill" better-method study (side branch `side-127-better-method`)

Open BLOCKERs from the audited branch (`fix-127-blockers-v4`) are not
addressed here; this branch is a side study and changes nothing on the audited branch.

- **Frozen:** 2026-12-17, before any offline run. This file is committed together with the method
  code it describes; every result commit comes after this commit.
- **Base commit:** `7618b38` (audited `fix-127-blockers-v4`, v4.3).
- **Method source (research blueprint):** `research-127-better-method-opus.md` (Claude Opus 5.5,
  desk research, nothing run). Candidates 1, 2, 3 in that order. Candidate 4 and 5 are not run.
- **Second design used only for added checks:** `parallel-studies-design-neon.md`, section `1.27-A`.
  Added from it (reported, not bars): deep-interior Cov90 per modality (5 values) and mean seconds
  per case per arm. Nothing else is taken from it (its blind-pass plan is outside this brief).
- **Disclosure:** the choice of candidate 1 came from per-cell blind-server logs (the blueprint
  read the logged blind JSONs to see where GP-mlfit beats Tier 2). That is a further use of hidden
  truth at the design stage and must be stated with any result.
- **Revisions allowed:** at most one, logged in this file with a reason, before results are read.

## 1. Frozen offline set

| Item | Value |
|---|---|
| Builder | `local_val.build_val_cases` over the 5 datasets (unchanged) |
| Cases | 396 (63 clean canvases × 6 synthetic mask kinds + 18 cutoff-source sub-masks) |
| Source images | 81 |
| Hidden truth used | none (evaluation pixels are observed pixels of the challenge inputs) |
| Set hash | `5140730264f16b9afffbba78d7a5a75ff1aa1d9967801470ad82210eeea76421` |
| Hash definition | `run_offline_better.offline_set_sha256`: sha256 over case id, packed input mask, packed eval mask, truth image (float64), data range, in case order |
| Data files | the challenge `data/raw/1.27/*.npz` + manifests (not committed; sha256 listed in `v4_blocker_fixes/logs/SHA256SUMS.json` lineage) |

Smoke test before freezing: 4 cases (indices 40, 66, 280, 360) on the local CPU to check that
every arm runs without error. Its numbers are not used for any choice and are not reported.

## 2. Arms and per-method configuration (equal footing)

All arms run in one harness (`better_method/run_offline_better.py`), on the same 396 cases, same
inputs (NaN at masked pixels), same scorer (`metrics.score_image`), same process pool
(8 workers, 1 BLAS thread each), same CUDA device for every DRUNet arm. No arm receives a feature
computed from another arm's fill. Hyperparameters are the logged v4 / v4.2 values; nothing is
tuned on the offline set.

| Arm | Role | Mean fill | Uncertainty head | Holdout | Cutoff masks |
|---|---|---|---|---|---|
| `trust_the_fill_v4` | baseline (Tier 1) | holdout-weighted blend of biharmonic, SPDE, Kalman-RTS, (+lock-in) | Tier-1 11-feature NNLS head, 2-fold `(s, c0)` | shipped mask-matched | Whittle-Matérn family |
| `pnp_drunet_v4` | baseline (Tier 2) | Tier 1 + 3 PnP-HQS DRUNet steps, 4-view TTA, holdout convex blend, `fwsp_steps=0` | Tier-1 features + 9 Stage-2 features, gap-depth weighted, power 1.25 | shipped | = Tier 1 |
| `gp_matern_2d_mlfit` | strongest external baseline | 2D Matérn-3/2 GP, ML-fit `Ly, Lx, σn` (10 windows 20×20, L-BFGS-B 40 it, 2 starts), tile 16 / pad 12 / ≤320 obs | pure-noB head + own analytic σ (`ana_own`) | shipped | GP band extrapolation |
| `kalman_noB_uq` | Reddy and Kalinin (2026) method (my re-implementation) | Kalman-RTS fixed (p00 = 25) | pure-noB head + own RTS σ | shipped | Kalman-RTS |
| `biharmonic_pnp_drunet_eqcut` | external neural baseline | biharmonic + same DRUNet steps as Tier 2 | pure-noB + Stage-2 features, gap-depth weighted, power 1.25 | shipped | GP-mlfit |
| `stack_gp` | **candidate 1** | Tier 1 blend with the unchanged GP-mlfit mean as member 4 (after `rts_fixed`, before lock-in); weights by the same `_fit_simplex_weights`, `rel_ridge = 0.015` | Tier-1 head + 2 features: GP analytic σ (`gp_sd`), \|GP − blend\| (`gp_gap`), prior 0.06 each | shipped | = Tier 1 (unchanged) |
| `stack_gp_pnp_drunet` | **candidate 2** | `pnp_drunet_v4` pipeline unchanged, started from the `stack_gp` bundle (mean, σ, holdout artefacts) | as Tier 2 (Tier-1 base features of the stack bundle; the 2 GP features are not added) | shipped | = Tier 1 |
| `gp_mlfit_pnp_drunet` | **control for candidate 2** (Gemini audit E-6) | `biharmonic_pnp_drunet_eqcut` with only the starting fill swapped: GP-mlfit mean and GP analytic σ on the full and holdout masks; zero Tier-1 code | as `biharmonic_pnp_drunet_eqcut` (pure-noB + Stage-2) | shipped | GP-mlfit |
| `tier1_depthcal` | **candidate 3** | Tier 1 v4 mean, unchanged (blend weights from the shipped holdout) | Tier-1 head refitted on a depth-matched holdout, then a 2-bin depth σ scale | depth-matched | = Tier 1 (unchanged) |
| `gp_mlfit_depthcal` | candidate 3 on the GP (equal-footing check) | GP-mlfit mean, unchanged | pure-noB head (+ `ana_own`) refitted on the depth-matched holdout, same 2-bin σ scale | depth-matched | = GP-mlfit (unchanged) |

### Candidate-3 details (fixed now)

- **Depth-matched holdout:** 8 fixed transforms of the image's own mask (4 rotations × optional
  left-right flip, each rolled by (H/3, W/3)). Eligible pixels: observed and more than 1 px from
  the real mask. For each transform, connected components (8-connectivity) of transform ∩ eligible
  are added in a seeded random order (seed = Tier-1 deterministic seed + transform index) until
  the size cap min(20 % of observed pixels, number of masked pixels) is reached. The transform
  whose holdout gap-depth histogram (depth under mask ∪ holdout; bins 1.01, 1.5, 2.01, 3.01, 5.01,
  8.01 px) is closest in total variation to the real mask's is used. Fewer than 40 px in every
  transform → the arm returns its parent's output unchanged and the case is counted as a fallback.
- **Depth-binned σ scale:** after the head is refitted, one multiplier per depth bin (≤ 2 px,
  > 2 px from an observed pixel) is chosen on the holdout from a 41-point log grid 0.5–2.0 (1.0
  included) with the heads' own objective (CRPS/range + 0.2 CalErr + 0.1 |Cov90 − 0.9|), using the
  head's in-sample holdout σ. A bin with fewer than 200 holdout pixels keeps multiplier 1.0 (counted).
- Cutoff masks are not changed by candidate 3 (one-sided extrapolation keeps its own holdout).

### Deviations from the blueprint (stated before any run)

1. Candidate 2's calibration bar compares CalErr with Tier 2 v4 (its parent), not Tier 1 v4.
2. Candidate 2 kill rule read as: no significant win over the control on PSNR **and** none on CRPS.
3. Candidate 3 "edge Cov90 ≤ 0.96" is checked on lakes and on scan lines separately (the two kinds
   the interior bar uses); the kill "interior gain below +0.015" uses the mean of the two gains.
4. Bootstrap strata: dataset × source type (clean canvas vs cutoff source), so every draw keeps
   all 30 cells non-empty.

## 3. Statistics

- Macro metric = mean over the 30 dataset × mask-kind cells of the per-cell mean over cases
  (as `run_offline_v4.py`). All 9 scorer metrics are reported for every arm.
- Intervals: paired difference, clustered bootstrap over the 81 source images, resampled within
  the 10 strata, 10,000 draws, seed 20261217, 2.5 / 97.5 percentiles (`better_method/analyze_better.py`).
- Cell wins (of 30) are reported for PSNR and CRPS.
- Deep-interior / edge Cov90: per case, eval pixels > 2 px / ≤ 2 px from an observed pixel (same
  definition as `run_v4_2_audit._worker_edge_interior`), then mean over cases that have such pixels.

## 4. Bars (offline, frozen)

Outcome per candidate: **pass** = every pass item holds; **kill** = the kill condition holds;
**fail** = neither. A tie or a loss is reported as such.

### Candidate 1 — `stack_gp`
- Pass, all of:
  1. Macro PSNR − GP-mlfit ≥ +0.15 dB and its 95 % interval above 0.
  2. Macro CRPS − GP-mlfit < 0 and its 95 % interval below 0.
  3. Macro CRPS no worse than Tier 1 v4.
  4. No dataset × mask cell PSNR worse than Tier 1 v4 by more than 0.10 dB.
  5. Macro Cov90 within 0.88–0.92; macro CalErr no more than 0.003 above Tier 1 v4.
- Kill: macro PSNR gain over GP-mlfit below +0.05 dB, or both PSNR and CRPS intervals include 0.

### Candidate 2 — `stack_gp_pnp_drunet` (decisive pair: vs `gp_mlfit_pnp_drunet`)
- Pass, all of:
  1. Candidate − control ≥ +0.10 dB PSNR with interval above 0, and CRPS lower with interval below 0.
  2. Candidate − GP-mlfit ≥ +0.25 dB PSNR.
  3. Macro Cov90 within 0.88–0.92; macro CalErr no more than 0.003 above Tier 2 v4.
- Kill: no significant win over the control on PSNR and none on CRPS. Then the control is reported
  as the strongest baseline, and any "Tier 2 beats the strongest external method" sentence is retracted.

### Candidate 3 — `tier1_depthcal` (vs `trust_the_fill_v4`)
- Pass, all of:
  1. Deep-interior Cov90 (> 2 px) on lakes ≥ 0.87 and on scan lines ≥ 0.87.
  2. Macro CalErr no worse than Tier 1 + 0.002.
  3. Macro CRPS no worse than Tier 1 × 1.005.
  4. Edge Cov90 (≤ 2 px) ≤ 0.96 on lakes and on scan lines.
- Kill: mean deep-interior Cov90 gain (lakes, scan lines) below +0.015, or macro CRPS worse by more
  than 0.5 %. `gp_mlfit_depthcal` − `gp_matern_2d_mlfit` is reported with the same quantities.

## 5. Blind looks

At most ONE blind scoring in total, only for a single candidate frozen after it clears its offline
pass bar, recorded as one row in `BLIND_LOOKS.md` (date, method commit, result file), finished before
Thu 2026-12-17 08:30 CET. If no candidate passes offline: no blind look, and `BLIND_LOOKS.md` says
"none". No method code changes after an offline result are called held out or blind.

## 6. Host

Runs over 5 minutes go to a fresh directory on the remote GPU host (RTX 3090, CPU limited to 8
worker processes). GPU used only after `nvidia-smi` shows no other process above 4 GB.

---

## Erratum (2026-12-17)

Under Rubric v2, all 122-image hidden-truth server passes referenced above are **`development`** (not confirmatory or clean held-out) because the same 122 server images accumulated `130` historical calls; see root `BLIND_LOOKS.md`.
