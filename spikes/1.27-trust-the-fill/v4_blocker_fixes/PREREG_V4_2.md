# Pre-Registration: Challenge 1.27 v4.2 Gate-2 Final Blocker Fixes

- **Branch:** `fix-127-blockers-v4` (following v4.1 commit `5fdf49ab51a255559b9525b533e0e4aedda7bb11`).
- **Strict Freeze Rule (Anti-Overfitting):**
  - `method.py`, `backbone.py`, `stem_lockin.py`, and `drunet_fwsp/method_drunet_fwsp.py` remain **100% frozen** (0 lines edited).
  - **ZERO** new blind HF Space calls will be made for `trust_the_fill_v4` or `pnp_drunet_v4`.
- **Timing Rule:** This pre-registration file and all upgraded external baseline & audit code (`baselines_v4.py`, `eval_server_v4.py`, `run_v4_2_audit.py`, `requirements-lock.txt`) are committed BEFORE running the offline audit suite and BEFORE making any new blind HF Space call.

---

## 1. Locked Code & Audit Additions (Closing Gemini E-1..E-4 + Claude F-1..F-13)

1. **Claude F-2 — Marginal-Likelihood External GP Baseline (`gp_matern_2d_mlfit` in `baselines_v4.py`):**
   - Fits anisotropic Matérn-3/2 kernel parameters `(Ly, Lx, sig_n)` per image by Gaussian marginal likelihood on up to 10 random `20×20` windows with `>= 100` observed pixels (`max 300 pts/window`, `np.random.default_rng(12345)`, expanding to `32×32` only on ultra-sparse `>75%` missing masks; raises `ValueError` if `< 3` valid windows).
   - Optimizes `log(Ly, Lx, sig_n)` via L-BFGS-B (`maxiter=40`, bounds `Ly, Lx in [2, 64]`, `sig_n in [1e-4, 0.95]`, 2 starts: rule-of-thumb and `(6.0, 6.0, 0.1)`, lower NLL wins), refitted inside every kernel call including holdout calibration calls.
   - All `"beats GP"` prose will be strictly aligned to what the 30-cell blind and 81-image offline clustered CIs support, citing Kelley et al. (2020, `arXiv:2004.11817`) and Ziatdinov et al. (2020, `doi:10.1038/s41524-020-0289-6`).

2. **Gemini E-1 — Cutoff-Parity External Neural Baseline (`biharmonic_pnp_drunet_eqcut` in `baselines_v4.py`):**
   - Identical to `biharmonic_pnp_drunet` on the 5 non-cutoff masks where frozen 32M DRUNet runs, and uses non-strawman external `gp_matern_2d_mlfit` on `cutoff` (zero Tier-1 solver, identical DRUNet cutoff bypass as `pnp_drunet_v4`).
   - All reports will print BOTH the all-30-cell macro comparison AND the explicit 25-non-cutoff-cell vs 5-cutoff-cell split plus 30-cell W/T/L counts next to every macro mean (closing E-1 and F-9).

3. **Claude F-3 & Gemini E-2 — Exact 122-Image `== bound` Clip Audit (`run_v4_2_audit.py`):**
   - Logs exact `== bound` clipped pixels across all 122 real images (`1,655,409` missing px): `bih_skimage_internal_clip_px`, `kalman_at_bound_px`, `tier1_final_at_bound_px`, `tier2_pnp_01_at_bound_px`, `tier2_tta_01_at_bound_px`, and `tier2_final_at_bound_px` in `logs/integrity_v4.json`.

4. **Claude F-5, F-6, F-7, F-10, F-12, F-13 & Gemini E-3, E-4:**
   - Full 122-image single-threaded (`OMP_NUM_THREADS=1`) per-modality CPU runtime log (`cpu_timing_122`) plus 15-image single-threaded `gp_matern_2d_mlfit` timing.
   - Offline 396-case `constant_floor` (trivial observed-median/std challenge floor), 396-case edge-vs-interior (`edt <= 2` vs `edt > 2`) Cov90 breakdown (`edge_interior_cov90_396.csv`), source-image-clustered (`n=81`) offline bootstrap in `replay_v4.py`, 10-image KQ9 doubled-noise sweep (`kq9_noise_sweep_10.csv`), and 122-image empirical `fit_nlf` collapse audit (`fit_nlf_audit_122`).
   - Judge-doc assertion suite inside `replay_v4.py` verifying every headline number in `README.md`, `spikes/1.27-trust-the-fill/README.md`, `submission_pack/SUMMARY_2PAGE.md`, and `submission_pack/VIDEO_SCRIPT_120S.md` (plus spoken/blurb word counts) so any mismatch exits `1` (closing F-1 & F-4).
   - Pinned `spikes/1.27-trust-the-fill/requirements-lock.txt` (closing F-12) and regenerated `hero_127_crps_and_uq.png`, `spatial_uq_127.png`, and `demo_capture_75s.mp4` with corrected legend colors and legible slides (closing E-4).

---

## 2. Locked Server Budget

- Exactly **10 single-attempt blind HF Space calls** (`maps_per_group=0`, `attempts=1`) via `eval_server_v4.py --v42-blind`:
  - 5 calls for `gp_matern_2d_mlfit` (rows `26–30`),
  - 5 calls for `biharmonic_pnp_drunet_eqcut` (rows `31–35`).
- Appended to `logs/server_query_log_v4.json` (total v4 ledger = `35` calls; 4-ledger total = `35 + 5 + 10 + 35 = 85` logged + `35` untracked pre-milestone triage = `120` total historical calls). Original rows `1–25` and all 3 prior ledgers remain byte-unchanged.

---

## Erratum (2026-12-17)

Under Rubric v2, all 122-image hidden-truth server passes referenced above are **`development`** (not confirmatory or clean held-out) because the same 122 server images accumulated `130` historical calls; see root `BLIND_LOOKS.md`.
