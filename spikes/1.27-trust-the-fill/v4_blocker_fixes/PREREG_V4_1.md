# Pre-Registration: Challenge 1.27 v4.1 Blocker Fixes (GP Fairness + Audit Honesty)

- **Branch:** `fix-127-blockers-v4` (following v4 commit `24f56eb8b81de56e371e4d52260c7c222b8303d2`).
- **Strict Freeze Rule (Anti-Overfitting):**
  - `method.py`, `backbone.py`, `stem_lockin.py`, and `drunet_fwsp/method_drunet_fwsp.py` are **100% frozen** (0 lines edited).
  - **ZERO** new blind HF Space calls will be made for `trust_the_fill_v4` or `pnp_drunet_v4`.
- **Timing Rule:** This file and all updated baseline/audit code are committed BEFORE running the updated offline 396-case + MNAR `gp_matern_2d` sweep and BEFORE running the single locked 5-call blind HF Space pass for bug-fixed `gp_matern_2d`.

---

## 1. Locked Code Changes

1. **BLOCKER E-1 (`v4_blocker_fixes/baselines_v4.py` — Bug-Fixed External `gp_matern_2d`):**
   - Replace `sig_n = float(np.clip(st["sig_n"], 0.02, 0.95))` with `sig_n = float(np.clip(st["sig_n"], 1e-4, 0.95))` (matching `backbone.py:576`) and `noise_var = max(sig_n ** 2, 1e-6 * var_tot)`.
   - Replace `32×32` tile (`pad=20`, `max_obs_tile=384`) and row-major `np.argsort(d_obs, kind="stable")[:288]` truncation with `16×16` tile (`pad=12`, `max_obs_tile=320`) and uniform distance-shell tie-breaking (`_select_obs_uniform_by_dist` using deterministic `np.linspace` per tied distance shell).
   - **Pre-registered monotonicity check:** On the 10-image MNAR stress suite (`mnar_stress_10.csv`), bug-fixed `gp_matern_2d` must satisfy `PSNR(mar_20) > PSNR(mar_75)` (eliminating the `+2.93 dB` inversion caused by row-major truncation).

2. **BLOCKER E-3 (`run_gp_v4_1_and_audit.py` — Full 122-Image Clipped-Pixel Audit):**
   - Log exact candidate-level clipped pixels (`biharmonic_norm_core`, `kalman_rts_fixed_norm`), post-ensemble pre-final-clip out-of-bounds pixels, and post-final-clip out-of-bounds pixels across ALL 122 real masked Challenge 1.27 images inside `logs/integrity_v4.json`, verified by `replay_v4.py`, replacing the untraceable `0 / 208,066` prose claim everywhere.

3. **HIGH-ROI E-4, E-7, E-8:**
   - Fix double-timed `trust_the_fill_v4` loop in `eval_server_v4.py` and log a clean single-pass CPU timing benchmark across 15 representative real images (3/modality) in `integrity_v4.json`.
   - Pin live synthetic CPU parity references (`psnr`, `crps`, `unc_err_corr`) in `integrity_v4.json` for `replay_v4.py --replay --with-parity`.
   - Add `drunet_fwsp/requirements-tier2.txt` pinning `torch` and document `scoring_client.py` SHA-256 provenance.

4. **BLOCKER E-2 + HIGH-ROI E-5 (Post-Pass Submission Pack Sync):**
   - After the locked 5-call `gp_matern_2d` blind pass completes, regenerate `submission_pack/figures/hero_127_crps_and_uq.png`, `figures/spatial_uq_127.png` (using near-median representative V4 cases with explicit `rank k/N, cell median ...` printed on every row, pinned in `v4_blocker_fixes/logs/spatial_uq_cases_v4.json`), `SUMMARY_2PAGE.md`, `VIDEO_SCRIPT_120S.md`, and `demo_capture_75s.mp4` strictly from verified V4/V4.1 logs.

---

## 2. Locked Server Budget

- Exactly **5 single-attempt blind HF Space calls** (`maps_per_group=0`, `attempts=1`) for bug-fixed `gp_matern_2d` (`eval_server_v4.py --only-gp-fixed`).
- Appended as rows `21–25` (`variant: "v4.1_bugfixed"`, files `logs/server_<ds>_gp_matern_2d_fixed.json`) to `logs/server_query_log_v4.json` (total v4 ledger = `25` calls; total across all 4 ledgers = `75` logged + `35` untracked pre-milestone triage = `110` historical calls). Original rows `1–20` and all 3 prior ledgers remain byte-unchanged.

---

## Erratum (2026-12-17)

Under Rubric v2, all 122-image hidden-truth server passes referenced above are **`development`** (not confirmatory or clean held-out) because the same 122 server images accumulated `130` historical calls; see root `BLIND_LOOKS.md`.
