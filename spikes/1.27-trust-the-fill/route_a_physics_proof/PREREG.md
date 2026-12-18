# Pre-Registration: Challenge 1.27 Route A Offline Physics & UQ Proof Package

Written and committed **before** executing the full 396-case offline sweep or the 122-image raw physics probe.

- **Branch:** `route-a-127-physics-proof` (branched from `pkg-127-submission` at `924aaa3`).
- **Server budget:** **0 Hugging Face Space calls** (enforced in `harness_route_a.py` by blocking `socket.connect`, `socket.connect_ex`, `socket.create_connection`, and `gradio_client` import).
- **Isolation contract:** Zero modifications outside `spikes/1.27-trust-the-fill/route_a_physics_proof/`. Frozen Stage-1 files (`method.py`, `backbone.py`, `stem_lockin.py`, `logs/`), Tier-2 files (`drunet_fwsp/`), equal-footing control (`fairness_equal_uq/`), and packaging files (`README.md`, `RESULTS.md`, `submission_pack/`) remain byte-identical to `924aaa3`.
- **Fail-loud policy:** No silent fallbacks. Any unexpected `use_cal == False` on the fixed harness, any non-finite/negative std, or any invariance check `!= 0.0` aborts the run.

---

## 1. Frozen Inputs and Aggregation Rules

1. **Offline split:** All **396** self-masked cases built deterministically by `../local_val.build_val_cases` across the 5 modalities (`afm_height`: 69, `pfm_amplitude`: 69, `topography`: 164, `kpfm`: 37, `stem`: 57) and 6 mask kinds (`blobs`, `cutoff`, `dropped_pixels`, `lakes`, `random_lines`, `scan_lines`).
2. **Real masked inputs (observed pixels only, zero ground truth):** All **122** masked micrographs in `data/raw/1.27` (`afm_height`: 21, `pfm_amplitude`: 21, `topography`: 51, `kpfm`: 10, `stem`: 19).
3. **Blind server responses (read-only, SHA-256 pinned):** The 20 committed server JSON responses (`5` modalities × `4` methods: `trust_the_fill`, `pnp_drunet`, `biharmonic_spatial_uq`, `kalman_rts_fixed_spatial_uq`) already in `../logs/`, `../drunet_fwsp/logs/`, and `../fairness_equal_uq/logs/`.
4. **Aggregation:** Identical to the official server and `metrics.py::aggregate_scores`: within each `(modality, mask_kind)` cell take the unweighted mean over cases; each modality `overall` is the unweighted mean over its 6 mask kinds; `macro` is the unweighted mean over the 5 modalities (equivalently, unweighted mean over all 30 `(modality, mask_kind)` cells).
5. **Bootstrap CIs:** Deterministic percentile bootstrap over the 30 paired `(modality, mask_kind)` cell differences, `B = 10,000` resamples, fixed PRNG seed `20261216` (`random.Random(20261216)` in pure Python stdlib).

---

## 2. Harness Fallback Reproduction and Fix

- **OLD harness (`run_old`):** Runs the frozen `stage1_bridge.run_stage1_bundle` and `equal_uq.equal_uq_from_bundle` with the committed `backbone.classify_mask_geometry` on the composite mask `orig_mask | eval_mask`.
  - **Check H1:** Must reproduce the committed `fairness_equal_uq/logs/offline_396_equal_uq_per_case.csv.gz` macro and per-case metrics within `1e-9` and reproduce the exact `80/396` unfitted-std fallback count (`59/63` `scan_lines`, `21/63` `dropped_pixels`).
- **FIXED harness (`run_fixed`):** Rebinds `stage1_bridge.classify_mask_geometry` in memory only to return the case's intended synthetic `mask_kind` (`case["mask_kind"]`). No frozen file is edited.
  - **Check H2:** Must achieve `396/396` fitted holdouts (`fixed_use_cal == 1`, `0/396` fallbacks).
  - **Check H3:** Must achieve exact `0.0` max `|diff|` across all 396 cases on all 4 invariance checks (`t1_head_invariance`, `t1_cur_vs_frozen_sd`, `bh_cur_vs_equal_uq`, `kf_cur_vs_equal_uq`) and `0` non-finite or negative outputs.

---

## 3. Pre-Registered Head Variants (Evaluated for All 3 Fills on 396 Fixed Cases)

All 3 fills — Tier 1 `trust_the_fill` (`t1`), `biharmonic_norm_core` (`bh`), and `kalman_rts_fixed_norm` (`kf`, `p00=25`) — are scored through the **unchanged** Tier-1 uncertainty fitting routine (`equal_uq.head_std_n` -> `method._fit_unc_weights_and_scale`). Variants modify only the feature list and prior vector passed to that routine:

| Head ID | Feature Set | Purpose |
|---|---|---|
| `cur` | Shipped Tier-1 keys/priors (8 non-cutoff / 5 cutoff) | Equal-footing reference on fixed harness |
| `noB` | `cur` minus the 3 Tier-1 borrowed features (`epist`, `d_bih_spde`, `sqrt_mu`) | Isolates feature-borrowing contribution to baseline `u_r` |
| `noSqrtMu` | `cur` minus `sqrt_mu` on all 5 modalities | Tests removing universal shot-noise term everywhere |
| `gateSqrtMu` | `cur` minus `sqrt_mu` whenever `not is_periodic` (Bragg gate) | Modality-blind shot-noise gate (drops on SPM + amorphous STEM) |
| `nlfForSqrtMu` | `cur` with `sqrt_mu` replaced by measured noise-level function `nlf` (`nlf * sat_Ly` on cutoff) | Modality-blind measured noise law (`v(t) = a + b t + c t^2`, `a,b,c >= 0`) |
| `v4` | `cur` + 4 physics features (`dirn`, `drm`, `lapmu`, `nlf`, each prior `0.05`) | Equal-improved-head comparison across all 3 fills |
| `v4noB` | `v4` minus the 3 borrowed features (`epist`, `d_bih_spde`, `sqrt_mu`) | Equal-improved-head comparison without borrowed Tier-1 features |

---

## 4. Four Pre-Registered Proofs

1. **Proof 1 — `u_r` Residual-Whitening Ceiling & Feature-Borrowing Decomposition (396 fixed cases):**
   - Report macro and per-modality `u_r` for `(t1, bh, kf)` × `(cur, noB, v4, v4noB)`, paired 30-cell differences (`t1 - bh`, `t1 - kf`) with 95% bootstrap CIs and W/T/L cell counts, fraction of each baseline's `u_r` lead removed when dropping the 3 borrowed features, single-feature `corr(|mu_base - mu_t1|, |err_base|)`, and truth-based leave-one-out (`sigma = 2 px`) upper reference `oracle_loo_*`.
2. **Proof 2 — Blind-Server `CalErr` Bootstrap CI vs Equal-UQ Kalman (and Biharmonic):**
   - From the 20 committed blind-server JSONs (30 paired cells, 122 images), report paired mean difference, 95% bootstrap CI (`B = 10,000`, seed `20261216`), and W/T/L cell counts for `CalErr`, `u_r`, `CRPS`, and `Cov90` for both Tier 1 and Tier 2 against `kalman_rts_fixed_spatial_uq` and `biharmonic_spatial_uq`. Supplement with fixed-396 offline `CalErr` differences and standardized residual excess kurtosis (`kurt_z_t1_cur`, `kurt_z_kf_cur`).
3. **Proof 3 — STEM Interior `u_r` Shot-Noise Ceiling Check:**
   - From `raw_122_physics.csv` (observed pixels only) and `diag_fixed.csv` / `scores_fixed.csv` (396 fixed cases): report per-modality fast/slow-axis noise (`s_fast_n`, `s_slow_n`), row/column line-offset noise, 8-bin bright/dark noise variance ratio, STEM observed noise share of image std, fitted `nlf_cv_true` and analytical Gaussian/Laplace `u_r` ceiling (`u_r_max = sqrt(2/pi) * cv / sqrt(cv^2 + 1 - 2/pi)`), truth-based LOO upper bound per STEM mask kind, and the share of biharmonic's offline STEM `u_r` lead explained by borrowed features.
4. **Proof 4 — Modality-Honest `sqrt_mu` Offline Ablation (all 5 modalities, 396 fixed cases):**
   - Report per-modality and macro `PSNR`, `CRPS`, `CalErr`, `Cov90`, and `u_r` deltas (with 95% bootstrap CIs and cell W/T/L counts) for `noSqrtMu - cur`, `gateSqrtMu - cur`, and `nlfForSqrtMu - cur` on Tier 1 (`t1`), alongside per-modality fitted feature weights and fractional std shares from `weights_t1_cur.csv` and single-feature correlations `corr_sqrt_mu_t1` vs `corr_nlf_t1`.

---

## 5. Pure-Stdlib Replay & Tamper Verification Contract

After the single full run on the Linux compute workstation (`<= 24` CPU workers, `threads_per_worker = 1`), `replay_route_a.py --replay` (pure Python 3 stdlib, `-O` safe, zero third-party packages, zero network) must:
1. Verify `logs/SHA256SUMS.json` matches a pinned constant and every tracked code/doc/raw-CSV/committed-server-JSON input matches its SHA-256.
2. Recompute every headline metric, bootstrap CI, win/loss count, and proof table directly from the raw per-sample CSVs (`cases.csv`, `scores_old.csv`, `scores_fixed.csv`, `diag_fixed.csv`, `weights_t1_cur.csv`, `raw_122_physics.csv`) and the 20 committed blind-server JSONs (never trusting pre-aggregated summary JSONs).
3. Verify H1 (exact match to committed `fairness_equal_uq/logs/offline_396_equal_uq_per_case.csv.gz` and `80/396` old fallbacks), H2 (`0/396` fixed fallbacks, `0/122` real-input fallbacks), and H3 (`0.0` max diff on all invariance checks).
4. Verify all generated tables appear verbatim in `RESULTS.md` and pass strict hygiene scanning (`0` personal paths, foreign emails, hostnames, or credential patterns).
5. Exit `0` under `env -i PATH=/usr/bin:/bin /usr/bin/python3 -O` from a fresh `git archive HEAD` export, and exit `1` when a single digit in any raw per-sample CSV is modified.

Whatever the numbers show will be reported verbatim, without post-hoc retuning.

---

## Erratum (2026-12-17)

Under Rubric v2, all 122-image hidden-truth server passes referenced above are **`development`** (not confirmatory or clean held-out) because the same 122 server images accumulated `130` historical calls; see root `BLIND_LOOKS.md`.
