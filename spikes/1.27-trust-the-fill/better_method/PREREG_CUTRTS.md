# Pre-Registration: Side Study `cutrts` (Kalman-RTS as a Selectable Cutoff Stack Member)

**Branch:** `side-127-cutrts` (branched from `side-127-better-method` @ `649bfaaf55cc58e4f489f581a0ad8f2f19407abb`)  
**Evidence level of all new numbers from this study:** **`development`** (never confirmatory, held out, or blind — both the 34 external scans and the 396-case offline set were read when designing this study).  
**Server calls:** `0` (strictly local / remote CPU host only; zero calls to the challenge Space hidden-truth server; frozen headline numbers unchanged).

---

## 1. Objective and Mechanism

On the 34 external scans (`1.27-B`, MAR), the frozen candidate `stack_gp_pnp_drunet` loses CRPS to `kalman_rts_fixed` (my re-implementation of the Reddy and Kalinin (2026) method) by `+0.00293 [+0.00065, +0.00536]`, driven entirely by `cutoff_22` (`23.216 dB / 0.05313 CRPS` vs `25.116 dB / 0.04196 CRPS`), while winning both non-cutoff MAR masks and winning all 5 cutoff modalities on the 122 server images (`+0.48` to `+3.34 dB`).

This side study tests adding the repo's existing `kalman_rts_fixed_norm` (`backbone.py`) as an additional selectable candidate `"rts_cut"` inside the cutoff branch of `_run_physics_candidates` (`method.py`), behind a **default-off flag `cutoff_rts=False`**, threaded through `drunet_fwsp/stage1_bridge.py:run_stage1_bundle`:
- Inserted **before** `"lockin_wm"` so lock-in remains last (`"lockin" in names[-1]`).
- Cutoff simplex prior keyed by candidate name (replacing the `K == 4` check):
  - `cutoff_rts=False` (unchanged default):
    - `["wm_fast", "wm_nom", "wm_slow"]` → `[0.15, 0.70, 0.15]`
    - `["wm_fast", "wm_nom", "wm_slow", "lockin_wm"]` → `[0.08, 0.25, 0.07, 0.60]`
  - `cutoff_rts=True` (`rts_cut` prior `0.10`, taken proportionally from the Whittle-Matérn variants; `rel_ridge = 0.06` unchanged):
    - `["wm_fast", "wm_nom", "wm_slow", "rts_cut"]` → `[0.135, 0.630, 0.135, 0.10]`
    - `["wm_fast", "wm_nom", "wm_slow", "rts_cut", "lockin_wm"]` → `[0.060, 0.1875, 0.0525, 0.10, 0.60]`
- Final clip `[obs_lo, obs_hi]` and Stage-1 cutoff σ head (`_CUTOFF_FEAT_KEYS`, including ensemble spread `epist`) remain unchanged.
- All frozen arms (`stack_gp_pnp_drunet`, `pnp_drunet_v4`, `trust_the_fill_v4`) keep `cutoff_rts=False`.
- **Judge text disclosure requirement:** Because the variant contains the Reddy and Kalinin (2026) method (`kalman_rts_fixed_norm`) as a stack member, any improvement over `kalman_rts_fixed` on cutoff means the holdout stack chooses it per image when its holdout score is better.

---

## 2. Equal-Footing Arms List (Same Host, Same Run, Challenge `scoring.py`)

All arms are executed on the remote CPU host (`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1`, `torch.set_num_threads(1)`, at most 6 worker processes, 0 GPU usage, network hard-blocked) and scored with the the challenge's `scoring.py` (commit `fc49f390ab65199c0d0c8f90909cdc878e2318a9`, SHA-256 `2bee22fc14e705e2ca66b0d639fd414814cb3f605b985a8837e5e0f4c4b2076f`, cross-checked against `metrics.score_image` with tolerance `1e-11`):

| Arm | Role | Cutoff Handling | Non-Cutoff Handling |
|---|---|---|---|
| `stack_gp_pnp_drunet` | Frozen method (`cutoff_rts=False`) | Tier-1 Whittle-Matérn (+ Bragg lock-in) | GP-stacked Tier 1 + 3-step PnP-HQS DRUNet + Stage-2 UQ |
| `gp_mlfit_pnp_drunet` | Frozen equal-wrapper control | Pure ML-fit Matérn-3/2 GP + pure-noB UQ | ML-fit GP + 3-step PnP-HQS DRUNet + Stage-2 UQ (`ana_own=gp_sd`) |
| `kalman_rts_fixed` | Reddy and Kalinin (2026) method (my re-impl.) | Kalman-RTS extrapolation + native RTS std | 2D anisotropic Kalman-RTS + native RTS std |
| `kalman_noB_uq` | Equal-UQ Reddy and Kalinin (2026) method | Kalman-RTS extrapolation + pure-noB UQ | 2D anisotropic Kalman-RTS + pure-noB UQ |
| `trust_the_fill_v4` | Frozen Tier-1 v4 CPU baseline (`cutoff_rts=False`) | Tier-1 Whittle-Matérn (+ Bragg lock-in) | Tier-1 Whittle-Matérn + biharmonic + Kalman + lock-in |
| `stack_gp_pnp_drunet_cutrts` | **Variant (`cutoff_rts=True`)** | Tier-1 Whittle-Matérn + `rts_cut` (+ lock-in), SLSQP holdout stack (`rts_cut` prior `0.10`, `rel_ridge=0.06`) | Byte-identical to `stack_gp_pnp_drunet` (`cutoff_rts` only read in cutoff branch) |
| `gp_mlfit_pnp_drunet_cutrts` | **Optional control with cutoff choice** | 2-member holdout stack of `gp_matern32_2d_norm(fit_ml=True)` + `kalman_rts_fixed_norm` (same `cal` holdout, SLSQP `prior_w=[0.90, 0.10]`, `rel_ridge=0.06`, pure-noB UQ with `ana_own=gp_sd` + `epist` prior `0.10`) | Byte-identical to `gp_mlfit_pnp_drunet` |

---

## 3. Datasets, Seeds, and Bootstrap Settings

- **All numbers from both sets are `development`.**
- **34 external scans (`1.27-B` split, `v4_blocker_fixes/logs/ood_127b_split.json`, 170 SHA-256 hashes verified):**
  - MAR subset: `34 scans × 3 MAR masks` (`tilted_dropouts_35`, `elliptical_voids`, `cutoff_22`) = `102 cases` (all 7 arms scored in one run on the remote CPU host).
  - Equal weight per scan (`1/34` per scan, averaging across a scan's MAR masks first).
  - **Bootstrap:** Paired cluster bootstrap over the `N = 34` scans, `B = 10,000` resamples, `seed = 20261217`, `[2.5%, 97.5%]` percentile 95% CI (exact same protocol as `PREREG_127B.md` and `analyze_127b.py`).
  - Win/Tie/Loss per metric: higher-is-better (`psnr`, `ssim`, `pearson`, `unc_err_corr`) WIN if `CI_lo > 0`, LOSS if `CI_hi < 0`, else TIE; lower-is-better (`nrmse`, `nmae`, `crps`, `calib_error`) WIN if `CI_hi < 0`, LOSS if `CI_lo > 0`, else TIE; `coverage_90` evaluated on `|Cov90 - 0.90|` (lower is better).
- **Frozen 396-case offline set (`local_val.build_val_cases`, SHA-256 `5140730264f16b9afffbba78d7a5a75ff1aa1d9967801470ad82210eeea76421`):**
  - Cutoff subset: all `5` cutoff cells (`afm_height` 14, `kpfm` 7, `pfm_amplitude` 14, `stem` 12, `topography` 34; `81` cutoff cases across `81` sources), all 7 arms scored on the remote CPU host.
  - Macro metric = unweighted mean of the 5 modality cell means.
  - **Bootstrap:** Stratified 81-source clustered bootstrap over the 5 modality strata (`B = 10,000` resamples, `seed = 20261217`), `[2.5%, 97.5%]` percentile 95% CI.
- **K0 non-cutoff identity sample:**
  - `30` non-cutoff cases from the 396-case offline set (`6` per modality across all 5 modalities, deterministic first 6 sorted non-cutoff case IDs per modality) PLUS `>= 10` non-cutoff 34-scan cases (in fact all `68` non-cutoff MAR cases from the 34-scan run, or deterministic 10-case subset if checked directly with array-level `max |Δμ|` and `max |Δσ|`).

---

## 4. Pre-Registered Keep Bars (K0–K4, Copied Verbatim from Design §2.4)

All numbers **development**. 34-scan clustered bootstrap `B=10,000`, `seed=20261217` (same as `PREREG_127B.md`); 396-set 81-source clustered bootstrap `B=10,000`, `seed=20261217`.

| Bar | Data | Pass condition |
|---|---|---|
| K0 identity | 30 non-cutoff cases (6 per modality from the 396 set) + 10 non-cutoff 34-scan cases | Variant output byte-identical to frozen (`max |Δμ| = max |Δσ| = 0`), same host. A sample suffices because the flag is read only in the cutoff branch (also verified for `trust_the_fill_v4` untouched and `gp_mlfit_pnp_drunet_cutrts` vs `gp_mlfit_pnp_drunet`) |
| K1 no server-style regression | 396 set, cutoff cells (5 cells, 81 cases; design noted "about 66 cases") | Variant − frozen: macro PSNR ≥ −0.05 dB, no single cutoff cell below −0.20 dB, macro CRPS change ≤ +1.0% |
| K2 Kalman-RTS gap | 34 scans, MAR (102 cases, the pre-registered metric set) | Variant − Reddy and Kalinin (2026) method CRPS: point estimate below the frozen method's +0.00293 **and** 95% interval no longer entirely above 0 (tie). Win only if entirely below 0 |
| K3 control comparison holds | 34 scans, MAR | Variant vs control still 0 losses across the 9 metrics |
| K4 no new crash | All cases | 0 crashes, 0 silent fallbacks (same fallback audit columns as `fallback_audit_396_offline.csv.gz`) |

**Decision rule:**
- **KEEP** = K0–K4 all pass. Record the variant as an extra **`development`** row in `better_method/RESULTS.md` and assert every new number against raw logs in replay (with tamper test exiting 1). The frozen method and its headline numbers remain unchanged byte-for-byte.
- **DROP** = any of K0–K4 fails. Record the failed variant in `better_method/RESULTS.md` as a failed **`development`** variant with all raw-log numbers asserted in replay.
- A tie is called a tie.

---

## 5. Planned Raw Output Artifacts

Committed under `spikes/1.27-trust-the-fill/better_method/logs/`:
1. `cutrts_k0_identity.csv` — per-case array-level `max |Δμ|` and `max |Δσ|` across 30 offline non-cutoff cases + 10 34-scan non-cutoff cases (with UTC timestamp per row).
2. `cutrts_offline_cutoff_per_case.csv.gz` — per-case metrics, `cand_names`, `weights`, `timestamp_utc`, and all 8 fallback audit columns for all 81 cutoff cases × 7 arms.
3. `cutrts_ood_mar_per_case.csv.gz` — per-case challenge-scored metrics, `org_vs_loc_maxdiff`, `cand_names`, `weights`, `timestamp_utc`, and all 8 fallback audit columns for all 102 MAR cases × 7 arms.
