# Pre-Registration: Side Study `sigma-gp` — Restore GP Posterior Std (`gp_sd`, `gp_gap`) in Stage-2 Uncertainty Head

**Branch:** `side-127-sigma-gp` (branched from anchor `side-127-better-method` @ `649bfaaf55cc58e4f489f581a0ad8f2f19407abb`)  
**Evidence level:** All numbers from this side study are strictly **`development`** (`0` hidden-truth server calls, `0` blind looks). The frozen headline method (`stack_gp_pnp_drunet` @ `649bfaa`) and its committed numbers stay unchanged.  
**Committed strictly before any code edit or scored run.**

---

## 1. Motivation and Exact Code Change (Design §4, Option B / Gemini Round-2 E-2)

In `stack_gp_pnp_drunet`, Stage 1 (`drunet_fwsp/stage1_bridge.py:174-179`) already computes two GP-derived uncertainty features on non-cutoff masks (`do_stack = stack_gp and kind != "cutoff"`):
- `gp_sd`: anisotropic Matérn-3/2 GP posterior standard deviation (`cal_out["gp_sd"]`, `full_out["gp_sd"]`),
- `gp_gap`: absolute disagreement between the GP mean and the Stage-1 ensemble mean (`|gp_mu - mu|`).

Both features are stored in `feats_cal` and `feats_full`, but Stage-2 uncertainty recalibration (`drunet_fwsp/method_drunet_fwsp.py:419-481`, `_recalibrate_stage2_uncertainty`) initializes `b_keys = list(_NONCUT_FEAT_KEYS)` plus 9 Stage-2 neural/roughness features and therefore drops `gp_sd` and `gp_gap`. Meanwhile, the equal-wrapper control `gp_mlfit_pnp_drunet` retains `ana_own = gp_sd` in the same Stage-2 uncertainty head.

**Exact change (default-off flag, ~6 lines):**
- Add a default-off boolean flag `use_gp_unc_feats: bool = False` to `_recalibrate_stage2_uncertainty` and thread it through `reconstruct_stage2_variants` in `spikes/1.27-trust-the-fill/drunet_fwsp/method_drunet_fwsp.py`.
- In the non-cutoff branch (`kind != "cutoff"`), when `use_gp_unc_feats=True` and `"gp_sd" in fc` (and in `ff`), append `"gp_sd"` and `"gp_gap"` to `b_keys` with prior `extra_prior` (`0.06`), guarded by the exact same standard-deviation check used for `extra_keys`: `float(np.std(fc[gk][cal])) > 1e-8 and float(np.std(ff[gk][m])) > 1e-8`.
- No external method is adopted; no mean prediction code (`mu_s1`, PnP-DRUNet, convex blend, cutoff branch) is touched. When `use_gp_unc_feats=False` (default), execution is byte-identical to `649bfaa`.

---

## 2. Equal-Footing Arms and Compute Protocol

All three arms are evaluated on the **same remote CPU host** in the **same run** (`device="cpu"`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`, `torch.set_num_threads(1)`, at most 6 worker processes, `verify_reset_sha=True`, frozen `drunet_gray.pth` SHA-256 `ebafe4afd74c74bdea135380fa1ee6a5e5f24f6260f9dbd4feddb067498ec156`, network sockets and `gradio_client` blocked at import time). Committed CUDA numbers are never compared directly against CPU variant runs.

| Arm | Role | Description |
|---|---|---|
| `stack_gp_pnp_drunet` | Frozen anchor (`649bfaa`) | `stack_gp=True`, `use_gp_unc_feats=False` (default off) |
| `stack_gp_pnp_drunet_sigmagp` | Variant (`sigma-gp`) | `stack_gp=True`, `use_gp_unc_feats=True` (restores `gp_sd`, `gp_gap` in non-cutoff Stage-2 σ head) |
| `gp_mlfit_pnp_drunet` | Equal-wrapper control | Unchanged `649bfaa` ML-fit GP + frozen PnP-DRUNet + Stage-2 UQ with `ana_own = gp_sd` |

Because `stack_gp_pnp_drunet` and `stack_gp_pnp_drunet_sigmagp` execute the exact deterministic Stage-1 bundle and PnP-DRUNet passes (`max |diff| = 0` verified empirically on a multi-modality parity check against two independent calls to `reconstruct_stage2_variants`), both arms are scored on identical inputs, masks, and `metrics.score_image` (verified within `5.551e-17` of challenge `scoring.py` SHA-256 `2bee22fc...`).

---

## 3. Frozen Evaluation Sets (Strictly `development`, 0 Server Calls)

1. **Primary set — Frozen 396-case offline set (`local_val.build_val_cases`):**
   - 396 cases across 81 source images and 30 `dataset × mask_kind` cells (`25` non-cutoff cells = `315` cases; `5` cutoff cells = `81` cases).
   - Frozen set SHA-256 asserted before scoring: `5140730264f16b9afffbba78d7a5a75ff1aa1d9967801470ad82210eeea76421`.
   - Raw per-case output: `spikes/1.27-trust-the-fill/better_method/logs/offline_396_sigmagp_per_case.csv.gz`.
2. **Secondary set — 34 external scans, MAR subset (`v4_blocker_fixes/logs/ood_127b_split.json`):**
   - 34 scans (`3` 512×512 STM + `31` EPFL SICM) × `3` MAR masks (`tilted_dropouts_35`, `elliptical_voids`, `cutoff_22`) = `102` cases (`68` non-cutoff + `34` cutoff).
   - All 170 truth + mask SHA-256 hashes verified against `ood_127b_split.json` before scoring.
   - Raw per-case output: `spikes/1.27-trust-the-fill/better_method/logs/ood_34_mar_sigmagp_per_case.csv.gz`.
   - Labelled strictly **`development`** (never held out, blind, or confirmatory).

---

## 4. Bootstrap and Statistical Settings

Matching `PREREG_127B.md`, `analyze_better.py`, and `replay_better.py`:
- **396-case offline set:** Paired stratified clustered bootstrap over the `81` source images in `10` strata (`dataset × {clean canvas, cutoff source}`), `B = 10,000` draws, `seed = 20261217`, `[2.5%, 97.5%]` percentile 95% confidence interval. Macro means are unweighted means of the 30 cell means (and 25 non-cutoff cell means for non-cutoff metrics).
- **34-scan MAR set:** Paired clustered bootstrap over the `34` independent scans (equal weight `1/34` per scan, averaging each scan's MAR cases first), `B = 10,000` draws, `seed = 20261217`, `[2.5%, 97.5%]` percentile 95% confidence interval (reported for all 102 MAR cases and the 68 non-cutoff MAR cases).
- **Tie rule:** If a 95% confidence interval includes `0` (`CI_lo <= 0 <= CI_hi`), the comparison is called a **TIE**.

---

## 5. Pre-Registered Keep Bars (Copied Verbatim from Design §4)

All numbers **development**:
- **B0:** max |Δμ| = 0 on every case (σ-only change).
- **B1:** 396 set, non-cutoff `u_r` variant − frozen > 0 with the 95% interval entirely above 0.
- **B2:** macro CRPS change ≤ +0.5%.
- **B3:** CalErr change ≤ +0.002.
- **B4:** deep-interior Cov90 (> 2 px from observed) on `lakes` does not fall (frozen value from `v4_blocker_fixes/logs/edge_interior_cov90_396.csv`).
- Report the 34-scan MAR `u_r` and Cov90 as a secondary development row.

### Operational Definitions & Verdict Rule
- **B0 check:** `max |mu_variant - mu_frozen| == 0.0` on every evaluated case (396 offline + 102 34-scan MAR), logged per case in the raw CSV as `max_abs_dmu`, plus standalone independent-call parity check on `reconstruct_stage2_variants`.
- **B1 check:** On the 396-case offline set, 25-cell non-cutoff macro `unc_err_corr` difference `(variant - frozen)` has point estimate `> 0` and 95% clustered bootstrap lower bound `CI_lo > 0`. (A tie fails B1.)
- **B2 check:** On the 396-case offline set, 30-cell macro CRPS relative change `(CRPS_variant / CRPS_frozen) - 1 <= +0.005` (`+0.5%`), same host and run.
- **B3 check:** On the 396-case offline set, 30-cell macro CalErr difference `CalErr_variant - CalErr_frozen <= +0.002`, same host and run.
- **B4 check:** On the 396-case offline set (`mask_kind == "lakes"`, `n = 63` cases), mean deep-interior `Cov90` (`edt(comb_mask) > 2.0`, exact definition of `v4_blocker_fixes/logs/edge_interior_cov90_396.csv` and `run_offline_better.py:_edge_interior`) satisfies `cov90_interior_lakes(variant) >= cov90_interior_lakes(frozen)` on the same-host run (for full transparency, also reported alongside the committed `edge_interior_cov90_396.csv` `trust_the_fill_v4` value `0.83753` and committed CUDA `stack_gp_pnp_drunet` value `0.82433`).
- **Verdict:** **KEEP** if and only if **all five bars (B0, B1, B2, B3, B4) PASS**. Otherwise **DROP**, recorded as a failed development variant. Zero post-hoc retuning, zero server calls.
