# Regrade Conditions Evidence (`side-127-better-method` @ `649bfaa` / `f078bba`)

**Scope:** Audit of the three verification conditions noted in `regrade-v2-evidence-0930.md:299-303` for the 34-scan external 1.27-B run (`better_method/logs/ood_127b_better_per_case.csv.gz`) on anchor `side-127-better-method` (`f078bba` / `649bfaa`).  
**Server calls:** 0. **Compute:** local static diff, AST verification, and 122-input array census only (full 122-image end-to-end CPU parity run not executed; see Condition 3 notes).

---

## Summary Verdict Table

| Condition | Statement (`regrade-v2-evidence-0930.md:299-303`) | Status | Basis |
|---|---|---|---|
| **Condition 1** | No score was seen before the two code fixes made after the first, crashed start (`e1e905e` non-square TTA dispatch; `d93c804` gzip writer). | **not shown** | Remote host scratch logs were deleted after completion; `run_ood_127b_better.py` prints single-case `stack` vs `gp_ctl` PSNR/CRPS every 8 completed cases (`done % 8 == 0`), so 1 single-case line printed before the `e1e905e` crash and up to 17 single-case lines before the `d93c804` writer `TypeError`, even though no CSV/aggregate was written before `d93c804` and 0 method lines changed after `e1e905e`. |
| **Condition 2** | The stack method's design did not use earlier 1.27-B results on the same 34 scans. | **shown (method freeze); caveat on candidate selection timestamp** | `54aa81b` (`2026-12-17 00:53:12 +0100`) froze `PREREG.md` and the complete `stack_gp_pnp_drunet` solver code **12 min before** `side-127-b-ood-mnar` pre-registration (`66e4d30`, `01:05:16 +0100`) and **53 min before** `1.27-B` results (`495eaa3`, `01:46:50 +0100`). Offline 396-case scoring ran `00:00:43Z`–`01:03:17Z` (`01:00:43`–`02:03:17 +0100`); candidate selection commit `d460bae` (`02:32:51 +0100`) post-dates `495eaa3` by 46 min. |
| **Condition 3** | Method-code changes after the server pass (`54aa81b` → `f078bba` / `649bfaa`) do not change any server-scored output. | **shown (for frozen candidate `stack_gp_pnp_drunet` method code; runner timing caveat noted)** | Only 2 method hunks exist in `stack_gp_pnp_drunet`'s entire import path (`backbone.py:61-66` and `method_drunet_fwsp.py:159-174`); all other imported modules have 0 diff. On all 122/122 server inputs: `122/122` are `(256, 256)` (`non_square=0`), `0/122` have zero observed variance (`min_obs_rng=1.370542e-10`), `normalize_observed` parity is `0.000e+00` across all 122 inputs, and the `H == W` branch in `_run_pnp_hqs_core` is AST-identical to `54aa81b`. **Caveat:** `better_method/eval_blind_better.py` was first committed at `d460bae` (`01:32:51Z`), 55 s *after* the `01:31:46Z`–`01:31:56Z` server calls, not before. |

---

## Condition 3 — Post-Freeze Method Parity on the 122 Server Inputs (**shown** for method code)

### 3.1 Post-Freeze `.py` Diff Scope (`54aa81b` → `f078bba` and `f078bba` → `649bfaa`)

Command:
```sh
git diff --stat 54aa81b f078bba -- 'spikes/1.27-trust-the-fill/*.py' 'spikes/1.27-trust-the-fill/**/*.py'
```
Verbatim stdout:
```text
 spikes/1.27-trust-the-fill/backbone.py             |   4 +-
 .../better_method/analyze_127b.py                  | 223 +++++
 .../better_method/eval_blind_better.py             | 531 ++++++++++++
 .../better_method/f4_mnar_cal.py                   | 323 +++++++
 .../better_method/replay_better.py                 | 951 +++++++++++++++++++++
 .../better_method/run_kq9_better.py                | 188 ++++
 .../better_method/run_ood_127b_better.py           | 297 +++++++
 .../better_method/run_stage_b_control.py           | 435 ++++++++++
 .../better_method/run_stage_c_checks.py            | 314 +++++++
 .../drunet_fwsp/method_drunet_fwsp.py              |  22 +-
 .../drunet_fwsp/replay_drunet_fwsp.py              | 226 +++--
 .../fairness_equal_uq/replay_equal_uq.py           |  41 +-
 spikes/1.27-trust-the-fill/replay.py               | 151 +++-
 .../route_a_physics_proof/replay_route_a.py        |   2 +-
 .../submission_pack/make_demo_capture.py           | 151 ++--
 .../submission_pack/make_figures.py                |  97 ++-
 .../v4_blocker_fixes/baselines_v4.py               |   9 +-
 .../v4_blocker_fixes/replay_v4.py                  | 310 +++++--
 18 files changed, 3951 insertions(+), 324 deletions(-)
```

Between `f078bba` and `649bfaa`, `git diff --stat f078bba 649bfaa` touches 0 method files (only markdown docs, `SHA256SUMS.json`, replay scripts, and `make_demo_capture.py` / `make_figures.py`).

### 3.2 Complete Import Path of `stack_gp_pnp_drunet` and Exact Method Diffs (`54aa81b..649bfaa`)

Files in `stack_gp_pnp_drunet`'s runtime import graph:
- `drunet_fwsp/method_drunet_fwsp.py` — **1 hunk** (lines 159–174, non-square TTA shape dispatch)
- `backbone.py` — **1 hunk** (lines 61–66, fail-loud `ValueError` on zero observed variance)
- `v4_blocker_fixes/baselines_v4.py` — **1 hunk** (lines 809–836) inside `biharmonic_pnp_drunet_reconstruct` (control `gp_mlfit_pnp_drunet` only); `gp_matern32_2d_norm` (lines 510–640, the only function imported by `stage1_bridge.py:53`) has **0 diff** (`GP_IDENTICAL`).
- `method.py`, `drunet_fwsp/stage1_bridge.py`, `drunet_fwsp/drunet_model.py`, `stem_lockin.py`, `metrics.py` — **0 diff**.

Command:
```sh
git diff 54aa81b 649bfaa -- spikes/1.27-trust-the-fill/backbone.py spikes/1.27-trust-the-fill/drunet_fwsp/method_drunet_fwsp.py spikes/1.27-trust-the-fill/v4_blocker_fixes/baselines_v4.py spikes/1.27-trust-the-fill/method.py spikes/1.27-trust-the-fill/drunet_fwsp/stage1_bridge.py spikes/1.27-trust-the-fill/drunet_fwsp/drunet_model.py spikes/1.27-trust-the-fill/stem_lockin.py spikes/1.27-trust-the-fill/metrics.py
```
Verbatim stdout (the 2 hunks in `stack_gp_pnp_drunet`'s path plus the control-only hunk in `baselines_v4.py`):
```diff
diff --git a/spikes/1.27-trust-the-fill/backbone.py b/spikes/1.27-trust-the-fill/backbone.py
index f0c23bd..410e009 100644
--- a/spikes/1.27-trust-the-fill/backbone.py
+++ b/spikes/1.27-trust-the-fill/backbone.py
@@ -61,7 +61,9 @@ def normalize_observed(img: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, f
         scale = float((q75 - q25) / 1.3489795)
     if not np.isfinite(scale) or scale <= 0.0:
         rng = float(np.max(vals) - np.min(vals))
-        scale = rng if rng > 0.0 else 1.0
+        if not np.isfinite(rng) or rng <= 0.0:
+            raise ValueError("normalize_observed: zero variance in observed pixels (~mask)")
+        scale = rng
 
     x_norm = np.zeros_like(arr, dtype=np.float64)
     x_norm[obs] = (vals - center) / scale
diff --git a/spikes/1.27-trust-the-fill/drunet_fwsp/method_drunet_fwsp.py b/spikes/1.27-trust-the-fill/drunet_fwsp/method_drunet_fwsp.py
index ab4a727..2287b3f 100644
--- a/spikes/1.27-trust-the-fill/drunet_fwsp/method_drunet_fwsp.py
+++ b/spikes/1.27-trust-the-fill/drunet_fwsp/method_drunet_fwsp.py
@@ -156,12 +156,22 @@ def _run_pnp_hqs_core(
     if use_tta:
         s_last = float(np.clip(alpha * (decay ** (n_iter - 1)) * u_rms, sigma_floor, sigma_max))
         x0 = pnp_01.astype(np.float32)
-        batch = torch.from_numpy(
-            np.stack([x0, x0[:, ::-1].copy(), x0[::-1, :].copy(), x0.T.copy()], axis=0)[:, None, :, :]
-        ).to(dev)
-        with torch.no_grad():
-            zb = model(batch, s_last)[:, 0].cpu().numpy().astype(np.float64)
-        stack = np.stack([zb[0], zb[1][:, ::-1], zb[2][::-1, :], zb[3].T], axis=0)
+        if x0.shape[0] == x0.shape[1]:
+            batch = torch.from_numpy(
+                np.stack([x0, x0[:, ::-1].copy(), x0[::-1, :].copy(), x0.T.copy()], axis=0)[:, None, :, :]
+            ).to(dev)
+            with torch.no_grad():
+                zb = model(batch, s_last)[:, 0].cpu().numpy().astype(np.float64)
+            stack = np.stack([zb[0], zb[1][:, ::-1], zb[2][::-1, :], zb[3].T], axis=0)
+        else:
+            batch3 = torch.from_numpy(
+                np.stack([x0, x0[:, ::-1].copy(), x0[::-1, :].copy()], axis=0)[:, None, :, :]
+            ).to(dev)
+            batch_t = torch.from_numpy(x0.T.copy()[None, None, :, :]).to(dev)
+            with torch.no_grad():
+                zb3 = model(batch3, s_last)[:, 0].cpu().numpy().astype(np.float64)
+                zbt = model(batch_t, s_last)[0, 0].cpu().numpy().astype(np.float64)
+            stack = np.stack([zb3[0], zb3[1][:, ::-1], zb3[2][::-1, :], zbt.T], axis=0)
         tta_std_01 = np.std(stack, axis=0)
         out_01 = np.clip(np.mean(stack, axis=0), 0.0, 1.0)
         out_01[obs] = y01_in[obs]
diff --git a/spikes/1.27-trust-the-fill/v4_blocker_fixes/baselines_v4.py b/spikes/1.27-trust-the-fill/v4_blocker_fixes/baselines_v4.py
index 6b6b5fb..5c69ff1 100644
--- a/spikes/1.27-trust-the-fill/v4_blocker_fixes/baselines_v4.py
+++ b/spikes/1.27-trust-the-fill/v4_blocker_fixes/baselines_v4.py
@@ -809,8 +809,11 @@ def biharmonic_pnp_drunet_reconstruct(
         mu_pnp_c_n = (mu_pnp_cal_oof - center) / scale
         abs_err_cal = np.abs(x_n - mu_pnp_c_n)
 
-        feats_full = compute_pure_nob_features(x_n, mu_pnp_f_n, m, kind, ana_own=None)
-        feats_cal = compute_pure_nob_features(x_n, mu_pnp_c_n, comb, kind, ana_own=None)
+        ana_f = gp_sd_f if init_fill == "gp_matern_2d_mlfit" else None
+        ana_c = gp_sd_c if init_fill == "gp_matern_2d_mlfit" else None
+        has_ana = init_fill == "gp_matern_2d_mlfit"
+        feats_full = compute_pure_nob_features(x_n, mu_pnp_f_n, m, kind, ana_own=ana_f)
+        feats_cal = compute_pure_nob_features(x_n, mu_pnp_c_n, comb, kind, ana_own=ana_c)
 
         s2_f = _compute_s2_unc_features(
             img_clean, m, mu_bih_f_raw.astype(np.float64), mu_pnp_raw_f, mu_pnp.astype(np.float64),
@@ -830,7 +833,7 @@ def biharmonic_pnp_drunet_reconstruct(
 
         std_full_n = fit_and_predict_pure_nob_std(
             feats_cal, feats_full, abs_err_cal, cal, m, obs_range_n, kind,
-            has_ana_own=False, extra_keys=s2_extra, extra_prior=0.06,
+            has_ana_own=has_ana, extra_keys=s2_extra, extra_prior=0.06,
             use_s2_iw_power=True, cal_comb=comb,
         )
         _, sd_raw = denormalize(mu_pnp_f_n, std_full_n, center, scale)
```

### 3.3 122-Input Shape Census, Observed-Variance Census, AST Identity, and `normalize_observed` Parity

Census across all 5 Challenge 1.27 input `.npz` archives (`data/raw/1.27/*.npz`):
```text
afm_height.npz: shapes={(256, 256): 21} n_images=21 arrays=42
kpfm.npz: shapes={(256, 256): 10} n_images=10 arrays=20
pfm_amplitude.npz: shapes={(256, 256): 21} n_images=21 arrays=42
stem.npz: shapes={(256, 256): 19} n_images=19 arrays=38
topography.npz: shapes={(256, 256): 51} n_images=51 arrays=102
TOTAL_IMAGES=122 TOTAL_ARRAYS=244 non_square=0 zero_var=0 min_obs_rng=1.370542e-10 min_obs_std=1.558567e-11
```

Committed `better_method/logs/fallback_audit_122_blind.csv` confirms `norm_zero_var = 0` (and `0` on all 8 audit columns) across all 122/122 server inputs:
```text
rows: 122 cols: ['dataset', 'id', 'mask_kind', 'norm_std_zero', 'norm_iqr_zero', 'norm_zero_var', 'slsqp_fail_fallback', 'slsqp_sum_zero', 'dir_noise_both_none', 'dir_noise_one_none', 'gp_chol_fail']
  norm_std_zero {'0'}
  norm_iqr_zero {'0'}
  norm_zero_var {'0'}
  slsqp_fail_fallback {'0'}
  slsqp_sum_zero {'0'}
  dir_noise_both_none {'0'}
  dir_noise_one_none {'0'}
  gp_chol_fail {'0'}
```

AST check of `_run_pnp_hqs_core` (`54aa81b` vs `f078bba` and `649bfaa`) and execution of `backbone.normalize_observed` (`54aa81b` vs `f078bba`) across all 122 server inputs:
```text
AST_CHECK: H==W branch in _run_pnp_hqs_core (f078bba & 649bfaa) is AST-identical to 54aa81b
NORMALIZE_PARITY: n=122 max|dx|=0.000e+00 max|dc|=0.000e+00 max|ds|=0.000e+00
```

Because every server input is `256x256` (`non_square=0`) with positive finite observed range (`zero_var=0`, `min_obs_rng=1.370542e-10`), neither post-freeze method hunk can execute a different code path on any of the 122 server inputs.

**Optional full 122-image end-to-end CPU parity run (`54aa81b` vs `f078bba`):** Not run. From logged single-thread CPU timings (`better_method/logs/ood_127b_better_per_case.csv.gz`), 104 non-cutoff `256x256` images take ~59 s per image-run on 1 CPU thread, so `104 x 2` runs on 6 CPU workers requires ~34 min (exceeding the optional 5-min compute cap and the remote host 6-process budget ahead of the 12:40 CET quiet window).

### 3.4 `better_method/eval_blind_better.py` Commit Timing vs 01:31Z Server Calls

Command:
```sh
git log --format="%H %ci %s" -- spikes/1.27-trust-the-fill/better_method/eval_blind_better.py
```
Verbatim stdout:
```text
f078bbaaf8b0d6166aab9834dc92fe9794d55f81 2026-12-17 08:06:09 +0100 1.27 better-method R2 fixes: Stage A disjoint 34-scan OOD results (PASS MAR 7W/2T/0L vs ctl, losses disclosed), Stage B claim-honesty relabeling, KQ9/thread/timing raw CSVs, updated figures/demo/replays
d460baec820eeb2b397e9205adc9111315630737 2026-12-17 02:32:51 +0100 1.27 better-method: single blind scoring of frozen Cand 2 (stack_gp_pnp_drunet @ 54aa81b; 30.53 dB, 0.0290 CRPS)
```

Server call timestamps in `better_method/logs/server_query_log_better.json` (queries 1–5, `stack_gp_pnp_drunet`):
- `query_index 1` (`afm_height`): `2026-12-17T01:31:46Z` (`02:31:46 +0100`)
- `query_index 5` (`stem`): `2026-12-17T01:31:56Z` (`02:31:56 +0100`)

**Finding:** `better_method/eval_blind_better.py` was **committed AFTER** the `01:31Z` server calls — specifically at `d460baec` (`01:32:51Z`, 55 seconds after query 5), in the same commit that added the 5 server response JSONs and `infer_122_manifest.json`. It was not committed prior to the server calls.

---

## Condition 1 — Whether Any Score Was Seen Before `e1e905e` / `d93c804` (**not shown**)

### 1.1 Remote Host Log Availability
Per `fix-127-better-r2-neon.md:9`, the remote GPU host scratch directory (`/tmp/mic127_r2_neon_work`) was deleted after completion; inspecting `/tmp` and home directories on the remote GPU host confirmed no crashed-run stdout log remains.

### 1.2 Git History & Runner Code Inspection (`dae9224`, `e1e905e`, `d93c804`, `f078bba`)

Commands:
```sh
git log --format="%H %ci %s" dae9224^..f078bba
git log --format="%H %ci %s" -- spikes/1.27-trust-the-fill/better_method/logs/ood_127b_better_per_case.csv.gz
```
Verbatim stdout:
```text
f078bbaaf8b0d6166aab9834dc92fe9794d55f81 2026-12-17 08:06:09 +0100 1.27 better-method R2 fixes: Stage A disjoint 34-scan OOD results (PASS MAR 7W/2T/0L vs ctl, losses disclosed), Stage B claim-honesty relabeling, KQ9/thread/timing raw CSVs, updated figures/demo/replays
d93c804fba96d38dd372cfce086d2d93daadb232 2026-12-17 07:11:15 +0100 1.27 better-method: fix gzip.GzipFile(mtime=0) writer in run_ood_127b_better.py before Stage A run
e1e905e73914c125e3c50dd3364ead2e95bd87f1 2026-12-17 06:34:21 +0100 1.27 better-method: non-square TTA shape-dispatch fix (0 diff on square images) + PREREG_127B.md addendum before Stage A run
dae92244bca6b2c2db51afe502d98a81eb119f01 2026-12-17 06:07:59 +0100 1.27 better-method: pre-register disjoint 34-scan 1.27-B held-out comparison (PREREG_127B.md + disjointness log + frozen runner)
```
and for `ood_127b_better_per_case.csv.gz`:
```text
f078bbaaf8b0d6166aab9834dc92fe9794d55f81 2026-12-17 08:06:09 +0100 1.27 better-method R2 fixes: ...
```

Reading `run_ood_127b_better.py` at `dae9224` and `e1e905e` shows:
1. `ood_127b_better_per_case.csv.gz` is written only once at the very end of `main()` after all 136 cases finish, and was absent from git at `dae9224`, `e1e905e`, and `d93c804`.
2. However, inside the main progress loop (`if done % 8 == 0 or done == len(tasks):`), `run_ood_127b_better.py` prints a single-case comparison line:
   `[{done:3d}/{len(tasks)}] {el:6.1f}s | last={c0['case_id']} | stack={s_row['psnr']:.2f}dB/{s_row['crps']:.4f} vs gp_ctl={g_row['psnr']:.2f}dB/{g_row['crps']:.4f}`.
   - On the first crashed start at `dae9224`, the 9 square `512x512` STM non-cutoff tasks were sorted first; `done=8` printed 1 single-case STM progress line (disclosed in `PREREG_127B.md` §6) before crashing on the first `200x300` SICM scan.
   - Between `e1e905e` (`06:34:21 +0100`) and `d93c804` (`07:11:15 +0100`, 36 min 54 s later — comparable to the 33 min 46 s full run time), `gzip.open(..., "wt", ..., mtime=0)` at line 283 is only reached *after* all 136 cases finish, meaning a run at `e1e905e` would have printed up to 17 single-case progress lines (no aggregates, no CSV written) before hitting `TypeError` on the gzip writer.
   - `d93c804` modified only the 5-line gzip writer in `run_ood_127b_better.py` (0 method lines changed).

**Verdict:** **not shown** — because the remote host crashed-run stdout logs were deleted and cannot be independently inspected, and the runner's progress logger prints single-case `stack` vs `gp_ctl` PSNR/CRPS every 8 completed cases prior to the end-of-run writer call.

---

## Condition 2 — Timeline of `stack_gp_pnp_drunet` Design vs Side Study 1.27-B (**shown** for method freeze; caveat on selection commit)

Commands:
```sh
git show -s --format="%H %ci %s" 54aa81b
git log -n 2 --format="%H %ci %s" side-127-b-ood-mnar
```
Verbatim stdout:
```text
54aa81be24192f8bf7cf381884b474c8ad606b4c 2026-12-17 00:53:12 +0100 1.27 better-method: PREREG (bars, frozen 396-case set hash, per-arm config) + frozen candidate code (stack_gp, stack_gp_pnp_drunet, gp_mlfit_pnp_drunet control, depth-matched calibration)
495eaa37ddda1263cbb0f63d34c6f9f1703117ee 2026-12-17 01:46:50 +0100 1.27-B results: VERDICT KILL (K2 WCP MNAR Cov90=0.4186 & MAR CRPS delta=+0.002685); raw logs and verdict
66e4d3084514a1b821d74cb0a2ebed7f77dc5b63 2026-12-17 01:05:16 +0100 1.27-B: pre-register zero-touch OOD (STM+SICM) and gradient-propensity WCP under MNAR side study
```

From `better_method/logs/run_record.json` (`start_unix = 1797465643.181522`, `wall_seconds = 3753.478`):
- 396-case offline run started `2026-12-17 00:00:43 UTC` (`01:00:43 +0100`) and ended `2026-12-17 01:03:17 UTC` (`02:03:17 +0100`).
- All `stack_gp_pnp_drunet` method code and `PREREG.md` were committed at `54aa81b` (`00:53:12 +0100`), **before** side study 1.27-B was pre-registered (`01:05:16 +0100`) or scored (`01:46:50 +0100`).
- Candidate selection among the pre-registered offline arms (`d460bae`, `02:32:51 +0100`) occurred after `495eaa3` (`01:46:50 +0100`), though `PREREG.md` and `run_record.json` tie selection to the 396-case offline set (`offline_396_better_per_case.csv.gz`).
