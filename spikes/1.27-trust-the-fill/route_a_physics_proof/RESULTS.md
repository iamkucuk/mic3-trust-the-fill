# Results: Challenge 1.27 Route A Offline Physics & UQ Proof Package

Open BLOCKERs disclosed as limits: **E-6** (equal-wrapper `gp_mlfit_pnp_drunet` with analytic GP `ana_own` is now server-scored at frozen `ca68fc5` in `../better_method/RESULTS.md`; pure-`noB` Tier-1 equal-UQ controls remain offline-only) and **E-7** (Bragg `p2 > 35.0` and mask-classifier thresholds set transductively on the 122 masked inputs/manifests; `95` logged across 5 ledgers + `35` unlogged = `130` cumulative server calls and per-cell feedback selection for `side-127-better-method` mean server margins are optimistic by an unknown amount and not a clean held-out estimate; see `../../../BLIND_LOOKS.md`).

- **Pre-registration:** [PREREG.md](PREREG.md) and `harness_route_a.py`, committed at `344cbade0ed602d73e39690574aa7c9e15af7369` before running the full 396-case sweep or the 122-image observed-pixel probe.
- **Server calls:** **0** Hugging Face Space calls (network sockets and `gradio_client` blocked inside `harness_route_a.py`; all 3 committed server ledgers are SHA-256-verified byte-unchanged).
- **Isolation:** Zero files edited outside `spikes/1.27-trust-the-fill/route_a_physics_proof/`. Frozen Stage-1 (`method.py`, `backbone.py`, `stem_lockin.py`, `logs/`), Tier-2 (`drunet_fwsp/`), equal-footing control (`fairness_equal_uq/`), and packaging files (`README.md`, `RESULTS.md`, `submission_pack/`) are byte-identical to base commit `924aaa3`.
- **Reproducibility:** Every table and headline number below is recomputed directly from the raw per-sample CSV logs (`logs/cases.csv`, `logs/scores_old.csv`, `logs/scores_fixed.csv`, `logs/diag_fixed.csv`, `logs/weights_t1_cur.csv`, `logs/raw_122_physics.csv`) and the 20 committed development-server JSON responses by pure-stdlib `replay_route_a.py --replay`. All bootstrap 95% confidence intervals use `B = 10,000` paired resamples over the 30 `(modality x mask_kind)` cells with fixed seed `20261216`.

---

## Executive Summary (4 Proofs + Harness Fix)

| Proof | Question | Result (396 fixed offline cases / 122 real images) |
|---|---|---|
| **Harness fix (H1–H3)** | Why did 80/396 offline cases fall back to unfitted std? | Composite masks (`orig_mask \| eval_mask`) caused `classify_mask_geometry` to mislabel `59/63` `scan_lines` and `21/63` `dropped_pixels` as `lakes`, yielding `0` holdout pixels (`old_use_cal = 0`). Passing the intended mask kind eliminates fallbacks (`0/396` fixed; `0/122` on real server inputs) with `0.0` invariance diff across all 396 cases. |
| **Proof 1 (`u_r` ceiling)** | Why do equal-footing baselines beat Tier 1 on `u_r`? | **Borrowed Tier-1 features explain `54.6%` of Biharmonic's `u_r` lead (`0.0638 -> 0.0290`) and `63.5%` of Kalman's (`0.0512 -> 0.0187`).** Even with an improved physics head (`v4`) given equally to all 3 fills, Tier 1 still trails Biharmonic by `-0.0743` (`[-0.1077, -0.0436]`, `5/0/25`) and Kalman by `-0.0515` (`[-0.0718, -0.0321]`, `4/0/26`) while winning `30/30` CRPS cells vs Kalman and `27/30` vs Biharmonic. |
| **Proof 2 (Server `CalErr` tie)** | Is the development-server `CalErr` loss to Kalman-UQ statistically real? | **No — statistical tie.** Paired across all 30 server cells: Tier 1 minus Kalman-UQ is `+0.0030` (`[-0.0016, +0.0079]`, `12/0/18`); Tier 2 minus Kalman-UQ is `+0.0020` (`[-0.0030, +0.0072]`, `15/0/15`). Offline on 396 fixed cases the sign reverses (`-0.0005`, `[-0.0045, +0.0028]`, `18/0/12`). Both tiers beat Biharmonic-UQ significantly on server `CalErr` (`20/0/10`) and beat both baselines on server CRPS (`30/0/0` vs Kalman, `28–29/30` vs Biharmonic). |
| **Proof 3 (STEM `u_r` ceiling)** | Is STEM interior `u_r` near `0.00–0.08` a UQ bug? | **No — it sits at the shot-noise ceiling.** On 19 real STEM images, median observed pixel noise is `0.5909` image-std (nearly isotropic `1.02x`, nearly uniform `1.22x` bright/dark variance). On 57 fixed STEM cases, median `nlf` CV across the 5 interior masks is `0.038–0.060`, capping a Gaussian oracle at `0.051–0.079` (`0.038–0.060` Laplace). Borrowed Tier-1 features account for `83.0%` of Biharmonic's offline STEM `u_r` lead (`78.6%` on the 5 interior masks). |
| **Proof 4 (`sqrt_mu` ablation)** | Does dropping shot-noise scaling on SPM change results? | **Physically mislabeled on 103/122 SPM images, tiny metric impact.** Real bright/dark noise variance is `1.05x` (`afm_height`), `1.00x` (`kpfm`), `0.85x` (`topography`), `5.78x` (`pfm_amplitude`, multiplicative), `1.22x` (`stem`). Dropping `sqrt_mu` everywhere shifts macro CRPS by `+0.00003` (`< 0.1%`), CalErr by `+0.0017`, and `u_r` by `-0.0025` (driven by `stem` `-0.0066` and `pfm_amplitude` `-0.0043`). Replacing it with measured `nlf` restores positive correlation on all 5 modalities with macro CRPS `+0.00001`, CalErr `+0.0001`, `u_r` `-0.0012`. |

---

## 1. Harness Fallback Reproduction, Fix, and Integrity Checks (H1–H3)

- **H1 (OLD harness reproduces committed equal-footing pass):** Across all 396 cases, `scores_old.csv` matches the committed `fairness_equal_uq/logs/offline_396_equal_uq_per_case.csv.gz` to **`7.87e-9`** max macro difference (`1.47e-6` max single-case difference across architectures): Tier-1 OLD macro PSNR `29.1102`, CRPS `0.03097`, CalErr `0.06430`, Cov90 `0.8809`, `u_r` `0.2902`.
- **Fallback root cause:** Exactly **`80/396`** OLD cases (`59/63` `scan_lines`, `21/63` `dropped_pixels`, `0` on the other 4 mask kinds) fall back to the fixed unfitted std (`old_use_cal == 0`). All `80/80` occur because the union `orig_mask | eval_mask` triggers `max_edt > 8.05` in `backbone.classify_mask_geometry`, mislabeling them as `lakes`, for which `_build_mask_matched_holdout` finds `0` eligible pixels.
- **H2 (FIXED harness & real 122-image check):** Passing the intended synthetic `mask_kind` into `stage1_bridge` inside `harness_route_a.py` eliminates every fallback (**`0/396`** fallbacks, `396/396` fitted holdouts). On the 122 real masked Challenge 1.27 images (`logs/raw_122_physics.csv`, observed pixels only), `classify_mask_geometry` matches `manifest['mask_kind']` on **`122/122`**, fits a holdout on **`122/122`** (`0/122` server fallbacks), and routes Bragg periodicity to **`16/19`** STEM and **`0/103`** SPM images.
- **Impact of fixing the offline yardstick (Tier 1 `cur`, 396 cases):** Macro PSNR `29.11 -> 29.26 dB`, CRPS `0.0310 -> 0.0306`, CalErr `0.0643 -> 0.0478` (`-0.0165`), Cov90 `0.8809 -> 0.8945`, `u_r` `0.2902 -> 0.2889` — aligning offline calibration closely with the development server (`CalErr 0.0403`, `Cov90 0.9011`).
- **H3 (Invariance & fail-loud integrity):** All 4 checks in `logs/checks_fixed.csv` (`t1_head_invariance`, `t1_cur_vs_frozen_sd`, `bh_cur_vs_equal_uq`, `kf_cur_vs_equal_uq`) have exact **`0.0`** maximum absolute difference across all 396 cases, with `0` non-finite or negative std outputs.

---

## 2. Detailed Discussion of the 4 Proofs

### Proof 1 — Why Stronger Fills Hit a Lower `u_r` Ceiling (Residual Whitening + Borrowed Features)
Write missing-pixel error as $|e_i| = s_i |\eta_i|$, where $s_i$ is the true local conditional error scale and $\eta_i$ is unit-variance innovation with $\mathrm{CV}(s) = \mathrm{SD}(s)/\mathbb{E}[s]$. Even an exact oracle $\hat{\sigma}_i = s_i$ is capped at:
$$u_r^{\max} = \sqrt{\frac{(2/\pi)\,\mathrm{CV}(s)^2}{\mathrm{CV}(s)^2 + (1 - 2/\pi)}} \quad \text{(Gaussian)}, \qquad u_r^{\max} = \frac{\mathrm{CV}(s)}{\sqrt{2\,\mathrm{CV}(s)^2 + 1}} \quad \text{(Laplace)}.$$
For a weaker fill $b$ and stronger fill $m$, $\mathrm{err}_b = \mathrm{err}_m + (m - b)$ contains a fully observable deterministic bias $d = m - b$. Two mechanisms therefore inflate a weaker baseline's `u_r` under equal footing:
1. **Feature borrowing from Tier 1:** The shipped equal-footing head passes Tier 1's own `epist` (spread of Tier 1's candidate fills), `d_bih_spde`, and `sqrt_mu` (from Tier 1's fill). For a baseline fill, those act as proxies for $|m - b|$ — indeed, the single feature $|\mu_{\text{base}} - \mu_{\text{T1}}|$ alone correlates with baseline error at **`0.3181`** (Biharmonic) and **`0.3439`** (Kalman) macro across the 396 fixed cases. Removing those 3 borrowed features (`cur -> noB`, Table 2) drops Biharmonic's `u_r` by `-0.0544` and Kalman's by `-0.0521` vs only `-0.0196` for Tier 1, cutting the baseline `u_r` lead by **`54.6%`** (Biharmonic) and **`63.5%`** (Kalman).
2. **Residual whitening (structural ceiling):** Even after removing borrowed features (`noB`, `v4noB`), weaker fills leave spatially clustered bias where the image is rough, giving them a higher error-scale dispersion and a higher truth-based leave-one-out (`sigma = 2 px`) `u_r` upper reference (`0.6008` Biharmonic, `0.5626` Kalman vs `0.5454` Tier 1). Giving the 4-feature physics upgrade (`v4`: `dirn`, `drm`, `lapmu`, `nlf`) to Tier 1 lifts Tier-1 `u_r` by `+0.0161` (`[+0.0066, +0.0272]`, `20/0/10`) and lowers `CalErr` by `-0.0054` (`[-0.0081, -0.0029]`, `23/0/7`), **but when all 3 fills receive `v4` equally, Tier 1 still trails Biharmonic by `-0.0743` (`5/0/25`) and Kalman by `-0.0515` (`4/0/26`)** while retaining **`30/30` CRPS wins vs Kalman** (`-0.00492`, `[-0.00755, -0.00283]`) and **`27/30` CRPS wins vs Biharmonic** (`-0.01376`, `[-0.02507, -0.00515]`).

### Proof 2 — Development-Server `CalErr` vs Equal-UQ Kalman Is a Statistical Tie
Table 3 recomputes paired 30-cell differences directly from the 20 committed development-server JSON responses (122 real images, `B = 10,000` bootstrap resamples, seed `20261216`):
- **Tier 1 vs Kalman-UQ `CalErr`:** `+0.0030`, 95% CI **`[-0.0016, +0.0079]`**, `12/0/18` W/T/L — CI straddles `0` (**statistical tie**).
- **Tier 2 vs Kalman-UQ `CalErr`:** `+0.0020`, 95% CI **`[-0.0030, +0.0072]`**, `15/0/15` W/T/L — exact 15–15 split (**statistical tie**).
- **Fixed-396 offline cross-check:** Offline, Tier 1 edges Kalman-UQ on `CalErr` (`0.0478` vs `0.0483`, diff `-0.0005`, 95% CI `[-0.0045, +0.0028]`, `18/0/12`; under `v4`: `-0.0027`, `[-0.0072, +0.0007]`, `20/0/10` — still straddling `0`). Standardized residuals of Tier 1 are more heavy-tailed than Kalman's (median excess kurtosis **`0.940`** vs **`0.502`** across 396 cases), because removing predictable smooth error leaves sharper unpredictable residuals that face a higher Gaussian quantile-shape floor.
- **Unambiguous CRPS and Biharmonic-UQ `CalErr` wins:** Both tiers beat Biharmonic-UQ significantly on `CalErr` (`20/0/10`, 95% CI strictly below `0`) and win `30/30` CRPS cells vs Kalman-UQ and `28–29/30` vs Biharmonic-UQ with 95% CIs strictly below `0`.

### Proof 3 — STEM Interior `u_r` Sits at the Empirical Variance-Contrast Ceiling
- **Raw 122-image observed-pixel variance & gradient audit (Table 4):** Across the 19 real STEM scans (`raw_122_physics.csv`), observed pixel difference scale is **`0.5909`** of image std along rows and **`0.6069`** across rows (isotropic `1.02x`, `0/19 > 1.25`), with no row-offset artifact (`1.09x`) and weak bright-vs-dark residual variance contrast (`1.22x`, about `1.10x` in std). By contrast, `topography` (`2.13x`, `48/51 > 1.25`, row/col offset `4.19x`) and `kpfm` (`1.90x`, `10/10 > 1.25`, row/col offset `3.33x`) show strong slow-axis scan-line anisotropy, while `pfm_amplitude` exhibits strong bright/dark variance growth (`5.78x`).
- **Ceiling comparison (Table 5):** Across the 5 STEM interior masks (`57` fixed STEM cases), the empirical signal-dependent variance feature `nlf` has median `CV = 0.0384–0.0597`, imposing a Gaussian empirical-variance ceiling of **`0.051–0.079`** (`0.038–0.060` Laplace) and a truth-based leave-one-out upper bound of `0.070–0.190`. Tier 1 `cur` reaches `0.091–0.126` offline (`0.095–0.127` with `v4`) and `0.001–0.078` on the development server (3–4 images per server STEM cell).
- **Why Biharmonic-UQ scores higher on STEM:** Removing the 3 borrowed Tier-1 features collapses Biharmonic's offline STEM `u_r` from `0.3026` to `0.1410` on the 5 interior masks (vs Tier 1 `0.1068 -> 0.0991`), explaining **`83.0%`** of Biharmonic's overall STEM `u_r` lead and **`78.6%`** of its STEM interior lead.

### Proof 4 — `sqrt_mu` Offline Ablation Across All 5 Modalities
- **What `sqrt_mu` actually does in Tier 1 `cur` (Table 7):** Because the NNLS prior pulls weight toward `0.04`/`0.05`, `sqrt_mu` supplies `7.7%` (`afm_height`), `10.1%` (`pfm_amplitude`), `4.0%` (`topography`), `7.9%` (`kpfm`), and `12.5%` (`stem`) of the pre-floor `u_full` field. Its single-feature correlation with `|error|` is positive on `pfm_amplitude` (`+0.1738`, intensity-coupled variance) and `stem` (`+0.1381`, intensity-coupled variance), negligible on `afm_height` (`+0.0354`) and `kpfm` (`+0.0050`), and negative on `topography` (`-0.0444`).
- **Ablation outcome (Tables 6–7):**
  - `noSqrtMu` (drop on all 5): macro CRPS `+0.00003` (`< 0.1%`), CalErr `+0.0017`, Cov90 `-0.0004`, `u_r` `-0.0025` (`afm_height -0.0005`, `topography -0.0004`, `kpfm -0.0010`, `pfm_amplitude -0.0043`, `stem -0.0066`).
  - `gateSqrtMu` (Bragg gate, drop on all 4 SPM + non-Bragg STEM): macro CRPS `+0.00002`, CalErr `+0.0012`, `u_r` `-0.0019` (turns off the feature on `pfm_amplitude` where intensity-coupled variance is `5.78x`).
  - `nlfForSqrtMu` (replace `sqrt_mu` with measured empirical variance feature `v(t) = a + b t + c t^2`, `a,b,c >= 0`): collapses to a constant on `103/164` `topography`, `26/69` `afm_height`, `17/37` `kpfm`, `0/69` `pfm_amplitude`, and `1/57` `stem` offline cases (it does not collapse on all SPM scans — on the 122 real images, `8/21` AFM, `32/51` topography, `5/10` KPFM, `0/21` PFM, `0/19` STEM; see `v4_blocker_fixes/RESULTS.md`); yields positive single-feature correlation on all 5 modalities (flipping `topography` to `+0.0301`) with near-zero macro change (`CRPS +0.00001`, `CalErr +0.0001`, `Cov90 -0.0007`, `u_r -0.0012`).
- **Takeaway:** Removing shot-noise scaling on SPM changes no headline metric materially (`<= 0.00006` CRPS per modality). The physically accurate remedy is documentation honesty (relabeling `sqrt_mu` as an empirical signal-amplitude noise proxy rather than universal Poisson shot noise — logged in [PENDING_DOC_FIXES.md](PENDING_DOC_FIXES.md)).

---

## 3. Verbatim Recomputed Proof Tables

<!-- tables generated by replay_route_a.py --build; checked verbatim by --replay -->

**Table 1. Offline 396-case harness fallback audit (OLD buggy vs FIXED harness)**

| Mask kind | Cases | OLD fallbacks (`use_cal=0`) | FIXED fallbacks (`use_cal=0`) |
|---|---:|---:|---:|
| `blobs` | 63 | 0 | 0 |
| `cutoff` | 81 | 0 | 0 |
| `dropped_pixels` | 63 | 21 | 0 |
| `lakes` | 63 | 0 | 0 |
| `random_lines` | 63 | 0 | 0 |
| `scan_lines` | 63 | 59 | 0 |
| **Total** | **396** | **80** | **0** |

**Table 2. Proof 1 — Feature-borrowing decomposition & equal-improved-head `u_r` (396 fixed cases, macro over 5 modalities)**

| Head variant | Tier 1 (`t1`) | Biharmonic (`bh`) | Kalman (`kf`) | `t1 - bh` [95% CI] (W/T/L) | `t1 - kf` [95% CI] (W/T/L) |
|---|---:|---:|---:|---|---|
| `cur` (shipped Tier-1 head) | 0.2889 | 0.3527 | 0.3401 | -0.0638 [-0.0961, -0.0344] (6/0/24) | -0.0512 [-0.0708, -0.0329] (3/0/27) |
| `noB` (drop 3 borrowed features) | 0.2693 | 0.2983 | 0.2880 | -0.0290 [-0.0466, -0.0127] (7/0/23) | -0.0187 [-0.0313, -0.0073] (9/0/21) |
| `v4` (equal-improved head, +4 physics) | 0.3051 | 0.3794 | 0.3566 | -0.0743 [-0.1077, -0.0436] (5/0/25) | -0.0515 [-0.0718, -0.0321] (4/0/26) |
| `v4noB` (`v4` minus 3 borrowed) | 0.2967 | 0.3430 | 0.3193 | -0.0463 [-0.0691, -0.0261] (4/0/26) | -0.0226 [-0.0409, -0.0067] (10/0/20) |

**Table 3. Proof 2 — Development-server paired 30-cell bootstrap CIs (122 real images, committed JSONs, B=10,000)**

| Pairing (Ours minus Baseline) | Metric | Ours | Baseline | Diff [95% CI] | Cells W/T/L |
|---|---|---:|---:|---|---:|
| Tier 1 vs Kalman-UQ | CalErr | 0.0403 | 0.0373 | +0.0030 [-0.0016, +0.0079] | 12/0/18 |
| Tier 1 vs Kalman-UQ | u_r | 0.2925 | 0.3423 | -0.0497 [-0.0732, -0.0277] | 5/0/25 |
| Tier 1 vs Kalman-UQ | CRPS | 0.0298 | 0.0345 | -0.0047 [-0.0076, -0.0024] | 30/0/0 |
| Tier 1 vs Kalman-UQ | Cov90 | 0.9011 | 0.9032 | -0.0021 [-0.0074, +0.0022] | 13/0/17 |
| Tier 1 vs Biharmonic-UQ | CalErr | 0.0403 | 0.0498 | -0.0094 [-0.0186, -0.0020] | 20/0/10 |
| Tier 1 vs Biharmonic-UQ | u_r | 0.2925 | 0.3797 | -0.0871 [-0.1321, -0.0488] | 7/0/23 |
| Tier 1 vs Biharmonic-UQ | CRPS | 0.0298 | 0.0451 | -0.0153 [-0.0292, -0.0051] | 28/0/2 |
| Tier 1 vs Biharmonic-UQ | Cov90 | 0.9011 | 0.8976 | +0.0036 [-0.0048, +0.0122] | 14/0/16 |
| Tier 2 vs Kalman-UQ | CalErr | 0.0393 | 0.0373 | +0.0020 [-0.0030, +0.0072] | 15/0/15 |
| Tier 2 vs Kalman-UQ | u_r | 0.2941 | 0.3423 | -0.0482 [-0.0716, -0.0251] | 6/0/24 |
| Tier 2 vs Kalman-UQ | CRPS | 0.0292 | 0.0345 | -0.0053 [-0.0082, -0.0031] | 30/0/0 |
| Tier 2 vs Kalman-UQ | Cov90 | 0.9014 | 0.9032 | -0.0019 [-0.0084, +0.0038] | 14/0/16 |
| Tier 2 vs Biharmonic-UQ | CalErr | 0.0393 | 0.0498 | -0.0105 [-0.0199, -0.0025] | 20/0/10 |
| Tier 2 vs Biharmonic-UQ | u_r | 0.2941 | 0.3797 | -0.0856 [-0.1329, -0.0436] | 7/0/23 |
| Tier 2 vs Biharmonic-UQ | CRPS | 0.0292 | 0.0451 | -0.0159 [-0.0298, -0.0058] | 29/0/1 |
| Tier 2 vs Biharmonic-UQ | Cov90 | 0.9014 | 0.8976 | +0.0038 [-0.0053, +0.0130] | 15/0/15 |

**Table 4. Proof 3a — Raw 122-image observed-pixel variance & gradient audit (medians across real masked images, 0 ground truth)**

| Modality | Images | `s_fast` / std | `s_slow` / std | Slow/fast ratio | Row/col offset ratio | Bright/dark 8-bin var |
|---|---:|---:|---:|---:|---:|---:|
| `afm_height` | 21 | 0.0248 | 0.0165 | 0.56x (8/21 >1.25) | 1.63x (n=21) | 1.05x (n=21) |
| `pfm_amplitude` | 21 | 0.1552 | 0.1238 | 0.85x (1/21 >1.25) | 1.25x (n=21) | 5.78x (n=21) |
| `topography` | 51 | 0.0218 | 0.0507 | 2.13x (48/51 >1.25) | 4.19x (n=51) | 0.85x (n=51) |
| `kpfm` | 10 | 0.1531 | 0.3096 | 1.90x (10/10 >1.25) | 3.33x (n=10) | 1.00x (n=10) |
| `stem` | 19 | 0.5909 | 0.6069 | 1.02x (0/19 >1.25) | 1.09x (n=19) | 1.22x (n=19) |

**Table 5. Proof 3b — STEM `u_r` empirical-variance ceiling check by mask kind (57 fixed offline cases + 19 server images)**

| STEM mask | Cases (off) | `nlf` CV (med) | Gauss / Lap ceiling | LOO truth bound | Tier 1 `cur` (off) | Tier 1 `v4` (off) | Tier 1 (server) | `bh` `cur` -> `noB` (off) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `blobs` | 9 | 0.0472 | 0.062 / 0.047 | 0.107 | 0.100 | 0.111 | 0.001 | 0.294 -> 0.111 |
| `cutoff` | 12 | 0.0515 | 0.068 / 0.051 | 0.540 | 0.286 | 0.283 | 0.171 | 0.223 -> 0.239 |
| `dropped_pixels` | 9 | 0.0597 | 0.079 / 0.060 | 0.070 | 0.091 | 0.095 | 0.067 | 0.256 -> 0.115 |
| `lakes` | 9 | 0.0432 | 0.057 / 0.043 | 0.190 | 0.126 | 0.126 | 0.030 | 0.469 -> 0.203 |
| `random_lines` | 9 | 0.0460 | 0.061 / 0.046 | 0.137 | 0.125 | 0.127 | 0.078 | 0.267 -> 0.141 |
| `scan_lines` | 9 | 0.0384 | 0.051 / 0.038 | 0.139 | 0.092 | 0.096 | 0.048 | 0.228 -> 0.134 |

**Table 6. Proof 4a — Empirical `sqrt_mu` offline ablation on Tier 1 (396 fixed cases, macro paired 30-cell deltas vs `cur`)**

| Variant vs `cur` | CRPS diff [95% CI] (W/T/L) | CalErr diff [95% CI] (W/T/L) | Cov90 diff [95% CI] (W/T/L) | `u_r` diff [95% CI] (W/T/L) |
|---|---|---|---|---|
| `noSqrtMu` (drop all 5) | +0.00003 [+0.00000, +0.00007] (11/0/19) | +0.0017 [+0.0003, +0.0030] (7/0/23) | -0.0004 [-0.0017, +0.0011] (11/0/19) | -0.0025 [-0.0038, -0.0014] (8/0/22) |
| `gateSqrtMu` (Bragg gate) | +0.00002 [-0.00000, +0.00005] (11/0/19) | +0.0012 [-0.0001, +0.0024] (8/0/22) | -0.0005 [-0.0017, +0.0010] (12/0/18) | -0.0019 [-0.0029, -0.0009] (9/0/21) |
| `nlfForSqrtMu` (measured `nlf`) | +0.00001 [-0.00000, +0.00004] (12/0/18) | +0.0001 [-0.0013, +0.0017] (13/0/17) | -0.0007 [-0.0017, +0.0003] (15/0/15) | -0.0012 [-0.0020, -0.0005] (11/0/19) |

**Table 7. Proof 4b — Per-modality `sqrt_mu` share, single-feature correlations, and `u_r` / CalErr / CRPS deltas (396 fixed cases)**

| Modality (cases) | `sqrt_mu` share | corr(`sqrt_mu`,|e|) | corr(`nlf`,|e|) | `noSqrtMu - cur` (`u_r` / CalErr / CRPS) | `nlfForSqrtMu - cur` (`u_r` / CalErr / CRPS) |
|---|---:|---:|---:|---|---|
| `afm_height` (69) | 7.7% | +0.0354 | +0.0655 | -0.0005 / -0.0009 / -0.00002 | -0.0003 / -0.0029 / -0.00003 |
| `pfm_amplitude` (69) | 10.1% | +0.1738 | +0.1820 | -0.0043 / +0.0014 / -0.00000 | -0.0004 / +0.0005 / +0.00001 |
| `topography` (164) | 4.0% | -0.0444 | +0.0301 | -0.0004 / +0.0001 / -0.00000 | +0.0000 / -0.0012 / +0.00000 |
| `kpfm` (37) | 7.9% | +0.0050 | +0.0265 | -0.0010 / +0.0042 / +0.00006 | -0.0007 / +0.0031 / +0.00005 |
| `stem` (57) | 12.5% | +0.1381 | +0.1329 | -0.0066 / +0.0038 / +0.00012 | -0.0047 / +0.0009 / +0.00004 |

---

## 4. Pure-Stdlib Offline Verification

```bash
env -i PATH=/usr/bin:/bin /usr/bin/python3 -O spikes/1.27-trust-the-fill/route_a_physics_proof/replay_route_a.py --replay
```

Exits `0` when all 37 pinned files match their SHA-256 hashes, every table and metric recomputes identically from the raw per-sample CSVs and committed development-server JSONs, and hygiene finds 0 issues; exits `1` on any mismatch or single-digit tamper.
