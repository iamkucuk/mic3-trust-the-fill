# Pre-Registration: Track 1.27 Next Improvement Study (`side-127-next`, `dpir_hqs8`)

- **Date:** 2026-12-17
- **Branch:** `side-127-next` (branched from anchor `side-127-better-method` @ `a95048bfa3a146b40b5e13169102cb9e90d76334`; anchor branch untouched)
- **Evidence level:** Strictly **`development`** (396-case offline set only; `0` challenge-server calls, `0` 34-scan OOD scorings, `0` new `BLIND_LOOKS.md` rows)
- **Frozen anchor method:** `stack_gp_pnp_drunet` at `a95048bfa3a146b40b5e13169102cb9e90d76334` (396-case offline committed reference `better_method/logs/offline_396_better_per_case.csv.gz`, macro PSNR `29.72924 dB`, macro CRPS `0.029989`)

---

## 1. Stage-0 Candidate Selection and Why

### 1.1 Candidate Chosen: DPIR-Faithful Noise-Aware Multi-Step PnP-HQS with Periodic $D_4$ Self-Ensemble (`dpir_hqs8`)

We modify **only** Stage-2 PnP-HQS (`_run_pnp_hqs_core` in `spikes/1.27-trust-the-fill/drunet_fwsp/method_drunet_fwsp.py`, behind a default-off parameter `hqs_mode="anchor"` vs `"dpir_hqs8"`) to match the published DPIR masked-restoration HQS algorithm rather than the anchor's 3-step hard-projection heuristic:

1. **Noise-aware soft HQS data-fidelity proximal step** instead of hard overwrite at every iteration:
   - Anchor (`method_drunet_fwsp.py:151`) hard-overwrites `x_t = torch.where(obs_t, y_t, z_t)` after every step, injecting raw measurement noise from noisy observed pixels (`stem`, `kpfm`, `pfm_amplitude`) directly into DRUNet's receptive field.
   - Variant applies the closed-form HQS data-fidelity proximal update on observed pixels before each denoiser step $k \ge 1$:
     $$x^{(k)}[\text{obs}] = \frac{y[\text{obs}] + \rho_k \, z^{(k-1)}[\text{obs}]}{1 + \rho_k}, \qquad \rho_k = 0.23 \frac{\sigma_{\text{obs},01}^2}{\sigma_k^2}, \qquad x^{(k)}[\text{miss}] = z^{(k-1)}[\text{miss}],$$
     where $\sigma_{\text{obs},01} = \mathrm{clip}(\text{sig\_n} \cdot \text{scale} / \text{rng}, 0.0, 0.25)$ is computed strictly from observed pixels (`~m` for full pass, `~comb` for holdout pass) via the existing `estimate_obs_noise_and_corr` (`backbone.py:559-578`). On clean AFM/topography ($\sigma_{\text{obs},01} \approx 0$), $\rho_k \to 0$ recovers hard projection; on noisy STEM/KPFM/PFM, it jointly denoises observed boundary context during iterations before restoring exact `out[obs] = y[obs]` at completion.
2. **8-iteration log-spaced DPIR annealing schedule** instead of 3 iterations:
   - Anchor uses `n_iter = 3`, `s_val = clip(1.0 * 0.65^k * u_rms, 0.002, 0.25)`, which has only 3 propagation steps across deep holes (`lakes`, `blobs`, `scan_lines`) and drops below $\sigma_{\text{obs},01}$ on noisy STEM scans.
   - Variant uses `n_iter = 8` (1 full cycle of $D_4$), with $\sigma_k$ logarithmically spaced from
     $$\sigma_1 = \mathrm{clip}(1.25 \, u_{\text{rms}}, \max(0.002, \sigma_{\text{obs},01}), 0.25)$$
     down to
     $$\sigma_2 = \mathrm{clip}(\max(0.35 \, u_{\text{rms}}, \sigma_{\text{obs},01}), 0.002, \sigma_1),$$
     clamping `x_t` to `[0, 1]` before each DRUNet call, and running the existing 4-view TTA at `s_last = sigma_2`.
3. **Periodical Geometric Self-Ensemble (PGSE)** across the 8 HQS iterations:
   - Applies dihedral transform `mode = k % 8` (exact $D_4$ group `augment_img_tensor4`) before DRUNet and its exact inverse (`8 - mode` for modes `3` and `5`, `mode` otherwise) after DRUNet at every iteration $k \in \{0, \dots, 7\}$, costing zero extra forward passes per iteration.
4. **Unchanged components:** Stage-1 `stack_gp` bundle (`run_stage1_bundle`), cutoff branch (Stage 1 only), Stage-2 do-no-harm convex blend (`_fit_convex_blend`), and Stage-2 uncertainty recalibration (`_recalibrate_stage2_uncertainty`, `use_gp_unc_feats=False`) remain completely unchanged.

### 1.2 Primary Source (Checked Directly)

- **Paper:** Kai Zhang, Yawei Li, Wangmeng Zuo, Lei Zhang, Luc Van Gool, and Radu Timofte, *"Plug-and-Play Image Restoration with Deep Denoiser Prior"*, IEEE TPAMI 2021 (arXiv:2008.13751).
- **Official Repository Checked:** `github.com/cszn/DPIR`, commit `15bca3fcc1f3cc51a1f99ccf027691e278c19354` (2022-11-21):
  - `utils/utils_pnp.py:27-36` (`get_rho_sigma`): `modelSigmaS = np.logspace(np.log10(modelSigma1), np.log10(modelSigma2), iter_num)`, `rhos = 0.23 * (sigma**2) / (sigmas**2)`.
  - `main_dpir_demosaick.py:60-63, 152, 159-198`: masked pixel-wise restoration HQS loop with `x8 = True` (PGSE), `modelSigma2 = max(..., noise_level_model)`, Step 1 closed-form `x = (y + rhos[i]*x) / (mask + rhos[i])`, `torch.clamp(x, 0, 1)`, Step 2 DRUNet with `augment_img_tensor4(x, i % 8)` and exact inverse (`8 - i % 8` for modes `3, 5`), and final `x[mask] = y[mask]`.
  - `utils/utils_image.py:335-351`: exact `augment_img_tensor4` definition for $D_4$ modes `0..7`.

### 1.3 Why Other Stage-0 Candidates Were Not Selected

- **Preference (a) — augmentation fine-tuning on disjoint materials-domain data:** Checked HuggingFace and Zenodo during Stage 0. Zenodo API returned HTTP 403; the immediately accessible HuggingFace datasets were single-modality simulated atomic STEM (`knc6/microscopygpt-c2db-stem`, no declared license) and 42 SEM metallography micrographs (`Voxel51/OD_MetalDAM`, MIT). No clean, openly licensed, multi-modality materials SPM (AFM/PFM/KPFM/topography) + STEM corpus disjoint from Challenge 1.27 / DTMicroscope was available within the 20-min Stage-0 window. Furthermore, `side-127-drunet-aug-ft` (`-0.082 dB` when fine-tuning on biological SICM) and `side-127-gaintuning` (`+0.00075 dB` even transductively on target patches where frozen `drunet_gray.pth` already reaches `36.51 dB`) indicate high risk of cross-modality degradation from fine-tuning on single-modality external data.
- **Preference (b) — MNAR-only Stage-1 reweighting:** The MNAR stress mask (`mnar_sigmoid_20`) exists only in the 34-scan OOD split, which is off-limits under this brief's rules (development data only: the 396-case offline set). All 6 mask kinds in the 396-case offline set are MAR (independent of image gradient). By contrast, `dpir_hqs8` directly addresses an untried core defect in Stage-2 PnP-HQS that affects both MAR (noisy STEM/KPFM/PFM boundaries and deep `lakes`/`blobs`/`scan_lines`) and clustered steep-slope masks, runs cleanly on the 396-case offline set in ~10–15 min on the remote GPU host (< 4 GB VRAM), and has zero overlap with prior dropped/merged studies (`cutrts`, `sigma-gp`, `gaintuning`, `aug8`, `drunet-aug-ft`).

---

## 2. Evaluation Protocol & Pre-Registered Keep Bar

- **Dataset:** Frozen 396-case offline set (`local_val.build_val_cases` across all 5 modalities, 81 source images, 30 `(dataset, mask_kind)` cells; verified SHA-256 `5140730264f16b9afffbba78d7a5a75ff1aa1d9967801470ad82210eeea76421`).
- **Arms evaluated in the same CUDA run on the remote GPU host (same `stage1_bundle` per case, `fwsp_steps=0`, `use_gp_unc_feats=False`, `verify_reset_sha=True`):**
  1. `anchor_stack_gp_pnp_drunet` (`hqs_mode="anchor"`, exact reproduction check against committed `better_method/logs/offline_396_better_per_case.csv.gz`).
  2. `stack_gp_pnp_drunet_dpir_hqs8` (`hqs_mode="dpir_hqs8"`).
- **Bootstrap:** Exact anchor protocol (`better_method/analyze_better.py`): paired 81-source stratified clustered bootstrap over 10 strata (`dataset x cutoff_source`), `B = 10,000` draws, `seed = 20261217`, 2.5th / 97.5th percentiles of 30-cell macro mean differences.
- **No-leakage & integrity checks (fail loud):**
  - Mask-poison invariance test (`NaN`, `0.0`, `+1e6` on masked pixels -> `0.0` max diff).
  - Non-square shape test (`(200, 256)`) and exact $D_4$ inverse identity test for all 8 modes.
  - Invalid `hqs_mode` and negative/NaN `sig_obs_01` raise `ValueError`.
  - Per-image frozen DRUNet weight SHA-256 verified before and after every case (`reset_ok == 1` on 396/396 cases).
  - `0` crashes, `0` non-finite or negative outputs.

### Keep Bar (All Required for `KEEP`; Otherwise `DROP`)

| Bar | Metric / Scope | Pass Condition (`stack_gp_pnp_drunet_dpir_hqs8` vs `anchor_stack_gp_pnp_drunet`) |
|---|---|---|
| **K0 (Anchor repro)** | 396 cases $\times$ 9 metrics | `max |anchor_repro - committed_anchor| <= 1e-6` |
| **K1 (Macro PSNR)** | 30-cell macro PSNR delta | `95% bootstrap CI lower bound > 0` (strictly positive gain) |
| **K2 (Macro CRPS)** | 30-cell macro CRPS delta | `95% bootstrap CI upper bound <= 0` (not worse) |
| **K3 (No cell drop)** | All 30 `(dataset, mask_kind)` cells | Worst cell PSNR delta `>= -0.20 dB` |
| **K4 (Integrity)** | All 396 cases | `0` crashes, `0` non-finite/negative values, `396/396` `reset_ok == 1`, `0.0` cutoff delta |

- **Verdict rule:** `KEEP` iff K0–K4 all pass; else `DROP`. `KEEP` does **not** merge into `side-127-better-method`: that requires owner approval and an independent Tier-1 check.
- **Zero hidden-truth calls:** `0` server submissions, `0` 34-scan OOD evaluations, `0` `BLIND_LOOKS.md` additions.
