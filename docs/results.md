# Trust the Fill: full results record

This page keeps the complete record behind the short [README](../README.md): every method I scored, every comparison with its 95% interval, the limits, and the server-call history. Every number on this page is recomputed from the committed raw logs by the replay scripts listed in [Reproduce every number](#reproduce-every-number); changing one digit here makes a replay fail.

Preparation before the hackathon start (15 Dec 2026, 15:00 CET): 3 commits in the development repository that touch these files predate it: the repository skeleton (14 Dec, 16:11 CET), the first Trust the Fill method with 2D GPA lock-in and calibrated uncertainty (15 Dec, 12:38 CET), and audit fixes with an offline replay script and citations (15 Dec, 13:03 CET).

**Better fill, equally calibrated σ.** Trust the Fill fills missing microscopy pixels and gives a per-pixel standard deviation (σ). It has two stages. Tier 1 is a training-free CPU physics ensemble with zero neural weights (`median 0.74 s`, `mean 0.96 s` per image across all 122 real scans). The submitted method stacks a marginal-likelihood 2D Gaussian process (GP) into Tier 1 and then runs 8 noise-aware DPIR half-quadratic-splitting steps of the frozen DRUNet denoiser (Zhang et al., 2022), `6.89 s/img` mean on a remote GPU machine. On the 122-image development server the submitted method reaches `30.59 dB` PSNR and `0.0289` CRPS (`0.0390` CalErr, `0.9016` Cov90, `0.2866` `u_r`). σ is calibrated for random gaps (MAR); it under-covers deep inside large gaps and when the missing pixels are the features themselves (MNAR). See [Limits](#limits).

**Metric names.** PSNR and SSIM: fill accuracy (higher is better). NRMSE, NMAE: fill error (lower is better). Pearson: correlation with the truth. CRPS: accuracy of the whole predicted distribution (lower is better). CalErr: calibration error of σ (lower is better). Cov90: share of true pixels inside the 90% interval (target 0.90). `u_r`: correlation between σ and the true error (higher is better). These are the 9 metrics of the Challenge 1.27 scorer.

## Development-server results (122 images)

Scored on the Challenge 1.27 development scoring server (`adityaraghavan98/mic-hackathon-1.27-scoring`, **122 real images** across 5 modalities × 6 mask geometries; the mask generator is private to the server). Macro = mean over the 5 modalities. All numbers in this table are **development** evidence: I chose the method with feedback from this same server, so the margins are optimistic by an unknown amount and are not a clean held-out estimate.

| Role | Method (code ID) | PSNR ↑ | SSIM ↑ | NRMSE ↓ | NMAE ↓ | Pearson ↑ | CRPS ↓ | CalErr ↓ | Cov90 (→ `0.90`) | `u_r` ↑ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Submitted method** | GP-stacked Tier 1 + 8-step DPIR noise-aware HQS + D4 self-ensemble of frozen DRUNet (`stack_gp_pnp_drunet_dpir_hqs8`) | **`30.59`** | **`0.7212`** | **`0.0525`** | **`0.0398`** | **`0.7923`** | **`0.0289`** | `0.0390` | `0.9016` | `0.2866` |
| **Equal-wrapper 8-step control (`gp_mlfit_pnp_drunet_dpir_hqs8`)** | 2D GP + the same 8-step DRUNet stage, no physics stack | `30.46` | `0.7146` | `0.0538` | `0.0407` | `0.7802` | `0.0294` | `0.0355` | `0.9044` | `0.2920` |
| Earlier 3-step method | GP-stacked Tier 1 + 3 DRUNet steps (`stack_gp_pnp_drunet`) | `30.53` | `0.7194` | `0.0527` | `0.0399` | `0.7891` | `0.0290` | `0.0382` | **`0.9005`** | `0.2931` |
| Equal-wrapper 3-step control | 2D GP + the same 3 DRUNet steps, no physics stack (`gp_mlfit_pnp_drunet`) | `30.35` | `0.7105` | `0.0543` | `0.0410` | `0.7719` | `0.0296` | **`0.0353`** | `0.9032` | `0.3004` |
| **Tier 2 v4** | Tier 1 + 3 DRUNet steps, no GP (`pnp_drunet_v4`) | `30.19` | `0.7170` | `0.0530` | `0.0402` | `0.7880` | `0.0292` | `0.0397` | `0.9023` | `0.3004` |
| External spatial baseline | Marginal-likelihood 2D Matérn-3/2 GP (Kelley et al. 2020 `arXiv:2004.11817`; Ziatdinov et al. 2020) (`gp_matern_2d_mlfit`) | `30.06` | `0.7062` | `0.0552` | `0.0417` | `0.7662` | `0.0302` | `0.0370` | `0.9055` | `0.3128` |
| External neural baseline | Biharmonic + frozen DRUNet + GP on cutoffs, no Tier 1 (`biharmonic_pnp_drunet_eqcut`) | `29.78` | `0.7101` | `0.0548` | `0.0414` | `0.7684` | `0.0300` | `0.0389` | `0.9040` | `0.3074` |
| **Tier 1 v4** (CPU only) | Physics ensemble, 0 neural weights (`trust_the_fill_v4`) | `29.76` | `0.7128` | `0.0541` | `0.0410` | `0.7844` | `0.0298` | `0.0387` | `0.9037` | `0.3080` |
| Earlier Tier 1 | Previous Tier 1 version (`trust_the_fill`) | `29.77` | `0.7128` | `0.0541` | `0.0410` | `0.7843` | `0.0298` | `0.0403` | `0.9011` | `0.2925` |
| External spatial baseline | Rule-of-thumb 2D Matérn-3/2 GP (`gp_matern_2d_fixed`) | `29.45` | `0.7019` | `0.0558` | `0.0422` | `0.7642` | `0.0305` | `0.0380` | `0.9053` | `0.3271` |
| External neural baseline | Biharmonic + frozen DRUNet, biharmonic on cutoffs (`biharmonic_pnp_drunet`) | `28.89` | `0.7120` | `0.0761` | `0.0594` | `0.7522` | `0.0423` | `0.0438` | `0.8982` | `0.3412` |
| Equal uncertainty head | Kalman-RTS + the Tier 1 σ head (`kalman_rts_fixed_spatial_uq`); re-implementation of **Kalman-RTS (Reddy and Kalinin, 2026, arXiv:2609.10638)** | `28.59` | `0.6942` | `0.0633` | `0.0478` | `0.7456` | `0.0345` | `0.0373` | `0.9032` | `0.3423` |
| Sequential baseline | Kalman-RTS re-implementation, 1-parameter σ scale (`kalman_rts_fixed`) | `28.59` | `0.6942` | `0.0633` | `0.0478` | `0.7456` | `0.0349` | `0.0521` | `0.8779` | `0.2497` |
| Equal uncertainty head | Biharmonic + the Tier 1 σ head (`biharmonic_spatial_uq`) | `28.09` | `0.6963` | `0.0806` | `0.0629` | `0.7357` | `0.0451` | `0.0498` | `0.8976` | **`0.3797`** |
| Floor | 1D vertical linear fill + uncalibrated distance σ (`linear`) | `26.95` | `0.6603` | `0.0708` | `0.0530` | `0.7165` | `0.2842` | `0.1864` | `0.9903` | `0.1974` |

![Figure 3: PSNR gain over Kalman-RTS by budget for the 8-step submitted method and Tier 1, and paired PSNR/CRPS gains on development and external scans](../spikes/1.27-trust-the-fill/submission_pack/figures/fig3_headline_comparison_127.png)

![Figure 2: HAADF-STEM moire early cutoff and PFM voids: Kalman-RTS, Tier 1, 8-step submitted method, predicted standard deviation and true error](../spikes/1.27-trust-the-fill/submission_pack/figures/fig2_side_by_side_127.png)

## Paired comparisons (development, 30 modality-by-mask cells)

Intervals are 95% paired bootstrap intervals over the 30 cells (10,000 resamples); a difference counts only when its interval excludes 0.

- **Submitted 8-step method.** Against the equal-wrapper 8-step GP control (the same 8-step DRUNet stage on a plain 2D GP, no physics stack): `+0.13562 dB [+0.04985, +0.23848]` PSNR on 25 of 30 cells; `u_r` ties at `-0.00535 [-0.01326, +0.00304]`. Against the earlier 3-step method: `+0.06731 dB [+0.01042, +0.13382]` (16 wins, 5 ties, 9 losses), with a `u_r` trade-off of `-0.00644 [-0.01096, -0.00248]`. Against the 3-step GP control: `+0.24855 dB [+0.14345, +0.36278]` on 25 of 30 cells; this pair is unequal-wrapper (8 steps against 3 steps), which is why the 8-step GP control above exists. Runtime `6.889 s/img` mean on the remote GPU machine; `11 / 1,655,409` missing pixels hit the value bound. On the 396 offline development cases it gains `+0.06595 dB [+0.04272, +0.09245]` over the 3-step method.
- **Earlier 3-step method** (GP-stacked Tier 1 + 3 DRUNet steps). On the 122-image development server it reaches `30.53 dB` PSNR (`30.52759`) and `0.0290` CRPS (`0.02899`), `7.23 s/img` mean, `13 / 1,655,409` pixels at the bound. Against its equal-wrapper 3-step GP control (`30.35 dB`; the lowest CalErr of the 15 rows above, `0.0353`): `+0.181 dB [+0.093, +0.283]` (28/30 cells) and CRPS `-0.00065 [-0.00120, -0.00024]` (25/30); the 5 cutoff cells give `+0.452 dB` (5/5); CalErr, Cov90 and overall `u_r` tie; non-cutoff `u_r` loses `-0.0117` (8/25). Against the standalone GP: `+0.47 dB [+0.34, +0.61]` (29/30) but `u_r` loses (`-0.0197 [-0.0294, -0.0095]`, 6/30).
- **Tier 1 v4 (CPU only)** keeps **30/30** PSNR and CRPS wins vs `kalman_rts_fixed` (`+1.17 dB`, `-0.00475` CRPS vs `kalman_rts_fixed_spatial_uq`) but only ties marginal-likelihood `gp_matern_2d_mlfit` on PSNR (`-0.30 dB [-0.70, +0.05]`) and CRPS (`-0.00038 [-0.00112, +0.00025]`; both 95% intervals include 0). On the 25 non-cutoff cells it loses to that GP (`-0.450 dB [-0.901, -0.064]`); it wins SSIM and the 5 cutoff cells (`+0.45 dB`, `-0.00172` CRPS). It runs about 2.5 times faster than the GP (`0.96 s` vs `2.41 s/img` mean / `2.26 s` median, single-threaded CPU).
- **Tier 2 v4** (Tier 1 + 3 DRUNet steps, no GP) beats the cutoff-matched neural baseline on all 30 cells (`+0.41 dB [+0.09, +0.85]`), on the 25 non-cutoff cells (`+0.40 dB [+0.02, +0.91]`) and on the 5 cutoff cells (`+0.45 dB [+0.10, +0.81]`).
- **Equal uncertainty heads** (baselines given the Tier 1 σ head; pre-registered, 10 server calls): Tier 1 v4 wins 6 of 9 metrics against Kalman-RTS with that head (30/30 CRPS cells) and 7 of 9 against biharmonic with that head. With no borrowed features at all (offline, clustered by 81 source images), Tier 1 v4 wins PSNR, CRPS and CalErr against Kalman-RTS but trails on `u_r` by `-0.0342` (`[-0.0544, -0.0151]`).

## External scans: pre-registered first look (34 scans)

Pre-registered before scoring ([PREREG_127B.md](../spikes/1.27-trust-the-fill/better_method/PREREG_127B.md), 0 server calls): 34 external scans (3 DTMicroscope STM + 31 EPFL SICM) that share no image with the 122 challenge images or the 81 design images (normalized cross-correlation below 0.90), scored with the Challenge 1.27 `scoring.py`. This evaluated the earlier 3-step method; the 8-step method was not re-scored here.

- **Random gaps (MAR), 102 cases:** the 3-step method (`31.04 dB`, CRPS `0.02174`) passes its pre-registered bar against the 3-step GP control (`30.25 dB`, CRPS `0.02655`): 7 wins, 2 ties, 0 losses; PSNR `+0.786 dB [+0.275, +1.354]` (21/34 scans), CRPS `-0.00482` (`[-0.00877, -0.00145]`), `u_r +0.0688 [+0.0385, +0.1003]`.
- **Losses and ties:** against Kalman-RTS the 3-step method ties MAR PSNR (`+0.138 dB [-0.611, +0.817]`) and loses MAR CRPS (`+0.00293 [+0.00065, +0.00536]`), driven by sloped SICM cutoffs. On 34 MNAR cases (gaps placed on high-gradient features) it loses PSNR (`-1.496 dB [-2.203, -0.843]`) and CRPS to the GP control; all 8 methods under-cover there (`Cov90 0.440–0.712`).

## Development side studies (default off, not in the submitted method)

- **Kalman-RTS as a cutoff option (`cutrts`, `development`, [better_method/RESULTS.md §9](../spikes/1.27-trust-the-fill/better_method/RESULTS.md)):** On 34-scan MAR (102 cases), it gets `31.34 dB` PSNR (`+0.30663 dB` vs frozen) and `0.01863` CRPS (**TIE** vs `kalman_rts_fixed` `0.01881`, `-0.00017 [-0.00185, +0.00169]`), with a `u_r` loss of `-0.016` (`-0.01606`, `0.58108` vs `0.59714`); 5 offline cutoff cells (81 cases): `+0.0294 dB` PSNR, `-0.666%` CRPS.
- **GP standard deviation in the σ head (`sigma-gp`, `development`, [better_method/RESULTS.md §10](../spikes/1.27-trust-the-fill/better_method/RESULTS.md)):** Fill unchanged. On 396 offline cases it raises non-cutoff `u_r` to `0.31789` vs `0.30974` (`+0.00815`, 19/25 cells), shifts CRPS `-0.113%`, CalErr `-0.00170`, and `lakes` interior Cov90 `+0.00771` (`0.83271` vs `0.82500`); on 34-scan MAR (102 cases), `u_r` (`+0.00113`), CRPS (`-0.00001`) and CalErr (`-0.00189`) tie while Cov90 wins (`0.91167` vs `0.90945`).

## Calibration detail

A zero-skill constant fill with a constant σ reaches `CalErr 0.0500` / `Cov90 0.8983` at `18.58 dB` PSNR on the 396 offline cases, so marginal 90% coverage alone is easy; `u_r` and CRPS show whether σ tracks the error. Per-mask Cov90 shows that the 90% intervals under-cover deep inside lost patches (`> 2 px` from observed pixels):

| Mask kind | Tier 1 v4 server Cov90 (5-modality mean; min–max) | 3-step method server Cov90 (5-modality mean; min–max) | Tier 1 v4 offline Cov90, all | Offline edge (`<= 2 px`) | Offline interior (`> 2 px`) |
|---|---:|---:|---:|---:|---:|
| `blobs` | `0.9044` (`0.8885–0.9294`) | `0.8996` (`0.8822–0.9052`) | `0.9068` | `0.9233` | `0.8678` |
| `cutoff` | `0.9303` (`0.8970–0.9534`) | `0.9303` (`0.8970–0.9534`) | `0.8877` | `0.9689` | `0.8852` |
| `dropped_pixels` | `0.8978` (`0.8911–0.9032`) | `0.8887` (`0.8751–0.9036`) | `0.9110` | `0.9110` | `0.8889` |
| `lakes` | `0.8844` (`0.7928–0.9333`) | `0.8817` (`0.7862–0.9312`) | `0.8672` | `0.9408` | `0.8375` |
| `random_lines` | `0.8971` (`0.8809–0.9079`) | `0.9023` (`0.8908–0.9192`) | `0.9134` | `0.9134` | `0.9375` |
| `scan_lines` | `0.9080` (`0.8990–0.9125`) | `0.9005` (`0.8931–0.9106`) | `0.9014` | `0.9065` | `0.8435` |

- **Per-modality `u_r` (Tier 1 v4, server):** `0.439` AFM height, `0.373` PFM amplitude, `0.413` topography, `0.249` KPFM, `0.067` STEM (near flat).
- **Physical units:** on the near-median AFM height early-cutoff case (`18.30 nm` scan range), Tier 1 v4 reaches `1.15 nm` RMSE, and the row-mean σ rises from `0.74 nm` to `1.08 nm` past the last scanned row.
- **Values at the bound** (122 images, `1,655,409` missing pixels): the Tier 1 biharmonic member clips **`304`** pixels, Kalman-RTS **`6`**, the final Tier 1 fill **`9`**; Tier 2 v4 clips **`12`**, **`13`** and **`10`** at its three stages; the 3-step method **`13`**.


## Detailed audit notes

The notes below keep the exact per-claim record that the replay scripts check against the raw logs.

- **34 external scans, pre-registered first look (`PREREG_127B.md`, `0` server calls, `better_method/logs/ood_127b_better_per_case.csv.gz`):** Pre-registered BEFORE scoring (`dae9224`; disjointness log `ood_127b_disjointness_check.csv`, `0.90` NCC threshold vs all 122 challenge & 81 design images; all 32 DTMicroscope AFM/PFM channels & duplicate `sicm_img_27` excluded; max pixel NCC `0.8602` on periodic STM, `0.8234` on SICM; scored directly with the Challenge 1.27 `scoring.py`, `max |ref - local| = 5.551e-17`; non-square `200×300` TTA shape-dispatch fix at `e1e905e` with `0.0` diff on square images). On **102 disjoint MAR cases** (34 scans × 3 masks, 34-scan clustered bootstrap `B=10,000`), `stack_gp_pnp_drunet` (`31.04 dB`, CRPS `0.02174`, CalErr `0.1160`, Cov90 `0.9095`, `u_r 0.5971`) **passes** its pre-registered bar vs equal-wrapper `gp_mlfit_pnp_drunet` (`30.25 dB`, CRPS `0.02655`, CalErr `0.1192`, Cov90 `0.9087`, `u_r 0.5283`): **7 WINs / 2 TIEs / 0 LOSSes** (PSNR `+0.786 dB [+0.275, +1.354]` `21/34` scans, CRPS `-0.00482 [-0.00877, -0.00145]` `24/34`, `u_r +0.0688 [+0.0385, +0.1003]` `27/34`; CalErr/Cov90 tie; holds on non-cutoff MAR `+0.701 dB`, cutoff MAR `+0.956 dB`, and 18-scan square-only MAR `+1.030 dB` untouched `54aa81b` branch). **Losses and ties on the external scans:** vs `kalman_rts_fixed` (`30.90 dB`, CRPS `0.01881`, native uncalibrated RTS std on OOD — see `PREREG_127B.md` §7), `stack_gp_pnp_drunet` **ties** MAR PSNR (`+0.138 dB [-0.611, +0.817]`) and **loses MAR CRPS** (`+0.00293 [+0.00065, +0.00536]`, driven by sloped SICM `cutoff_22` `23.22 vs 25.12 dB`; vs equal-UQ `kalman_noB_uq`: ties CRPS `+0.00211`, Cov90, and `u_r`, and wins CalErr `-0.00915`); on **34 disjoint MNAR cases** (`mnar_sigmoid_20`, `136/136` cases ran with 0 crashes), `stack_gp_pnp_drunet` **loses PSNR (`-1.496 dB [-2.203, -0.843]`) and CRPS (`+0.00487 [+0.00246, +0.00769]`)** to `gp_mlfit_pnp_drunet` while winning CalErr/Cov90/`u_r` (all 8 arms under-cover, `Cov90 0.440–0.712`; `0.577–0.712` across the 3 Trust the Fill arms + `pnp_drunet_v4`); across all 4 masks combined (136 cases), `stack_gp_pnp_drunet` ties `gp_mlfit_pnp_drunet` on PSNR (`+0.215 dB`) and CRPS (`-0.00240`) and wins CalErr/Cov90/`u_r`. The same frozen 3-step method (`stack_gp_pnp_drunet`) was later re-scored on the same 102 cases in two development side studies (`cutrts` and `sigma-gp`, `BLIND_LOOKS.md` rows 22 and 23), which did not change the reported number.
- **Marginal-likelihood GP (`gp_matern_2d_mlfit`, Kelley et al. 2020 `arXiv:2004.11817`; Ziatdinov et al. 2020 `10.1038/s41524-020-0289-6`, raw CSV `2.41 s/img` mean / `2.26 s` median single-threaded CPU in `better_method/logs/gp_mlfit_cpu_timing_15img.csv`):** Pure-CPU `trust_the_fill_v4` (`0.96 s/img` mean, `~2.5x` faster) **ties** `gp_matern_2d_mlfit` on server PSNR (`-0.300 dB [-0.699, +0.052]`, `16/0/14`), CRPS (`-0.00038 [-0.00112, +0.00025]`, `16/0/14`), CalErr (`+0.0017`, `16/0/14`), and `u_r` (`-0.0048`, `11/0/19`), **loses** on the **25 non-cutoff server cells** (`-0.450 dB [-0.901, -0.064]`, `11/0/14`), and **wins significantly on SSIM** (`+0.0065 [+0.0001, +0.0135]`, `18/0/12`) and on **5/5 cutoff cells** (`+0.45 dB`, `-0.00172` CRPS). Tier 2 `pnp_drunet_v4` **ties** `gp_matern_2d_mlfit` on PSNR (`+0.135 dB [-0.205, +0.420]`, `22/0/8`) and **wins significantly** on **CRPS** (`-0.00098 [-0.00171, -0.00037]`, `23/0/7`), **SSIM** (`+0.0108 [+0.0043, +0.0181]`, `23/0/7`), and **NRMSE** (`-0.0022 [-0.0037, -0.0010]`, `24/0/6`).
- **Cutoff-parity standalone neural baseline (`biharmonic_pnp_drunet_eqcut`, same frozen 32M DRUNet + ML-fit GP on cutoff, 0 Tier-1):** `pnp_drunet_v4` beats it significantly across **all 30 cells** (`+0.41 dB [+0.09, +0.85]`, `26/0/4`; CRPS `-0.00081 [-0.00146, -0.00031]`, `28/0/2`), AND across **both** regimes separately: **`+0.40 dB [+0.02, +0.91]` (`21/0/4`) / `-0.00063` CRPS (`23/0/2`) on the 25 non-cutoff cells** where DRUNet runs, and **`+0.45 dB [+0.10, +0.81]` (`5/0/0`) / `-0.00172` CRPS (`5/0/0`) on the 5 cutoff cells**. Against the older biharmonic-cutoff `biharmonic_pnp_drunet`, Tier 1 v4's `+0.86 dB` macro edge is driven by cutoff (`13/0/17` PSNR, `14/0/16` CRPS cells); against `biharmonic_pnp_drunet_eqcut`, pure-CPU Tier 1 v4 ties (`-0.03 dB`, `13/0/17`; CRPS `-0.00021`, `14/0/16`) with zero neural weights.
- **Physics scope, per-modality `u_r`, physical units, MNAR, noise sweep and exact 122-image clip audit:**
  - **3 scored Tier-1 versions (`V2 -> V3 -> V4`):** Server `u_r` progressed `0.2677 -> 0.2925 -> 0.3080` (`+0.0155 [+0.0068, +0.0253]` V3->V4) with PSNR steady (`29.76–29.77 dB`). Per-modality server `u_r` for `trust_the_fill_v4`: **`0.439` (`afm_height`), `0.373` (`pfm_amplitude`), `0.413` (`topography`), `0.249` (`kpfm`), `0.067` (`stem`, near-flat)**.
  - **Empirical signal-dependent variance feature (`fit_nlf`):** Not a noise model for plane-levelled SPM channels; across 122 real scans it collapses to constant variance on `8/21` AFM, `32/51` topography, `5/10` KPFM, `0/21` PFM (zero floor `a=0` on `10/21` PFM and `2/51` topography), and `0/19` STEM (curvature-confounded on steep AFM peaks).
  - **Physical units:** On near-median self-masked `afm_height_0008__cutoff` (`18.30 nm` scan range; unit `nm` from the scoring server's `/datasets` description, absent from manifest), Tier 1 v4 reaches `1.15 nm` RMSE (`0.88 nm` MAE), with row-mean std rising from `0.74 nm` to `1.08 nm`.
  - **Calibration floor, edge/interior, MNAR & doubled noise:** Offline zero-skill `constant_floor` achieves `CalErr 0.0500` / `Cov90 0.8983` at `18.58 dB` (`u_r 0.0000`), confirming marginal coverage alone is trivial. On 396 offline cases, Tier 1 v4's 90% interval under-covers deep inside lost patches (`> 2 px`: `lakes 0.8375`, `scan_lines 0.8435`, `blobs 0.8678`) while staying slightly wide at boundaries (`<= 2 px`: `0.9065–0.9689`). **σ is calibrated for random gaps; it under-covers when missing pixels are the features:** under high-gradient MNAR (`mnar_stress_10.csv`), all MAR holdout methods under-cover (`Cov90 0.587–0.623`, `CalErr 0.269–0.302` — worse than zero-skill `constant_floor` at `Cov90 0.7829 / CalErr 0.1331`), and on a 25-case MNAR stress set (`better_method/logs/offline_mnar_f4_25_per_case.csv`), `stack_gp_pnp_drunet` reaches `Cov90 0.649–0.778` (`0.649` topography, `0.687` AFM height; Stage D `f4_mnar_cal.py` failed its pre-registered bars at `+2.005%` MAR CRPS and was not shipped). Under `2x` added noise (`kq9_noise_sweep_10.csv`, noise-in-input), all 4 methods over-cover (`Cov90 0.974–0.981`, `CalErr 0.1065–0.1182`) and `gp_matern_2d_mlfit` edges `trust_the_fill_v4` (`33.75 vs 33.34 dB`). Under noise-in-truth perturbations (`better_method/logs/kq9_better_noise_sweep.csv`, 10 images), `stack_gp_pnp_drunet` loses CRPS (`+0.0008`) at `1x` (and CalErr `+0.0220` vs `gp_matern_2d_mlfit`) and PSNR (`29.03 vs 29.24 dB`, `-0.21 dB`) at `2x` vs `gp_mlfit_pnp_drunet`; an independent external review's small-sample (`n=8`) `2x` sweep also reported calibration degradation relative to the GP baselines (no raw per-image CSV is committed for that external check, so its summary figures are omitted).
  - **Exact 122-image `== bound` clip audit (`integrity_v4.json`, `1,655,409` missing px):** Tier-1 `bih_skimage_internal_clip` hits **`304`** pixels (`0.0184%`: `151` AFM, `3` PFM, `148` topography, `2` KPFM, `0` STEM), `kalman_at_bound` hits **`6`** (`5` AFM, `1` PFM), and `tier1_final_at_bound` hits **`9`** (`3` AFM, `6` topography); Tier-2 `pnp_drunet_v4` `[0,1]` clips hit **`12`** (`pnp_01`), **`13`** (`out_01`), and **`10`** in final output (`2` AFM, `8` topography); `stack_gp_pnp_drunet` hits **`13`** (`5` AFM, `8` topography).
  - **External OOD coverage & transfer limits (side study 1.27-B, `v4_blocker_fixes/logs/ood_127b_per_case.csv` & `better_method/logs/ood_127b_better_per_case.csv.gz`):** Evaluated zero-touch on `34` disjoint external scans (`3` 512×512 DTMicroscope STM + `31` EPFL SICM; `15/32` public DTMicroscope AFM/PFM channels had NCC `>= 0.90` against the 122 challenge inputs and all `32` were excluded). On `102` OOD MAR cases, raw `trust_the_fill_v4` reaches `Cov90 0.9137` (`CalErr 0.1121`, `30.84 dB`, `0/136` `use_cal` fallbacks, `0/124` SICM Bragg FP, `12/12` STM recall), winning `26/34` scans vs `kalman_noB_uq` on both `tilted_dropouts_35` and `elliptical_voids`, but losing on sloped `cutoff_22` (`13/34`, `23.22 vs 25.12 dB`; `15/34` per-scan 3-MAR mean) due to Whittle-Matérn mean-reversion. On `30` non-crash OOD MNAR cases (`mnar_sigmoid_20` in `ood_127b_per_case.csv`), raw `trust_the_fill_v4` under-covers at **`Cov90 0.5856` (`CalErr 0.2692`; all 4 physics/learned methods `Cov90 0.4505–0.5856`, `CalErr 0.2692–0.3954`)**; the tested WCP wrapper (`wcp3`, killed and not shipped) worsened OOD MNAR to `Cov90 0.4186` and crashed on `4` meandering MNAR masks (`92–193 px < 200`), whereas my direct 8-arm run (`better_method/logs/ood_127b_better_per_case.csv.gz`) ran all `136/136` cases (all `34/34` MNAR masks) cleanly with `0` crashes (`trust_the_fill_v4` 34-scan MNAR `Cov90 0.5773`, `stack_gp_pnp_drunet` `0.6977`).
  - **Baseline, platform and design-scope limits:** (i) server comparisons vs non-Stage-2 baselines pair unequal UQ heads, pure-`noB` Tier-1 equal-UQ controls remain offline-only, and promoted `dpir_hqs8` vs committed 3-step `gp_mlfit_pnp_drunet` pairs 8-step vs 3-step HQS (now complemented by equal-wrapper 8-step `gp_mlfit_pnp_drunet_dpir_hqs8` at `30.46 dB` in `BLIND_LOOKS.md` row 26); (ii) Bragg (`p2 > 35.0`) and mask-classifier thresholds were set transductively on the 122 masked inputs/manifests, candidate choice used per-cell server feedback, and `105` logged + `35` unlogged early triage calls (see [Server-call record](#server-call-record)) mean **122-image server numbers are not a clean held-out estimate**; (iii) `backbone.py:64` raises `ValueError` on zero-variance inputs (`0/122` server and `0/396` offline quiet-fallback hits); offline `nlf=0` on `afm_height`/`topography`/`kpfm` shifts macro CRPS by `<= 0.000002` and slightly worsens CalErr (`+0.0005–0.0008`); (iv) `better_method/logs/thread_determinism_and_cpu_parity.csv` verifies `0.000e+00` 1-vs-8 thread determinism across all 5 modalities, while reproducing platform sensitivity of σ on `pfm_amplitude_0000` (CPU/CUDA std ratio `0.8399–1.3203` from discrete `(s, c0)` grid argmin switching; other 4 modalities `0.9933–1.0069`).

## Limits

- **Development evidence only on the 122 images.** Method choice used per-cell feedback from the development server, and the Bragg threshold (`p2 > 35.0`) and mask-classifier thresholds were set on the 122 masked inputs. The 122-image margins are optimistic by an unknown amount and are not a clean held-out estimate.
- **Unequal uncertainty heads.** Server rows for baselines without the DRUNet stage pair a different σ head; the equal-head controls without any borrowed Tier 1 features were run offline only.
- **MNAR and doubled noise.** σ is calibrated for random gaps. When high-gradient features are missing, every method under-covers (`Cov90 0.587–0.623` offline). With doubled added noise, all 4 tested methods over-cover (`Cov90 0.974–0.981`). An attempted fix for MNAR calibration failed its pre-registered bars and was not shipped.
- **External scans:** only the earlier 3-step method was scored there; it loses to Kalman-RTS on MAR CRPS and to the GP control on MNAR (see above).
- **Inputs:** `backbone.py:64` raises `ValueError` on a zero-variance input instead of returning a guess (0 of 122 server images and 0 of 396 offline cases hit it). σ on one PFM image differs between CPU and CUDA (std ratio `0.8399–1.3203`); the other 4 modalities agree within `0.9933–1.0069`.
- **Tier 2 dependencies:** `torch` (`drunet_fwsp/requirements-tier2.txt`) and a one-time 125 MB SHA-256-checked download of `drunet_gray.pth` (not committed). Tier 1 single-threaded CPU time over 122 images: `median 0.74 s`, `mean 0.96 s`, `max 3.52 s` (`117.7 s` total; STEM lattice median `3.11 s`).

## Server-call record

Every development-server scoring is listed in [BLIND_LOOKS.md](../BLIND_LOOKS.md). On the submission line: `105` logged + `35` unlogged early triage calls (no raw record) = `140` total historical calls; plus `10` logged 40-step side-study calls committed here (`BLIND_LOOKS.md` rows 27–28) and 10 logged calls on the unmerged side branches `side-127-next2-server` and `side-127-next3-server` (row 25) = `125` logged / `160` total across all branches. Totals: `125` logged (`160` total historical) development-server calls; rows 27–28 included, the complete count is = `160` across all branches.

## Reproduce every number

Pure Python standard library: no install, no network, no raw image data. Wall times measured with `python3 -O` (macOS system Python 3.9.6, empty environment) on an Apple M2 Max laptop CPU; `replay_v4.py --replay` 3 runs: `20.18 s`, `19.96 s`, `20.10 s`. Python 3.13 runs about twice as fast.

```bash
# Tier 1 server and offline logs: SHA-256 of committed logs, 315 internal checks, RESULTS.md parity (about 0.1-2 s)
python3 -O spikes/1.27-trust-the-fill/replay.py --replay

# Tier 2 (3 DRUNet steps): offline logs, 5 server logs, call ledgers, 30-cell counts (under 0.5 s)
python3 -O spikes/1.27-trust-the-fill/drunet_fwsp/replay_drunet_fwsp.py --replay

# Equal uncertainty heads: 10 server logs, ledger and offline logs (under 0.5 s)
python3 -O spikes/1.27-trust-the-fill/fairness_equal_uq/replay_equal_uq.py --replay

# Offline physics and uncertainty proofs: 396 cases and the 122-image noise audit from raw CSVs (about 2-6 s)
python3 -O spikes/1.27-trust-the-fill/route_a_physics_proof/replay_route_a.py --replay

# Tier 1 v4 and external baselines: intervals, edge/interior Cov90, MNAR, noise sweep, the ledger of 35 server calls, summary and video text (about 9-20 s)
python3 -O spikes/1.27-trust-the-fill/v4_blocker_fixes/replay_v4.py --replay

# 3-step method: 396 offline cases, 122-image server intervals, 34 external scans, sigma-gp study (about 9-18 s)
python3 -O spikes/1.27-trust-the-fill/better_method/replay_better.py --replay

# cutrts side study: offline cutoffs and 102 external MAR cases (about 3-6 s)
python3 -O spikes/1.27-trust-the-fill/better_method/replay_cutrts.py --replay

# Submitted 8-step method: 396 offline cases, 122-image server intervals (about 4-8 s)
python3 -O spikes/1.27-trust-the-fill/better_method/next_dpir_hqs/replay_next_dpir_hqs.py --replay

# Equal-wrapper 8-step GP control and the side studies below (about 1-3 s)
python3 -O spikes/1.27-trust-the-fill/better_method/next2_hier_stack/replay_gp_ctl_hqs8.py --replay
```

Optional: `pip install -r spikes/1.27-trust-the-fill/requirements.txt` and pass `--with-parity` to `replay.py` or `v4_blocker_fixes/replay_v4.py` to also run the CPU solver on synthetic inputs and compare PSNR, CRPS and `u_r`.

## Side studies

The submitted method remains the 8-step method (30.59490 dB PSNR and 0.02890 CRPS on the 122-image development server; 6.89 s per image on a remote GPU machine), which holds a positive equal-wrapper margin over its 8-step 2D Matérn Gaussian process (GP) control (30.45928 dB) across all 30 modality-by-mask cells (+0.13562 dB [+0.04985, +0.23848]) and across the 25 non-cutoff cells (+0.07238 dB [+0.01036, +0.13484]).

Two unmerged side-study branches test a heavier 40-step two-network trajectory stack (branch side-127-next5-server @ 54a7433) and its same-wrapper 2D GP control (branch side-127-next5-gp-control @ 28b1f3a). On non-cutoff masks, the 40-step wrapper runs 40 noise-aware half-quadratic splitting steps with two frozen grayscale DRUNet denoisers (the standard checkpoint and DeepInverse's 26k fine-tuned grayscale checkpoint) and stacks intermediate trajectory horizons by out-of-fold validation; cutoff masks bypass the neural stage and match the 8-step method identically. Every figure below is development evidence on the 122-image Challenge 1.27 development server (95% paired cell bootstrap confidence intervals, 10,000 resamples; 0 calls on the 34-scan external split):

- **40-step two-network trajectory stack vs. submitted 8-step method (development):** 30.69088 dB PSNR (0.02881 CRPS, 0.03984 calibration error, 0.90295 90% coverage, 0.28310 uncertainty-error correlation) vs. 30.59490 dB PSNR (0.02890 CRPS) for the submitted 8-step method — a development-server difference of +0.09598 dB [+0.03872, +0.16634] (20 wins, 5 cutoff ties, 5 losses) and -0.000095 [-0.000185, -0.000010] CRPS.
- **Same-wrapper 40-step 2D GP control (development):** Running the standalone 2D Matérn GP inside the identical 40-step two-network wrapper (zero Tier-1 code) reaches 30.60352 dB PSNR (0.02919 CRPS, 0.03520 calibration error, 0.90398 90% coverage, 0.29068 uncertainty-error correlation), a +0.14423 dB [+0.08136, +0.22301] lift over the 8-step GP control.
- **Equal-wrapper comparison (40-step stack minus same-wrapper 40-step GP control, development):** Across all 30 cells, PSNR is a statistical tie at +0.08736 dB [-0.00313, +0.19527] (23 wins, 7 losses; 95% interval crosses 0), CRPS is a statistical tie at -0.000378 [-0.000892, +0.000002] (19 wins, 11 losses), uncertainty-error correlation is a statistical tie at -0.00758 [-0.01596, +0.00078] (9 wins, 21 losses), and calibration error is worse by +0.00465 [+0.00076, +0.00951]. On the 25 non-cutoff cells where the 40-step wrapper runs, PSNR is a statistical tie at +0.01447 dB [-0.05202, +0.06979] (18 wins, 7 losses), CRPS is a statistical tie at -0.000109 [-0.000478, +0.000142] (14 wins, 11 losses), and uncertainty-error correlation loses by -0.01193 [-0.02003, -0.00458] (5 wins, 20 losses). On the 5 cutoff cells, the stack keeps its +0.45182 dB [+0.10157, +0.80829] (5 of 5 cells) and -0.001724 [-0.003649, -0.000355] CRPS advantage. Because the 40-step wrapper lifted the GP control more (+0.14423 dB) than the Stage-1 stack (+0.09598 dB), the equal-wrapper non-cutoff gap narrowed to a tie.
- **Runtime and selection scope:** The 40-step stack takes 9.7 s per image on a remote GPU machine (9.749 s mean across 122 images; 9.125 s mean for the same-wrapper GP control) and 362 s per image on 1 CPU core (362.046 s mean across 3 non-cutoff 256×256 images, about 6 min per image). It was selected after several development-server tries on the same 122 images (following earlier 8-step and 40-step single-network hierarchical stacking runs on unmerged side branches; 5 development-server calls for the 40-step stack and 5 for its same-wrapper GP control), so these development-server margins are not a held-out estimate. Neither side-study branch is merged into this repository.

## Literature used

During development, 11 literature lookups were made through Valency MCP (full record in [docs/valency/bond-calls.md](valency/bond-calls.md); the method does not call it at run time):

- **Reddy and Kalinin (2026)** ([arXiv:2609.10638](https://arxiv.org/abs/2609.10638)): the 2D forward Kalman filter + RTS backward smoother baseline with calibrated scan-axis variance (`spikes/1.27-trust-the-fill/backbone.py:476`).
- **Ye et al. (2025)** ([arXiv:2507.14760](https://arxiv.org/abs/2507.14760)): scalar vs spatially adaptive calibration, which led to the affine out-of-fold calibration of σ (`spikes/1.27-trust-the-fill/method.py`).
- **Robinson et al. (2022)** ([arXiv:2207.10984](https://arxiv.org/abs/2207.10984)): periodic atomic-resolution STEM recovery, which led to the Bragg-gated periodic routing (`spikes/1.27-trust-the-fill/backbone.py:134-147`).
- **Ayar et al. (2025)** ([PMID 41078001](https://pubmed.ncbi.nlm.nih.gov/41078001/)), **Wei et al. (2026)** ([arXiv:2603.14850](https://arxiv.org/abs/2603.14850)) and **Deveci et al. (2026)** ([PMID 42627346](https://pubmed.ncbi.nlm.nih.gov/42627346/)): positioning only (partial-convolution baseline, diffusion upper bound, drift-aware AFM); none set a method parameter.
- Full list: [docs/valency-ledger.md](valency-ledger.md).

## Where to find the details

| Topic | File |
|---|---|
| Track overview and code layout | [spikes/1.27-trust-the-fill/README.md](../spikes/1.27-trust-the-fill/README.md) |
| Tier 2 DRUNet stage | [drunet_fwsp/README.md](../spikes/1.27-trust-the-fill/drunet_fwsp/README.md) |
| Equal uncertainty heads | [fairness_equal_uq/README.md](../spikes/1.27-trust-the-fill/fairness_equal_uq/README.md) |
| Offline physics and uncertainty proofs | [route_a_physics_proof/RESULTS.md](../spikes/1.27-trust-the-fill/route_a_physics_proof/RESULTS.md) |
| Tier 1 v4, external baselines, timing, bound clips, MNAR | [v4_blocker_fixes/RESULTS.md](../spikes/1.27-trust-the-fill/v4_blocker_fixes/RESULTS.md) |
| 3-step and 8-step methods, 34 external scans, pre-registrations | [better_method/RESULTS.md](../spikes/1.27-trust-the-fill/better_method/RESULTS.md), [PREREG.md](../spikes/1.27-trust-the-fill/better_method/PREREG.md), [PREREG_127B.md](../spikes/1.27-trust-the-fill/better_method/PREREG_127B.md) |
| First Tier 1 version and failure analysis | [spikes/1.27-trust-the-fill/RESULTS.md](../spikes/1.27-trust-the-fill/RESULTS.md) |
| 2-page summary source | [SUMMARY_2PAGE.md](../spikes/1.27-trust-the-fill/submission_pack/SUMMARY_2PAGE.md) |
| Licenses | [LICENSE](../LICENSE) (MIT), [THIRD_PARTY.md](../THIRD_PARTY.md) |
