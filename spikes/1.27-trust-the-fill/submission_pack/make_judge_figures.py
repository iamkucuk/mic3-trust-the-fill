#!/usr/bin/env python3
"""Generate paper-style 300-dpi figures for Challenge 1.27 ("Trust the Fill").

Figure 1 (fig1_system_diagram_127.png):
  Compact Nature-style horizontal system architecture diagram accurately showing
  the three-model hierarchy (pure-CPU Tier 1 physics stack without 2D GP, optional
  Tier 2 frozen DRUNet, promoted headline stacking 2D Matern GP + 8-step frozen
  DRUNet with cutoff bypass, and 2-fold spatial cross-fit uncertainty) contrasted
  against our re-implementation of Kalman-RTS (Reddy & Kalinin, 2026). Short 2-5
  word labels only; large print-legible fonts; no banners or text blobs.

Figure 2 (fig2_side_by_side_127.png):
  Two-row, six-column real unmodified microscopy figure on two pinned near-median self-masked
  development cases from v4_blocker_fixes/logs/spatial_uq_cases_v4.json (mask SHA-256 verified):
    Row 1: AFM height early cutoff (rank 8/14); the 8-step headline bypasses DRUNet on early
           cutoffs, so its output equals Tier 1 exactly (checked: max |difference| == 0).
    Row 2: the only pinned case without an early cutoff (PFM amplitude, lakes, rank 6/11), so the
           headline's 2D Matern GP + 8-step DRUNet stage runs. Rule written before rendering.
  Columns: Masked input | Kalman-RTS re-implementation | Tier 1 (CPU) | 8-step headline |
           headline predicted standard deviation | headline true error (nm for AFM; percent of the
           scan's value range for PFM amplitude, whose unit the challenge files do not record).
  Every PSNR is recomputed and must match the raw offline per-case logs (development).

Figure 3 (fig3_headline_comparison_127.png):
  Three-panel quantitative figure computed strictly from raw per-cell server
  JSONs (122 images, 30 cells), raw per-image pixel counts, and raw per-case
  external-set CSV (34 scans, 102 random-gap cases; pre-registered first look) with 95% paired
  bootstrap intervals (B = 10,000):
    a: PSNR gain vs Kalman-RTS re-implementation by fixed acquisition budget + macro CI.
    b: Paired PSNR gain (dB, 95% CI) vs key non-duplicate baselines.
    c: Paired CRPS reduction (%, 95% CI) on the exact same baseline rows.

Shared colour-blind-safe Okabe-Ito palette:
  Headline (8-step):        #0072B2
  CPU physics (Tier 1):     #009E73
  Uncertainty / external:   #D55E00
  Standalone 2D Matern GP:  #6B4C9A
  No-physics 3-step base:   #332288
  Kalman-RTS re-implementation: #555555
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import Rectangle
import numpy as np

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "Helvetica", "DejaVu Sans"]

SPIKE = Path(__file__).resolve().parents[1]
REPO = SPIKE.parents[1]
FIG_DIR = SPIKE / "submission_pack" / "figures"

COL_HEAD = "#0072B2"
COL_T1 = "#009E73"
COL_OOD = "#D55E00"
COL_GP = "#6B4C9A"
COL_CTL = "#332288"
COL_ORG = "#555555"

DATASETS = ["afm_height", "pfm_amplitude", "topography", "kpfm", "stem"]
MASKS = ["blobs", "cutoff", "dropped_pixels", "lakes", "random_lines", "scan_lines"]


def load_server_cells(folder: Path, suffix: str) -> tuple[dict, dict]:
    cells = {}
    overall = {}
    for ds in DATASETS:
        raw = json.loads((folder / f"server_{ds}_{suffix}.json").read_text(encoding="utf-8"))
        sr = raw["server_response"]
        cells[ds] = sr["by_group"]
        overall[ds] = sr["overall"]
    return cells, overall


def paired_bootstrap_mean(diffs: list[float], n_boot: int, seed: int) -> tuple[float, float, float]:
    rng = random.Random(seed)
    n = len(diffs)
    mean_v = sum(diffs) / n
    boots = []
    for _ in range(n_boot):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        boots.append(s / n)
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[int(0.975 * n_boot)]
    return mean_v, lo, hi


def paired_bootstrap_crps_pct(av: list[float], bv: list[float], n_boot: int, seed: int) -> tuple[float, float, float, int]:
    """Paired percentage CRPS reduction: 100 * mean(b - a) / mean(b)."""
    diffs = [b - a for a, b in zip(av, bv)]
    n = len(diffs)
    pt = 100.0 * (sum(diffs) / n) / (sum(bv) / n)
    rng = random.Random(seed)
    boots = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        num = sum(diffs[i] for i in idxs) / n
        den = sum(bv[i] for i in idxs) / n
        boots.append(100.0 * num / den)
    boots.sort()
    wins = sum(1 for d in diffs if d > 0)
    return pt, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)], wins


def make_figure1_system_diagram() -> dict:
    """Compact, print-legible Nature-style pipeline schematic (300 dpi, no tiny thumbnails)."""
    fig = plt.figure(figsize=(10.4, 3.05), dpi=300, facecolor="#FFFFFF")
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    ax.set_xlim(0, 104)
    ax.set_ylim(0, 31)
    ax.axis("off")

    # Lane a: Trust the Fill (two-tier + promoted GP + 8-step DRUNet)
    lane_a = patches.FancyBboxPatch(
        (17.5, 11.4), 85.2, 18.6,
        boxstyle="round,pad=0.3,rounding_size=1.2",
        facecolor="#F7FBFD", edgecolor="#CBE0EE", linewidth=1.2, zorder=0,
    )
    ax.add_patch(lane_a)
    ax.text(18.9, 29.1, "a", fontsize=13.5, fontweight="bold", color="#111827", ha="left", va="top")
    ax.text(21.1, 29.0, "Trust the Fill (two-tier pipeline)", fontsize=11.0, fontweight="bold", color=COL_HEAD, ha="left", va="top")

    # Lane b: Baseline comparison (compact horizontal band, zero dead whitespace)
    lane_b = patches.FancyBboxPatch(
        (17.5, 1.0), 85.2, 8.6,
        boxstyle="round,pad=0.3,rounding_size=1.2",
        facecolor="#F6F7F8", edgecolor="#CCCCCC", linewidth=1.1, linestyle="--", zorder=0,
    )
    ax.add_patch(lane_b)
    ax.text(18.9, 8.7, "b", fontsize=13.5, fontweight="bold", color="#111827", ha="left", va="top")
    ax.text(21.1, 8.6, "Baseline comparators (identical masks)", fontsize=10.6, fontweight="bold", color=COL_ORG, ha="left", va="top")

    def box(x, y, w, h, title, sub, ec, fc, tc, ls="-", title_fs=10.6, sub_fs=10.6):
        p = patches.FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.25,rounding_size=0.9",
            facecolor=fc, edgecolor=ec, linewidth=1.8, linestyle=ls, zorder=2,
        )
        ax.add_patch(p)
        if sub:
            ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center",
                    fontsize=title_fs, fontweight="bold", color=tc, zorder=3)
            ax.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center",
                    fontsize=sub_fs, color="#334155", zorder=3)
        else:
            ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                    fontsize=title_fs, fontweight="bold", color=tc, zorder=3)

    def arrow(x0, y0, x1, y1, col, lbl="", lx=None, ly=None, ls="-", rad=0.0):
        ax.annotate(
            "", xy=(x1, y1), xytext=(x0, y0),
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.6,head_width=0.36",
                color=col, lw=1.9, linestyle=ls,
                connectionstyle=f"arc3,rad={rad}",
            ),
            zorder=5,
        )
        if lbl:
            ax.text(
                (x0 + x1) / 2 if lx is None else lx,
                (y0 + y1) / 2 if ly is None else ly,
                lbl, ha="center", va="center", fontsize=10.6, fontweight="bold",
                color=col, bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="none", alpha=0.92),
                zorder=6,
            )

    # Input box (left, spanning lanes)
    box(1.0, 12.2, 13.4, 9.6, "Masked scan", "observed-only\nscaling", ec=COL_ORG, fc="#F5F6F8", tc="#111827")

    # Stage 1 (CPU physics stack, NO 2D GP)
    box(20.4, 15.6, 22.8, 10.2, "Tier 1: CPU physics stack", "route mask & Bragg;\nsolve & holdout-blend",
        ec=COL_T1, fc="#ECF8F3", tc="#006D4F")

    # Stage 2 / Headline (optional GPU: + 2D GP & 8-step frozen DRUNet)
    box(50.2, 15.6, 25.0, 10.2, "Headline GPU stage", "+ 2D Matérn GP &\n8-step frozen DRUNet",
        ec=COL_HEAD, fc="#ECF4FB", tc=COL_HEAD)

    # Output: Spatial uncertainty
    box(81.6, 15.6, 19.6, 10.2, "Fill & uncertainty", "2-fold spatial cross-fit\n(native channel units)",
        ec=COL_OOD, fc="#FEF4EB", tc="#A64800")

    # Bottom lane: three baseline comparators cleanly aligned
    box(20.4, 1.9, 24.4, 4.8, "Kalman-RTS re-implementation", "single raster-axis smoother",
        ec=COL_ORG, fc="#FFFFFF", tc="#333333", ls="--")
    box(48.2, 1.9, 23.0, 4.8, "2D Matérn GP", "standalone spatial kernel",
        ec=COL_GP, fc="#F8F5FC", tc=COL_GP, ls="--")
    box(74.6, 1.9, 26.6, 4.8, "GP + DRUNet (no physics)", "equal-wrapper control",
        ec=COL_CTL, fc="#F3F2FA", tc=COL_CTL, ls="--")

    # Main arrows
    arrow(14.8, 19.5, 20.0, 20.7, COL_T1)
    arrow(43.6, 20.7, 49.8, 20.7, COL_HEAD, lbl="optional\nGPU", lx=46.7, ly=23.6)
    arrow(75.6, 20.7, 81.2, 20.7, COL_OOD)

    # Cutoff / CPU-only bypass dashed arrow underneath Stage 2
    arrow(43.6, 16.4, 81.2, 16.4, COL_T1, lbl="CPU-only Tier 1 & early-cutoff bypass (physics spread + gap depth)",
          lx=62.4, ly=13.2, ls="--", rad=0.10)

    # Branch arrow down to baselines
    arrow(14.8, 14.0, 20.0, 4.4, COL_ORG, ls="--", rad=0.18)

    out_path = FIG_DIR / "fig1_system_diagram_127.png"
    fig.savefig(out_path, dpi=300, facecolor="#FFFFFF")
    plt.close(fig)
    return {"file": str(out_path.relative_to(REPO)), "dpi": 300}


def _logged_offline_row(path: Path, arm_key: str, arm: str, case_id: str) -> dict:
    """One raw per-case row (development, 396-case offline set); raises if absent or duplicated."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r[arm_key] == arm and r["case_id"] == case_id]
    if len(rows) != 1:
        raise RuntimeError(f"{path.name}: expected 1 row for {arm}/{case_id}, got {len(rows)}")
    return rows[0]


def make_figure2_physics_and_error(data_dir: Path) -> dict:
    """Two-row, six-column real microscopy figure: Kalman-RTS, Tier 1 and the 8-step headline (300 dpi).

    Row rule (written before rendering, not chosen by looking at images): the pinned near-median
    cases come from v4_blocker_fixes/logs/spatial_uq_cases_v4.json (mask SHA-256 verified).
      Row 1 keeps the HAADF-STEM moire early-cutoff case (rank 6/12) of the earlier Figure 2
            (2D GPA lock-in continues the lattice). The owner asked for AFM height, STEM and PFM
            rows, and to drop the AFM row first if three rows do not fit two pages; three rows
            gave a 3-page summary, so the AFM early-cutoff row (rank 8/14) is left out.
      On early cutoffs the headline bypasses DRUNet, so its output equals Tier 1 exactly; the
            script checks max |difference| == 0 on the cutoff row.
      Row 2 is the only pinned case whose mask is not an early cutoff (PFM amplitude, lakes,
            rank 6/11), so the headline's GP + 8-step DRUNet stage runs on it.
    Every PSNR printed in the caption is recomputed here and must match the raw per-case offline
    logs (development): offline_396_v4_per_case.csv.gz (Tier 1 = trust_the_fill_v4, Kalman-RTS =
    kalman_noB_uq mean) and offline_396_dpir_hqs8_per_case.csv.gz (headline).
    Colour scale per row is shared by columns b-d; standard deviation and |error| share one scale.
    """
    sys.path.insert(0, str(SPIKE))
    for extra in (SPIKE / "drunet_fwsp", SPIKE / "v4_blocker_fixes", SPIKE / "better_method"):
        sys.path.insert(0, str(extra))
    import backbone
    import method as method_mod
    from local_val import build_val_cases
    from metrics import score_image
    from drunet_model import load_pretrained_drunet
    from method_drunet_fwsp import reconstruct_stage2_variants
    from stage1_bridge import run_stage1_bundle

    pinned = json.loads((SPIKE / "v4_blocker_fixes" / "logs" / "spatial_uq_cases_v4.json").read_text(encoding="utf-8"))
    pinned_by_id = {r["case_id"]: r for r in pinned["rows"]}
    non_cutoff = [r["case_id"] for r in pinned["rows"] if r["mask_kind"] != "cutoff"]
    if non_cutoff != ["pfm_amplitude_0020__lakes"]:
        raise RuntimeError(f"Row-2 rule expects exactly one pinned non-cutoff case, got {non_cutoff}")
    v4_log = SPIKE / "v4_blocker_fixes" / "logs" / "offline_396_v4_per_case.csv.gz"
    h8_log = SPIKE / "better_method" / "next_dpir_hqs" / "logs" / "offline_396_dpir_hqs8_per_case.csv.gz"

    specs = [
        {
            "dataset": "stem",
            "case_id": "stem_0005__cutoff_sub",
            "row_label": "HAADF-STEM\nmoir\u00e9 cutoff\n(rank 6/12)",
            "cmap": "gray",
            "unit": "% of range",  # HAADF intensity has no physical unit in the challenge files
            "err_vmax_frac": 0.30,
        },
        {
            "dataset": "pfm_amplitude",
            "case_id": non_cutoff[0],
            "row_label": "PFM amplitude\nwith voids\n(rank 6/11)",
            "cmap": "gray",
            "unit": "% of range",  # percent of the scan's value range; the challenge files record no PFM amplitude unit
            "err_vmax_frac": 0.20,
        },
    ]

    model, model_sha, _ = load_pretrained_drunet(device="cpu")
    computed = []
    for sp in specs:
        cases = {c["id"]: c for c in build_val_cases(sp["dataset"], data_dir=str(data_dir))}
        c = cases[sp["case_id"]]
        rec = pinned_by_id[sp["case_id"]]
        f_sha = hashlib.sha256(np.packbits(c["comb_mask"]).tobytes()).hexdigest()
        e_sha = hashlib.sha256(np.packbits(c["eval_mask"]).tobytes()).hexdigest()
        if f_sha != rec["filled_mask_sha256"] or e_sha != rec["scored_holdout_mask_sha256"]:
            raise RuntimeError(f"Mask SHA mismatch for {sp['case_id']}")
        img, m = c["masked_in"], c["comb_mask"]

        mu_t1, sd_t1 = (np.asarray(a, dtype=np.float64) for a in method_mod.trust_the_fill_reconstruct(img, m))
        bundle = run_stage1_bundle(img, m, stack_gp=True)
        out = reconstruct_stage2_variants(
            img, m, model, model_sha, stage1_bundle=bundle, fwsp_steps=0,
            verify_reset_sha=True, use_gp_unc_feats=False, hqs_mode="dpir_hqs8",
        )
        mu_h, sd_h = (np.asarray(a, dtype=np.float64) for a in out["pnp_drunet"])
        mu_kf = np.asarray(backbone.kalman_rts_fixed(img, m)[0], dtype=np.float64)

        sc_t1 = score_image(c["true_img"], mu_t1, sd_t1, c["eval_mask"], data_range=c["data_range"])
        sc_h = score_image(c["true_img"], mu_h, sd_h, c["eval_mask"], data_range=c["data_range"])
        sc_kf = score_image(c["true_img"], mu_kf, np.ones_like(mu_kf), c["eval_mask"], data_range=c["data_range"])
        for label, got, want in (
            ("Tier 1", sc_t1["psnr"], float(_logged_offline_row(v4_log, "method", "trust_the_fill_v4", sp["case_id"])["psnr"])),
            ("Kalman-RTS", sc_kf["psnr"], float(_logged_offline_row(v4_log, "method", "kalman_noB_uq", sp["case_id"])["psnr"])),
            ("headline", sc_h["psnr"], float(_logged_offline_row(h8_log, "arm", "stack_gp_pnp_drunet_dpir_hqs8", sp["case_id"])["psnr"])),
            ("Tier 1 pinned", sc_t1["psnr"], float(rec["scores"]["psnr"])),
        ):
            if not math.isclose(got, want, abs_tol=1e-3):
                raise RuntimeError(f"{sp['case_id']}: recomputed {label} PSNR {got:.6f} != logged {want:.6f}")
        max_diff = float(np.max(np.abs(mu_h - mu_t1)))
        if rec["mask_kind"] == "cutoff" and (bundle["mask_kind"] != "cutoff" or max_diff != 0.0):
            raise RuntimeError(f"{sp['case_id']}: headline should equal Tier 1 on a cutoff, max diff {max_diff}")
        computed.append({"spec": sp, "case": c, "rec": rec, "mu_t1": mu_t1, "mu_h": mu_h, "sd_h": sd_h,
                         "mu_kf": mu_kf, "sc_t1": sc_t1, "sc_h": sc_h, "sc_kf": sc_kf,
                         "mask_kind": bundle["mask_kind"], "w_pnp": float(out["meta"]["w_pnp"]), "max_diff": max_diff})

    fig, axes = plt.subplots(2, 6, figsize=(8.0, 2.95), dpi=300, facecolor="#FFFFFF")
    plt.subplots_adjust(left=0.105, right=0.905, top=0.85, bottom=0.01, wspace=0.05, hspace=0.06)
    col_titles = [
        "Masked\ninput",
        "Kalman-RTS\nre-implementation",
        "Trust the Fill\nTier 1 (CPU)",
        "Trust the Fill\n8-step headline",
        "Predicted\nstandard deviation",
        "True error\n|truth − fill|",
    ]
    panel_letters = [list("abcdef"), list("ghijkl")]
    unc_cmap = plt.get_cmap("viridis").copy()
    unc_cmap.set_bad("#e5e7eb")
    fs_title, fs_label, fs_small = 8.6, 8.6, 8.2

    summary_out = []
    colour_bars = []
    for ri, item in enumerate(computed):
        sp, c = item["spec"], item["case"]
        dr = float(c["data_range"])
        obs = c["masked_in"][~c["comb_mask"]]
        vmin, vmax = float(np.percentile(obs, 1.5)), float(np.percentile(obs, 98.5))
        # nm rows plot native units; a row without a recorded unit plots percent of the scan's value range
        to_plot = 1.0 if sp["unit"] == "nm" else 100.0 / dr
        err_vmax = sp["err_vmax_frac"] * dr * to_plot
        img_cmap = plt.get_cmap(sp["cmap"])
        normed = np.clip((c["masked_in"] - vmin) / max(vmax - vmin, 1e-30), 0.0, 1.0)
        rgb = img_cmap(np.where(c["comb_mask"], 0.0, normed))[..., :3].copy()
        orig_miss = c["comb_mask"] & ~c["eval_mask"]
        rgb[c["eval_mask"]] = np.array([0.13, 0.83, 0.93])   # cyan: scored self-masked
        rgb[orig_miss] = np.array([0.12, 0.23, 0.54])        # navy: originally missing
        sd_vis = np.where(c["comb_mask"], item["sd_h"] * to_plot, np.nan)
        err_vis = np.where(c["eval_mask"], np.abs(c["true_img"] - item["mu_h"]) * to_plot, np.nan)

        im_err = None
        for ci in range(6):
            ax = axes[ri, ci]
            if ci == 0:
                ax.imshow(rgb, interpolation="nearest")
            elif ci in (1, 2, 3):
                mu = (item["mu_kf"], item["mu_t1"], item["mu_h"])[ci - 1]
                ax.imshow(mu, cmap=sp["cmap"], vmin=vmin, vmax=vmax, interpolation="nearest")
            elif ci == 4:
                ax.imshow(sd_vis, cmap=unc_cmap, vmin=0.0, vmax=err_vmax, interpolation="nearest")
            else:
                im_err = ax.imshow(err_vis, cmap=unc_cmap, vmin=0.0, vmax=err_vmax, interpolation="nearest")
            if ri == 0:
                ax.set_title(col_titles[ci], fontsize=fs_title, fontweight="bold", pad=4, color="#111827", linespacing=1.05)
            if ci == 0:
                ax.set_ylabel(sp["row_label"], fontsize=fs_label, fontweight="bold", color="#111827", labelpad=4)
                h_im, w_im = c["true_img"].shape
                ax.plot([w_im - 76, w_im - 12], [h_im - 16, h_im - 16], color="#FFFFFF", linewidth=2.0)
                ax.text(w_im - 44, h_im - 24, "64 px", color="#FFFFFF", ha="center", va="bottom",
                        fontsize=fs_small, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.12", facecolor="#000000", alpha=0.62, edgecolor="none"))
            ax.set_xticks([])
            ax.set_yticks([])
            for spn in ax.spines.values():
                spn.set_edgecolor("#64748b")
                spn.set_linewidth(0.7)
            ax.text(0.04, 0.96, panel_letters[ri][ci], transform=ax.transAxes, ha="left", va="top",
                    fontsize=fs_label, fontweight="bold", color="#111827",
                    bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", alpha=0.90, edgecolor="none"), zorder=5)

        pos = axes[ri, 5].get_position()
        cax = fig.add_axes([0.915, pos.y0, 0.012, pos.height])
        cb = fig.colorbar(im_err, cax=cax)
        cb.set_label(f"\u03c3 or |error|\n({sp['unit']})", fontsize=fs_small, color="#111827", linespacing=1.0)
        cb.ax.tick_params(labelsize=fs_small)
        colour_bars.append(cb)

        summary_out.append({
            "case_id": sp["case_id"],
            "rank": item["rec"]["rank_in_cell"],
            "mask_kind_routed": item["mask_kind"],
            "w_pnp": item["w_pnp"],
            "max_abs_headline_minus_tier1": item["max_diff"],
            "unit": sp["unit"],
            "data_range": dr,
            "psnr_kalman": item["sc_kf"]["psnr"],
            "psnr_tier1": item["sc_t1"]["psnr"],
            "psnr_headline": item["sc_h"]["psnr"],
            "coverage_90_headline": item["sc_h"]["coverage_90"],
            "calib_error_headline": item["sc_h"]["calib_error"],
            "rmse_headline": item["sc_h"]["nrmse"] * dr,
        })

    fig.canvas.draw()
    for cb in colour_bars:
        if cb.ax.yaxis.get_offset_text().get_text():
            raise RuntimeError("Figure 2 colour bar has an exponent offset; plot in plain units")
    out_path = FIG_DIR / "fig2_side_by_side_127.png"
    fig.savefig(out_path, dpi=300, facecolor="#FFFFFF", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return {"file": str(out_path.relative_to(REPO)), "cases": summary_out, "dpi": 300}


def make_figure3_comparison() -> dict:
    """Three-panel print-legible quantitative comparison (PSNR by budget + paired PSNR & CRPS)."""
    h8_c, _ = load_server_cells(SPIKE / "better_method" / "next_dpir_hqs" / "logs", "stack_gp_pnp_drunet_dpir_hqs8")
    ctl8_c, _ = load_server_cells(SPIKE / "better_method" / "next2_hier_stack" / "logs", "gp_mlfit_pnp_drunet_dpir_hqs8")
    a3_c, _ = load_server_cells(SPIKE / "better_method" / "logs", "stack_gp_pnp_drunet")
    ctl_c, _ = load_server_cells(SPIKE / "better_method" / "logs", "gp_mlfit_pnp_drunet")
    t1_c, _ = load_server_cells(SPIKE / "v4_blocker_fixes" / "logs", "trust_the_fill_v4")
    gp_c, _ = load_server_cells(SPIKE / "v4_blocker_fixes" / "logs", "gp_matern_2d_mlfit")
    kf_c, _ = load_server_cells(SPIKE / "logs", "kalman_rts_fixed")

    clip_path = SPIKE / "v4_blocker_fixes" / "logs" / "clip_audit_122_per_image.csv"
    by_mk_acq: dict[str, list[float]] = {}
    tot_miss = 0
    tot_px = 0
    with clip_path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            mp = int(r["total_missing_px"])
            tot_miss += mp
            tot_px += 65536
            by_mk_acq.setdefault(r["mask_kind"], []).append(100.0 * (1.0 - mp / 65536.0))
    dev_acq_mean = 100.0 * (1.0 - tot_miss / tot_px)

    mask_order = [
        ("scan_lines", "Skipped lines"),
        ("cutoff", "Early cutoff"),
        ("dropped_pixels", "Dropped pixels"),
        ("random_lines", "Random lines"),
        ("lakes", "Extended voids"),
        ("blobs", "Localized voids"),
    ]
    budget_labels = []
    budget_gains_h8 = []
    budget_gains_t1 = []
    budget_meta = {}
    for mk, plain in mask_order:
        acq = sum(by_mk_acq[mk]) / len(by_mk_acq[mk])
        g_h8 = [h8_c[ds][mk]["psnr"] - kf_c[ds][mk]["psnr"] for ds in DATASETS]
        g_t1 = [t1_c[ds][mk]["psnr"] - kf_c[ds][mk]["psnr"] for ds in DATASETS]
        budget_labels.append(f"{acq:.1f}% {plain}")
        budget_gains_h8.append(sum(g_h8) / len(g_h8))
        budget_gains_t1.append(sum(g_t1) / len(g_t1))
        budget_meta[mk] = {"acq_pct": acq, "h8_gain": sum(g_h8) / len(g_h8), "t1_gain": sum(g_t1) / len(g_t1)}

    all_diffs_h8 = [h8_c[ds][mk]["psnr"] - kf_c[ds][mk]["psnr"] for ds in DATASETS for mk in MASKS]
    all_diffs_t1 = [t1_c[ds][mk]["psnr"] - kf_c[ds][mk]["psnr"] for ds in DATASETS for mk in MASKS]
    m_h8, lo_h8, hi_h8 = paired_bootstrap_mean(all_diffs_h8, 10000, 20261216)
    m_t1, lo_t1, hi_t1 = paired_bootstrap_mean(all_diffs_t1, 10000, 20261216)

    # Non-duplicate key comparisons for Panels b (PSNR) and c (CRPS % reduction)
    def vec(c_dict, k):
        return [c_dict[ds][mk][k] for ds in DATASETS for mk in MASKS]

    p_h8_gp = paired_bootstrap_mean([a - b for a, b in zip(vec(h8_c, "psnr"), vec(gp_c, "psnr"))], 10000, 20261216)
    p_h8_ctl8 = paired_bootstrap_mean([a - b for a, b in zip(vec(h8_c, "psnr"), vec(ctl8_c, "psnr"))], 10000, 20261216)
    p_a3_ctl = paired_bootstrap_mean([a - b for a, b in zip(vec(a3_c, "psnr"), vec(ctl_c, "psnr"))], 10000, 20261216)

    c_h8_gp = paired_bootstrap_crps_pct(vec(h8_c, "crps"), vec(gp_c, "crps"), 10000, 20261216)
    c_h8_ctl8 = paired_bootstrap_crps_pct(vec(h8_c, "crps"), vec(ctl8_c, "crps"), 10000, 20261216)
    c_a3_ctl = paired_bootstrap_crps_pct(vec(a3_c, "crps"), vec(ctl_c, "crps"), 10000, 20261216)

    # 34-scan external MAR set (pre-registered first look)
    ood_path = SPIKE / "better_method" / "logs" / "ood_127b_better_per_case.csv.gz"
    by_scan_p: dict[str, dict[str, list[float]]] = {}
    by_scan_c: dict[str, dict[str, list[float]]] = {}
    ood_miss_fracs: list[float] = []
    with gzip.open(ood_path, "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if str(r["is_mnar"]).strip().lower() not in ("0", "false"):
                continue
            arm = r["method"]
            if arm == "stack_gp_pnp_drunet":
                ood_miss_fracs.append(float(r["miss_frac"]))
            if arm not in ("stack_gp_pnp_drunet", "gp_mlfit_pnp_drunet"):
                continue
            by_scan_p.setdefault(r["scan_id"], {}).setdefault(arm, []).append(float(r["psnr"]))
            by_scan_c.setdefault(r["scan_id"], {}).setdefault(arm, []).append(float(r["crps"]))
    ood_acq_mean = 100.0 * (1.0 - sum(ood_miss_fracs) / len(ood_miss_fracs))
    sids = sorted(by_scan_p.keys())
    ood_p_diffs = [
        (sum(by_scan_p[s]["stack_gp_pnp_drunet"]) / len(by_scan_p[s]["stack_gp_pnp_drunet"]))
        - (sum(by_scan_p[s]["gp_mlfit_pnp_drunet"]) / len(by_scan_p[s]["gp_mlfit_pnp_drunet"]))
        for s in sids
    ]
    ood_c_a = [sum(by_scan_c[s]["stack_gp_pnp_drunet"]) / len(by_scan_c[s]["stack_gp_pnp_drunet"]) for s in sids]
    ood_c_b = [sum(by_scan_c[s]["gp_mlfit_pnp_drunet"]) / len(by_scan_c[s]["gp_mlfit_pnp_drunet"]) for s in sids]
    p_ood = paired_bootstrap_mean(ood_p_diffs, 10000, 20261217)
    c_ood = paired_bootstrap_crps_pct(ood_c_a, ood_c_b, 10000, 20261217)

    fig = plt.figure(figsize=(8.6, 3.5), dpi=300, facecolor="#FFFFFF")  # 8.6 in source prints labels >= 7 pt at 174 mm
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 0.92, 0.88], left=0.165, right=0.985, top=0.90, bottom=0.22, wspace=0.14)
    ax1 = fig.add_subplot(gs[0, 0])
    # Add extra horizontal gap before Panel b for shared y-labels
    pos1 = ax1.get_position()
    ax1.set_position([0.205, 0.19, 0.235, 0.66])
    ax2 = fig.add_axes([0.685, 0.19, 0.135, 0.66])
    ax3 = fig.add_axes([0.85, 0.19, 0.135, 0.66])

    # Panel a: PSNR gain vs Kalman-RTS re-implementation by fixed acquisition budget + Macro CI
    y_labels = budget_labels + [f"Macro {dev_acq_mean:.1f}% (95% CI)"]
    y_pos = np.arange(len(y_labels))
    vals_h8 = budget_gains_h8 + [m_h8]
    vals_t1 = budget_gains_t1 + [m_t1]
    bh = 0.37

    bars1 = ax1.barh(y_pos - bh / 2, vals_h8, height=bh, color=COL_HEAD, label="8-step headline")
    bars2 = ax1.barh(y_pos + bh / 2, vals_t1, height=bh, color=COL_T1, label="Tier 1 (CPU)")

    ax1.errorbar([m_h8], [len(y_labels) - 1 - bh / 2], xerr=[[m_h8 - lo_h8], [hi_h8 - m_h8]],
                 fmt="none", ecolor="#111827", elinewidth=1.7, capsize=3.5, zorder=5)
    ax1.errorbar([m_t1], [len(y_labels) - 1 + bh / 2], xerr=[[m_t1 - lo_t1], [hi_t1 - m_t1]],
                 fmt="none", ecolor="#111827", elinewidth=1.7, capsize=3.5, zorder=5)

    for bar, v in zip(bars1, vals_h8):
        x_txt = hi_h8 + 0.08 if bar is bars1[-1] else v + 0.07
        ax1.text(x_txt, bar.get_y() + bar.get_height() / 2, f"+{v:.2f}", va="center", ha="left",
                 fontsize=9.6, fontweight="bold", color=COL_HEAD)
    for bar, v in zip(bars2, vals_t1):
        x_txt = hi_t1 + 0.08 if bar is bars2[-1] else v + 0.07
        ax1.text(x_txt, bar.get_y() + bar.get_height() / 2, f"+{v:.2f}", va="center", ha="left",
                 fontsize=9.4, color="#006D4F")

    ax1.axvline(0.0, color=COL_ORG, linestyle="--", linewidth=1.0)
    ax1.axhline(len(y_labels) - 1.5, color="#bbbbbb", linestyle=":", linewidth=1.1)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(y_labels, fontsize=9.8, color="#111827")
    ax1.tick_params(axis="x", labelsize=9.8)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 3.85)
    ax1.set_xlabel("PSNR gain vs Kalman-RTS\nre-implementation (dB)", fontsize=10.2, fontweight="bold")
    fig.text(0.005, 0.975, "a", fontsize=14.0, fontweight="bold", color="#111827", va="top")
    ax1.grid(axis="x", alpha=0.25, linewidth=0.7)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=2,
        fontsize=9.6, frameon=True, framealpha=0.95, columnspacing=1.0, handlelength=1.4,
    )

    # Panels b & c: Shared 4 non-duplicate key comparisons (strict equal-depth parity!)
    rows = [
        ("8-step vs 2D Matérn GP\n(development, 79.3%,\n29/30)", p_h8_gp, c_h8_gp, COL_GP),
        ("8-step vs 8-step no-physics\n(equal depth; development,\n25/30)", p_h8_ctl8, c_h8_ctl8, COL_CTL),
        ("3-step vs 3-step no-physics\n(equal depth; development,\n28/30)", p_a3_ctl, c_a3_ctl, "#475569"),
        ("3-step vs 3-step no-physics\n(pre-registered first look,\n72.4%, 21/34)", p_ood, c_ood, COL_OOD),
    ]
    cy = np.arange(len(rows))

    for i, (lbl, pv, cv, col) in enumerate(rows):
        ax2.errorbar([pv[0]], [i], xerr=[[pv[0] - pv[1]], [pv[2] - pv[0]]],
                     fmt="o", color=col, ecolor=col, markersize=6.8, elinewidth=2.2, capsize=3.8, zorder=4)
        ax2.text(pv[2] + 0.06, i, f"+{pv[0]:.2f}", va="center", ha="left", fontsize=9.8, fontweight="bold", color=col)

        ax3.errorbar([cv[0]], [i], xerr=[[cv[0] - cv[1]], [cv[2] - cv[0]]],
                     fmt="s", color=col, ecolor=col, markersize=6.2, elinewidth=2.2, capsize=3.8, zorder=4)
        ax3.text(cv[2] + 0.8, i, f"{cv[0]:.1f}%", va="center", ha="left", fontsize=9.6, fontweight="bold", color=col)

    for ax_p in (ax2, ax3):
        ax_p.axvline(0.0, color=COL_ORG, linestyle="--", linewidth=1.0)
        ax_p.axhline(2.5, color="#bbbbbb", linestyle=":", linewidth=1.1)
        ax_p.set_yticks(cy)
        ax_p.invert_yaxis()
        ax_p.set_ylim(3.55, -0.55)
        ax_p.tick_params(axis="x", labelsize=9.8)
        ax_p.grid(axis="x", alpha=0.25, linewidth=0.7)
        ax_p.spines["top"].set_visible(False)
        ax_p.spines["right"].set_visible(False)

    ax2.set_yticklabels([r[0] for r in rows], fontsize=9.5, color="#111827")
    ax2.set_xlim(-0.12, 1.92)
    ax2.set_xticks([0.0, 0.5, 1.0, 1.5])
    ax2.set_xlabel("Paired ΔPSNR\n(dB, 95% CI)", fontsize=10.2, fontweight="bold")
    fig.text(0.455, 0.975, "b", fontsize=14.0, fontweight="bold", color="#111827", va="top")

    ax3.set_yticklabels([])
    ax3.set_xlim(-2.0, 38.5)
    ax3.set_xticks([0, 10, 20, 30])
    ax3.set_xlabel("CRPS reduction\n(%, 95% CI)", fontsize=10.2, fontweight="bold")
    fig.text(0.838, 0.975, "c", fontsize=14.0, fontweight="bold", color="#111827", va="top")

    out_path = FIG_DIR / "fig3_headline_comparison_127.png"
    fig.savefig(out_path, dpi=300, facecolor="#FFFFFF", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    return {
        "file": str(out_path.relative_to(REPO)),
        "dev_acq_mean_pct": dev_acq_mean,
        "ood_acq_mean_pct": ood_acq_mean,
        "dev_h8_vs_kalman_psnr": {"mean": m_h8, "lo": lo_h8, "hi": hi_h8},
        "dev_t1_vs_kalman_psnr": {"mean": m_t1, "lo": lo_t1, "hi": hi_t1},
        "dev_h8_vs_gp": {"psnr": p_h8_gp, "crps_pct": c_h8_gp},
        "dev_h8_vs_ctl8": {"psnr": p_h8_ctl8, "crps_pct": c_h8_ctl8},
        "dev_a3_vs_ctl": {"psnr": p_a3_ctl, "crps_pct": c_a3_ctl},
        "ood_a3_vs_ctl": {"psnr": p_ood, "crps_pct": c_ood},
        "dpi": 300,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate paper-style 300-dpi figures for Challenge 1.27.")
    ap.add_argument(
        "--data-dir",
        type=Path,
        default=REPO / "data" / "raw" / "1.27",
        help="Directory containing raw Challenge 1.27 .npz and _manifest.json files.",
    )
    args = ap.parse_args()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    info1 = make_figure1_system_diagram()
    info2 = make_figure2_physics_and_error(args.data_dir)
    info3 = make_figure3_comparison()
    print(json.dumps({"figure1": info1, "figure2": info2, "figure3": info3}, indent=2))


if __name__ == "__main__":
    main()
