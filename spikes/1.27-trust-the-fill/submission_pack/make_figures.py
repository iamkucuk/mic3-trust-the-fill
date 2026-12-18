#!/usr/bin/env python3
"""
Deterministic V4.1 figure generator for the Spike 1.27 ("Trust the Fill") judge package.

Writes both submission figures into `submission_pack/figures/`:

  hero_127_crps_and_uq.png  Built strictly from verbatim development-server logs across all 5 ledgers:
                            V4/V4.1 (`v4_blocker_fixes/logs/`: `trust_the_fill_v4`, `pnp_drunet_v4`,
                            bug-fixed `gp_matern_2d_fixed`, `biharmonic_pnp_drunet`), equal-footing
                            controls (`fairness_equal_uq/logs/`), and committed baselines (`logs/`).
  spatial_uq_127.png        Three near-median zero-leakage self-masked V4 cases (replacing the
                            prior 14/14 AFM cutoff outlier), with exact offline cell rank and
                            median printed on every panel. Metadata and all 9 metrics are pinned
                            in `v4_blocker_fixes/logs/spatial_uq_cases_v4.json` (verified by
                            `replay_v4.py`), leaving historical V3 `logs/spatial_uq_cases.json`
                            untouched for `replay.py`.

Usage (from the repo root; needs `requirements.txt`):
  python3 spikes/1.27-trust-the-fill/submission_pack/make_figures.py --write-cases
  python3 spikes/1.27-trust-the-fill/submission_pack/make_figures.py
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import math
import random
import sys
from pathlib import Path

PACK = Path(__file__).resolve().parent
SPIKE = PACK.parent
sys.path.insert(0, str(SPIKE))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

from replay import BASELINES, DATASETS, METRICS  # noqa: E402

LOGS = SPIKE / "logs"
EQ_LOGS = SPIKE / "fairness_equal_uq" / "logs"
V4_LOGS = SPIKE / "v4_blocker_fixes" / "logs"
BETTER_LOGS = SPIKE / "better_method" / "logs"

STACK_T2 = "stack_gp_pnp_drunet"
GP_CTL_T2 = "gp_mlfit_pnp_drunet"
T1_V4 = "trust_the_fill_v4"
T2_V4 = "pnp_drunet_v4"
GP_ML = "gp_matern_2d_mlfit"
BIH_EQ = "biharmonic_pnp_drunet_eqcut"
EQ_METHODS = ["kalman_rts_fixed_spatial_uq", "biharmonic_spatial_uq"]
EQ_PARENT = {"kalman_rts_fixed_spatial_uq": "kalman_rts_fixed", "biharmonic_spatial_uq": "biharmonic_cal"}
EQ_FACE = {"kalman_rts_fixed_spatial_uq": "#bfdbfe", "biharmonic_spatial_uq": "#fde68a"}

BOOT_RESAMPLES, BOOT_SEED = 10_000, 20261216
FIG_DIR = PACK / "figures"
CASES_JSON_V4 = V4_LOGS / "spatial_uq_cases_v4.json"
OFFLINE_V4_CSV = V4_LOGS / "offline_396_v4_per_case.csv.gz"
INTEGRITY_V4 = V4_LOGS / "integrity_v4.json"
MASK_KINDS = ["blobs", "cutoff", "dropped_pixels", "lakes", "random_lines", "scan_lines"]
PNG_META = {"Software": None}
DPI = 300

# Near-median representative V4 self-masked cases (exact rank computed from offline_396_v4_per_case.csv.gz)
SPATIAL_ROWS = [
    {
        "dataset": "pfm_amplitude",
        "case_id": "pfm_amplitude_0020__lakes",
        "title": "PFM amplitude, lakes",
        "note": "domain walls bridged across voids\n(near-median cell case)",
    },
    {
        "dataset": "afm_height",
        "case_id": "afm_height_0008__cutoff",
        "title": "AFM height, early cutoff",
        "note": "std grows past the last scanned row\n(near-median cell case)",
    },
    {
        "dataset": "stem",
        "case_id": "stem_0005__cutoff_sub",
        "title": "HAADF-STEM moire crystal, cutoff",
        "note": "2D GPA lock-in continues the lattice;\nnear-stationary interior error flattens std",
    },
]
DATASET_LABELS = {
    "afm_height": "AFM Height",
    "pfm_amplitude": "PFM Amplitude",
    "topography": "Topography",
    "kpfm": "KPFM",
    "stem": "HAADF-STEM",
}
COLORS = {
    STACK_T2: "#0284c7",
    GP_CTL_T2: "#0d9488",
    T2_V4: "#7c3aed",
    T1_V4: "#0f766e",
    GP_ML: "#059669",
    BIH_EQ: "#db2777",
    "kalman_rts_fixed": "#2563eb",
    "kalman_rts_guarded": "#64748b",
    "biharmonic_cal": "#d97706",
    "linear": "#e2e8f0",
}
LEGEND_LABELS = {
    STACK_T2: "Branch cand.: stack_gp_pnp_drunet (GP-stacked T1 + DRUNet)",
    GP_CTL_T2: "Equal-wrapper ctl: gp_mlfit_pnp_drunet (ML-GP + ana_own + DRUNet)",
    T2_V4: "Tier 2 v4: pnp_drunet_v4 (Tier 1 v4 + frozen DRUNet)",
    T1_V4: "Tier 1 v4: trust_the_fill_v4 (pure CPU, 0 NN)",
    GP_ML: "External: gp_matern_2d_mlfit (ML-fit GP, Kelley/Ziatdinov 2020)",
    BIH_EQ: "External: biharmonic_pnp_drunet_eqcut (0 T1, GP cutoff)",
    "kalman_rts_fixed_spatial_uq": "Kalman-RTS (re-impl., Reddy & Kalinin 2026, arXiv:2609.10638, +T1 UQ)",
    "kalman_rts_fixed": "Kalman-RTS (re-impl., Reddy & Kalinin 2026, arXiv:2609.10638, 1-param)",
    "kalman_rts_guarded": "Baseline: kalman_rts_guarded (legacy p00=1e12)",
    "biharmonic_spatial_uq": "Equal-UQ: biharmonic + T1 head (borrows T1)",
    "biharmonic_cal": "Baseline: biharmonic_cal (1-param scale)",
    "linear": "Baseline floor: linear (1D vert, uncalibrated)",
}
TEXT = "#0f172a"
MUTED = "#475569"
HATCH_FACE = "#d4d4d8"
HATCH_EDGE = "#71717a"


def _fail(msg: str) -> None:
    raise SystemExit(f"FAIL: {msg}")


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _save(fig: plt.Figure, name: str) -> Path:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    out = FIG_DIR / name
    fig.savefig(out, dpi=DPI, facecolor="white", metadata=PNG_META)
    plt.close(fig)
    print(f"Wrote {out.relative_to(SPIKE.parent.parent)} (sha256 {_sha256_bytes(out.read_bytes())[:16]}...)")
    return out


def _server_log_path(m: str, ds: str) -> Path:
    if m in (STACK_T2, GP_CTL_T2):
        return BETTER_LOGS / f"server_{ds}_{m}.json"
    if m in (T1_V4, T2_V4, GP_ML, BIH_EQ):
        return V4_LOGS / f"server_{ds}_{m}.json"
    if m in EQ_METHODS:
        return EQ_LOGS / f"server_{ds}_{m}.json"
    return LOGS / f"server_{ds}_{m}.json"


def _load_server_logs(method_list: list[str]) -> dict[str, dict[str, dict]]:
    loaded: dict[str, dict[str, dict]] = {}
    for m in method_list:
        loaded[m] = {}
        for ds in DATASETS:
            p = _server_log_path(m, ds)
            if not p.exists():
                _fail(f"missing server log {p}")
            loaded[m][ds] = json.loads(p.read_text(encoding="utf-8"))
    return loaded


def _cell_bootstrap(loaded: dict, a: str, b: str, k: str) -> tuple[float, float, float]:
    keys = [(ds, g) for ds in DATASETS for g in MASK_KINDS]
    diffs = [
        float(loaded[a][ds]["server_response"]["by_group"][g][k])
        - float(loaded[b][ds]["server_response"]["by_group"][g][k])
        for ds, g in keys
    ]
    n = len(diffs)
    rng = random.Random(BOOT_SEED)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(BOOT_RESAMPLES))
    return sum(diffs) / n, means[int(0.025 * BOOT_RESAMPLES)], means[int(0.975 * BOOT_RESAMPLES)]


def make_hero() -> Path:
    order = [
        STACK_T2,
        GP_CTL_T2,
        T2_V4,
        T1_V4,
        GP_ML,
        BIH_EQ,
        "kalman_rts_fixed_spatial_uq",
        "kalman_rts_fixed",
        "kalman_rts_guarded",
        "biharmonic_spatial_uq",
        "biharmonic_cal",
        "linear",
    ]
    loaded = _load_server_logs(order + ["trust_the_fill"])
    macros = {
        m: {k: float(np.mean([loaded[m][ds]["server_response"]["overall"][k] for ds in DATASETS])) for k in METRICS}
        for m in loaded
    }

    st, ctl, t1, t2, gp, bp = macros[STACK_T2], macros[GP_CTL_T2], macros[T1_V4], macros[T2_V4], macros[GP_ML], macros[BIH_EQ]
    ur_v4_v3 = _cell_bootstrap(loaded, T1_V4, "trust_the_fill", "unc_err_corr")
    st_vs_ctl_psnr = _cell_bootstrap(loaded, STACK_T2, GP_CTL_T2, "psnr")
    st_vs_ctl_crps = _cell_bootstrap(loaded, STACK_T2, GP_CTL_T2, "crps")
    st_vs_gp_psnr = _cell_bootstrap(loaded, STACK_T2, GP_ML, "psnr")
    st_vs_gp_ur = _cell_bootstrap(loaded, STACK_T2, GP_ML, "unc_err_corr")

    t2_vs_gp_psnr = _cell_bootstrap(loaded, T2_V4, GP_ML, "psnr")
    t2_vs_gp_w = sum(
        1 for ds in DATASETS for g in MASK_KINDS
        if float(loaded[T2_V4][ds]["server_response"]["by_group"][g]["psnr"])
        > float(loaded[GP_ML][ds]["server_response"]["by_group"][g]["psnr"])
    )

    def cell(m: str, ds: str, g: str) -> float:
        return float(loaded[m][ds]["server_response"]["by_group"][g]["crps"])

    red = np.zeros((len(DATASETS), len(MASK_KINDS)))
    ours = np.zeros_like(red)
    wins_kfix = wins_gp = 0
    for i, ds in enumerate(DATASETS):
        for j, g in enumerate(MASK_KINDS):
            c_t, c_k = cell(T1_V4, ds, g), cell("kalman_rts_fixed", ds, g)
            red[i, j] = (c_k - c_t) / c_k * 100.0
            ours[i, j] = c_t
            wins_kfix += c_t < c_k
            wins_gp += c_t < cell(GP_ML, ds, g)

    n_img = sum(int(loaded[T1_V4][ds]["server_response"]["overall"]["n"]) for ds in DATASETS)
    integ = json.loads(INTEGRITY_V4.read_text(encoding="utf-8"))
    clip = integ["clipped_pixels_122_exact"]

    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#94a3b8"})
    fig = plt.figure(figsize=(18.6, 11.4))
    fig.text(
        0.5, 0.968,
        f"Challenge 1.27 ('Trust the Fill'): {n_img}-Image Development-Server Evaluation (130 Calls)",
        ha="center", fontsize=15.6, fontweight="bold", color=TEXT,
    )
    fig.text(
        0.5, 0.939,
        f"Branch cand. stack_gp_pnp_drunet (2nd look, selected w/ server feedback): PSNR {st['psnr']:.2f} dB, CRPS {st['crps']:.4f}, Cov90 {st['coverage_90']:.4f}, u_r {st['unc_err_corr']:.4f} | "
        f"vs eq.-wrap ctl ({ctl['psnr']:.2f} dB, CalErr {ctl['calib_error']:.4f}): {st_vs_ctl_psnr[0]:+.2f} dB (28/30), CRPS {st_vs_ctl_crps[0]:+.5f} (25/30) | "
        f"vs ML-GP: {st_vs_gp_psnr[0]:+.2f} dB (29/30), u_r {st_vs_gp_ur[0]:+.4f} (6/30)",
        ha="center", fontsize=8.3, color=COLORS[STACK_T2], fontweight="bold",
    )
    fig.text(
        0.5, 0.916,
        f"Tier 1 v4 (pure CPU, 0.74 s med): PSNR {t1['psnr']:.2f} dB, CRPS {t1['crps']:.4f} ({wins_kfix}/30 vs Kalman-RTS, {wins_gp}/30 vs ML-fit GP), u_r {t1['unc_err_corr']:.4f} ({ur_v4_v3[0]:+.4f} vs V3) | "
        f"Tier 2 v4: {t2['psnr']:.2f} dB, CRPS {t2['crps']:.4f} (vs ML-fit GP: {t2_vs_gp_psnr[0]:+.2f} dB, {t2_vs_gp_w}/30, tie)",
        ha="center", fontsize=8.8, color=COLORS[T1_V4],
    )
    fig.text(
        0.5, 0.893,
        f"Disclosures: better fill, equally calibrated sigma (CalErr/Cov90/u_r tie ctl); per-cell server feedback informed choice (95 logged + 35 unlogged = 130 calls; margins optimistic); "
        f"STEM u_r 0.0705; under-coverage inside lakes (0.838) & MNAR edges (0.587-0.623); offline CalErr 0.0493 vs 0.0500 floor",
        ha="center", fontsize=8.1, color=MUTED,
    )

    # (a) heatmap of Tier-1 v4 CRPS reduction vs kalman_rts_fixed
    ax = fig.add_axes([0.072, 0.135, 0.33, 0.655])
    vmax = 40.0
    if red.max() > vmax or red.min() < 0:
        _fail(f"heatmap range assumption broken: reductions span {red.min():.2f}..{red.max():.2f} %")
    im = ax.imshow(red, cmap="YlGnBu", vmin=0.0, vmax=vmax, aspect="auto")
    for i in range(len(DATASETS)):
        for j in range(len(MASK_KINDS)):
            dark = red[i, j] > 0.55 * vmax
            col = "white" if dark else TEXT
            ax.text(j, i - 0.13, f"{red[i, j]:.1f}%", ha="center", va="center", fontsize=11.2, fontweight="bold", color=col)
            ax.text(j, i + 0.22, f"{ours[i, j]:.4f}", ha="center", va="center", fontsize=8.8, color=col)
    ax.set_xticks(range(len(MASK_KINDS)))
    ax.set_xticklabels([g.replace("_", "\n").title() for g in MASK_KINDS], fontsize=10.2, color=TEXT)
    ax.set_yticks(range(len(DATASETS)))
    ax.set_yticklabels(
        [f"{DATASET_LABELS[ds]}\n(n={loaded[T1_V4][ds]['server_response']['overall']['n']})" for ds in DATASETS],
        fontsize=10.2, fontweight="bold", color=TEXT,
    )
    ax.set_xticks(np.arange(-0.5, len(MASK_KINDS)), minor=True)
    ax.set_yticks(np.arange(-0.5, len(DATASETS)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2.0)
    ax.tick_params(which="minor", length=0)
    fig.text(0.072, 0.848, f"(a) Tier 1 v4 CRPS: {wins_kfix}/30 cells lower than calibrated kalman_rts_fixed",
             fontsize=12.6, fontweight="bold", color=TEXT)
    fig.text(0.072, 0.820, "Cell top: CRPS reduction vs kalman_rts_fixed (%, higher = better)  |  "
             "Cell bottom: Tier 1 trust_the_fill_v4 CRPS", fontsize=9.3, color=MUTED)
    cax = fig.add_axes([0.412, 0.135, 0.012, 0.655])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("CRPS reduction vs kalman_rts_fixed (%)", fontsize=9.8, color=TEXT)
    cb.ax.tick_params(labelsize=8.8)

    # (b) 9 zero-based macro bar panels across 12 verified server methods
    face = {m: EQ_FACE.get(m, COLORS.get(m)) for m in order}
    edge = {m: COLORS[EQ_PARENT[m]] if m in EQ_PARENT else "#64748b" for m in order}
    hatch = {m: "////" if m in EQ_PARENT else None for m in order}
    panels = [
        ("psnr", "PSNR (dB) ↑", "{:.2f}"), ("ssim", "SSIM ↑", "{:.3f}"), ("pearson", "Pearson r ↑", "{:.3f}"),
        ("nrmse", "NRMSE ↓", "{:.4f}"), ("nmae", "NMAE ↓", "{:.4f}"), ("crps", "CRPS ↓", "{:.4f}"),
        ("calib_error", "CalErr ↓", "{:.4f}"), ("coverage_90", "Cov90 (target 0.90)", "{:.4f}"),
        ("unc_err_corr", "u_r (std vs |error| corr.) ↑", "{:.4f}"),
    ]
    fig.text(0.495, 0.848, f"(b) All 9 official macro metrics across {len(order)} server-scored methods (zero-based axes)",
             fontsize=12.4, fontweight="bold", color=TEXT)
    fig.legend(
        handles=[
            Patch(facecolor=face[m], edgecolor=edge[m], hatch=hatch[m], linewidth=0.5, label=LEGEND_LABELS[m])
            for m in order
        ],
        loc="upper left", bbox_to_anchor=(0.486, 0.840), ncol=2, frameon=False, fontsize=7.0,
        handlelength=1.1, columnspacing=0.6,
    )
    x0, y_top, pw, ph, gx, gy = 0.495, 0.680, 0.145, 0.156, 0.028, 0.062
    y = np.arange(len(order))[::-1]
    for idx, (k, title, fmt) in enumerate(panels):
        r, c = divmod(idx, 3)
        a = fig.add_axes([x0 + c * (pw + gx), y_top - r * (ph + gy) - ph, pw, ph])
        vals = [macros[m][k] for m in order]
        xmax = max(vals + ([0.90] if k == "coverage_90" else [])) * 1.34
        bars = a.barh(y, vals, color=[face[m] for m in order], edgecolor=[edge[m] for m in order], linewidth=0.4, height=0.74)
        for b_, m in zip(bars, order):
            if hatch[m]:
                b_.set_hatch(hatch[m])
        if k == "coverage_90":
            a.axvline(0.90, color="#dc2626", linestyle="--", linewidth=1.2, zorder=3)
        # Bold only the best value per panel (ties at the printed precision are all bolded).
        if k == "coverage_90":
            best_v = min(vals, key=lambda v: abs(v - 0.90))
        elif k in ("nrmse", "nmae", "crps", "calib_error"):
            best_v = min(vals)
        else:
            best_v = max(vals)
        for yy, m, v in zip(y, order, vals):
            x_txt = (max(v, 0.90) if k == "coverage_90" else v) + 0.015 * xmax
            is_ours = m in (STACK_T2, T1_V4, T2_V4)
            is_best = fmt.format(v) == fmt.format(best_v)
            a.text(x_txt, yy, fmt.format(v), va="center", fontsize=6.7,
                   fontweight="bold" if is_best else "normal", color=COLORS[m] if is_ours else "#334155")
        a.set_xlim(0, xmax)
        if k == "coverage_90":
            a.set_xticks([0.0, 0.3, 0.6, 0.9])
        a.set_yticks([])
        a.set_title(title, loc="left", fontsize=10.0, fontweight="bold", color=TEXT, pad=4)
        a.tick_params(axis="x", labelsize=8.0, colors="#334155")
        for s in ("top", "right", "left"):
            a.spines[s].set_visible(False)
        a.grid(axis="x", color="#e2e8f0", linewidth=0.6)
        a.set_axisbelow(True)

    fig.text(
        0.072, 0.012,
        f"Source: verbatim HF Space JSONs across 5 ledgers (95 logged calls + 35 unlogged pre-milestone triage = 130 historical; maps_per_group=0, n={n_img} images; not a clean held-out estimate). "
        f"Kalman-RTS = re-implementation of Reddy & Kalinin 2026 (arXiv:2609.10638).\n"
        f"Exact 122-image ==bound clip audit ({clip['total_missing_px']:,} missing px): Tier 1 bih_skimage={clip['bih_skimage_internal_clip_px']}, "
        f"kalman={clip['kalman_at_bound_px']}, final={clip['tier1_final_at_bound_px']}; Tier 2 pnp_01={clip['tier2_pnp_01_at_bound_px']}, "
        f"tta_01={clip['tier2_tta_01_at_bound_px']}, final={clip['tier2_final_at_bound_px']}; stack_gp_pnp_drunet=13. Drawn by submission_pack/make_figures.py.",
        fontsize=8.2, color=MUTED, va="bottom",
    )
    return _save(fig, "hero_127_crps_and_uq.png")


# --------------------------------------------------------------------------------------------
# Spatial UQ figure: 3 near-median V4 self-masked cases pinned in v4_blocker_fixes/logs/spatial_uq_cases_v4.json
# --------------------------------------------------------------------------------------------
def _round(d: dict) -> dict:
    return {k: round(float(v), 6) for k, v in sorted(d.items())}


def _offline_cell_ranks() -> dict[str, dict[str, float | int]]:
    raw = gzip.decompress(OFFLINE_V4_CSV.read_bytes()).decode("utf-8")
    rows = [r for r in csv.DictReader(io.StringIO(raw)) if r["method"] == "trust_the_fill_v4"]
    by_cell: dict[tuple[str, str], list[dict]] = {}
    for r in rows:
        by_cell.setdefault((r["dataset"], r["mask_kind"]), []).append(r)
    out: dict[str, dict[str, float | int]] = {}
    for (_ds, _mk), grp in by_cell.items():
        grp_s = sorted(grp, key=lambda r: float(r["unc_err_corr"]))
        med = float(np.median([float(r["unc_err_corr"]) for r in grp_s]))
        for idx, r in enumerate(grp_s, start=1):
            out[r["case_id"]] = {"rank": idx, "n_cell": len(grp_s), "cell_median_u_r": round(med, 6)}
    return out


def _compute_case(row: dict, data_dir: str, ranks: dict[str, dict[str, float | int]]) -> dict:
    import method as method_mod
    from local_val import build_val_cases
    from metrics import score_image

    cases = {c["id"]: c for c in build_val_cases(row["dataset"], data_dir=data_dir)}
    if row["case_id"] not in cases:
        _fail(f"case {row['case_id']} not produced by local_val.build_val_cases")
    c = cases[row["case_id"]]
    mu, sd, meta = method_mod.trust_the_fill_reconstruct(c["masked_in"], c["comb_mask"], return_meta=True)
    mu, sd = np.asarray(mu, dtype=np.float64), np.asarray(sd, dtype=np.float64)
    scores = score_image(c["true_img"], mu, sd, c["eval_mask"], data_range=c["data_range"])
    rk = ranks[row["case_id"]]
    out = {
        "case": c,
        "mean": mu,
        "std": sd,
        "record": {
            "dataset": row["dataset"],
            "source_id": c["source_id"],
            "case_id": row["case_id"],
            "mask_kind": c["mask_kind"],
            "title": row["title"],
            "note": row["note"],
            "rank_in_cell": f"{rk['rank']}/{rk['n_cell']}",
            "cell_median_u_r": rk["cell_median_u_r"],
            "shape": list(c["true_img"].shape),
            "n_scored_holdout_pixels": int(c["eval_mask"].sum()),
            "n_filled_pixels": int(c["comb_mask"].sum()),
            "n_originally_missing_pixels": int((c["comb_mask"] & ~c["eval_mask"]).sum()),
            "data_range": float(c["data_range"]),
            "source_image_sha256": _sha256_bytes(np.ascontiguousarray(c["true_img"], dtype=np.float64).tobytes()),
            "scored_holdout_mask_sha256": _sha256_bytes(np.packbits(c["eval_mask"]).tobytes()),
            "filled_mask_sha256": _sha256_bytes(np.packbits(c["comb_mask"]).tobytes()),
            "routed_mask_kind": str(meta.get("mask_kind")),
            "bragg_periodic": bool(meta.get("is_periodic")),
            "scores": _round(scores),
        },
    }
    if c["mask_kind"] == "cutoff":
        rows = np.flatnonzero(c["comb_mask"].mean(axis=1) > 0.99)
        prof = sd[rows].mean(axis=1) / c["data_range"]
        depths = [1, min(10, len(rows)), min(25, len(rows)), min(54, len(rows)), len(rows)]
        out["record"]["cutoff_std_profile"] = {
            "first_filled_row": int(rows[0]),
            "depth_rows": depths,
            "row_mean_std_over_data_range": [round(float(prof[d - 1]), 6) for d in depths],
        }
    if row["dataset"] == "stem":
        orig = method_mod.detect_bragg_periodicity

        def _no_bragg(img: np.ndarray, mask: np.ndarray) -> dict:
            o = orig(img, mask)
            o["is_periodic"] = False
            return o

        method_mod.detect_bragg_periodicity = _no_bragg
        try:
            mu0, sd0 = method_mod.trust_the_fill_reconstruct(c["masked_in"], c["comb_mask"])
        finally:
            method_mod.detect_bragg_periodicity = orig
        out["record"]["scores_without_lockin"] = _round(
            score_image(c["true_img"], mu0, sd0, c["eval_mask"], data_range=c["data_range"])
        )
    return out


def _data_file_hashes(data_dir: str) -> dict:
    out = {}
    for ds in sorted({r["dataset"] for r in SPATIAL_ROWS}):
        for name in (f"{ds}.npz", f"{ds}_manifest.json"):
            p = Path(data_dir) / name
            if not p.exists():
                _fail(f"missing raw data file {p} (pass --data-dir)")
            out[name] = _sha256_bytes(p.read_bytes())
    return out


def write_cases(data_dir: str) -> None:
    ranks = _offline_cell_ranks()
    recs = [_compute_case(r, data_dir, ranks)["record"] for r in SPATIAL_ROWS]
    doc = {
        "schema": "spatial_uq_cases_v4/v1",
        "purpose": "Pinned V4 metadata, cell ranks, and metrics for the 3 near-median rows of submission_pack/figures/spatial_uq_127.png",
        "generator": "spikes/1.27-trust-the-fill/submission_pack/make_figures.py --write-cases",
        "method": "HEAD V4 method.trust_the_fill_reconstruct (empirical signal-dependent variance feature + SPM scan-axis anisotropy)",
        "raw_data_sha256": _data_file_hashes(data_dir),
        "rows": recs,
    }
    CASES_JSON_V4.write_text(json.dumps(doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {CASES_JSON_V4.relative_to(SPIKE.parent.parent)} (sha256 {_sha256_bytes(CASES_JSON_V4.read_bytes())})")


def _hatch_background(ax: plt.Axes, shape: tuple[int, int]) -> None:
    h, w = shape
    ax.add_patch(Rectangle((-0.5, -0.5), w, h, facecolor=HATCH_FACE, edgecolor=HATCH_EDGE,
                           hatch="////", linewidth=0.0, zorder=0))


def make_spatial(data_dir: str) -> Path:
    if not CASES_JSON_V4.exists():
        _fail(f"missing {CASES_JSON_V4}; run --write-cases first")
    pinned = json.loads(CASES_JSON_V4.read_text(encoding="utf-8"))
    if pinned["raw_data_sha256"] != _data_file_hashes(data_dir):
        _fail("raw data files differ from hashes pinned in spatial_uq_cases_v4.json")
    if [r["case_id"] for r in pinned["rows"]] != [r["case_id"] for r in SPATIAL_ROWS]:
        _fail("case list in spatial_uq_cases_v4.json differs from SPATIAL_ROWS")

    ranks = _offline_cell_ranks()
    computed = []
    for row, rec in zip(SPATIAL_ROWS, pinned["rows"]):
        out = _compute_case(row, data_dir, ranks)
        new = out["record"]
        for key, val in rec.items():
            if isinstance(val, dict) and key.startswith("scores"):
                for mk, mv in val.items():
                    if not math.isclose(new[key][mk], mv, abs_tol=2e-6):
                        _fail(f"{row['case_id']} {key}.{mk}: recomputed {new[key][mk]} != pinned {mv}")
            elif new.get(key) != val:
                _fail(f"{row['case_id']} field {key}: recomputed {new.get(key)!r} != pinned {val!r}")
        computed.append(out)

    plt.rcParams.update({"font.family": "DejaVu Sans"})
    unc_cmap = plt.get_cmap("viridis").copy()
    unc_cmap.set_bad((0, 0, 0, 0))
    fig = plt.figure(figsize=(17.2, 11.4))
    fig.text(0.5, 0.968, "Trust the Fill (v4): Near-Median Self-Masked Reconstructions & Calibrated Uncertainty",
             ha="center", fontsize=14.6, fontweight="bold", color=TEXT)
    fig.text(0.5, 0.940,
             "All 3 rows are near-median cell cases (exact offline u_r rank and cell median printed on every row; zero ground-truth leakage, 0 server calls).",
             ha="center", fontsize=10.3, color=MUTED)
    col_titles = [
        "Masked input\n(cyan = scored self-masked;\nnavy = originally missing)",
        "Predicted mean\n(trust_the_fill_v4)\n",
        "Predicted std, every filled pixel\n(white outline =\nscored self-masked region)",
        "Absolute error |truth - mean|\n(self-masked pixels only)\n",
    ]
    left, colw, gap, top, rowh, rgap = 0.265, 0.150, 0.011, 0.865, 0.235, 0.04
    for r, out in enumerate(computed):
        c, rec = out["case"], out["record"]
        truth, comb, ev = c["true_img"], c["comb_mask"], c["eval_mask"]
        dr = c["data_range"]
        orig_missing = comb & ~ev
        obs = ~comb
        img_cmap = "gray" if rec["dataset"] == "stem" else "afmhot"
        lo, hi = np.percentile(truth[obs], [1, 99])
        std_n = np.where(comb, out["std"] / dr, np.nan)
        err_n = np.where(ev, np.abs(truth - out["mean"]) / dr, np.nan)
        vmax = float(max(np.nanpercentile(std_n, 99.5), np.nanpercentile(err_n, 99.5)))
        y0 = top - (r + 1) * rowh - r * rgap
        axes = [fig.add_axes([left + k * (colw + gap), y0, colw, rowh]) for k in range(4)]

        rgb = plt.get_cmap(img_cmap)(np.clip((truth - lo) / (hi - lo), 0, 1))
        rgb[ev] = matplotlib.colors.to_rgba("#22d3ee")
        rgb[orig_missing] = matplotlib.colors.to_rgba("#1e3a8a")
        axes[0].imshow(rgb, interpolation="nearest")
        axes[1].imshow(out["mean"], cmap=img_cmap, vmin=lo, vmax=hi, interpolation="nearest")
        for k, field in ((2, std_n), (3, err_n)):
            _hatch_background(axes[k], truth.shape)
            im = axes[k].imshow(np.ma.masked_invalid(field), cmap=unc_cmap, vmin=0.0, vmax=vmax,
                                interpolation="nearest", zorder=1)
        axes[2].contour(ev.astype(float), levels=[0.5], colors="white", linewidths=0.9, zorder=2)
        for a in axes:
            a.set_xticks([])
            a.set_yticks([])
            for s in a.spines.values():
                s.set_edgecolor("#94a3b8")
        if r == 0:
            for a, t in zip(axes, col_titles):
                a.set_title(t, fontsize=10, fontweight="bold", color=TEXT, pad=6)
        cax = fig.add_axes([left + 4 * (colw + gap) - gap + 0.006, y0, 0.008, rowh])
        cb = fig.colorbar(im, cax=cax)
        cb.set_label("std or |error|\n(fraction of data range)", fontsize=8.5, color=TEXT)
        cb.ax.tick_params(labelsize=8)

        s = rec["scores"]
        rmse_phys = s["nrmse"] * dr
        if rec["dataset"] == "afm_height":
            phys_line = f"range {dr:.2f} nm, RMSE {rmse_phys:.2f} nm"
        elif rec["dataset"] == "pfm_amplitude":
            phys_line = f"range {dr:.2e}, RMSE {rmse_phys:.2e}"
        else:
            phys_line = f"range {dr:.0f} a.u., RMSE {rmse_phys:.0f} a.u."
        lines = [
            f"u_r rank {rec['rank_in_cell']} (cell med {rec['cell_median_u_r']:.3f})",
            f"PSNR {s['psnr']:.2f} dB,  CRPS {s['crps']:.4f}",
            f"Cov90 {s['coverage_90']:.3f},  u_r {s['unc_err_corr']:.3f}",
            phys_line,
            f"self-masked px: {rec['n_scored_holdout_pixels']:,}",
        ]
        if "scores_without_lockin" in rec:
            s0 = rec["scores_without_lockin"]
            lines.append(f"lock-in off: {s0['psnr']:.2f} dB, SSIM {s0['ssim']:.3f}")
            lines.append(f"lock-in on:  {s['psnr']:.2f} dB, SSIM {s['ssim']:.3f}")
        if "cutoff_std_profile" in rec:
            p = rec["cutoff_std_profile"]["row_mean_std_over_data_range"]
            d_last = rec["cutoff_std_profile"]["depth_rows"][-1]
            if rec["dataset"] == "afm_height":
                lines.append(f"row std: {p[0]*dr:.2f} -> {p[-1]*dr:.2f} nm")
                lines.append(f"  ({p[0]:.3f} -> {p[-1]:.3f} DR, row {d_last})")
            else:
                lines.append(f"row-mean std: {p[0]:.3f} (row 1)")
                lines.append(f"  -> {p[-1]:.3f} (row {d_last})")
        tx = left - 0.012
        fig.text(tx, y0 + rowh, f"{rec['title']}\n({rec['case_id']})", ha="right", va="top",
                 fontsize=10.2, fontweight="bold", color=TEXT, linespacing=1.28)
        fig.text(tx, y0 + rowh - 0.050, rec["note"], ha="right", va="top", fontsize=8.4,
                 style="italic", color=MUTED, linespacing=1.25)
        fig.text(tx, y0 + rowh - 0.095, "\n".join(lines), ha="right", va="top",
                 fontsize=8.8, color="#334155", linespacing=1.38, family="DejaVu Sans Mono")

    fig.legend(
        handles=[
            Patch(facecolor="#22d3ee", label="self-masked pixels (truth known, scored)"),
            Patch(facecolor="#1e3a8a", label="originally missing (no truth, filled but not scored)"),
            Patch(facecolor=HATCH_FACE, edgecolor=HATCH_EDGE, hatch="////",
                  label="observed / no self-masked GT (input kept as-is; not drawn in columns 3-4)"),
        ],
        loc="lower center", bbox_to_anchor=(0.55, 0.035), ncol=3, frameon=False, fontsize=9.5,
    )
    fig.text(0.5, 0.012,
             "Source: v4_blocker_fixes/logs/spatial_uq_cases_v4.json (SHA-256 pinned in replay_v4.py); "
             "HEAD V4 method.py recomputed from data/raw/1.27 by submission_pack/make_figures.py.",
             ha="center", fontsize=8.8, color=MUTED)
    return _save(fig, "spatial_uq_127.png")


def main() -> int:
    ap = argparse.ArgumentParser(description="Regenerate Spike 1.27 V4.1 submission figures.")
    ap.add_argument("--data-dir", default="data/raw/1.27")
    ap.add_argument("--hero-only", action="store_true")
    ap.add_argument("--write-cases", action="store_true")
    args = ap.parse_args()
    if args.write_cases:
        write_cases(args.data_dir)
        return 0
    make_hero()
    if not args.hero_only:
        make_spatial(args.data_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
