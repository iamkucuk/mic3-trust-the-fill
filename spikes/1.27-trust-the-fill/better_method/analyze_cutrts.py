#!/usr/bin/env python3
"""Pure-stdlib bootstrap evaluator for side study `cutrts` (PREREG_CUTRTS.md).

Computes K0-K4 pass/fail verdicts, 95% clustered bootstrap CIs (B=10,000, seed=20261217),
and equal-footing comparisons (including the optional control-with-cutoff-choice arm)
strictly from raw per-case CSV/CSV.GZ logs.
"""
from __future__ import annotations

import csv
import gzip
import io
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
LOGS = HERE / "logs"

DATASETS = ("afm_height", "kpfm", "pfm_amplitude", "stem", "topography")
METRICS = ("psnr", "ssim", "nrmse", "nmae", "pearson", "crps", "calib_error", "coverage_90", "unc_err_corr")
LOWER_BETTER = {"nrmse", "nmae", "crps", "calib_error"}
MAR_REGIMES = ("tilted_dropouts_35", "elliptical_voids", "cutoff_22")
NONCUT_MAR = ("tilted_dropouts_35", "elliptical_voids")
ALL_ARMS = (
    "stack_gp_pnp_drunet",
    "gp_mlfit_pnp_drunet",
    "kalman_rts_fixed",
    "kalman_noB_uq",
    "trust_the_fill_v4",
    "stack_gp_pnp_drunet_cutrts",
    "gp_mlfit_pnp_drunet_cutrts",
)
FALLBACK_COLS = (
    "norm_std_zero",
    "norm_iqr_zero",
    "norm_zero_var",
    "slsqp_fail_fallback",
    "slsqp_sum_zero",
    "dir_noise_both_none",
    "dir_noise_one_none",
    "gp_chol_fail",
)
BOOT_B = 10_000
BOOT_SEED = 20261217


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def load_csv_gz(path: Path) -> list[dict[str, str]]:
    raw = gzip.decompress(path.read_bytes()).decode("utf-8")
    return list(csv.DictReader(io.StringIO(raw)))


def load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def paired_scan_boot(
    rows_a: list[dict[str, str]],
    rows_b: list[dict[str, str]],
    metric: str,
    regimes: tuple[str, ...],
    scan_filter: set[str] | None = None,
) -> dict[str, Any]:
    """Exact 34-scan clustered paired bootstrap matching `analyze_127b.py` (B=10,000, seed=20261217)."""
    by_a: dict[str, list[float]] = defaultdict(list)
    by_b: dict[str, list[float]] = defaultdict(list)
    case_a: dict[str, float] = {}
    case_b: dict[str, float] = {}
    for r in rows_a:
        if r["regime"] in regimes and (scan_filter is None or r["scan_id"] in scan_filter):
            v = float(r[metric])
            by_a[r["scan_id"]].append(v)
            case_a[r["case_id"]] = v
    for r in rows_b:
        if r["regime"] in regimes and (scan_filter is None or r["scan_id"] in scan_filter):
            v = float(r[metric])
            by_b[r["scan_id"]].append(v)
            case_b[r["case_id"]] = v
    scans = sorted(by_a.keys())
    if scans != sorted(by_b.keys()) or not scans:
        raise RuntimeError(f"Scan mismatch for {metric}")
    cases = sorted(case_a.keys())
    if cases != sorted(case_b.keys()):
        raise RuntimeError(f"Case mismatch for {metric}")

    if metric == "coverage_90":
        sa = [abs(_mean(by_a[s]) - 0.90) for s in scans]
        sb = [abs(_mean(by_b[s]) - 0.90) for s in scans]
        diffs = [a - b for a, b in zip(sa, sb)]
        raw_a = _mean([_mean(by_a[s]) for s in scans])
        raw_b = _mean([_mean(by_b[s]) for s in scans])
        scan_w = sum(1 for a, b in zip(sa, sb) if a < b)
        scan_l = sum(1 for a, b in zip(sa, sb) if a > b)
        case_w = sum(1 for c in cases if abs(case_a[c] - 0.90) < abs(case_b[c] - 0.90))
        case_l = sum(1 for c in cases if abs(case_a[c] - 0.90) > abs(case_b[c] - 0.90))
        lower_is_better = True
    else:
        sa = [_mean(by_a[s]) for s in scans]
        sb = [_mean(by_b[s]) for s in scans]
        diffs = [a - b for a, b in zip(sa, sb)]
        raw_a = _mean(sa)
        raw_b = _mean(sb)
        lower_is_better = metric in LOWER_BETTER
        if lower_is_better:
            scan_w = sum(1 for a, b in zip(sa, sb) if a < b)
            scan_l = sum(1 for a, b in zip(sa, sb) if a > b)
            case_w = sum(1 for c in cases if case_a[c] < case_b[c])
            case_l = sum(1 for c in cases if case_a[c] > case_b[c])
        else:
            scan_w = sum(1 for a, b in zip(sa, sb) if a > b)
            scan_l = sum(1 for a, b in zip(sa, sb) if a < b)
            case_w = sum(1 for c in cases if case_a[c] > case_b[c])
            case_l = sum(1 for c in cases if case_a[c] < case_b[c])

    n = len(diffs)
    rng = random.Random(BOOT_SEED)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(BOOT_B))
    lo, hi = boots[int(0.025 * BOOT_B)], boots[int(0.975 * BOOT_B)]
    if lower_is_better:
        verdict = "WIN" if hi < 0.0 else ("LOSS" if lo > 0.0 else "TIE")
    else:
        verdict = "WIN" if lo > 0.0 else ("LOSS" if hi < 0.0 else "TIE")
    return {
        "raw_a": raw_a, "raw_b": raw_b, "diff": _mean(diffs), "lo": lo, "hi": hi,
        "verdict": verdict,
        "scan_w": scan_w, "scan_t": n - scan_w - scan_l, "scan_l": scan_l, "n_scans": n,
        "case_w": case_w, "case_t": len(cases) - case_w - case_l, "case_l": case_l, "n_cases": len(cases),
    }


def offline_cutoff_boot(
    rows_a: list[dict[str, str]],
    rows_b: list[dict[str, str]],
    metric: str,
) -> dict[str, Any]:
    """Stratified 81-source clustered bootstrap over the 5 cutoff modality cells (B=10,000, seed=20261217)."""
    by_ds_a: dict[str, dict[str, float]] = defaultdict(dict)
    by_ds_b: dict[str, dict[str, float]] = defaultdict(dict)
    for r in rows_a:
        by_ds_a[r["dataset"]][r["source_id"]] = float(r[metric])
    for r in rows_b:
        by_ds_b[r["dataset"]][r["source_id"]] = float(r[metric])

    cell_a: dict[str, float] = {}
    cell_b: dict[str, float] = {}
    cell_diff: dict[str, float] = {}
    strata_a: list[list[float]] = []
    strata_b: list[list[float]] = []
    n_sources = 0
    for ds in DATASETS:
        sids = sorted(by_ds_a[ds].keys())
        if sids != sorted(by_ds_b[ds].keys()) or not sids:
            raise RuntimeError(f"Offline cutoff source mismatch on {ds}")
        n_sources += len(sids)
        va = [by_ds_a[ds][s] for s in sids]
        vb = [by_ds_b[ds][s] for s in sids]
        strata_a.append(va)
        strata_b.append(vb)
        cell_a[ds] = _mean(va)
        cell_b[ds] = _mean(vb)
        cell_diff[ds] = cell_a[ds] - cell_b[ds]

    macro_a = _mean([cell_a[ds] for ds in DATASETS])
    macro_b = _mean([cell_b[ds] for ds in DATASETS])
    macro_diff = macro_a - macro_b
    rel_pct = 100.0 * (macro_a - macro_b) / macro_b if macro_b != 0.0 else float("nan")

    rng = random.Random(BOOT_SEED)
    boot_diffs: list[float] = []
    boot_rel: list[float] = []
    for _ in range(BOOT_B):
        ma_sum = 0.0
        mb_sum = 0.0
        for va, vb in zip(strata_a, strata_b):
            m = len(va)
            sa = 0.0
            sb = 0.0
            for _j in range(m):
                idx = rng.randrange(m)
                sa += va[idx]
                sb += vb[idx]
            ma_sum += sa / m
            mb_sum += sb / m
        ma = ma_sum / len(DATASETS)
        mb = mb_sum / len(DATASETS)
        boot_diffs.append(ma - mb)
        boot_rel.append(100.0 * (ma - mb) / mb if mb != 0.0 else float("nan"))
    boot_diffs.sort()
    boot_rel.sort()
    return {
        "n_sources": n_sources,
        "macro_a": macro_a,
        "macro_b": macro_b,
        "macro_diff": macro_diff,
        "lo": boot_diffs[int(0.025 * BOOT_B)],
        "hi": boot_diffs[int(0.975 * BOOT_B)],
        "rel_pct": rel_pct,
        "rel_lo": boot_rel[int(0.025 * BOOT_B)],
        "rel_hi": boot_rel[int(0.975 * BOOT_B)],
        "cell_a": cell_a,
        "cell_b": cell_b,
        "cell_diff": cell_diff,
    }


def evaluate_all(logs_dir: Path = LOGS) -> dict[str, Any]:
    k0_path = logs_dir / "cutrts_k0_identity.csv"
    off_path = logs_dir / "cutrts_offline_cutoff_per_case.csv.gz"
    ood_path = logs_dir / "cutrts_ood_mar_per_case.csv.gz"

    k0_rows = load_csv(k0_path)
    off_rows = load_csv_gz(off_path)
    ood_rows = load_csv_gz(ood_path)

    # ---- K0 ----
    k0_off = [r for r in k0_rows if r["source_set"] == "offline_396_noncut"]
    k0_ood = [r for r in k0_rows if r["source_set"] == "ood_34_mar"]
    k0_max = {
        k: max(float(r[k]) for r in k0_rows)
        for k in ("stack_max_abs_dmu", "stack_max_abs_dsd", "ctl_max_abs_dmu", "ctl_max_abs_dsd", "t1_untouched_dmu", "t1_untouched_dsd")
    }
    k0_pass = (
        len(k0_off) == 30
        and len(k0_ood) >= 10
        and all(v == 0.0 for v in k0_max.values())
    )

    # ---- K1 ----
    off_by_arm: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in off_rows:
        off_by_arm[r["arm"]].append(r)
    k1_psnr = offline_cutoff_boot(off_by_arm["stack_gp_pnp_drunet_cutrts"], off_by_arm["stack_gp_pnp_drunet"], "psnr")
    k1_crps = offline_cutoff_boot(off_by_arm["stack_gp_pnp_drunet_cutrts"], off_by_arm["stack_gp_pnp_drunet"], "crps")
    k1_cal = offline_cutoff_boot(off_by_arm["stack_gp_pnp_drunet_cutrts"], off_by_arm["stack_gp_pnp_drunet"], "calib_error")
    k1_cov = offline_cutoff_boot(off_by_arm["stack_gp_pnp_drunet_cutrts"], off_by_arm["stack_gp_pnp_drunet"], "coverage_90")
    k1_ur = offline_cutoff_boot(off_by_arm["stack_gp_pnp_drunet_cutrts"], off_by_arm["stack_gp_pnp_drunet"], "unc_err_corr")
    min_cell_psnr_diff = min(k1_psnr["cell_diff"].values())
    k1_pass = (
        k1_psnr["macro_diff"] >= -0.05
        and min_cell_psnr_diff >= -0.20
        and k1_crps["rel_pct"] <= 1.0
    )

    # Control cutoff-choice on offline cutoff
    k1_ctl_psnr = offline_cutoff_boot(off_by_arm["gp_mlfit_pnp_drunet_cutrts"], off_by_arm["gp_mlfit_pnp_drunet"], "psnr")
    k1_ctl_crps = offline_cutoff_boot(off_by_arm["gp_mlfit_pnp_drunet_cutrts"], off_by_arm["gp_mlfit_pnp_drunet"], "crps")

    # ---- K2 & K3 ----
    ood_by_arm: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in ood_rows:
        ood_by_arm[r["method"]].append(r)

    k2_frz = paired_scan_boot(ood_by_arm["stack_gp_pnp_drunet"], ood_by_arm["kalman_rts_fixed"], "crps", MAR_REGIMES)
    k2_var = paired_scan_boot(ood_by_arm["stack_gp_pnp_drunet_cutrts"], ood_by_arm["kalman_rts_fixed"], "crps", MAR_REGIMES)
    k2_pass = (k2_var["diff"] < k2_frz["diff"]) and (k2_var["lo"] <= 0.0)

    k3_metrics = {
        m: paired_scan_boot(ood_by_arm["stack_gp_pnp_drunet_cutrts"], ood_by_arm["gp_mlfit_pnp_drunet"], m, MAR_REGIMES)
        for m in METRICS
    }
    k3_losses = [m for m, d in k3_metrics.items() if d["verdict"] == "LOSS"]
    k3_pass = len(k3_losses) == 0

    # ---- K4 ----
    fb_off_by_arm: dict[str, dict[str, int]] = {a: {c: 0 for c in FALLBACK_COLS} for a in ALL_ARMS}
    for r in off_rows:
        for c in FALLBACK_COLS:
            fb_off_by_arm[r["arm"]][c] += int(r[c])
    fb_ood_by_arm: dict[str, dict[str, int]] = {a: {c: 0 for c in FALLBACK_COLS} for a in ALL_ARMS}
    for r in ood_rows:
        for c in FALLBACK_COLS:
            fb_ood_by_arm[r["method"]][c] += int(r[c])
    var_fb_total = sum(fb_off_by_arm["stack_gp_pnp_drunet_cutrts"].values()) + sum(fb_ood_by_arm["stack_gp_pnp_drunet_cutrts"].values())
    all_fb_total = sum(sum(d.values()) for d in fb_off_by_arm.values()) + sum(sum(d.values()) for d in fb_ood_by_arm.values())
    max_org_diff = max(float(r["org_vs_loc_maxdiff"]) for r in ood_rows)
    k4_pass = (
        len(off_rows) == 81 * len(ALL_ARMS)
        and len(ood_rows) == 102 * len(ALL_ARMS)
        and var_fb_total == 0
        and max_org_diff <= 1e-11
    )

    overall = "KEEP" if (k0_pass and k1_pass and k2_pass and k3_pass and k4_pass) else "DROP"

    # ---- Print detailed report ----
    print(f"=== CUTRTS PRE-REGISTERED EVALUATION (ALL NUMBERS: DEVELOPMENT) ===")
    print(f"Raw logs: {k0_path.name}, {off_path.name}, {ood_path.name}")
    min_ts = min(r["timestamp_utc"] for r in (k0_rows + off_rows + ood_rows))
    max_ts = max(r["timestamp_utc"] for r in (k0_rows + off_rows + ood_rows))
    print(f"Per-case UTC timestamp range: {min_ts} .. {max_ts}")
    print(f"Max |challenge scoring.py - local metrics.py| diff (OOD MAR): {max_org_diff:.3e}\n")

    print(f"--- K0 Identity ({'PASS' if k0_pass else 'FAIL'}) ---")
    print(f"  offline_396_noncut={len(k0_off)} cases, ood_34_mar_noncut={len(k0_ood)} cases")
    for k, v in k0_max.items():
        print(f"  max {k:20s} = {v:.3e}")

    print(f"\n--- K1 Offline 396 Cutoff Cells (5 cells, {k1_psnr['n_sources']} cases/sources) ({'PASS' if k1_pass else 'FAIL'}) ---")
    print(f"  stack_cutrts - stack_frozen macro PSNR: {k1_psnr['macro_diff']:+.5f} dB [{k1_psnr['lo']:+.5f}, {k1_psnr['hi']:+.5f}] (A={k1_psnr['macro_a']:.5f}, B={k1_psnr['macro_b']:.5f}; bar >= -0.05)")
    print(f"  stack_cutrts - stack_frozen macro CRPS: {k1_crps['macro_diff']:+.6f} [{k1_crps['lo']:+.6f}, {k1_crps['hi']:+.6f}] ({k1_crps['rel_pct']:+.3f}% [{k1_crps['rel_lo']:+.3f}%, {k1_crps['rel_hi']:+.3f}%]; bar <= +1.0%)")
    print(f"  Per-cell PSNR (var - frz, min={min_cell_psnr_diff:+.5f}, bar >= -0.20):")
    for ds in DATASETS:
        print(f"    {ds:14s}: A={k1_psnr['cell_a'][ds]:.4f} B={k1_psnr['cell_b'][ds]:.4f} diff={k1_psnr['cell_diff'][ds]:+.4f} dB | CRPS A={k1_crps['cell_a'][ds]:.5f} B={k1_crps['cell_b'][ds]:.5f}")
    print(f"  ctl_cutrts - ctl_frozen macro PSNR: {k1_ctl_psnr['macro_diff']:+.5f} dB [{k1_ctl_psnr['lo']:+.5f}, {k1_ctl_psnr['hi']:+.5f}] | CRPS {k1_ctl_crps['rel_pct']:+.3f}% [{k1_ctl_crps['rel_lo']:+.3f}%, {k1_ctl_crps['rel_hi']:+.3f}%]")

    print(f"\n--- 34-Scan MAR Means (102 cases, equal weight per scan, same CPU run) ---")
    print(f"{'Arm':28s} {'PSNR':>8s} {'SSIM':>7s} {'NRMSE':>7s} {'NMAE':>7s} {'Pear':>7s} {'CRPS':>8s} {'CalEr':>7s} {'Cov90':>7s} {'u_r':>7s}")
    for arm in ALL_ARMS:
        sub = ood_by_arm[arm]
        scans = sorted({r["scan_id"] for r in sub})
        vals = {k: _mean([_mean([float(r[k]) for r in sub if r["scan_id"] == s]) for s in scans]) for k in METRICS}
        print(
            f"{arm:28s} {vals['psnr']:8.4f} {vals['ssim']:7.4f} {vals['nrmse']:7.4f} {vals['nmae']:7.4f} "
            f"{vals['pearson']:7.4f} {vals['crps']:8.5f} {vals['calib_error']:7.4f} {vals['coverage_90']:7.4f} {vals['unc_err_corr']:7.4f}"
        )

    print(f"\n--- 34-Scan cutoff_22 Means (34 cases) ---")
    print(f"{'Arm':28s} {'PSNR':>8s} {'CRPS':>8s} {'CalEr':>7s} {'Cov90':>7s} {'u_r':>7s}")
    for arm in ALL_ARMS:
        sub = [r for r in ood_by_arm[arm] if r["regime"] == "cutoff_22"]
        vals = {k: _mean([float(r[k]) for r in sub]) for k in ("psnr", "crps", "calib_error", "coverage_90", "unc_err_corr")}
        print(f"{arm:28s} {vals['psnr']:8.4f} {vals['crps']:8.5f} {vals['calib_error']:7.4f} {vals['coverage_90']:7.4f} {vals['unc_err_corr']:7.4f}")

    print(f"\n--- K2 Kalman-RTS Gap: MAR CRPS vs kalman_rts_fixed ({'PASS' if k2_pass else 'FAIL'}) ---")
    print(f"  frozen  - kalman_rts_fixed CRPS: {k2_frz['diff']:+.5f} [{k2_frz['lo']:+.5f}, {k2_frz['hi']:+.5f}] {k2_frz['verdict']} (scans {k2_frz['scan_w']}/{k2_frz['n_scans']})")
    print(f"  variant - kalman_rts_fixed CRPS: {k2_var['diff']:+.5f} [{k2_var['lo']:+.5f}, {k2_var['hi']:+.5f}] {k2_var['verdict']} (scans {k2_var['scan_w']}/{k2_var['n_scans']})")
    for tag, a_arm, b_arm in [
        ("variant vs kalman_rts_fixed (MAR)", "stack_gp_pnp_drunet_cutrts", "kalman_rts_fixed"),
        ("variant vs kalman_noB_uq (MAR)", "stack_gp_pnp_drunet_cutrts", "kalman_noB_uq"),
        ("variant vs frozen (MAR)", "stack_gp_pnp_drunet_cutrts", "stack_gp_pnp_drunet"),
        ("variant vs frozen (cutoff_22)", "stack_gp_pnp_drunet_cutrts", "stack_gp_pnp_drunet"),
        ("variant vs ctl_cutrts (MAR)", "stack_gp_pnp_drunet_cutrts", "gp_mlfit_pnp_drunet_cutrts"),
        ("ctl_cutrts vs kalman_rts_fixed (MAR)", "gp_mlfit_pnp_drunet_cutrts", "kalman_rts_fixed"),
        ("ctl_cutrts vs ctl_frozen (MAR)", "gp_mlfit_pnp_drunet_cutrts", "gp_mlfit_pnp_drunet"),
    ]:
        regs = ("cutoff_22",) if "cutoff_22" in tag else MAR_REGIMES
        print(f"  [{tag}]")
        for m in ("psnr", "crps", "calib_error", "coverage_90", "unc_err_corr"):
            d = paired_scan_boot(ood_by_arm[a_arm], ood_by_arm[b_arm], m, regs)
            print(f"    {m:13s}: A={d['raw_a']:.5f} B={d['raw_b']:.5f} diff={d['diff']:+.5f} [{d['lo']:+.5f}, {d['hi']:+.5f}] {d['verdict']:4s} (scans {d['scan_w']}/{d['n_scans']})")

    print(f"\n--- K3 Control Comparison: stack_gp_pnp_drunet_cutrts vs gp_mlfit_pnp_drunet (MAR 9 metrics) ({'PASS' if k3_pass else 'FAIL'}) ---")
    w_cnt = sum(1 for d in k3_metrics.values() if d["verdict"] == "WIN")
    t_cnt = sum(1 for d in k3_metrics.values() if d["verdict"] == "TIE")
    l_cnt = sum(1 for d in k3_metrics.values() if d["verdict"] == "LOSS")
    print(f"  Summary: {w_cnt} WIN / {t_cnt} TIE / {l_cnt} LOSS (losses={k3_losses})")
    for m in METRICS:
        d = k3_metrics[m]
        print(f"    {m:13s}: A={d['raw_a']:.5f} B={d['raw_b']:.5f} diff={d['diff']:+.5f} [{d['lo']:+.5f}, {d['hi']:+.5f}] {d['verdict']:4s} (scans {d['scan_w']}/{d['n_scans']}, cases {d['case_w']}/{d['n_cases']})")

    print(f"\n--- K4 Crashes & Silent Fallbacks ({'PASS' if k4_pass else 'FAIL'}) ---")
    print(f"  offline_cutoff rows={len(off_rows)} (expected {81*len(ALL_ARMS)}), ood_mar rows={len(ood_rows)} (expected {102*len(ALL_ARMS)})")
    print(f"  variant fallback total={var_fb_total}, all-arms fallback total={all_fb_total}")
    for arm in ALL_ARMS:
        tot_off = sum(fb_off_by_arm[arm].values())
        tot_ood = sum(fb_ood_by_arm[arm].values())
        if tot_off or tot_ood:
            print(f"    {arm}: off={fb_off_by_arm[arm]} ood={fb_ood_by_arm[arm]}")

    # rts_cut weight diagnostics
    for label, subset, arm in [
        ("offline_cutoff (81 cases)", off_by_arm["stack_gp_pnp_drunet_cutrts"], "stack_gp_pnp_drunet_cutrts"),
        ("ood_cutoff_22 (34 cases)", [r for r in ood_by_arm["stack_gp_pnp_drunet_cutrts"] if r["regime"] == "cutoff_22"], "stack_gp_pnp_drunet_cutrts"),
        ("ood_cutoff_22 ctl_cutrts (34 cases)", [r for r in ood_by_arm["gp_mlfit_pnp_drunet_cutrts"] if r["regime"] == "cutoff_22"], "gp_mlfit_pnp_drunet_cutrts"),
    ]:
        ws = []
        for r in subset:
            names = json.loads(r["cand_names"])
            weights = json.loads(r["weights"])
            if "rts_cut" in names:
                ws.append(float(weights[names.index("rts_cut")]))
        ws_s = sorted(ws)
        med = ws_s[len(ws_s) // 2] if ws_s else float("nan")
        print(f"  rts_cut weight {label}: n={len(ws)} mean={_mean(ws):.4f} med={med:.4f} max={max(ws):.4f} frac>0.05={sum(w>0.05 for w in ws)}/{len(ws)}")

    print(f"\n=== OVERALL PRE-REGISTERED VERDICT: {overall} (K0={'PASS' if k0_pass else 'FAIL'}, K1={'PASS' if k1_pass else 'FAIL'}, K2={'PASS' if k2_pass else 'FAIL'}, K3={'PASS' if k3_pass else 'FAIL'}, K4={'PASS' if k4_pass else 'FAIL'}) ===")
    return {
        "overall": overall,
        "k0_pass": k0_pass, "k1_pass": k1_pass, "k2_pass": k2_pass, "k3_pass": k3_pass, "k4_pass": k4_pass,
        "k0_max": k0_max, "k1_psnr": k1_psnr, "k1_crps": k1_crps, "k2_frz": k2_frz, "k2_var": k2_var,
        "k3_metrics": k3_metrics, "var_fb_total": var_fb_total, "all_fb_total": all_fb_total,
    }


if __name__ == "__main__":
    evaluate_all()
