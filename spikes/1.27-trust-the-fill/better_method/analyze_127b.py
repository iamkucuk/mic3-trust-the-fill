#!/usr/bin/env python3
"""
Pure-stdlib analyzer for Stage A disjoint 34-scan 1.27-B OOD results and KQ9 noise sweep.
Computes 34-scan clustered paired bootstrap 95% CIs (B=10,000, seed=20261217) and win/tie/loss
verdicts strictly from raw per-case CSVs.
"""
from __future__ import annotations

import csv
import gzip
import io
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
LOGS = HERE / "logs"

METRICS = ("psnr", "ssim", "nrmse", "nmae", "pearson", "crps", "calib_error", "coverage_90", "unc_err_corr")
LOWER_BETTER = {"nrmse", "nmae", "crps", "calib_error"}
MAR_REGIMES = ("tilted_dropouts_35", "elliptical_voids", "cutoff_22")
NONCUT_MAR = ("tilted_dropouts_35", "elliptical_voids")
MNAR_REGIMES = ("mnar_sigmoid_20",)
ALL_REGIMES = MAR_REGIMES + MNAR_REGIMES
ARMS = (
    "stack_gp_pnp_drunet",
    "gp_mlfit_pnp_drunet",
    "pnp_drunet_v4",
    "trust_the_fill_v4",
    "gp_matern_2d_mlfit",
    "kalman_rts_fixed",
    "kalman_noB_uq",
    "constant_floor",
)
BOOT_B = 10_000
BOOT_SEED = 20261217


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def load_ood_rows(path: Path) -> list[dict[str, str]]:
    raw = gzip.decompress(path.read_bytes()).decode("utf-8")
    return list(csv.DictReader(io.StringIO(raw)))


def paired_scan_boot(
    rows_a: list[dict[str, str]],
    rows_b: list[dict[str, str]],
    metric: str,
    regimes: tuple[str, ...],
    scan_filter: set[str] | None = None,
) -> dict[str, Any]:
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
    assert scans == sorted(by_b.keys()) and len(scans) > 0
    cases = sorted(case_a.keys())
    assert cases == sorted(case_b.keys())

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


def summarize_ood(path: Path) -> None:
    rows = load_ood_rows(path)
    by_m: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in rows:
        by_m[r["method"]].append(r)

    square_scans = {r["scan_id"] for r in rows if int(r["H"]) == int(r["W"])}
    sicm_scans = {r["scan_id"] for r in rows if r["group"] == "sicm"}
    stm_scans = {r["scan_id"] for r in rows if r["group"] == "stm_z"}
    print(f"Loaded {len(rows)} rows | square_scans={len(square_scans)} sicm={len(sicm_scans)} stm={len(stm_scans)}")
    print(f"Max |challenge scoring.py - local metrics.py| diff: {max(float(r['org_vs_loc_maxdiff']) for r in rows):.3e}\n")

    for label, regs, sfilt in [
        ("MAR (34 scans x 3 masks = 102 cases) [PRIMARY]", MAR_REGIMES, None),
        ("Non-cutoff MAR (34 scans x 2 masks = 68 cases)", NONCUT_MAR, None),
        ("Cutoff MAR (34 scans x 1 mask = 34 cases)", ("cutoff_22",), None),
        ("MNAR stress (34 scans x 1 mask = 34 cases)", MNAR_REGIMES, None),
        ("All 4 masks (34 scans x 4 masks = 136 cases)", ALL_REGIMES, None),
        ("Square-only MAR (18 scans x 3 masks = 54 cases, untouched 54aa81b branch)", MAR_REGIMES, square_scans),
        ("SICM-only MAR (31 scans x 3 masks = 93 cases)", MAR_REGIMES, sicm_scans),
        ("STM-only MAR (3 scans x 3 masks = 9 cases)", MAR_REGIMES, stm_scans),
    ]:
        print(f"=== {label} ===")
        print(f"{'Method':24s} {'PSNR':>7s} {'SSIM':>7s} {'NRMSE':>7s} {'NMAE':>7s} {'Pear':>7s} {'CRPS':>7s} {'CalEr':>7s} {'Cov90':>7s} {'u_r':>7s}")
        for m in ARMS:
            sub = [r for r in by_m[m] if r["regime"] in regs and (sfilt is None or r["scan_id"] in sfilt)]
            # Equal weight per scan
            scans = sorted({r["scan_id"] for r in sub})
            vals = {
                k: _mean([_mean([float(r[k]) for r in sub if r["scan_id"] == s]) for s in scans])
                for k in METRICS
            }
            print(
                f"{m:24s} {vals['psnr']:7.3f} {vals['ssim']:7.4f} {vals['nrmse']:7.4f} {vals['nmae']:7.4f} "
                f"{vals['pearson']:7.4f} {vals['crps']:7.5f} {vals['calib_error']:7.4f} {vals['coverage_90']:7.4f} {vals['unc_err_corr']:7.4f}"
            )
        print()

    print("=== PRIMARY PAIRED COMPARISON: stack_gp_pnp_drunet vs gp_mlfit_pnp_drunet (34-scan MAR clustered bootstrap, B=10000, seed=20261217) ===")
    for k in METRICS:
        b = paired_scan_boot(by_m["stack_gp_pnp_drunet"], by_m["gp_mlfit_pnp_drunet"], k, MAR_REGIMES)
        print(
            f"  {k:13s}: A={b['raw_a']:.5f} B={b['raw_b']:.5f} | diff={b['diff']:+.5f} [{b['lo']:+.5f}, {b['hi']:+.5f}] "
            f"| {b['verdict']:4s} | scans W/T/L {b['scan_w']}/{b['scan_t']}/{b['scan_l']} | cases W/T/L {b['case_w']}/{b['case_t']}/{b['case_l']}"
        )

    print("\n=== PAIRED COMPARISONS vs OTHER BASELINES (34-scan MAR) ===")
    for opp in ("pnp_drunet_v4", "gp_matern_2d_mlfit", "trust_the_fill_v4", "kalman_rts_fixed", "kalman_noB_uq"):
        print(f"-- stack_gp_pnp_drunet vs {opp} --")
        for k in ("psnr", "crps", "calib_error", "coverage_90", "unc_err_corr"):
            b = paired_scan_boot(by_m["stack_gp_pnp_drunet"], by_m[opp], k, MAR_REGIMES)
            print(f"  {k:13s}: diff={b['diff']:+.5f} [{b['lo']:+.5f}, {b['hi']:+.5f}] {b['verdict']:4s} (scans {b['scan_w']}/{b['n_scans']}, cases {b['case_w']}/{b['n_cases']})")

    print("\n=== SQUARE-ONLY (18 scans) & NON-CUTOFF / CUTOFF MAR: stack_gp_pnp_drunet vs gp_mlfit_pnp_drunet ===")
    for tag, regs, sfilt in [
        ("noncut_mar_34", NONCUT_MAR, None),
        ("cutoff_mar_34", ("cutoff_22",), None),
        ("square_mar_18", MAR_REGIMES, square_scans),
        ("mnar_34", MNAR_REGIMES, None),
        ("all4_34", ALL_REGIMES, None),
    ]:
        print(f"-- {tag} --")
        for k in ("psnr", "crps", "calib_error", "coverage_90", "unc_err_corr"):
            b = paired_scan_boot(by_m["stack_gp_pnp_drunet"], by_m["gp_mlfit_pnp_drunet"], k, regs, sfilt)
            print(f"  {k:13s}: A={b['raw_a']:.5f} B={b['raw_b']:.5f} diff={b['diff']:+.5f} [{b['lo']:+.5f}, {b['hi']:+.5f}] {b['verdict']:4s} (scans {b['scan_w']}/{b['n_scans']})")


def summarize_kq9(path: Path) -> None:
    if not path.exists():
        return
    rows = list(csv.DictReader(path.open()))
    print(f"\n=== KQ9 NOISE SWEEP ({len(rows)} rows) ===")
    for cons in ("noise_in_truth", "noise_in_input"):
        lvls = sorted({r["noise_level"] for r in rows if r["construction"] == cons})
        for lvl in lvls:
            print(f"-- {cons} / {lvl} --")
            for arm in ("stack_gp_pnp_drunet", "gp_mlfit_pnp_drunet", "gp_matern_2d_mlfit", "trust_the_fill_v4", "constant_floor"):
                sub = [r for r in rows if r["construction"] == cons and r["noise_level"] == lvl and r["method"] == arm]
                if not sub:
                    continue
                print(
                    f"  {arm:22s}: PSNR={_mean([float(r['psnr']) for r in sub]):6.2f} "
                    f"CRPS={_mean([float(r['crps']) for r in sub]):.5f} "
                    f"CalErr={_mean([float(r['calib_error']) for r in sub]):.4f} "
                    f"Cov90={_mean([float(r['coverage_90']) for r in sub]):.4f} "
                    f"u_r={_mean([float(r['unc_err_corr']) for r in sub]):.4f}"
                )
            # Paired bootstrap (n=10 images) for stack vs gp_ctl and vs gp_mlfit on CalErr & PSNR
            s_rows = {r["source_id"]: r for r in rows if r["construction"] == cons and r["noise_level"] == lvl and r["method"] == "stack_gp_pnp_drunet"}
            for opp in ("gp_mlfit_pnp_drunet", "gp_matern_2d_mlfit"):
                o_rows = {r["source_id"]: r for r in rows if r["construction"] == cons and r["noise_level"] == lvl and r["method"] == opp}
                sids = sorted(s_rows)
                for k in ("psnr", "crps", "calib_error"):
                    diffs = [float(s_rows[s][k]) - float(o_rows[s][k]) for s in sids]
                    rng = random.Random(BOOT_SEED)
                    n = len(diffs)
                    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(BOOT_B))
                    print(f"    stack - {opp:20s} {k:11s}: {_mean(diffs):+.4f} [{boots[int(0.025*BOOT_B)]:+.4f}, {boots[int(0.975*BOOT_B)]:+.4f}]")


if __name__ == "__main__":
    summarize_ood(LOGS / "ood_127b_better_per_case.csv.gz")
    summarize_kq9(LOGS / "kq9_better_noise_sweep.csv")
