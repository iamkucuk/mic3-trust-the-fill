#!/usr/bin/env python3
"""Pure Python 3.9 stdlib analyzer for 1.27 side study `sigma-gp` (PREREG_SIGMAGP.md).

Reads strictly from raw per-case CSV.GZ logs:
  - `better_method/logs/offline_396_sigmagp_per_case.csv.gz`
  - `better_method/logs/ood_34_mar_sigmagp_per_case.csv.gz`
  - `v4_blocker_fixes/logs/edge_interior_cov90_396.csv` (reference)
  - `better_method/logs/ood_127b_better_per_case.csv.gz` (optional parity cross-check)

Computes exact B0-B4 bar verdicts with clustered bootstrap 95% CIs (B=10,000, seed=20261217).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SPIKE = HERE.parent
LOGS = HERE / "logs"

METRICS = ("psnr", "ssim", "nrmse", "nmae", "pearson", "crps", "calib_error", "coverage_90", "unc_err_corr")
LOWER_BETTER = {"nrmse", "nmae", "crps", "calib_error"}
ARMS = ("stack_gp_pnp_drunet", "stack_gp_pnp_drunet_sigmagp", "gp_mlfit_pnp_drunet")
MAR_REGIMES = ("tilted_dropouts_35", "elliptical_voids", "cutoff_22")
NONCUT_MAR = ("tilted_dropouts_35", "elliptical_voids")
BOOT_B = 10_000
BOOT_SEED = 20261217


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def _load_csv_gz(path: Path) -> list[dict[str, str]]:
    raw = gzip.decompress(path.read_bytes()).decode("utf-8")
    return list(csv.DictReader(io.StringIO(raw)))


class StratifiedOfflineBoot:
    """Exact stdlib stratified 81-source clustered bootstrap over 30 cells (matches replay_better.py)."""

    def __init__(self, ref_rows: dict[str, dict[str, str]]):
        self.case_ids = sorted(ref_rows)
        rows = [ref_rows[c] for c in self.case_ids]
        self.cells = sorted({(r["dataset"], r["mask_kind"]) for r in rows})
        if len(self.cells) != 30:
            raise RuntimeError(f"Expected 30 cells, got {len(self.cells)}")
        cell_map = {c: i for i, c in enumerate(self.cells)}
        self.cell_of_case = [cell_map[(r["dataset"], r["mask_kind"])] for r in rows]
        self.noncut_cell_idxs = [i for i, (_, mk) in enumerate(self.cells) if mk != "cutoff"]
        if len(self.noncut_cell_idxs) != 25:
            raise RuntimeError(f"Expected 25 non-cutoff cells, got {len(self.noncut_cell_idxs)}")

        cutoff_src = {r["source_id"] for r in rows if r["case_id"].endswith("__cutoff_sub")}
        self.sources = sorted({r["source_id"] for r in rows})
        if len(self.sources) != 81:
            raise RuntimeError(f"Expected 81 sources, got {len(self.sources)}")
        src_map = {s: i for i, s in enumerate(self.sources)}
        self.src_of_case = [src_map[r["source_id"]] for r in rows]

        ds_of_src = {r["source_id"]: r["dataset"] for r in rows}
        strata: dict[tuple[str, bool], list[int]] = defaultdict(list)
        for i, s in enumerate(self.sources):
            strata[(ds_of_src[s], s in cutoff_src)].append(i)
        self.strata = [strata[k] for k in sorted(strata)]

        # Precompute per-(source, cell) case counts
        self.src_cell_cnt: list[list[int]] = [[0] * 30 for _ in range(81)]
        for ci, si in zip(self.cell_of_case, self.src_of_case):
            self.src_cell_cnt[si][ci] += 1

        # Match replay_better.py exact RNG stream (random.Random(20261217))
        rng = random.Random(BOOT_SEED)
        self.draws: list[list[int]] = []
        for _ in range(BOOT_B):
            cnt = [0] * 81
            for members in self.strata:
                m = len(members)
                for _j in range(m):
                    cnt[members[rng.randrange(m)]] += 1
            self.draws.append(cnt)

        # Precompute denominators for all 30 cells per draw
        self.draw_den: list[list[int]] = []
        for cnt in self.draws:
            den = [0] * 30
            for si, w in enumerate(cnt):
                if w:
                    row_c = self.src_cell_cnt[si]
                    for ci in range(30):
                        den[ci] += w * row_c[ci]
            if any(x <= 0 for x in den):
                raise RuntimeError("Empty cell in bootstrap draw")
            self.draw_den.append(den)

    def vec(self, arm_rows: dict[str, dict[str, str]], metric: str) -> list[float]:
        if sorted(arm_rows) != self.case_ids:
            raise RuntimeError("Arm case_id mismatch")
        return [float(arm_rows[c][metric]) for c in self.case_ids]

    def cell_means(self, v: list[float]) -> list[float]:
        sums = [0.0] * 30
        cnts = [0] * 30
        for ci, val in zip(self.cell_of_case, v):
            sums[ci] += val
            cnts[ci] += 1
        return [sums[i] / cnts[i] for i in range(30)]

    def macro(self, v: list[float], cell_idxs: list[int] | None = None) -> float:
        cm = self.cell_means(v)
        idxs = cell_idxs if cell_idxs is not None else list(range(30))
        return _mean([cm[i] for i in idxs])

    def paired_diff(
        self,
        va: list[float],
        vb: list[float],
        cell_idxs: list[int] | None = None,
    ) -> dict[str, Any]:
        idxs = cell_idxs if cell_idxs is not None else list(range(30))
        d = [a - b for a, b in zip(va, vb)]
        src_cell_sum: list[list[float]] = [[0.0] * 30 for _ in range(81)]
        for ci, si, dv in zip(self.cell_of_case, self.src_of_case, d):
            src_cell_sum[si][ci] += dv

        # Sparse active sources per cell for fast bootstrap
        cell_active: list[list[tuple[int, float]]] = [
            [(si, src_cell_sum[si][ci]) for si in range(81) if src_cell_sum[si][ci] != 0.0]
            for ci in idxs
        ]
        k = len(idxs)
        boots: list[float] = []
        for cnt, den in zip(self.draws, self.draw_den):
            s = 0.0
            for ci, act in zip(idxs, cell_active):
                num = 0.0
                for si, sv in act:
                    w = cnt[si]
                    if w:
                        num += w * sv
                s += num / den[ci]
            boots.append(s / k)
        boots.sort()
        cma = self.cell_means(va)
        cmb = self.cell_means(vb)
        pt = _mean([cma[i] - cmb[i] for i in idxs])
        lo = boots[int(0.025 * BOOT_B)]
        hi = boots[int(0.975 * BOOT_B)]
        cell_w = sum(1 for i in idxs if cma[i] > cmb[i])
        cell_l = sum(1 for i in idxs if cma[i] < cmb[i])
        return {
            "a": _mean([cma[i] for i in idxs]),
            "b": _mean([cmb[i] for i in idxs]),
            "diff": pt,
            "lo": lo,
            "hi": hi,
            "cell_gt": cell_w,
            "cell_eq": k - cell_w - cell_l,
            "cell_lt": cell_l,
            "n_cells": k,
        }


def paired_scan_boot(
    rows_a: list[dict[str, str]],
    rows_b: list[dict[str, str]],
    metric: str,
    regimes: tuple[str, ...],
) -> dict[str, Any]:
    """Exact match to analyze_127b.paired_scan_boot (B=10,000, seed=20261217)."""
    by_a: dict[str, list[float]] = defaultdict(list)
    by_b: dict[str, list[float]] = defaultdict(list)
    case_a: dict[str, float] = {}
    case_b: dict[str, float] = {}
    for r in rows_a:
        if r["regime"] in regimes:
            v = float(r[metric])
            by_a[r["scan_id"]].append(v)
            case_a[r["case_id"]] = v
    for r in rows_b:
        if r["regime"] in regimes:
            v = float(r[metric])
            by_b[r["scan_id"]].append(v)
            case_b[r["case_id"]] = v
    scans = sorted(by_a.keys())
    if scans != sorted(by_b.keys()) or len(scans) != 34:
        raise RuntimeError(f"Expected 34 matching scans, got {len(scans)}")
    cases = sorted(case_a.keys())
    if cases != sorted(case_b.keys()):
        raise RuntimeError("Case mismatch in OOD rows")

    if metric == "coverage_90":
        sa = [abs(_mean(by_a[s]) - 0.90) for s in scans]
        sb = [abs(_mean(by_b[s]) - 0.90) for s in scans]
        diffs = [a - b for a, b in zip(sa, sb)]
        raw_a = _mean([_mean(by_a[s]) for s in scans])
        raw_b = _mean([_mean(by_b[s]) for s in scans])
        scan_w = sum(1 for a, b in zip(sa, sb) if a < b)
        scan_l = sum(1 for a, b in zip(sa, sb) if a > b)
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
        else:
            scan_w = sum(1 for a, b in zip(sa, sb) if a > b)
            scan_l = sum(1 for a, b in zip(sa, sb) if a < b)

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
        "verdict": verdict, "sw": scan_w, "st": n - scan_w - scan_l, "sl": scan_l, "n_scans": n,
    }


def _lakes_interior_cov90(arm_rows: dict[str, dict[str, str]]) -> tuple[float, int]:
    vals = [
        float(r["cov90_interior"])
        for r in arm_rows.values()
        if r["mask_kind"] == "lakes" and r["cov90_interior"] not in ("", "nan")
        and not math.isnan(float(r["cov90_interior"]))
    ]
    return _mean(vals), len(vals)


def analyze(off_path: Path, ood_path: Path | None) -> dict[str, Any]:
    raw_off = _load_csv_gz(off_path)
    by_arm: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    for r in raw_off:
        by_arm[r["arm"]][r["case_id"]] = r
    for a in ("stack_gp_pnp_drunet", "stack_gp_pnp_drunet_sigmagp"):
        if len(by_arm[a]) != 396:
            raise RuntimeError(f"Expected 396 offline rows for {a}, got {len(by_arm[a])}")

    bt = StratifiedOfflineBoot(by_arm["stack_gp_pnp_drunet"])
    frz = by_arm["stack_gp_pnp_drunet"]
    var = by_arm["stack_gp_pnp_drunet_sigmagp"]
    ctl = by_arm.get("gp_mlfit_pnp_drunet", {})
    has_full_ctl = len(ctl) == 396
    active_arms = ARMS if has_full_ctl else ("stack_gp_pnp_drunet", "stack_gp_pnp_drunet_sigmagp")

    print("=== OFFLINE 396-CASE SAME-HOST CPU MACRO (30 cells, development) ===")
    if not has_full_ctl:
        print(f"  [note] control gp_mlfit_pnp_drunet has {len(ctl)}/396 rows (partial subset)")
    print(f"{'Arm':30s} {'PSNR':>9s} {'CRPS':>9s} {'CalErr':>9s} {'Cov90':>9s} {'u_r':>9s} {'u_r_nc25':>9s} {'lakes_int':>9s}")
    off_macro: dict[str, dict[str, float]] = {}
    for a in active_arms:
        m30 = {k: bt.macro(bt.vec(by_arm[a], k)) for k in METRICS}
        m25 = {k: bt.macro(bt.vec(by_arm[a], k), bt.noncut_cell_idxs) for k in METRICS}
        lk, lk_n = _lakes_interior_cov90(by_arm[a])
        off_macro[a] = {**m30, "noncut_ur": m25["unc_err_corr"], "noncut_crps": m25["crps"],
                        "noncut_calerr": m25["calib_error"], "noncut_cov90": m25["coverage_90"],
                        "lakes_cov90_interior": lk, "lakes_n": lk_n}
        print(
            f"{a:30s} {m30['psnr']:9.5f} {m30['crps']:9.5f} {m30['calib_error']:9.5f} "
            f"{m30['coverage_90']:9.5f} {m30['unc_err_corr']:9.5f} {m25['unc_err_corr']:9.5f} {lk:9.5f}"
        )

    # B0..B4 evaluation
    max_dmu_off = max(float(r["max_abs_dmu"]) for r in var.values())
    max_dmu_ood = 0.0
    if ood_path is not None and ood_path.exists():
        raw_ood = _load_csv_gz(ood_path)
        ood_by_m: dict[str, list[dict[str, str]]] = defaultdict(list)
        for r in raw_ood:
            ood_by_m[r["method"]].append(r)
        max_dmu_ood = max(float(r["max_abs_dmu"]) for r in ood_by_m["stack_gp_pnp_drunet_sigmagp"])
    else:
        ood_by_m = {}

    b0_max = max(max_dmu_off, max_dmu_ood)
    b0_pass = b0_max == 0.0

    d_ur_nc = bt.paired_diff(bt.vec(var, "unc_err_corr"), bt.vec(frz, "unc_err_corr"), bt.noncut_cell_idxs)
    b1_pass = d_ur_nc["diff"] > 0.0 and d_ur_nc["lo"] > 0.0

    d_crps_30 = bt.paired_diff(bt.vec(var, "crps"), bt.vec(frz, "crps"))
    crps_rel = d_crps_30["a"] / d_crps_30["b"] - 1.0
    b2_pass = crps_rel <= 0.005

    d_cal_30 = bt.paired_diff(bt.vec(var, "calib_error"), bt.vec(frz, "calib_error"))
    b3_pass = d_cal_30["diff"] <= 0.002

    d_cov_30 = bt.paired_diff(bt.vec(var, "coverage_90"), bt.vec(frz, "coverage_90"))
    d_ur_30 = bt.paired_diff(bt.vec(var, "unc_err_corr"), bt.vec(frz, "unc_err_corr"))

    # Paired lakes interior Cov90 bootstrap over all 63 lakes cases (= 63 unique sources)
    lk_frz, lk_n = _lakes_interior_cov90(frz)
    lk_var, _ = _lakes_interior_cov90(var)
    lk_ctl, lk_ctl_n = (_lakes_interior_cov90(ctl) if ctl else (float("nan"), 0))
    lk_diff = lk_var - lk_frz
    lk_cids = sorted(c for c, r in frz.items() if r["mask_kind"] == "lakes")
    lk_diffs = [float(var[c]["cov90_interior"]) - float(frz[c]["cov90_interior"]) for c in lk_cids]
    lk_rng = random.Random(BOOT_SEED)
    lk_boots = sorted(sum(lk_diffs[lk_rng.randrange(len(lk_diffs))] for _ in range(len(lk_diffs))) / len(lk_diffs) for _ in range(BOOT_B))
    lk_lo, lk_hi = lk_boots[int(0.025 * BOOT_B)], lk_boots[int(0.975 * BOOT_B)]
    b4_pass = lk_var >= lk_frz

    # Reference committed v4 trust_the_fill_v4 value from edge_interior_cov90_396.csv
    ei_ref_path = SPIKE / "v4_blocker_fixes" / "logs" / "edge_interior_cov90_396.csv"
    with ei_ref_path.open("r", encoding="utf-8") as f:
        ei_ref_vals = [float(r["cov90_interior"]) for r in csv.DictReader(f) if r["mask_kind"] == "lakes" and r["cov90_interior"] not in ("", "nan")]
    lk_v4_ref = _mean(ei_ref_vals)

    verdict = "KEEP" if all((b0_pass, b1_pass, b2_pass, b3_pass, b4_pass)) else "DROP"

    print("\n=== PRE-REGISTERED BARS B0-B4 (PREREG_SIGMAGP.md, development, B=10000, seed=20261217) ===")
    print(f"  B0 max |Delta mu| == 0 every case : {'PASS' if b0_pass else 'FAIL'} | offline396={max_dmu_off:.1e}, ood34mar={max_dmu_ood:.1e}")
    print(
        f"  B1 396 non-cut u_r (var-frz >0 CI): {'PASS' if b1_pass else 'FAIL'} | "
        f"var={d_ur_nc['a']:.5f} frz={d_ur_nc['b']:.5f} diff={d_ur_nc['diff']:+.5f} "
        f"[{d_ur_nc['lo']:+.5f}, {d_ur_nc['hi']:+.5f}] (cells >0: {d_ur_nc['cell_gt']}/25)"
    )
    print(
        f"  B2 396 macro CRPS <= +0.5%        : {'PASS' if b2_pass else 'FAIL'} | "
        f"var={d_crps_30['a']:.5f} frz={d_crps_30['b']:.5f} rel={100.0 * crps_rel:+.3f}% "
        f"diff={d_crps_30['diff']:+.6f} [{d_crps_30['lo']:+.6f}, {d_crps_30['hi']:+.6f}]"
    )
    print(
        f"  B3 396 macro CalErr <= +0.002     : {'PASS' if b3_pass else 'FAIL'} | "
        f"var={d_cal_30['a']:.5f} frz={d_cal_30['b']:.5f} diff={d_cal_30['diff']:+.5f} "
        f"[{d_cal_30['lo']:+.5f}, {d_cal_30['hi']:+.5f}]"
    )
    print(
        f"  B4 lakes deep-int Cov90 (>2px)    : {'PASS' if b4_pass else 'FAIL'} | "
        f"var={lk_var:.5f} frz={lk_frz:.5f} diff={lk_diff:+.5f} [{lk_lo:+.5f}, {lk_hi:+.5f}] "
        f"(n={lk_n}; ctl={lk_ctl:.5f}[n={lk_ctl_n}]; v4_ref={lk_v4_ref:.5f})"
    )
    print(f"  >>> VERDICT: {verdict} <<<")

    if ctl and not has_full_ctl:
        cids_sub = sorted(ctl)
        srcs_sub = sorted({ctl[c]["source_id"] for c in cids_sub})
        print(f"\n=== MATCHED CONTROL SUBSET ({len(cids_sub)}/396 non-cutoff cases, {len(srcs_sub)} sources; stopped before quiet window) ===")
        print(f"  {'Arm':30s} {'PSNR':>9s} {'CRPS':>9s} {'CalErr':>9s} {'Cov90':>9s} {'u_r':>9s}")
        for name, d_arm in (("stack_gp_pnp_drunet", frz), ("stack_gp_pnp_drunet_sigmagp", var), ("gp_mlfit_pnp_drunet", ctl)):
            vals = {k: _mean([float(d_arm[c][k]) for c in cids_sub]) for k in ("psnr", "crps", "calib_error", "coverage_90", "unc_err_corr")}
            print(
                f"  {name:30s} {vals['psnr']:9.5f} {vals['crps']:9.5f} {vals['calib_error']:9.5f} "
                f"{vals['coverage_90']:9.5f} {vals['unc_err_corr']:9.5f}"
            )

    print("\n=== ADDITIONAL OFFLINE 396 PAIRED COMPARISONS (same-host CPU, development) ===")
    pair_specs = [("var - frz (30 cells)", var, frz, None)]
    if has_full_ctl:
        pair_specs.extend([
            ("var - ctl (25 noncut)", var, ctl, bt.noncut_cell_idxs),
            ("frz - ctl (25 noncut)", frz, ctl, bt.noncut_cell_idxs),
            ("var - ctl (30 cells)", var, ctl, None),
            ("frz - ctl (30 cells)", frz, ctl, None),
        ])
    for label, a_d, b_d, idxs in pair_specs:
        parts = []
        for k in ("psnr", "crps", "calib_error", "coverage_90", "unc_err_corr"):
            r = bt.paired_diff(bt.vec(a_d, k), bt.vec(b_d, k), idxs)
            parts.append(f"{k}={r['diff']:+.5f}[{r['lo']:+.5f},{r['hi']:+.5f}]")
        print(f"  {label:24s}: " + " | ".join(parts))

    ood_summary: dict[str, Any] = {}
    if ood_by_m:
        print("\n=== SECONDARY DEVELOPMENT ROW: 34-SCAN MAR (102 cases, same-host CPU, B=10000, seed=20261217) ===")
        for reg_label, regs in [("MAR 102 cases (34x3)", MAR_REGIMES), ("Non-cutoff MAR 68 cases (34x2)", NONCUT_MAR)]:
            print(f"-- {reg_label} --")
            print(f"  {'Arm':30s} {'PSNR':>9s} {'CRPS':>9s} {'CalErr':>9s} {'Cov90':>9s} {'u_r':>9s}")
            for a in ARMS:
                sub = [r for r in ood_by_m[a] if r["regime"] in regs]
                scans = sorted({r["scan_id"] for r in sub})
                vals = {k: _mean([_mean([float(r[k]) for r in sub if r["scan_id"] == s]) for s in scans]) for k in METRICS}
                print(
                    f"  {a:30s} {vals['psnr']:9.5f} {vals['crps']:9.5f} {vals['calib_error']:9.5f} "
                    f"{vals['coverage_90']:9.5f} {vals['unc_err_corr']:9.5f}"
                )
            for pair_lbl, pa, pb in [
                ("var - frz", "stack_gp_pnp_drunet_sigmagp", "stack_gp_pnp_drunet"),
                ("var - ctl", "stack_gp_pnp_drunet_sigmagp", "gp_mlfit_pnp_drunet"),
                ("frz - ctl", "stack_gp_pnp_drunet", "gp_mlfit_pnp_drunet"),
            ]:
                for k in ("psnr", "crps", "calib_error", "coverage_90", "unc_err_corr"):
                    b = paired_scan_boot(ood_by_m[pa], ood_by_m[pb], k, regs)
                    print(
                        f"    {pair_lbl:9s} {k:13s}: A={b['raw_a']:.5f} B={b['raw_b']:.5f} "
                        f"diff={b['diff']:+.5f} [{b['lo']:+.5f}, {b['hi']:+.5f}] {b['verdict']:4s} "
                        f"(scans {b['sw']}/{b['st']}/{b['sl']})"
                    )
                    ood_summary[(reg_label, pair_lbl, k)] = b

        # Cross-check frozen & control parity vs committed ood_127b_better_per_case.csv.gz
        ref_ood = LOGS / "ood_127b_better_per_case.csv.gz"
        if ref_ood.exists():
            ref_rows = {
                (r["method"], r["case_id"]): r
                for r in _load_csv_gz(ref_ood)
                if r["regime"] in MAR_REGIMES
            }
            print("\n=== CROSS-CHECK vs COMMITTED ood_127b_better_per_case.csv.gz (MAR 102 cases) ===")
            for a in ("stack_gp_pnp_drunet", "gp_mlfit_pnp_drunet"):
                md = {
                    k: max(abs(float(r[k]) - float(ref_rows[(a, r["case_id"])][k])) for r in ood_by_m[a])
                    for k in ("psnr", "crps", "calib_error", "coverage_90", "unc_err_corr")
                }
                print(f"  {a:24s} max|diff|: " + " ".join(f"{k}={v:.3e}" for k, v in md.items()))

    return {
        "verdict": verdict,
        "b0": (b0_pass, max_dmu_off, max_dmu_ood),
        "b1": (b1_pass, d_ur_nc),
        "b2": (b2_pass, crps_rel, d_crps_30),
        "b3": (b3_pass, d_cal_30),
        "b4": (b4_pass, lk_var, lk_frz, lk_ctl, lk_v4_ref, lk_n),
        "off_macro": off_macro,
        "ood_summary": ood_summary,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline-log", default=str(LOGS / "offline_396_sigmagp_per_case.csv.gz"))
    ap.add_argument("--ood-log", default=str(LOGS / "ood_34_mar_sigmagp_per_case.csv.gz"))
    args = ap.parse_args()
    ood_p = Path(args.ood_log) if args.ood_log else None
    analyze(Path(args.offline_log), ood_p)


if __name__ == "__main__":
    main()
