#!/usr/bin/env python3
"""Pure Python 3.9 stdlib offline replay verifier for Track 1.27 better-method study.

Strictly stdlib-only (`-O`-safe, zero numpy/scipy/torch, zero network):
  1. Verifies pinned SHA-256 digests of raw per-case/per-image/server logs and frozen code
     in `better_method/logs/SHA256SUMS.json` (never depends on summary JSONs `analysis.json`,
     `blind_analysis.json`, `run_record.json`, or `infer_122_manifest.json`).
  2. Recomputes all offline 396-case metrics (10 arms x 9 metrics), 81-source stratified
     clustered bootstrap 95% CIs (B=10,000, seed=20261217), per-cell wins, edge/interior
     Cov90, Candidate 1/2/3 bar verdicts, and 122-image inference runtime/clip totals
     strictly from raw CSV/CSV.GZ logs.
  3. Recomputes all blind 122-image macro metrics (7 methods x 9 metrics), 30-cell paired
     bootstrap 95% CIs (B=10,000, seed=20261216), 25 non-cutoff vs 5 cutoff splits, and
     diagnostic cells strictly from verbatim server JSON logs.
  4. Asserts every judge-facing table and prose number in `better_method/RESULTS.md`,
     docs in `better_method/RESULTS.md` and `PREREG.md`,
     and blind-look ledger rows in `better_method/BLIND_LOOKS.md` and root `BLIND_LOOKS.md`.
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
import re
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SPIKE = HERE.parent
REPO = SPIKE.parent.parent
LOGS = HERE / "logs"
V4_LOGS = SPIKE / "v4_blocker_fixes" / "logs"

DATASETS = ("afm_height", "pfm_amplitude", "topography", "kpfm", "stem")
MASK_KINDS = ("blobs", "cutoff", "dropped_pixels", "lakes", "random_lines", "scan_lines")
N_IMAGES = {"afm_height": 21, "pfm_amplitude": 21, "topography": 51, "kpfm": 10, "stem": 19}
METRICS = ("psnr", "ssim", "nrmse", "nmae", "pearson", "crps", "calib_error", "coverage_90", "unc_err_corr")
OFFLINE_ARMS = (
    "trust_the_fill_v4", "pnp_drunet_v4", "gp_matern_2d_mlfit", "kalman_noB_uq", "biharmonic_pnp_drunet_eqcut",
    "stack_gp", "stack_gp_pnp_drunet", "gp_mlfit_pnp_drunet", "tier1_depthcal", "gp_mlfit_depthcal",
)
BLIND_METHODS = (
    "stack_gp_pnp_drunet", "gp_mlfit_pnp_drunet", "pnp_drunet_v4", "gp_matern_2d_mlfit", "trust_the_fill_v4",
    "biharmonic_pnp_drunet_eqcut", "kalman_rts_fixed_spatial_uq", "kalman_rts_fixed",
)
METHOD_NAME = "stack_gp_pnp_drunet"
CONTROL_NAME = "gp_mlfit_pnp_drunet"
FROZEN_METHOD_COMMIT = "54aa81be24192f8bf7cf381884b474c8ad606b4c"
FROZEN_CONTROL_COMMIT = "ca68fc54641a8efb3da4dc98bd51edaffa20deee"
FROZEN_STATE_SHA256 = "ebafe4afd74c74bdea135380fa1ee6a5e5f24f6260f9dbd4feddb067498ec156"
OFF_BOOT_B = 10_000
OFF_BOOT_SEED = 20261217
BLIND_BOOT_B = 10_000
BLIND_BOOT_SEED = 20261216

MANIFEST_SHA256 = "ff5517e04bc2e12987df94b404dbb821ad7ce68639a9b53d0ebef704292b507f"


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
         "fifteen sixteen seventeen eighteen nineteen").split()
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")


def _int_words(n: int) -> str:
    if not 0 <= n <= 999:
        raise ValueError(f"spoken-number helper covers 0..999, got {n}")
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("-" + _ONES[n % 10] if n % 10 else "")
    rest = n % 100
    return _ONES[n // 100] + " hundred" + (" " + _int_words(rest) if rest else "")


def _spoken(printed: str) -> str:
    """Read-aloud form used in the video script: '29.76' -> 'twenty-nine point seven six', '122' -> 'one hundred twenty-two'."""
    if not re.fullmatch(r"\d+(?:\.\d+)?", printed):
        raise ValueError(f"cannot speak {printed!r}")
    whole, _, frac = printed.partition(".")
    out = _int_words(int(whole))
    if frac:
        out += " point " + " ".join(_ONES[int(c)] for c in frac)
    return out


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def _blind_path(method: str, ds: str) -> Path:
    if method in (METHOD_NAME, CONTROL_NAME):
        return LOGS / f"server_{ds}_{method}.json"
    if method in ("pnp_drunet_v4", "trust_the_fill_v4", "gp_matern_2d_mlfit", "biharmonic_pnp_drunet_eqcut"):
        return V4_LOGS / f"server_{ds}_{method}.json"
    if method == "kalman_rts_fixed_spatial_uq":
        return SPIKE / "fairness_equal_uq" / "logs" / f"server_{ds}_{method}.json"
    if method == "kalman_rts_fixed":
        return SPIKE / "logs" / f"server_{ds}_{method}.json"
    raise ValueError(method)


def pinned_files() -> list[Path]:
    """Raw logs and frozen code only (deliberately excludes summary JSONs for M1b)."""
    files = [
        HERE / "PREREG.md",
        HERE / "PREREG_F4.md",
        HERE / "PREREG_127B.md",
        HERE / "PREREG_SIGMAGP.md",
        HERE / "f4_mnar_cal.py",
        HERE / "run_offline_better.py",
        HERE / "run_ood_127b_better.py",
        HERE / "run_kq9_better.py",
        HERE / "run_sigmagp_study.py",
        HERE / "analyze_127b.py",
        HERE / "analyze_sigmagp.py",
        HERE / "depth_cal.py",
        HERE / "analyze_better.py",
        HERE / "eval_blind_better.py",
        HERE / "run_stage_b_control.py",
        HERE / "run_stage_c_checks.py",
        LOGS / "offline_396_better_per_case.csv.gz",
        LOGS / "offline_396_gp_control_ana_per_case.csv.gz",
        LOGS / "offline_stage_c_nlf_zero_per_case.csv.gz",
        LOGS / "offline_396_f4_per_case.csv.gz",
        LOGS / "offline_mnar_f4_25_per_case.csv",
        LOGS / "ood_127b_disjointness_check.csv",
        LOGS / "ood_127b_better_per_case.csv.gz",
        LOGS / "offline_396_sigmagp_per_case.csv.gz",
        LOGS / "ood_34_mar_sigmagp_per_case.csv.gz",
        LOGS / "kq9_better_noise_sweep.csv",
        LOGS / "thread_determinism_and_cpu_parity.csv",
        LOGS / "gp_mlfit_cpu_timing_15img.csv",
        LOGS / "fallback_audit_122_blind.csv",
        LOGS / "fallback_audit_396_offline.csv.gz",
        LOGS / "infer_122_per_image.csv",
        LOGS / "infer_122_gp_control_per_image.csv",
        LOGS / "server_query_log_better.json",
    ]
    for m in BLIND_METHODS:
        for ds in DATASETS:
            files.append(_blind_path(m, ds))
    for ds in DATASETS:
        files.append(HERE / "preds_122" / f"{ds}_{METHOD_NAME}.npz")
        files.append(HERE / "preds_122_gp_control" / f"{ds}_{CONTROL_NAME}.npz")
    return files


def verify_manifest() -> int:
    mpath = LOGS / "SHA256SUMS.json"
    _req(mpath.exists(), f"Missing manifest {mpath}")
    got_m = _sha256(mpath)
    _req(got_m == MANIFEST_SHA256, f"SHA256SUMS.json digest {got_m} != pinned {MANIFEST_SHA256}")
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    files = pinned_files()
    expected_keys = sorted(str(p.relative_to(SPIKE)) for p in files)
    _req(sorted(manifest.keys()) == expected_keys, "SHA256SUMS.json key set mismatch")
    for p in files:
        rel = str(p.relative_to(SPIKE))
        _req(p.exists(), f"Missing pinned file: {rel}")
        _req(_sha256(p) == manifest[rel], f"SHA-256 mismatch: {rel}")
    return len(files)


def write_manifest() -> str:
    manifest = {str(p.relative_to(SPIKE)): _sha256(p) for p in pinned_files()}
    mpath = LOGS / "SHA256SUMS.json"
    mpath.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return _sha256(mpath)


def _better(metric: str, a: float, b: float) -> int:
    if metric == "coverage_90":
        a, b = -abs(a - 0.90), -abs(b - 0.90)
    elif metric in ("nrmse", "nmae", "crps", "calib_error"):
        a, b = -a, -b
    return 1 if a > b else (-1 if a < b else 0)


def _paired_boot_cells(av: list[float], bv: list[float], metric: str) -> dict[str, Any]:
    diffs = [a - b for a, b in zip(av, bv)]
    n = len(diffs)
    rng = random.Random(BLIND_BOOT_SEED)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(BLIND_BOOT_B))
    w = sum(1 for a, b in zip(av, bv) if _better(metric, a, b) > 0)
    l = sum(1 for a, b in zip(av, bv) if _better(metric, a, b) < 0)
    return {
        "diff": _mean(diffs),
        "lo": boots[int(0.025 * BLIND_BOOT_B)],
        "hi": boots[int(0.975 * BLIND_BOOT_B)],
        "w": w, "t": n - w - l, "l": l, "n": n,
    }


class OfflineBoot:
    """Fast stdlib stratified 81-source clustered bootstrap over 30 cells."""

    def __init__(self, ref_rows: dict[str, dict[str, str]]):
        self.case_ids = sorted(ref_rows)
        rows = [ref_rows[c] for c in self.case_ids]
        self.cells = sorted({(r["dataset"], r["mask_kind"]) for r in rows})
        _req(len(self.cells) == 30, f"Expected 30 offline cells, got {len(self.cells)}")
        cell_map = {c: i for i, c in enumerate(self.cells)}
        self.cell_of_case = [cell_map[(r["dataset"], r["mask_kind"])] for r in rows]
        self.cell_counts = [0] * 30
        for ci in self.cell_of_case:
            self.cell_counts[ci] += 1

        cutoff_src = {r["source_id"] for r in rows if r["case_id"].endswith("__cutoff_sub")}
        self.sources = sorted({r["source_id"] for r in rows})
        _req(len(self.sources) == 81, f"Expected 81 sources, got {len(self.sources)}")
        src_map = {s: i for i, s in enumerate(self.sources)}
        self.src_of_case = [src_map[r["source_id"]] for r in rows]

        ds_of_src = {r["source_id"]: r["dataset"] for r in rows}
        strata_map: dict[tuple[str, bool], list[int]] = defaultdict(list)
        for i, s in enumerate(self.sources):
            strata_map[(ds_of_src[s], s in cutoff_src)].append(i)
        strata = [strata_map[k] for k in sorted(strata_map)]
        _req(len(strata) == 10, f"Expected 10 strata, got {len(strata)}")

        # Precompute each source's (cell_idx, case_count) and draw B stratified source-count vectors
        src_cell_cnt: list[list[tuple[int, int]]] = []
        for s_idx in range(len(self.sources)):
            cc: dict[int, int] = defaultdict(int)
            for c_idx, sc in enumerate(self.src_of_case):
                if sc == s_idx:
                    cc[self.cell_of_case[c_idx]] += 1
            src_cell_cnt.append(list(cc.items()))
        self.src_cell_cnt = src_cell_cnt

        rng = random.Random(OFF_BOOT_SEED)
        self.draws: list[list[int]] = []
        self.dens: list[list[int]] = []
        for _ in range(OFF_BOOT_B):
            cnt = [0] * len(self.sources)
            for members in strata:
                m = len(members)
                for _j in range(m):
                    cnt[members[rng.randrange(m)]] += 1
            den = [0] * 30
            for s_idx, mult in enumerate(cnt):
                if mult:
                    for ci, nc in src_cell_cnt[s_idx]:
                        den[ci] += mult * nc
            _req(all(d > 0 for d in den), "Empty cell in bootstrap draw")
            self.draws.append(cnt)
            self.dens.append(den)

    def vec(self, arm_rows: dict[str, dict[str, str]], metric: str) -> list[float]:
        _req(sorted(arm_rows) == self.case_ids, "Arm case_ids mismatch")
        v = [float(arm_rows[c][metric]) for c in self.case_ids]
        _req(all(math.isfinite(x) for x in v), f"Non-finite {metric}")
        return v

    def cell_means(self, v: list[float]) -> list[float]:
        sums = [0.0] * 30
        for x, ci in zip(v, self.cell_of_case):
            sums[ci] += x
        return [sums[i] / self.cell_counts[i] for i in range(30)]

    def macro(self, v: list[float]) -> float:
        return _mean(self.cell_means(v))

    def diff_ci(self, va: list[float], vb: list[float]) -> tuple[float, float, float]:
        diffs = [a - b for a, b in zip(va, vb)]
        point = self.macro(diffs)
        # Precompute per-source per-cell diff sums
        src_cell_sum: list[list[tuple[int, float]]] = []
        for s_idx in range(len(self.sources)):
            cs: dict[int, float] = defaultdict(float)
            for c_idx, sc in enumerate(self.src_of_case):
                if sc == s_idx:
                    cs[self.cell_of_case[c_idx]] += diffs[c_idx]
            src_cell_sum.append(list(cs.items()))
        boots: list[float] = []
        for cnt, den in zip(self.draws, self.dens):
            num = [0.0] * 30
            for s_idx, mult in enumerate(cnt):
                if mult:
                    for ci, sv in src_cell_sum[s_idx]:
                        num[ci] += mult * sv
            boots.append(sum(num[i] / den[i] for i in range(30)) / 30.0)
        boots.sort()
        return point, boots[int(0.025 * OFF_BOOT_B)], boots[int(0.975 * OFF_BOOT_B)]

    def diff_ci_subset(self, va: list[float], vb: list[float], cell_idxs: list[int]) -> tuple[float, float, float]:
        diffs = [a - b for a, b in zip(va, vb)]
        cm = self.cell_means(diffs)
        point = _mean([cm[i] for i in cell_idxs])
        idx_set = set(cell_idxs)
        src_cell_sum: list[list[tuple[int, float]]] = []
        for s_idx in range(len(self.sources)):
            cs: dict[int, float] = defaultdict(float)
            for c_idx, sc in enumerate(self.src_of_case):
                if sc == s_idx and self.cell_of_case[c_idx] in idx_set:
                    cs[self.cell_of_case[c_idx]] += diffs[c_idx]
            src_cell_sum.append(list(cs.items()))
        k = float(len(cell_idxs))
        boots: list[float] = []
        for cnt, den in zip(self.draws, self.dens):
            num = [0.0] * 30
            for s_idx, mult in enumerate(cnt):
                if mult:
                    for ci, sv in src_cell_sum[s_idx]:
                        num[ci] += mult * sv
            boots.append(sum(num[i] / den[i] for i in cell_idxs) / k)
        boots.sort()
        return point, boots[int(0.025 * OFF_BOOT_B)], boots[int(0.975 * OFF_BOOT_B)]


def _kind_mean(arm_rows: dict[str, dict[str, str]], col: str, kind: str | None = None, dataset: str | None = None) -> tuple[float, int]:
    vals = []
    for r in arm_rows.values():
        if kind is not None and r["mask_kind"] != kind:
            continue
        if dataset is not None and r["dataset"] != dataset:
            continue
        raw = r[col]
        if raw in ("", "nan", "NaN"):
            continue
        fv = float(raw)
        if not math.isnan(fv):
            vals.append(fv)
    return (_mean(vals) if vals else float("nan")), len(vals)


def compute_all() -> dict[str, Any]:
    # 1. Raw offline 396-case CSV.GZ
    raw_txt = gzip.decompress((LOGS / "offline_396_better_per_case.csv.gz").read_bytes()).decode("utf-8")
    by_arm: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    n_rows = 0
    for r in csv.DictReader(io.StringIO(raw_txt)):
        by_arm[r["arm"]][r["case_id"]] = r
        n_rows += 1
    _req(n_rows == 396 * len(OFFLINE_ARMS), f"Expected {396 * len(OFFLINE_ARMS)} offline rows, got {n_rows}")
    _req(tuple(sorted(by_arm)) == tuple(sorted(OFFLINE_ARMS)), "Offline arm set mismatch")

    bt = OfflineBoot(by_arm["trust_the_fill_v4"])
    off_macro: dict[str, dict[str, float]] = {}
    for arm in OFFLINE_ARMS:
        mac = {k: bt.macro(bt.vec(by_arm[arm], k)) for k in METRICS}
        mac["seconds_mean"] = _mean([float(r["seconds"]) for r in by_arm[arm].values()])
        off_macro[arm] = mac

    off_pairs = [
        ("stack_gp", "gp_matern_2d_mlfit"),
        ("stack_gp", "trust_the_fill_v4"),
        ("stack_gp_pnp_drunet", "gp_mlfit_pnp_drunet"),
        ("stack_gp_pnp_drunet", "gp_matern_2d_mlfit"),
        ("stack_gp_pnp_drunet", "pnp_drunet_v4"),
        ("gp_mlfit_pnp_drunet", "pnp_drunet_v4"),
        ("tier1_depthcal", "trust_the_fill_v4"),
        ("gp_mlfit_depthcal", "gp_matern_2d_mlfit"),
    ]
    off_diff: dict[str, dict[str, Any]] = {}
    for a, b in off_pairs:
        key = f"{a} - {b}"
        dp = [x - y for x, y in zip(bt.cell_means(bt.vec(by_arm[a], "psnr")), bt.cell_means(bt.vec(by_arm[b], "psnr")))]
        dc = [x - y for x, y in zip(bt.cell_means(bt.vec(by_arm[a], "crps")), bt.cell_means(bt.vec(by_arm[b], "crps")))]
        wi = min(range(30), key=lambda i: dp[i])
        off_diff[key] = {
            "psnr": bt.diff_ci(bt.vec(by_arm[a], "psnr"), bt.vec(by_arm[b], "psnr")),
            "crps": bt.diff_ci(bt.vec(by_arm[a], "crps"), bt.vec(by_arm[b], "crps")),
            "calib_error": bt.diff_ci(bt.vec(by_arm[a], "calib_error"), bt.vec(by_arm[b], "calib_error")),
            "psnr_wins": sum(1 for x in dp if x > 0),
            "crps_wins": sum(1 for x in dc if x < 0),
            "worst_cell": f"{bt.cells[wi][0]}/{bt.cells[wi][1]}",
            "worst_psnr": dp[wi],
        }

    # Edge / interior Cov90
    ei: dict[str, dict[str, tuple[float, int]]] = {}
    for arm in OFFLINE_ARMS:
        e: dict[str, tuple[float, int]] = {}
        for kind in ("lakes", "scan_lines", "blobs"):
            for col in ("cov90_edge", "cov90_interior"):
                e[f"{kind}/{col}"] = _kind_mean(by_arm[arm], col, kind=kind)
        for ds in DATASETS:
            e[f"{ds}/cov90_interior"] = _kind_mean(by_arm[arm], "cov90_interior", dataset=ds)
        ei[arm] = e

    # Pre-registered bar verdicts
    p1 = off_diff["stack_gp - gp_matern_2d_mlfit"]["psnr"]
    c1 = off_diff["stack_gp - gp_matern_2d_mlfit"]["crps"]
    c1_t1 = off_diff["stack_gp - trust_the_fill_v4"]["crps"][0]
    w1_t1 = off_diff["stack_gp - trust_the_fill_v4"]["worst_psnr"]
    ce1 = off_macro["stack_gp"]["calib_error"] - off_macro["trust_the_fill_v4"]["calib_error"]
    cand1_pass = all([
        p1[0] >= 0.15 and p1[1] > 0,
        c1[0] < 0 and c1[2] < 0,
        c1_t1 <= 0,
        w1_t1 >= -0.10,
        0.88 <= off_macro["stack_gp"]["coverage_90"] <= 0.92 and ce1 <= 0.003,
    ])
    cand1_kill = p1[0] < 0.05 or (p1[1] <= 0 <= p1[2] and c1[1] <= 0 <= c1[2])
    v1 = "PASS" if cand1_pass else ("KILL" if cand1_kill else "FAIL")

    p2 = off_diff["stack_gp_pnp_drunet - gp_mlfit_pnp_drunet"]["psnr"]
    c2 = off_diff["stack_gp_pnp_drunet - gp_mlfit_pnp_drunet"]["crps"]
    p2g = off_diff["stack_gp_pnp_drunet - gp_matern_2d_mlfit"]["psnr"]
    ce2 = off_macro["stack_gp_pnp_drunet"]["calib_error"] - off_macro["pnp_drunet_v4"]["calib_error"]
    cand2_pass = all([
        p2[0] >= 0.10 and p2[1] > 0,
        c2[0] < 0 and c2[2] < 0,
        p2g[0] >= 0.25,
        0.88 <= off_macro["stack_gp_pnp_drunet"]["coverage_90"] <= 0.92 and ce2 <= 0.003,
    ])
    cand2_kill = (not (p2[1] > 0)) and (not (c2[2] < 0))
    v2 = "PASS" if cand2_pass else ("KILL" if cand2_kill else "FAIL")

    il = ei["tier1_depthcal"]["lakes/cov90_interior"][0]
    isc = ei["tier1_depthcal"]["scan_lines/cov90_interior"][0]
    gain3 = 0.5 * ((il - ei["trust_the_fill_v4"]["lakes/cov90_interior"][0]) + (isc - ei["trust_the_fill_v4"]["scan_lines/cov90_interior"][0]))
    ce3 = off_macro["tier1_depthcal"]["calib_error"] - off_macro["trust_the_fill_v4"]["calib_error"]
    cr3 = off_macro["tier1_depthcal"]["crps"] / off_macro["trust_the_fill_v4"]["crps"] - 1.0
    el3 = ei["tier1_depthcal"]["lakes/cov90_edge"][0]
    es3 = ei["tier1_depthcal"]["scan_lines/cov90_edge"][0]
    cand3_pass = all([il >= 0.87 and isc >= 0.87, ce3 <= 0.002, cr3 <= 0.005, el3 <= 0.96 and es3 <= 0.96])
    cand3_kill = gain3 < 0.015 or cr3 > 0.005
    v3 = "PASS" if cand3_pass else ("KILL" if cand3_kill else "FAIL")
    _req((v1, v2, v3) == ("FAIL", "PASS", "FAIL"), f"Unexpected bar verdicts: {(v1, v2, v3)}")

    # 2. Raw 122-image blind inference CSV
    inf_rows = list(csv.DictReader((LOGS / "infer_122_per_image.csv").open(encoding="utf-8")))
    _req(len(inf_rows) == 122, f"Expected 122 infer rows, got {len(inf_rows)}")
    secs = [float(r["seconds"]) for r in inf_rows]
    wgp = [float(r["w_gp"]) for r in inf_rows if r["w_gp"] not in ("", "nan", "NaN")]
    wpnp = [float(r["w_pnp"]) for r in inf_rows]
    use_cal_ok = sum(int(r["use_cal"]) for r in inf_rows)
    reset_ok = sum(int(r["reset_ok"]) for r in inf_rows)
    at_bound = sum(int(r["at_bound_px"]) for r in inf_rows)
    tot_miss = sum(int(r["n_missing"]) for r in inf_rows)
    _req(use_cal_ok == 122 and reset_ok == 122, f"use_cal={use_cal_ok}, reset_ok={reset_ok}")
    _req(len(wgp) == 104, f"Expected 104 non-cutoff images, got {len(wgp)}")
    infer_stats = {
        "n": 122, "mean_s": _mean(secs), "median_s": statistics.median(secs), "max_s": max(secs),
        "sum_s": sum(secs), "at_bound_px": at_bound, "total_missing_px": tot_miss,
        "w_gp_mean": _mean(wgp), "w_gp_median": statistics.median(wgp),
        "w_pnp_mean": _mean(wpnp), "w_pnp_median": statistics.median(wpnp),
        "at_bound_afm": sum(int(r["at_bound_px"]) for r in inf_rows if r["dataset"] == "afm_height"),
        "at_bound_topo": sum(int(r["at_bound_px"]) for r in inf_rows if r["dataset"] == "topography"),
    }

    # 1b. Stage B equal-wrapper offline control (gp_mlfit_pnp_drunet w/ ana_own=gp_sd)
    raw_ctl_ana = gzip.decompress((LOGS / "offline_396_gp_control_ana_per_case.csv.gz").read_bytes()).decode("utf-8")
    ctl_ana_rows = {r["case_id"]: r for r in csv.DictReader(io.StringIO(raw_ctl_ana))}
    _req(len(ctl_ana_rows) == 396, f"Expected 396 Stage B offline rows, got {len(ctl_ana_rows)}")
    ctl_ana_macro = {k: bt.macro(bt.vec(ctl_ana_rows, k)) for k in METRICS}
    ctl_ana_macro["seconds_mean"] = _mean([float(r["seconds"]) for r in ctl_ana_rows.values()])
    dp_ca = [x - y for x, y in zip(bt.cell_means(bt.vec(by_arm[METHOD_NAME], "psnr")), bt.cell_means(bt.vec(ctl_ana_rows, "psnr")))]
    dc_ca = [x - y for x, y in zip(bt.cell_means(bt.vec(by_arm[METHOD_NAME], "crps")), bt.cell_means(bt.vec(ctl_ana_rows, "crps")))]
    off_ctl_ana_diff = {
        "psnr": bt.diff_ci(bt.vec(by_arm[METHOD_NAME], "psnr"), bt.vec(ctl_ana_rows, "psnr")),
        "crps": bt.diff_ci(bt.vec(by_arm[METHOD_NAME], "crps"), bt.vec(ctl_ana_rows, "crps")),
        "calib_error": bt.diff_ci(bt.vec(by_arm[METHOD_NAME], "calib_error"), bt.vec(ctl_ana_rows, "calib_error")),
        "unc_err_corr": bt.diff_ci(bt.vec(by_arm[METHOD_NAME], "unc_err_corr"), bt.vec(ctl_ana_rows, "unc_err_corr")),
        "psnr_wins": sum(1 for x in dp_ca if x > 0),
        "crps_wins": sum(1 for x in dc_ca if x < 0),
    }

    # 1c. Stage C #8 fallback audit & #9 nlf=0 offline confirming check
    fb_blind = list(csv.DictReader((LOGS / "fallback_audit_122_blind.csv").open(encoding="utf-8")))
    fb_off = list(csv.DictReader(io.StringIO(gzip.decompress((LOGS / "fallback_audit_396_offline.csv.gz").read_bytes()).decode("utf-8"))))
    _req(len(fb_blind) == 122 and len(fb_off) == 396, f"Fallback audit counts: {len(fb_blind)}, {len(fb_off)}")
    fb_cols = ("norm_std_zero", "norm_iqr_zero", "norm_zero_var", "slsqp_fail_fallback", "slsqp_sum_zero",
               "dir_noise_both_none", "dir_noise_one_none", "gp_chol_fail")
    fb_blind_tot = sum(int(r[c]) for r in fb_blind for c in fb_cols)
    fb_off_tot = sum(int(r[c]) for r in fb_off for c in fb_cols)
    _req(fb_blind_tot == 0 and fb_off_tot == 0, f"Non-zero quiet fallback count: blind={fb_blind_tot}, off={fb_off_tot}")

    raw_nlf0 = gzip.decompress((LOGS / "offline_stage_c_nlf_zero_per_case.csv.gz").read_bytes()).decode("utf-8")
    nlf0_by_arm: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    for r in csv.DictReader(io.StringIO(raw_nlf0)):
        nlf0_by_arm[r["arm"]][r["case_id"]] = r
    _req(len(nlf0_by_arm["trust_the_fill_v4_nlf0"]) == 270 and len(nlf0_by_arm["stack_gp_pnp_drunet_nlf0"]) == 270, "Expected 270 nlf=0 rows per arm")
    nlf0_stats: dict[str, dict[str, float]] = {}
    for base_a, ab_a in (("trust_the_fill_v4", "trust_the_fill_v4_nlf0"), ("stack_gp_pnp_drunet", "stack_gp_pnp_drunet_nlf0")):
        hyb = {cid: nlf0_by_arm[ab_a].get(cid, r) for cid, r in by_arm[base_a].items()}
        nlf0_stats[base_a] = {
            f"d_{k}": bt.macro(bt.vec(hyb, k)) - bt.macro(bt.vec(by_arm[base_a], k))
            for k in ("crps", "calib_error", "coverage_90", "unc_err_corr")
        }

    # 1d. Stage D (F4) offline side study verification (PREREG_F4 bars)
    f4_mnar = list(csv.DictReader((LOGS / "offline_mnar_f4_25_per_case.csv").open(encoding="utf-8")))
    _req(len(f4_mnar) == 50, f"Expected 50 F4 MNAR rows (25x2), got {len(f4_mnar)}")
    f4_mnar_cov: dict[str, dict[str, float]] = defaultdict(dict)
    for arm_f in ("stack_gp_pnp_drunet", "stack_gp_pnp_drunet_f4"):
        for ds in DATASETS:
            grp = [float(r["coverage_90"]) for r in f4_mnar if r["arm"] == arm_f and r["dataset"] == ds]
            _req(len(grp) == 5, f"F4 MNAR {arm_f}/{ds}: expected 5 rows")
            f4_mnar_cov[arm_f][ds] = _mean(grp)
    raw_f4_mar = gzip.decompress((LOGS / "offline_396_f4_per_case.csv.gz").read_bytes()).decode("utf-8")
    f4_mar: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    for r in csv.DictReader(io.StringIO(raw_f4_mar)):
        f4_mar[r["arm"]][r["case_id"]] = r
    _req(len(f4_mar["stack_gp_pnp_drunet_f4"]) == 396, "Expected 396 F4 MAR rows")
    f4_crps_pct = 100.0 * (bt.macro(bt.vec(f4_mar["stack_gp_pnp_drunet_f4"], "crps")) / bt.macro(bt.vec(f4_mar["stack_gp_pnp_drunet"], "crps")) - 1.0)
    f4_pass = (f4_mnar_cov["stack_gp_pnp_drunet_f4"]["afm_height"] >= 0.85
               and f4_mnar_cov["stack_gp_pnp_drunet_f4"]["topography"] >= 0.85
               and f4_crps_pct <= 1.0)
    _req(not f4_pass, "Unexpected F4 pass")

    # 3. Raw blind server ledger (10 calls: 5 stack_gp_pnp_drunet + 5 gp_mlfit_pnp_drunet) + 8-method server JSONs
    ledger = json.loads((LOGS / "server_query_log_better.json").read_text(encoding="utf-8"))
    _req(len(ledger) == 10, f"Expected 10 blind ledger rows, got {len(ledger)}")
    for idx_r, row in enumerate(ledger):
        _req(row["status"] == "ok" and row["attempts"] == 1, f"Bad ledger row: {row}")
        want_m = METHOD_NAME if idx_r < 5 else CONTROL_NAME
        want_c = FROZEN_METHOD_COMMIT if idx_r < 5 else FROZEN_CONTROL_COMMIT
        _req(row["method"] == want_m and row["method_commit"] == want_c, f"Ledger row {idx_r+1} method/commit mismatch")
        lf = LOGS / row["log_file"]
        _req(_sha256(lf) == row["log_sha256"], f"Ledger log_sha256 mismatch for {lf.name}")

    blind_cells: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    blind_macro: dict[str, dict[str, float]] = {}
    for m in BLIND_METHODS:
        blind_cells[m] = {}
        by_ds: dict[str, dict[str, float]] = {}
        for ds in DATASETS:
            rec = json.loads(_blind_path(m, ds).read_text(encoding="utf-8"))
            resp = rec["server_response"]
            _req(rec.get("maps_per_group", 0) == 0 and not resp.get("maps"), f"{m}/{ds}: maps present")
            if m in (METHOD_NAME, CONTROL_NAME):
                want_c = FROZEN_METHOD_COMMIT if m == METHOD_NAME else FROZEN_CONTROL_COMMIT
                _req(rec["method_commit"] == want_c, f"{m}/{ds}: commit mismatch")
                _req(rec["frozen_state_dict_sha256"] == FROZEN_STATE_SHA256, f"{m}/{ds}: weight SHA mismatch")
                _req(rec["weight_sha_checks_passed"] == 2 * N_IMAGES[ds], f"{m}/{ds}: weight check count mismatch")
            ov = resp["overall"]
            _req(int(ov["n"]) == N_IMAGES[ds], f"{m}/{ds}: n mismatch")
            blind_cells[m][ds] = {mk: {k: float(resp["by_group"][mk][k]) for k in METRICS} for mk in MASK_KINDS}
            for k in METRICS:
                gm = _mean([blind_cells[m][ds][mk][k] for mk in MASK_KINDS])
                _req(math.isclose(gm, float(ov[k]), rel_tol=1e-9, abs_tol=1e-9), f"{m}/{ds}/{k}: overall != mean(by_group)")
            by_ds[ds] = {k: float(ov[k]) for k in METRICS}
        blind_macro[m] = {k: _mean([by_ds[ds][k] for ds in DATASETS]) for k in METRICS}

    blind_pairs = [
        (METHOD_NAME, CONTROL_NAME),
        (METHOD_NAME, "gp_matern_2d_mlfit"),
        (METHOD_NAME, "pnp_drunet_v4"),
        (METHOD_NAME, "trust_the_fill_v4"),
        (METHOD_NAME, "biharmonic_pnp_drunet_eqcut"),
        (METHOD_NAME, "kalman_rts_fixed_spatial_uq"),
        (METHOD_NAME, "kalman_rts_fixed"),
        (CONTROL_NAME, "pnp_drunet_v4"),
        ("pnp_drunet_v4", "gp_matern_2d_mlfit"),
    ]
    blind_boot: dict[str, dict[str, Any]] = {}
    for a, b in blind_pairs:
        pkey = f"{a} - {b}"
        blind_boot[pkey] = {}
        for k in ("psnr", "ssim", "crps", "calib_error", "coverage_90", "unc_err_corr"):
            av = [blind_cells[a][ds][mk][k] for ds in DATASETS for mk in MASK_KINDS]
            bv = [blind_cells[b][ds][mk][k] for ds in DATASETS for mk in MASK_KINDS]
            blind_boot[pkey][k] = _paired_boot_cells(av, bv, k)

    split_25_5: dict[str, dict[str, Any]] = {}
    for a, b in ((METHOD_NAME, CONTROL_NAME), (METHOD_NAME, "gp_matern_2d_mlfit"), (METHOD_NAME, "pnp_drunet_v4")):
        pkey = f"{a} - {b}"
        split_25_5[pkey] = {}
        for name, mks in (("non_cutoff_25", [mk for mk in MASK_KINDS if mk != "cutoff"]), ("cutoff_5", ["cutoff"])):
            split_25_5[pkey][name] = {
                k: _paired_boot_cells(
                    [blind_cells[a][ds][mk][k] for ds in DATASETS for mk in mks],
                    [blind_cells[b][ds][mk][k] for ds in DATASETS for mk in mks],
                    k,
                )
                for k in ("psnr", "crps", "unc_err_corr")
            }

    diag_cells = [
        ("afm_height", "scan_lines"), ("afm_height", "blobs"), ("afm_height", "dropped_pixels"),
        ("afm_height", "lakes"), ("pfm_amplitude", "blobs"), ("stem", "cutoff"),
    ]
    diag = {
        f"{ds}/{mk}": {
            "gp": blind_cells["gp_matern_2d_mlfit"][ds][mk]["psnr"],
            "t2": blind_cells["pnp_drunet_v4"][ds][mk]["psnr"],
            "c2": blind_cells[METHOD_NAME][ds][mk]["psnr"],
        }
        for ds, mk in diag_cells
    }

    # Stage A disjoint 34-scan 1.27-B OOD verification strictly from raw CSV.GZ
    ood_raw = gzip.decompress((LOGS / "ood_127b_better_per_case.csv.gz").read_bytes()).decode("utf-8")
    ood_rows = list(csv.DictReader(io.StringIO(ood_raw)))
    _req(len(ood_rows) == 1088, f"Expected 1088 OOD 1.27-B rows (136 x 8), got {len(ood_rows)}")
    _req(max(float(r["org_vs_loc_maxdiff"]) for r in ood_rows) < 1e-12, "Challenge scorer vs local metric diff exceeded 1e-12 on 1.27-B")
    ood_by_m: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in ood_rows:
        ood_by_m[r["method"]].append(r)
    ood_arms = (
        METHOD_NAME, CONTROL_NAME, "pnp_drunet_v4", "trust_the_fill_v4",
        "gp_matern_2d_mlfit", "kalman_rts_fixed", "kalman_noB_uq", "constant_floor",
    )
    mar_regs = ("tilted_dropouts_35", "elliptical_voids", "cutoff_22")
    ood_mar_macro: dict[str, dict[str, float]] = {}
    for m_name in ood_arms:
        sub = [r for r in ood_by_m[m_name] if r["regime"] in mar_regs]
        scans = sorted({r["scan_id"] for r in sub})
        _req(len(scans) == 34 and len(sub) == 102, f"OOD MAR scan/case count mismatch for {m_name}")
        ood_mar_macro[m_name] = {
            k: _mean([_mean([float(r[k]) for r in sub if r["scan_id"] == s]) for s in scans])
            for k in METRICS
        }

    def _ood_pair(a_name: str, b_name: str, k: str, regs: tuple[str, ...]) -> dict[str, Any]:
        by_a: dict[str, list[float]] = defaultdict(list)
        by_b: dict[str, list[float]] = defaultdict(list)
        ca: dict[str, float] = {}
        cb: dict[str, float] = {}
        for r in ood_by_m[a_name]:
            if r["regime"] in regs:
                v = float(r[k]); by_a[r["scan_id"]].append(v); ca[r["case_id"]] = v
        for r in ood_by_m[b_name]:
            if r["regime"] in regs:
                v = float(r[k]); by_b[r["scan_id"]].append(v); cb[r["case_id"]] = v
        scans = sorted(by_a)
        cases = sorted(ca)
        lower = k in ("nrmse", "nmae", "crps", "calib_error", "coverage_90")
        if k == "coverage_90":
            sa = [abs(_mean(by_a[s]) - 0.90) for s in scans]
            sb = [abs(_mean(by_b[s]) - 0.90) for s in scans]
            sw = sum(1 for a, b in zip(sa, sb) if a < b)
            sl = sum(1 for a, b in zip(sa, sb) if a > b)
            cw = sum(1 for c in cases if abs(ca[c] - 0.90) < abs(cb[c] - 0.90))
            cl = sum(1 for c in cases if abs(ca[c] - 0.90) > abs(cb[c] - 0.90))
        else:
            sa = [_mean(by_a[s]) for s in scans]
            sb = [_mean(by_b[s]) for s in scans]
            if lower:
                sw = sum(1 for a, b in zip(sa, sb) if a < b); sl = sum(1 for a, b in zip(sa, sb) if a > b)
                cw = sum(1 for c in cases if ca[c] < cb[c]); cl = sum(1 for c in cases if ca[c] > cb[c])
            else:
                sw = sum(1 for a, b in zip(sa, sb) if a > b); sl = sum(1 for a, b in zip(sa, sb) if a < b)
                cw = sum(1 for c in cases if ca[c] > cb[c]); cl = sum(1 for c in cases if ca[c] < cb[c])
        diffs = [a - b for a, b in zip(sa, sb)]
        rng = random.Random(OFF_BOOT_SEED)
        n = len(diffs)
        boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(OFF_BOOT_B))
        lo, hi = boots[int(0.025 * OFF_BOOT_B)], boots[int(0.975 * OFF_BOOT_B)]
        verd = ("WIN" if hi < 0 else ("LOSS" if lo > 0 else "TIE")) if lower else ("WIN" if lo > 0 else ("LOSS" if hi < 0 else "TIE"))
        return {
            "raw_a": _mean([_mean(by_a[s]) for s in scans]),
            "raw_b": _mean([_mean(by_b[s]) for s in scans]),
            "diff": _mean(diffs), "lo": lo, "hi": hi, "verdict": verd,
            "sw": sw, "st": n - sw - sl, "sl": sl, "cw": cw, "ct": len(cases) - cw - cl, "cl": cl,
        }

    ood_mar_pair = {k: _ood_pair(METHOD_NAME, CONTROL_NAME, k, mar_regs) for k in METRICS}
    ood_mnar_psnr = _ood_pair(METHOD_NAME, CONTROL_NAME, "psnr", ("mnar_sigmoid_20",))
    ood_kal_crps = _ood_pair(METHOD_NAME, "kalman_rts_fixed", "crps", mar_regs)
    ood_kal_nob = {k: _ood_pair(METHOD_NAME, "kalman_noB_uq", k, mar_regs) for k in ("calib_error", "coverage_90", "unc_err_corr")}

    # Disjointness CSV, KQ9 noise-in-truth CSV, thread determinism CSV, and gp_mlfit 15-img timing CSV
    dis_rows = list(csv.DictReader((LOGS / "ood_127b_disjointness_check.csv").open(encoding="utf-8")))
    _req(sum(int(r["included"]) for r in dis_rows) == 34, "Expected 34 included OOD scans in disjointness CSV")
    _req(max(max(float(r["max_pix_ncc_122"]), float(r["max_fft_ncc_122"])) for r in dis_rows if r["included"] == "1") < 0.90, "OOD scan >= 0.90 NCC")

    kq9_rows = list(csv.DictReader((LOGS / "kq9_better_noise_sweep.csv").open(encoding="utf-8")))
    _req(len(kq9_rows) == 150, f"Expected 150 KQ9 noise_in_truth rows, got {len(kq9_rows)}")
    kq9_k2_stack = _mean([float(r["psnr"]) for r in kq9_rows if r["noise_level"] == "k2.0" and r["method"] == METHOD_NAME])
    kq9_k2_ctl = _mean([float(r["psnr"]) for r in kq9_rows if r["noise_level"] == "k2.0" and r["method"] == CONTROL_NAME])

    td_rows = list(csv.DictReader((LOGS / "thread_determinism_and_cpu_parity.csv").open(encoding="utf-8")))
    _req(len(td_rows) == 5, f"Expected 5 thread determinism rows, got {len(td_rows)}")
    _req(max(float(r["t1_vs_t8_mu_maxabs"]) for r in td_rows) == 0.0 and max(float(r["t1_vs_t8_sd_maxabs"]) for r in td_rows) == 0.0, "Non-zero 1v8 thread diff")

    gpt_rows = list(csv.DictReader((LOGS / "gp_mlfit_cpu_timing_15img.csv").open(encoding="utf-8")))
    _req(len(gpt_rows) == 15, f"Expected 15 gp_mlfit timing rows, got {len(gpt_rows)}")
    gpt_s = [float(r["seconds"]) for r in gpt_rows]
    gp_timing = {"median": statistics.median(gpt_s), "mean": _mean(gpt_s), "max": max(gpt_s)}

    # Side study `sigma-gp` (development, strictly from raw per-case CSV.GZ logs)
    sg_off_raw = gzip.decompress((LOGS / "offline_396_sigmagp_per_case.csv.gz").read_bytes()).decode("utf-8")
    sg_off_rows = list(csv.DictReader(io.StringIO(sg_off_raw)))
    sg_off_by: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    for r in sg_off_rows:
        sg_off_by[r["arm"]][r["case_id"]] = r
    sg_frz = sg_off_by[METHOD_NAME]
    sg_var = sg_off_by["stack_gp_pnp_drunet_sigmagp"]
    sg_ctl = sg_off_by[CONTROL_NAME]
    _req(len(sg_frz) == 396 and len(sg_var) == 396, f"Expected 396 sigma-gp offline rows per arm, got {len(sg_frz)}/{len(sg_var)}")
    noncut_idxs = [i for i, (_, mk) in enumerate(bt.cells) if mk != "cutoff"]
    _req(len(noncut_idxs) == 25, "Expected 25 non-cutoff cells")

    sg_off_macro: dict[str, dict[str, float]] = {}
    for arm_name, arm_d in ((METHOD_NAME, sg_frz), ("stack_gp_pnp_drunet_sigmagp", sg_var)):
        m30 = {k: bt.macro(bt.vec(arm_d, k)) for k in METRICS}
        ur_cm = bt.cell_means(bt.vec(arm_d, "unc_err_corr"))
        ur_nc = _mean([ur_cm[i] for i in noncut_idxs])
        lk_mean, lk_n = _kind_mean(arm_d, "cov90_interior", kind="lakes")
        _req(lk_n == 63, f"Expected 63 lakes cases for sigma-gp {arm_name}, got {lk_n}")
        sg_off_macro[arm_name] = {**m30, "noncut_ur": ur_nc, "lakes_cov90_interior": lk_mean}

    sg_d_ur_nc = bt.diff_ci_subset(bt.vec(sg_var, "unc_err_corr"), bt.vec(sg_frz, "unc_err_corr"), noncut_idxs)
    sg_ur_nc_cells_gt = sum(
        1 for i in noncut_idxs
        if bt.cell_means(bt.vec(sg_var, "unc_err_corr"))[i] > bt.cell_means(bt.vec(sg_frz, "unc_err_corr"))[i]
    )
    sg_d_ur_30 = bt.diff_ci(bt.vec(sg_var, "unc_err_corr"), bt.vec(sg_frz, "unc_err_corr"))
    sg_d_crps_30 = bt.diff_ci(bt.vec(sg_var, "crps"), bt.vec(sg_frz, "crps"))
    sg_crps_rel = sg_off_macro["stack_gp_pnp_drunet_sigmagp"]["crps"] / sg_off_macro[METHOD_NAME]["crps"] - 1.0
    sg_d_cal_30 = bt.diff_ci(bt.vec(sg_var, "calib_error"), bt.vec(sg_frz, "calib_error"))

    lk_cids = sorted(c for c, r in sg_frz.items() if r["mask_kind"] == "lakes")
    lk_diffs = [float(sg_var[c]["cov90_interior"]) - float(sg_frz[c]["cov90_interior"]) for c in lk_cids]
    lk_rng = random.Random(OFF_BOOT_SEED)
    lk_boots = sorted(sum(lk_diffs[lk_rng.randrange(len(lk_diffs))] for _ in range(len(lk_diffs))) / len(lk_diffs) for _ in range(OFF_BOOT_B))
    sg_d_lakes = (_mean(lk_diffs), lk_boots[int(0.025 * OFF_BOOT_B)], lk_boots[int(0.975 * OFF_BOOT_B)])

    sg_sub_cids = sorted(sg_ctl)
    sg_sub_srcs = sorted({sg_ctl[c]["source_id"] for c in sg_sub_cids})
    sg_sub_means: dict[str, dict[str, float]] = {}
    for arm_name, arm_d in ((METHOD_NAME, sg_frz), ("stack_gp_pnp_drunet_sigmagp", sg_var), (CONTROL_NAME, sg_ctl)):
        sg_sub_means[arm_name] = {
            k: _mean([float(arm_d[c][k]) for c in sg_sub_cids])
            for k in ("psnr", "crps", "calib_error", "coverage_90", "unc_err_corr")
        }

    # Secondary development row: 34-scan MAR (102 cases x 3 arms)
    sg_ood_raw = gzip.decompress((LOGS / "ood_34_mar_sigmagp_per_case.csv.gz").read_bytes()).decode("utf-8")
    sg_ood_rows = list(csv.DictReader(io.StringIO(sg_ood_raw)))
    _req(len(sg_ood_rows) == 306, f"Expected 306 sigma-gp OOD MAR rows (102 x 3), got {len(sg_ood_rows)}")
    sg_ood_by: dict[str, list[dict[str, str]]] = defaultdict(list)
    for r in sg_ood_rows:
        sg_ood_by[r["method"]].append(r)

    sg_max_dmu_off = max(float(r["max_abs_dmu"]) for r in sg_var.values())
    sg_max_dmu_ood = max(float(r["max_abs_dmu"]) for r in sg_ood_by["stack_gp_pnp_drunet_sigmagp"])
    sg_b0 = max(sg_max_dmu_off, sg_max_dmu_ood) == 0.0
    sg_b1 = sg_d_ur_nc[0] > 0.0 and sg_d_ur_nc[1] > 0.0
    sg_b2 = sg_crps_rel <= 0.005
    sg_b3 = sg_d_cal_30[0] <= 0.002
    sg_b4 = sg_off_macro["stack_gp_pnp_drunet_sigmagp"]["lakes_cov90_interior"] >= sg_off_macro[METHOD_NAME]["lakes_cov90_interior"]
    sg_verdict = "KEEP" if all((sg_b0, sg_b1, sg_b2, sg_b3, sg_b4)) else "DROP"
    _req(sg_verdict == "KEEP", f"Expected sigma-gp verdict KEEP, got {sg_verdict}")

    def _sg_ood_pair(a_name: str, b_name: str, k: str, regs: tuple[str, ...]) -> dict[str, Any]:
        by_a: dict[str, list[float]] = defaultdict(list)
        by_b: dict[str, list[float]] = defaultdict(list)
        for r in sg_ood_by[a_name]:
            if r["regime"] in regs:
                by_a[r["scan_id"]].append(float(r[k]))
        for r in sg_ood_by[b_name]:
            if r["regime"] in regs:
                by_b[r["scan_id"]].append(float(r[k]))
        scans = sorted(by_a)
        _req(len(scans) == 34 and scans == sorted(by_b), "sigma-gp OOD scan mismatch")
        lower = k in ("nrmse", "nmae", "crps", "calib_error", "coverage_90")
        if k == "coverage_90":
            sa = [abs(_mean(by_a[s]) - 0.90) for s in scans]
            sb = [abs(_mean(by_b[s]) - 0.90) for s in scans]
            sw = sum(1 for a, b in zip(sa, sb) if a < b)
            sl = sum(1 for a, b in zip(sa, sb) if a > b)
        else:
            sa = [_mean(by_a[s]) for s in scans]
            sb = [_mean(by_b[s]) for s in scans]
            if lower:
                sw = sum(1 for a, b in zip(sa, sb) if a < b); sl = sum(1 for a, b in zip(sa, sb) if a > b)
            else:
                sw = sum(1 for a, b in zip(sa, sb) if a > b); sl = sum(1 for a, b in zip(sa, sb) if a < b)
        diffs = [a - b for a, b in zip(sa, sb)]
        rng = random.Random(OFF_BOOT_SEED)
        n = len(diffs)
        boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(OFF_BOOT_B))
        lo, hi = boots[int(0.025 * OFF_BOOT_B)], boots[int(0.975 * OFF_BOOT_B)]
        verd = ("WIN" if hi < 0 else ("LOSS" if lo > 0 else "TIE")) if lower else ("WIN" if lo > 0 else ("LOSS" if hi < 0 else "TIE"))
        return {
            "raw_a": _mean([_mean(by_a[s]) for s in scans]),
            "raw_b": _mean([_mean(by_b[s]) for s in scans]),
            "diff": _mean(diffs), "lo": lo, "hi": hi, "verdict": verd,
            "sw": sw, "st": n - sw - sl, "sl": sl,
        }

    sg_ood_mar_macro: dict[str, dict[str, float]] = {}
    for m_name in (METHOD_NAME, "stack_gp_pnp_drunet_sigmagp", CONTROL_NAME):
        sub = [r for r in sg_ood_by[m_name] if r["regime"] in mar_regs]
        scans = sorted({r["scan_id"] for r in sub})
        sg_ood_mar_macro[m_name] = {
            k: _mean([_mean([float(r[k]) for r in sub if r["scan_id"] == s]) for s in scans])
            for k in ("psnr", "crps", "calib_error", "coverage_90", "unc_err_corr")
        }
    noncut_mar_regs = ("tilted_dropouts_35", "elliptical_voids")
    sg_ood_mar_vf = {k: _sg_ood_pair("stack_gp_pnp_drunet_sigmagp", METHOD_NAME, k, mar_regs) for k in ("psnr", "crps", "calib_error", "coverage_90", "unc_err_corr")}
    sg_ood_nc_vf = {k: _sg_ood_pair("stack_gp_pnp_drunet_sigmagp", METHOD_NAME, k, noncut_mar_regs) for k in ("coverage_90", "unc_err_corr")}
    sg_ood_nc_vc = _sg_ood_pair("stack_gp_pnp_drunet_sigmagp", CONTROL_NAME, "unc_err_corr", noncut_mar_regs)
    sg_ood_nc_fc = _sg_ood_pair(METHOD_NAME, CONTROL_NAME, "unc_err_corr", noncut_mar_regs)

    # Exact parity cross-check against committed ood_127b_better_per_case.csv.gz
    ref_ood_map = {(r["method"], r["case_id"]): r for r in ood_rows if r["regime"] in mar_regs}
    sg_ood_xcheck = max(
        abs(float(r[k]) - float(ref_ood_map[(r["method"], r["case_id"])][k]))
        for m_name in (METHOD_NAME, CONTROL_NAME)
        for r in sg_ood_by[m_name]
        for k in ("psnr", "crps", "calib_error", "coverage_90", "unc_err_corr")
    )
    _req(sg_ood_xcheck < 1e-12, f"sigma-gp OOD cross-check mismatch: {sg_ood_xcheck}")

    sigmagp = {
        "off_macro": sg_off_macro,
        "b0": (sg_b0, sg_max_dmu_off, sg_max_dmu_ood),
        "b1": (sg_b1, sg_d_ur_nc, sg_ur_nc_cells_gt),
        "b2": (sg_b2, sg_crps_rel, sg_d_crps_30),
        "b3": (sg_b3, sg_d_cal_30),
        "b4": (sg_b4, sg_d_lakes),
        "d_ur_30": sg_d_ur_30,
        "verdict": sg_verdict,
        "sub_n": len(sg_sub_cids),
        "sub_srcs": len(sg_sub_srcs),
        "sub_means": sg_sub_means,
        "ood_mar_macro": sg_ood_mar_macro,
        "ood_mar_vf": sg_ood_mar_vf,
        "ood_nc_vf": sg_ood_nc_vf,
        "ood_nc_vc": sg_ood_nc_vc,
        "ood_nc_fc": sg_ood_nc_fc,
        "ood_xcheck": sg_ood_xcheck,
    }

    return {
        "off_macro": off_macro, "off_diff": off_diff, "ei": ei,
        "ctl_ana_macro": ctl_ana_macro, "off_ctl_ana_diff": off_ctl_ana_diff,
        "nlf0_stats": nlf0_stats,
        "verdicts": {"cand1": v1, "cand2": v2, "cand3": v3, "gain3": gain3, "cr3": cr3, "ce3": ce3, "ce2": ce2, "ce1": ce1},
        "infer": infer_stats, "blind_macro": blind_macro, "blind_cells": blind_cells, "blind_boot": blind_boot,
        "split_25_5": split_25_5, "diag": diag, "ledger": ledger,
        "ood_arms": ood_arms, "ood_mar_macro": ood_mar_macro, "ood_mar_pair": ood_mar_pair,
        "ood_mnar_psnr": ood_mnar_psnr, "ood_kal_crps": ood_kal_crps, "ood_kal_nob": ood_kal_nob,
        "kq9_k2": {"stack_psnr": kq9_k2_stack, "ctl_psnr": kq9_k2_ctl},
        "gp_timing": gp_timing,
        "sigmagp": sigmagp,
    }


def render_tables(d: dict[str, Any]) -> dict[str, str]:
    """Render deterministic Markdown tables directly from raw recomputed dicts."""
    # Table 1: Offline 10-arm macro
    t1 = [
        "| Arm | PSNR (dB) | SSIM | NRMSE | NMAE | Pearson | CRPS | CalErr | Cov90 | u_r | sec/case |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in OFFLINE_ARMS:
        m = d["off_macro"][arm]
        t1.append(
            f"| `{arm}` | {m['psnr']:.5f} | {m['ssim']:.5f} | {m['nrmse']:.5f} | {m['nmae']:.5f} | "
            f"{m['pearson']:.5f} | {m['crps']:.5f} | {m['calib_error']:.5f} | {m['coverage_90']:.5f} | "
            f"{m['unc_err_corr']:.5f} | {m['seconds_mean']:.2f} |"
        )

    # Table 2: Offline paired clustered CIs
    t2 = [
        "| Pair (A − B) | ΔPSNR dB [95% CI] | PSNR Wins | ΔCRPS [95% CI] | CRPS Wins | Worst PSNR Cell |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for key, r in d["off_diff"].items():
        p, c = r["psnr"], r["crps"]
        t2.append(
            f"| `{key}` | {p[0]:+.4f} [{p[1]:+.4f}, {p[2]:+.4f}] | {r['psnr_wins']}/30 | "
            f"{c[0]:+.6f} [{c[1]:+.6f}, {c[2]:+.6f}] | {r['crps_wins']}/30 | `{r['worst_cell']}` ({r['worst_psnr']:+.4f} dB) |"
        )

    # Table 3: Blind 7-method macro
    t3 = [
        "| Method | PSNR (dB) | SSIM | NRMSE | NMAE | Pearson | CRPS | CalErr | Cov90 | u_r |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m_name in BLIND_METHODS:
        m = d["blind_macro"][m_name]
        t3.append(
            f"| `{m_name}` | {m['psnr']:.5f} | {m['ssim']:.5f} | {m['nrmse']:.5f} | {m['nmae']:.5f} | "
            f"{m['pearson']:.5f} | {m['crps']:.5f} | {m['calib_error']:.5f} | {m['coverage_90']:.5f} | {m['unc_err_corr']:.5f} |"
        )

    # Table 3b: Per-mask dev-server Cov90 & CalErr for stack_gp_pnp_drunet vs gp_mlfit_pnp_drunet
    t3b = [
        "| Mask Kind | `stack_gp_pnp_drunet` Cov90 Mean (Min–Max) | `stack_gp_pnp_drunet` CalErr | `gp_mlfit_pnp_drunet` Cov90 Mean (Min–Max) | `gp_mlfit_pnp_drunet` CalErr |",
        "|---|---:|---:|---:|---:|",
    ]
    bc_m = d["blind_cells"][METHOD_NAME]
    bc_c = d["blind_cells"][CONTROL_NAME]
    for mk in MASK_KINDS:
        mc = [bc_m[ds][mk]["coverage_90"] for ds in DATASETS]
        me = [bc_m[ds][mk]["calib_error"] for ds in DATASETS]
        cc = [bc_c[ds][mk]["coverage_90"] for ds in DATASETS]
        ce = [bc_c[ds][mk]["calib_error"] for ds in DATASETS]
        t3b.append(
            f"| `{mk}` | {_mean(mc):.4f} ({min(mc):.4f}–{max(mc):.4f}) | {_mean(me):.4f} | "
            f"{_mean(cc):.4f} ({min(cc):.4f}–{max(cc):.4f}) | {_mean(ce):.4f} |"
        )

    # Table 4: Blind paired 30-cell bootstrap
    t4 = [
        "| Pair (A − B) | ΔPSNR dB [95% CI] (W/30) | ΔCRPS [95% CI] (W/30) | ΔCalErr [95% CI] | Δu_r [95% CI] |",
        "|---|---:|---:|---:|---:|",
    ]
    for key, r in d["blind_boot"].items():
        p, c, ce, ur = r["psnr"], r["crps"], r["calib_error"], r["unc_err_corr"]
        t4.append(
            f"| `{key}` | {p['diff']:+.5f} [{p['lo']:+.5f}, {p['hi']:+.5f}] ({p['w']}/30) | "
            f"{c['diff']:+.5f} [{c['lo']:+.5f}, {c['hi']:+.5f}] ({c['w']}/30) | "
            f"{ce['diff']:+.5f} [{ce['lo']:+.5f}, {ce['hi']:+.5f}] | "
            f"{ur['diff']:+.5f} [{ur['lo']:+.5f}, {ur['hi']:+.5f}] |"
        )

    # Table 5: Diagnostic cells
    t5 = [
        "| Server Cell | `gp_matern_2d_mlfit` | `pnp_drunet_v4` | `stack_gp_pnp_drunet` | Cand 2 − GP | Cand 2 − Tier 2 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for cell, v in d["diag"].items():
        t5.append(
            f"| `{cell}` | {v['gp']:.2f} | {v['t2']:.2f} | {v['c2']:.2f} | {v['c2'] - v['gp']:+.2f} | {v['c2'] - v['t2']:+.2f} |"
        )

    # Table 6: Stage A Disjoint 34-scan MAR 8-arm table
    t6 = [
        "| Method | PSNR (dB) | SSIM | NRMSE | NMAE | Pearson | CRPS | CalErr | Cov90 | u_r |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m_name in d["ood_arms"]:
        m = d["ood_mar_macro"][m_name]
        t6.append(
            f"| `{m_name}` | {m['psnr']:.5f} | {m['ssim']:.5f} | {m['nrmse']:.5f} | {m['nmae']:.5f} | "
            f"{m['pearson']:.5f} | {m['crps']:.5f} | {m['calib_error']:.5f} | {m['coverage_90']:.5f} | {m['unc_err_corr']:.5f} |"
        )

    # Table 7: Stage A Primary Paired 34-scan MAR bootstrap table
    t7 = [
        "| Metric | `stack_gp_pnp_drunet` | `gp_mlfit_pnp_drunet` | Paired Diff [95% CI] | Verdict | Scans W/T/L | Cases W/T/L |",
        "|---|---:|---:|---:|---|---:|---:|",
    ]
    labels = {"coverage_90": "`coverage_90` (`|Cov-0.90|`)", "unc_err_corr": "`unc_err_corr` (`u_r`)"}
    for k in METRICS:
        b = d["ood_mar_pair"][k]
        lab = labels.get(k, f"`{k}`")
        t7.append(
            f"| {lab} | {b['raw_a']:.5f} | {b['raw_b']:.5f} | {b['diff']:+.5f} [{b['lo']:+.5f}, {b['hi']:+.5f}] | "
            f"**{b['verdict']}** | {b['sw']}/{b['st']}/{b['sl']} | {b['cw']}/{b['ct']}/{b['cl']} |"
        )

    # Table 8-10: Side study `sigma-gp` (development)
    sg = d["sigmagp"]
    t8 = [
        "| Arm (`development`, same-host CPU) | PSNR (dB) | CRPS | CalErr | Cov90 | u_r (30 cells) | u_r (25 non-cutoff) | Lakes Deep-Int Cov90 (>2 px) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm_name in (METHOD_NAME, "stack_gp_pnp_drunet_sigmagp"):
        m = sg["off_macro"][arm_name]
        t8.append(
            f"| `{arm_name}` | {m['psnr']:.5f} | {m['crps']:.5f} | {m['calib_error']:.5f} | "
            f"{m['coverage_90']:.5f} | {m['unc_err_corr']:.5f} | {m['noncut_ur']:.5f} | {m['lakes_cov90_interior']:.5f} |"
        )

    t9 = [
        f"| Arm (`development`, {sg['sub_n']}/396 non-cutoff subset) | PSNR (dB) | CRPS | CalErr | Cov90 | u_r |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm_name in (METHOD_NAME, "stack_gp_pnp_drunet_sigmagp", CONTROL_NAME):
        m = sg["sub_means"][arm_name]
        t9.append(
            f"| `{arm_name}` | {m['psnr']:.5f} | {m['crps']:.5f} | {m['calib_error']:.5f} | "
            f"{m['coverage_90']:.5f} | {m['unc_err_corr']:.5f} |"
        )

    t10 = [
        "| Arm (`development`, 34-scan MAR 102 cases) | PSNR (dB) | CRPS | CalErr | Cov90 | u_r |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm_name in (METHOD_NAME, "stack_gp_pnp_drunet_sigmagp", CONTROL_NAME):
        m = sg["ood_mar_macro"][arm_name]
        t10.append(
            f"| `{arm_name}` | {m['psnr']:.5f} | {m['crps']:.5f} | {m['calib_error']:.5f} | "
            f"{m['coverage_90']:.5f} | {m['unc_err_corr']:.5f} |"
        )

    return {
        "offline_macro": "\n".join(t1),
        "offline_diff": "\n".join(t2),
        "blind_macro": "\n".join(t3),
        "blind_per_mask_cov90": "\n".join(t3b),
        "blind_boot": "\n".join(t4),
        "diag_cells": "\n".join(t5),
        "ood_mar_macro": "\n".join(t6),
        "ood_mar_pair": "\n".join(t7),
        "sigmagp_off": "\n".join(t8),
        "sigmagp_sub250": "\n".join(t9),
        "sigmagp_ood_mar": "\n".join(t10),
    }


def verify_docs_and_ledgers(d: dict[str, Any]) -> int:
    n_checks = 0
    # 1. (Ship freeze, owner-approved: DRAFT banners were removed from all docs and figure scripts, so they
    #    are no longer asserted.) Anchored branch judge-doc consistency (Claude F6) follows.
    mf_txt = (SPIKE / "submission_pack" / "make_figures.py").read_text(encoding="utf-8")
    n_checks += 1

    bm2 = d["blind_macro"][METHOD_NAME]
    bmc = d["blind_macro"][CONTROL_NAME]
    ood_p = d["ood_mar_pair"]["psnr"]
    ood_c = d["ood_mar_pair"]["crps"]
    gp_t = d["gp_timing"]
    for jdoc in (REPO / "docs" / "results.md",):
        jtxt = jdoc.read_text(encoding="utf-8")
        # Anchored table-row AND prose checks (Claude F6: prevent tampering one occurrence while leaving another intact)
        anchored_pats = [
            rf"`stack_gp_pnp_drunet`[^\n]*`{bm2['psnr']:.2f}`[^\n]*`{bm2['crps']:.4f}`[^\n]*`{bm2['calib_error']:.4f}`[^\n]*`{bm2['coverage_90']:.4f}`[^\n]*`{bm2['unc_err_corr']:.4f}`",
            rf"`gp_mlfit_pnp_drunet`[^\n]*`{bmc['psnr']:.2f}`[^\n]*`{bmc['crps']:.4f}`[^\n]*`{bmc['calib_error']:.4f}`",
            rf"reaches `{bm2['psnr']:.2f} dB` PSNR[^\n]*`{bm2['crps']:.4f}` CRPS",
            re.escape(f"`{ood_p['diff']:+.3f} dB"),
            re.escape(f"`{ood_c['diff']:+.5f}`"),
            rf"`{gp_t['mean']:.2f} s/img` mean / `{gp_t['median']:.2f} s` median|`{gp_t['median']:.2f} s` median / `{gp_t['mean']:.2f} s` mean",
            r"optimistic by an unknown amount",
            r"35`?\s*unlogged",
            r"Better fill, equally calibrated",
        ]
        for pat in anchored_pats:
            _req(re.search(pat, jtxt) is not None, f"{jdoc.relative_to(REPO)}: anchored check failed: {pat}")
            n_checks += 1
        # Verify stack_gp_pnp_drunet per-mask server Cov90 rows in README docs against raw server_*.json
        bc_m = d["blind_cells"][METHOD_NAME]
        for mk in MASK_KINDS:
            mc = [bc_m[ds][mk]["coverage_90"] for ds in DATASETS]
            pat_mk = rf"\|\s*`{mk}`\s*\|[^|\n]+\|\s*`{_mean(mc):.4f}`\s*\(`{min(mc):.4f}[–-]{max(mc):.4f}`\)\s*\|"
            _req(re.search(pat_mk, jtxt) is not None, f"{jdoc.relative_to(REPO)}: stack_gp_pnp_drunet per-mask Cov90 mismatch for {mk}")
            n_checks += 1
        for stale in ("85` logged", "85 logged", "90` logged", "90 logged", "120 cumulative", "120 total historical",
                      "125 cumulative", "125 total historical", "remains untested", "not yet blind-scored", "Five pure-stdlib",
                      "Others Under 6 s", "runs `~3 s`", "0.15–5.42 s", "5-call ledger", "Offline Equal-Wrapper Control",
                      "2.82 s/img", "2.82 s mean", "91–184 px", "0.0441", "0.0308", "0.0229"):
            _req(stale not in jtxt, f"{jdoc.relative_to(REPO)}: stale phrase {stale!r}")
            n_checks += 1

    # Judge-facing submission pack assertions (plain-English names, every printed number tied to raw logs)
    bb_ctl_j = d["blind_boot"][f"{METHOD_NAME} - {CONTROL_NAME}"]
    sp_ctl_j = d["split_25_5"][f"{METHOD_NAME} - {CONTROL_NAME}"]
    bb_gp_j = d["blind_boot"][f"{METHOD_NAME} - gp_matern_2d_mlfit"]
    bb_kf_j = d["blind_boot"][f"{METHOD_NAME} - kalman_rts_fixed_spatial_uq"]
    ood_ur = d["ood_mar_pair"]["unc_err_corr"]
    ood_m2 = d["ood_mar_macro"][METHOD_NAME]
    ood_mc = d["ood_mar_macro"][CONTROL_NAME]
    inf_j = d["infer"]
    su_path = SPIKE / "submission_pack" / "SUMMARY_2PAGE.md"
    su_txt = su_path.read_text(encoding="utf-8")
    d_ctl_p = re.escape(f"{bb_ctl_j['psnr']['diff']:+.2f}")
    d_ctl_nc = re.escape(f"{sp_ctl_j['non_cutoff_25']['psnr']['diff']:+.3f}")
    d_ctl_cut = re.escape(f"{sp_ctl_j['cutoff_5']['psnr']['diff']:+.3f}")
    d_ctl_c = re.escape(f"{bb_ctl_j['crps']['diff']:+.5f}")
    d_gp_p = re.escape(f"{bb_gp_j['psnr']['diff']:+.2f}")
    d_gp_c = re.escape(f"{bb_gp_j['crps']['diff']:+.5f}")
    d_kf_p = re.escape(f"{bb_kf_j['psnr']['diff']:+.2f}")
    d_ood_p = re.escape(f"{ood_p['diff']:+.3f}")
    d_ood_p2 = re.escape(f"{ood_p['diff']:+.2f}")
    d_ood_c = re.escape(f"{ood_c['diff']:+.5f}")
    d_ood_ur = re.escape(f"{ood_ur['diff']:+.4f}")
    # Exact 34-scan external held-out acquisition budget & out-of-sample Bragg counts from raw ood_127b_better_per_case.csv.gz
    ood_acq_by_reg: dict[str, list[float]] = {}
    ood_stm_tot = ood_stm_per = ood_sicm_tot = ood_sicm_per = 0
    with gzip.open(LOGS / "ood_127b_better_per_case.csv.gz", "rt", encoding="utf-8") as f_oa:
        for r_oa in csv.DictReader(f_oa):
            if r_oa["method"] == METHOD_NAME and str(r_oa["is_mnar"]).strip().lower() in ("0", "false"):
                ood_acq_by_reg.setdefault(r_oa["regime"], []).append(100.0 * (1.0 - float(r_oa["miss_frac"])))
            if r_oa["method"] == "trust_the_fill_v4":
                is_p = str(r_oa["is_periodic"]).strip().lower() in ("1", "true")
                if r_oa["group"] == "stm_z":
                    ood_stm_tot += 1
                    ood_stm_per += int(is_p)
                else:
                    ood_sicm_tot += 1
                    ood_sicm_per += int(is_p)
    ood_acq_all = [x for vs in ood_acq_by_reg.values() for x in vs]
    ood_acq_mean = sum(ood_acq_all) / len(ood_acq_all)
    ood_acq_lo = min(sum(vs) / len(vs) for vs in ood_acq_by_reg.values())
    ood_acq_hi = max(sum(vs) / len(vs) for vs in ood_acq_by_reg.values())

    # SUMMARY after the readable-127 rewrite: Table 1 / Table 2 rows plus short prose; the other
    # 3-step and external numbers moved to README / RESULTS and are asserted there.
    su_pats = [
        rf"Trust the Fill, 3-step GPU \|[^\n]*{bm2['psnr']:.2f}[^\n]*{bm2['ssim']:.4f}[^\n]*{bm2['crps']:.4f}[^\n]*{bm2['coverage_90']:.4f}",
        rf"{ood_acq_mean:.1f}% acquired",
        rf"reaches {ood_m2['psnr']:.2f} dB PSNR",
        rf"CRPS from {ood_mc['crps']:.5f} to {ood_m2['crps']:.5f}",
        rf"34 external scans \| \*\*{d_ood_p2}\*\*[^\n]*{ood_p['sw']}/34",
    ]
    for pat in su_pats:
        _req(re.search(pat, su_txt) is not None, f"{su_path.relative_to(REPO)}: judge-pack check failed: {pat}")
        n_checks += 1

    vs_path = SPIKE / "submission_pack" / "VIDEO_SCRIPT_120S.md"
    vs_txt = vs_path.read_text(encoding="utf-8")
    ood_psnr_spoken = _spoken(f"{ood_m2['psnr']:.2f}")
    ood_diff_spoken = _spoken(f"{ood_p['diff']:.2f}")
    for pat in (
        # read-aloud text (voice pass a24382e): numbers are spelled out
        rf"with {_spoken(str(ood_sicm_per))} triggers on {_spoken(str(ood_sicm_tot))} SICM cases",
        rf"{ood_acq_mean:.1f} percent acquired mean",  # visual cue line
        rf"on {_spoken('34')} external scans\. The three-step physics stack reaches {ood_psnr_spoken} decibels",
        rf"gaining {ood_diff_spoken} decibels",
    ):
        _req(re.search(pat, vs_txt) is not None, f"{vs_path.relative_to(REPO)}: judge-pack check failed: {pat}")
        n_checks += 1
    # Replay-script count in the video script must equal the replay commands documented in the top-level README.
    n_replay_cmds = len(set(re.findall(r"^python3 -O spikes/1\.27-trust-the-fill/\S+\.py --replay$",
                                   (REPO / "docs" / "results.md").read_text(encoding="utf-8"), flags=re.MULTILINE)))
    _req(n_replay_cmds == 9, f"README.md documents {n_replay_cmds} replay commands, expected 9")
    n_word = {9: "nine"}[n_replay_cmds]
    for pat in (rf"all {n_word} pure-standard-library verification scripts", rf"{n_word.capitalize()} standard-library Python scripts verify every logged metric offline"):
        _req(re.search(pat, vs_txt) is not None, f"{vs_path.relative_to(REPO)}: replay-count check failed: {pat}")
        n_checks += 1
    _req(re.search(r"\b[Ee]ight (?:pure-)?standard-library", vs_txt) is None, f"{vs_path.relative_to(REPO)}: stale 'eight' replay-script count")
    n_checks += 1

    fb_path = SPIKE / "submission_pack" / "FORM_BLURB.md"
    fb_txt = fb_path.read_text(encoding="utf-8")
    for pat in (
        rf"{ood_acq_mean:.1f}(?:%| percent)",
        rf"gaining \+?{ood_p['diff']:.2f} dB over no-physics",
    ):
        _req(re.search(pat, fb_txt) is not None, f"{fb_path.relative_to(REPO)}: judge-pack check failed: {pat}")
        n_checks += 1

    for jdoc in (su_path, vs_path, fb_path):
        jtxt = jdoc.read_text(encoding="utf-8")
        for stale in ("85` logged", "85 logged", "90` logged", "90 logged", "120 cumulative", "120 total historical",
                      "125 cumulative", "125 total historical", "remains untested", "not yet blind-scored", "Five pure-stdlib",
                      "Others Under 6 s", "runs `~3 s`", "0.15–5.42 s", "5-call ledger", "Offline Equal-Wrapper Control",
                      "2.82 s/img", "2.82 s mean", "91–184 px", "0.0441", "0.0308", "0.0229"):
            _req(stale not in jtxt, f"{jdoc.relative_to(REPO)}: stale phrase {stale!r}")
            n_checks += 1

    # 2. Blind & held-out look ledgers (M6e)
    for ledger_path in (HERE / "BLIND_LOOKS.md", REPO / "BLIND_LOOKS.md"):
        txt = ledger_path.read_text(encoding="utf-8")
        for needle in (
            FROZEN_METHOD_COMMIT, "2026-12-17T01:31:46Z", METHOD_NAME,
            FROZEN_CONTROL_COMMIT, "2026-12-17T03:53:08Z", CONTROL_NAME,
            "server_query_log_better.json",
            "dae9224", "ood_127b_better_per_case.csv.gz", "first look",
        ):
            _req(needle in txt, f"{ledger_path}: missing {needle}")
            n_checks += 1
    root_bl = (REPO / "BLIND_LOOKS.md").read_text(encoding="utf-8")
    _req("`140` total historical calls" in root_bl, "Root BLIND_LOOKS.md missing updated 140 total historical calls")
    n_checks += 1

    # 3. Exact verbatim tables + prose assertions in better_method/RESULTS.md (M6b)
    res_path = HERE / "RESULTS.md"
    res_txt = res_path.read_text(encoding="utf-8")
    tables = render_tables(d)
    for name, tbl in tables.items():
        _req(tbl in res_txt, f"better_method/RESULTS.md table mismatch: {name}")
        n_checks += 1

    # Prose assertions for every Candidate 2 (and Candidate 1/3) headline number
    bm2 = d["blind_macro"][METHOD_NAME]
    bb_gp = d["blind_boot"][f"{METHOD_NAME} - gp_matern_2d_mlfit"]
    bb_t2 = d["blind_boot"][f"{METHOD_NAME} - pnp_drunet_v4"]
    bb_kf = d["blind_boot"][f"{METHOD_NAME} - kalman_rts_fixed_spatial_uq"]
    sp_gp = d["split_25_5"][f"{METHOD_NAME} - gp_matern_2d_mlfit"]
    sp_t2 = d["split_25_5"][f"{METHOD_NAME} - pnp_drunet_v4"]
    od_ctl = d["off_diff"]["stack_gp_pnp_drunet - gp_mlfit_pnp_drunet"]
    od_gp = d["off_diff"]["stack_gp_pnp_drunet - gp_matern_2d_mlfit"]
    od_c1 = d["off_diff"]["stack_gp - gp_matern_2d_mlfit"]
    od_c1_t1 = d["off_diff"]["stack_gp - trust_the_fill_v4"]
    inf = d["infer"]
    v = d["verdicts"]
    ei3 = d["ei"]["tier1_depthcal"]

    bb_ctl = d["blind_boot"][f"{METHOD_NAME} - {CONTROL_NAME}"]
    sp_ctl = d["split_25_5"][f"{METHOD_NAME} - {CONTROL_NAME}"]
    oc_ana = d["off_ctl_ana_diff"]
    prose_needles = [
        f"`{bm2['psnr']:.5f}` dB",
        f"`{bm2['crps']:.5f}`",
        f"`{bm2['coverage_90']:.5f}`",
        f"`{bm2['calib_error']:.5f}`",
        f"`{bm2['unc_err_corr']:.5f}`",
        f"`{bmc['psnr']:.5f}` dB",
        f"`{bmc['crps']:.5f}`",
        f"`{bmc['calib_error']:.5f}`",
        f"`{bb_ctl['psnr']['diff']:+.5f}` dB (`[{bb_ctl['psnr']['lo']:+.5f}, {bb_ctl['psnr']['hi']:+.5f}]`, `{bb_ctl['psnr']['w']}/30` cells)",
        f"`{bb_ctl['crps']['diff']:+.5f}` (`[{bb_ctl['crps']['lo']:+.5f}, {bb_ctl['crps']['hi']:+.5f}]`, `{bb_ctl['crps']['w']}/30` cells)",
        f"`{sp_ctl['non_cutoff_25']['psnr']['diff']:+.4f}` dB (`{sp_ctl['non_cutoff_25']['psnr']['w']}/25`)",
        f"`{sp_ctl['cutoff_5']['psnr']['diff']:+.4f}` dB (`{sp_ctl['cutoff_5']['psnr']['w']}/5`)",
        f"`{oc_ana['crps'][0]:+.6f}` (`[{oc_ana['crps'][1]:+.6f}, {oc_ana['crps'][2]:+.6f}]`, `{oc_ana['crps_wins']}/30`)",
        f"`{bb_gp['psnr']['diff']:+.5f}` dB (`[{bb_gp['psnr']['lo']:+.5f}, {bb_gp['psnr']['hi']:+.5f}]`, `{bb_gp['psnr']['w']}/30` cells)",
        f"`{bb_gp['crps']['diff']:+.5f}` (`[{bb_gp['crps']['lo']:+.5f}, {bb_gp['crps']['hi']:+.5f}]`, `{bb_gp['crps']['w']}/30` cells)",
        f"`{bb_t2['psnr']['diff']:+.5f}` dB (`[{bb_t2['psnr']['lo']:+.5f}, {bb_t2['psnr']['hi']:+.5f}]`, `{bb_t2['psnr']['w']}/30` cells)",
        f"`{bb_t2['crps']['diff']:+.5f}` (`[{bb_t2['crps']['lo']:+.5f}, {bb_t2['crps']['hi']:+.5f}]`, `{bb_t2['crps']['w']}/30` cells)",
        f"`{bb_kf['psnr']['diff']:+.5f}` dB (`{bb_kf['psnr']['w']}/30` cells)",
        f"`{sp_gp['non_cutoff_25']['psnr']['diff']:+.4f}` dB (`{sp_gp['non_cutoff_25']['psnr']['w']}/25`)",
        f"`{sp_gp['cutoff_5']['psnr']['diff']:+.4f}` dB (`{sp_gp['cutoff_5']['psnr']['w']}/5`)",
        f"`{sp_t2['non_cutoff_25']['psnr']['diff']:+.4f}` dB (`{sp_t2['non_cutoff_25']['psnr']['w']}/25`)",
        f"`{od_ctl['psnr'][0]:+.4f}` dB (`[{od_ctl['psnr'][1]:+.4f}, {od_ctl['psnr'][2]:+.4f}]`, `{od_ctl['psnr_wins']}/30`)",
        f"`{od_ctl['crps'][0]:+.6f}` (`[{od_ctl['crps'][1]:+.6f}, {od_ctl['crps'][2]:+.6f}]`, `{od_ctl['crps_wins']}/30`)",
        f"`{od_gp['psnr'][0]:+.4f}` dB (`{od_gp['psnr_wins']}/30`)",
        f"`{od_c1['psnr'][0]:+.4f}` dB",
        f"`{od_c1_t1['worst_cell']}` (`{od_c1_t1['worst_psnr']:+.4f}` dB)",
        f"lakes `{ei3['lakes/cov90_interior'][0]:.4f}`, scan_lines `{ei3['scan_lines/cov90_interior'][0]:.4f}`",
        f"mean `{inf['mean_s']:.3f}` s/img (median `{inf['median_s']:.3f}` s, max `{inf['max_s']:.3f}` s, sum `{inf['sum_s']:.2f}` s)",
        f"`{inf['at_bound_px']}` / `{inf['total_missing_px']:,}` missing pixels (`{inf['at_bound_afm']}` AFM, `{inf['at_bound_topo']}` topography)",
        f"`{d['ood_kal_nob']['calib_error']['diff']:+.5f} [{d['ood_kal_nob']['calib_error']['lo']:+.5f}, {d['ood_kal_nob']['calib_error']['hi']:+.5f}]`",
        f"`{d['ood_kal_nob']['coverage_90']['diff']:+.5f} [{d['ood_kal_nob']['coverage_90']['lo']:+.5f}, {d['ood_kal_nob']['coverage_90']['hi']:+.5f}]`",
        f"`{d['ood_kal_nob']['unc_err_corr']['diff']:+.5f} [{d['ood_kal_nob']['unc_err_corr']['lo']:+.5f}, {d['ood_kal_nob']['unc_err_corr']['hi']:+.5f}]`",
        f"`{v['cand1']}`", f"`{v['cand2']}`", f"`{v['cand3']}`",
    ]
    # Side study `sigma-gp` prose assertions strictly from raw CSV.GZ logs
    sg = d["sigmagp"]
    _, sg_ur_nc, sg_ur_nc_w = sg["b1"]
    _, sg_crps_rel, sg_crps_d = sg["b2"]
    _, sg_cal_d = sg["b3"]
    _, sg_lk_d = sg["b4"]
    sg_ur30 = sg["d_ur_30"]
    sg_m_frz = sg["off_macro"][METHOD_NAME]
    sg_m_var = sg["off_macro"]["stack_gp_pnp_drunet_sigmagp"]
    sg_ovf = sg["ood_mar_vf"]
    sg_nc_vf = sg["ood_nc_vf"]
    sg_nc_vc = sg["ood_nc_vc"]
    sg_nc_fc = sg["ood_nc_fc"]
    prose_needles.extend([
        f"Verdict: `{sg['verdict']}`",
        f"`{sg_m_var['noncut_ur']:.5f}` vs `{sg_m_frz['noncut_ur']:.5f}`, paired diff `{sg_ur_nc[0]:+.5f}` (`[{sg_ur_nc[1]:+.5f}, {sg_ur_nc[2]:+.5f}]`, `{sg_ur_nc_w}/25` non-cutoff cells; 30-cell macro `{sg_ur30[0]:+.5f} [{sg_ur30[1]:+.5f}, {sg_ur30[2]:+.5f}]`)",
        f"`{sg_m_var['crps']:.5f}` vs `{sg_m_frz['crps']:.5f}`, relative change `{100.0 * sg_crps_rel:+.3f}%` (`{sg_crps_d[0]:+.6f} [{sg_crps_d[1]:+.6f}, {sg_crps_d[2]:+.6f}]`)",
        f"`{sg_m_var['calib_error']:.5f}` vs `{sg_m_frz['calib_error']:.5f}`, paired diff `{sg_cal_d[0]:+.5f}` (`[{sg_cal_d[1]:+.5f}, {sg_cal_d[2]:+.5f}]`)",
        f"`{sg_m_var['lakes_cov90_interior']:.5f}` vs same-host frozen `{sg_m_frz['lakes_cov90_interior']:.5f}`, paired diff `{sg_lk_d[0]:+.5f}` (`[{sg_lk_d[1]:+.5f}, {sg_lk_d[2]:+.5f}]`",
        f"`u_r {sg_ovf['unc_err_corr']['diff']:+.5f} [{sg_ovf['unc_err_corr']['lo']:+.5f}, {sg_ovf['unc_err_corr']['hi']:+.5f}]` (**{sg_ovf['unc_err_corr']['verdict']}**, `{sg_ovf['unc_err_corr']['sw']}/{sg_ovf['unc_err_corr']['st']}/{sg_ovf['unc_err_corr']['sl']}` scans)",
        f"`Δ|Cov90 - 0.90| = {sg_ovf['coverage_90']['diff']:+.5f} [{sg_ovf['coverage_90']['lo']:+.5f}, {sg_ovf['coverage_90']['hi']:+.5f}]`, **{sg_ovf['coverage_90']['verdict']}**, `{sg_ovf['coverage_90']['sw']}/{sg_ovf['coverage_90']['st']}/{sg_ovf['coverage_90']['sl']}` scans",
        f"`u_r {sg_nc_vf['unc_err_corr']['raw_a']:.5f}` vs frozen `{sg_nc_vf['unc_err_corr']['raw_b']:.5f}` (`{sg_nc_vf['unc_err_corr']['diff']:+.5f} [{sg_nc_vf['unc_err_corr']['lo']:+.5f}, {sg_nc_vf['unc_err_corr']['hi']:+.5f}]`, **{sg_nc_vf['unc_err_corr']['verdict']}**)",
        f"`Cov90 {sg_nc_vf['coverage_90']['raw_a']:.5f}` vs frozen `{sg_nc_vf['coverage_90']['raw_b']:.5f}` (`Δ|Cov90 - 0.90| = {sg_nc_vf['coverage_90']['diff']:+.5f} [{sg_nc_vf['coverage_90']['lo']:+.5f}, {sg_nc_vf['coverage_90']['hi']:+.5f}]`, **{sg_nc_vf['coverage_90']['verdict']}**)",
        f"`{sg_nc_vc['diff']:+.5f} [{sg_nc_vc['lo']:+.5f}, {sg_nc_vc['hi']:+.5f}]` (**{sg_nc_vc['verdict']}**, `{sg_nc_vc['sw']}/{sg_nc_vc['st']}/{sg_nc_vc['sl']}` scans, vs frozen − control `{sg_nc_fc['diff']:+.5f} [{sg_nc_fc['lo']:+.5f}, {sg_nc_fc['hi']:+.5f}]` **{sg_nc_fc['verdict']}**)",
    ])
    for needle in prose_needles:
        _req(needle in res_txt, f"better_method/RESULTS.md missing raw-verified claim: {needle}")
        n_checks += 1

    # Side study `sigma-gp` judge-facing doc assertions strictly from raw CSV.GZ logs
    sg_j_common = [
        "sigma-gp",
        "development",
        f"`{sg_m_var['noncut_ur']:.5f}` vs `{sg_m_frz['noncut_ur']:.5f}` (`{sg_ur_nc[0]:+.5f}`",
        f"`{100.0 * sg_crps_rel:+.3f}%`",
        f"`{sg_cal_d[0]:+.5f}`",
        f"`{sg_ovf['unc_err_corr']['diff']:+.5f}`",
        f"`{sg_ovf['coverage_90']['raw_a']:.5f}` vs `{sg_ovf['coverage_90']['raw_b']:.5f}`",
    ]
    sg_j_full = [
        f"`{sg_lk_d[0]:+.5f}` (`{sg_m_var['lakes_cov90_interior']:.5f}` vs `{sg_m_frz['lakes_cov90_interior']:.5f}`)",
        f"`{sg_ovf['crps']['diff']:+.5f}`",
        f"`{sg_ovf['calib_error']['diff']:+.5f}`",
    ]
    for jdoc, is_full in (
        (REPO / "docs" / "results.md", True),
    ):
        jtxt = jdoc.read_text(encoding="utf-8")
        for nd in sg_j_common + (sg_j_full if is_full else []):
            _req(nd in jtxt, f"{jdoc.relative_to(REPO)}: missing raw-verified sigma-gp claim: {nd}")
            n_checks += 1
    return n_checks


def verify_hygiene() -> int:
    pat = re.compile(
        "sk" + "-ant-|gh" + "p_|h" + "f_[A-Za-z0-9]{20,}|AI" + "za|BEGIN " + "PRIVATE KEY|"
        + "/Us" + "ers/|/ho" + "me/|@(gm" + "ail|outl" + "ook)\\.|"
        + "osi" + "ris",
        re.I,
    )
    self_path = Path(__file__).resolve()
    scanned = 0
    for p in sorted(HERE.rglob("*")):
        if not p.is_file() or p.suffix in (".gz", ".pyc", ".npz") or p.resolve() == self_path:
            continue
        if "__pycache__" in p.parts:
            continue
        scanned += 1
        txt = p.read_text(encoding="utf-8", errors="ignore")
        m = pat.search(txt)
        if m is not None:
            raise RuntimeError(f"Hygiene violation in {p.relative_to(REPO)}: matched {m.group(0)!r}")
    return scanned


def main() -> None:
    ap = argparse.ArgumentParser(description="Pure stdlib replay verifier for 1.27 better-method study.")
    ap.add_argument("--replay", action="store_true", help="Run full offline + blind raw-log replay and doc verification.")
    ap.add_argument("--pin", action="store_true", help="Write SHA256SUMS.json and print its digest.")
    ap.add_argument("--print-tables", action="store_true", help="Print rendered Markdown tables from raw logs.")
    args = ap.parse_args()

    if args.pin:
        digest = write_manifest()
        print(f"Wrote SHA256SUMS.json digest={digest}")
        return

    t0 = time.perf_counter()
    d = compute_all()
    if args.print_tables:
        for k, v in render_tables(d).items():
            print(f"=== {k} ===\n{v}\n")
        return

    if not args.replay:
        ap.print_help()
        sys.exit(2)

    n_pin = verify_manifest()
    n_doc = verify_docs_and_ledgers(d)
    n_hyg = verify_hygiene()
    dt = time.perf_counter() - t0
    bm2 = d["blind_macro"][METHOD_NAME]
    bmc = d["blind_macro"][CONTROL_NAME]
    bb_ctl = d["blind_boot"][f"{METHOD_NAME} - {CONTROL_NAME}"]
    bb_gp = d["blind_boot"][f"{METHOD_NAME} - gp_matern_2d_mlfit"]
    bb_t2 = d["blind_boot"][f"{METHOD_NAME} - pnp_drunet_v4"]
    od_ctl = d["off_diff"]["stack_gp_pnp_drunet - gp_mlfit_pnp_drunet"]
    print(f"[ok] manifest: {n_pin} pinned raw/code files match SHA256SUMS.json (manifest={MANIFEST_SHA256[:12]}...)")
    print(f"[ok] offline 396 cases (10 arms + Stage B ana_own control + Stage C nlf=0/fallbacks, 81 sources, B={OFF_BOOT_B} seed={OFF_BOOT_SEED}): "
          f"Cand1={d['verdicts']['cand1']}, Cand2={d['verdicts']['cand2']} "
          f"(vs gp_mlfit_pnp_drunet ana_own PSNR {d['off_ctl_ana_diff']['psnr'][0]:+.4f}, CRPS {d['off_ctl_ana_diff']['crps'][0]:+.6f}), Cand3={d['verdicts']['cand3']}")
    print(f"[ok] development 122-image server (10 calls: 5 cand @ {FROZEN_METHOD_COMMIT[:7]} + 5 ctl @ {FROZEN_CONTROL_COMMIT[:7]}, maps_per_group=0, B={BLIND_BOOT_B} seed={BLIND_BOOT_SEED}): "
          f"cand PSNR={bm2['psnr']:.5f} CRPS={bm2['crps']:.5f} Cov90={bm2['coverage_90']:.5f} CalErr={bm2['calib_error']:.5f} "
          f"| ctl PSNR={bmc['psnr']:.5f} CRPS={bmc['crps']:.5f} CalErr={bmc['calib_error']:.5f} "
          f"| cand-ctl {bb_ctl['psnr']['diff']:+.5f} dB ({bb_ctl['psnr']['w']}/30) CRPS {bb_ctl['crps']['diff']:+.5f} ({bb_ctl['crps']['w']}/30)")
    print(f"[ok] disjoint 34-scan 1.27-B OOD (136 cases x 8 arms, challenge scoring.py): "
          f"MAR stack-ctl PSNR {d['ood_mar_pair']['psnr']['diff']:+.5f} dB ({d['ood_mar_pair']['psnr']['verdict']}) "
          f"CRPS {d['ood_mar_pair']['crps']['diff']:+.5f} ({d['ood_mar_pair']['crps']['verdict']}) "
          f"u_r {d['ood_mar_pair']['unc_err_corr']['diff']:+.5f} ({d['ood_mar_pair']['unc_err_corr']['verdict']}) "
          f"| MNAR PSNR {d['ood_mnar_psnr']['diff']:+.5f} ({d['ood_mnar_psnr']['verdict']}) "
          f"| KQ9 k2 PSNR {d['kq9_k2']['stack_psnr']:.2f} vs {d['kq9_k2']['ctl_psnr']:.2f} "
          f"| gp_mlfit 15-img CPU mean={d['gp_timing']['mean']:.2f}s")
    sg = d["sigmagp"]
    print(f"[ok] side study sigma-gp (development, 396 offline + 34-scan MAR 102 cases): "
          f"verdict={sg['verdict']} | B0 dmu=0.0 | B1 noncut u_r {sg['b1'][1][0]:+.5f} [{sg['b1'][1][1]:+.5f},{sg['b1'][1][2]:+.5f}] ({sg['b1'][2]}/25) "
          f"| B2 CRPS {100.0*sg['b2'][1]:+.3f}% | B3 CalErr {sg['b3'][1][0]:+.5f} | B4 lakes_int {sg['b4'][1][0]:+.5f} "
          f"| 34-scan MAR var-frz u_r {sg['ood_mar_vf']['unc_err_corr']['diff']:+.5f} ({sg['ood_mar_vf']['unc_err_corr']['verdict']}) "
          f"Cov90 {sg['ood_mar_vf']['coverage_90']['raw_a']:.5f} ({sg['ood_mar_vf']['coverage_90']['verdict']})")
    print(f"[ok] docs & ledgers: {n_doc} assertions passed (BLIND_LOOKS.md, verbatim tables & anchored prose)")
    print(f"[ok] hygiene: 0 forbidden paths, hostnames, emails, or keys across {n_hyg} files")
    print(f"REPLAY BETTER PASSED ({dt:.2f}s, pure Python {sys.version.split()[0]} stdlib)")


if __name__ == "__main__":
    main()
