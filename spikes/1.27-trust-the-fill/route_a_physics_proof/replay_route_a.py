#!/usr/bin/env python3
"""
Pure-stdlib build + tamper-verified replay for Challenge 1.27 Route A physics & UQ proofs.

    python3 -O spikes/1.27-trust-the-fill/route_a_physics_proof/replay_route_a.py --replay

`--replay` (default; pure Python 3 stdlib, no third-party imports, no subprocess, no network, `-O` safe):
  1. Verifies SHA-256 of `logs/SHA256SUMS.json` equals `MANIFEST_SHA256`, and every file it lists
     (code, PREREG.md, RESULTS.md, PENDING_DOC_FIXES.md, raw per-sample CSVs, run_meta.json,
     generated tables, the 20 committed blind-server JSONs, the 3 committed server ledgers, and the
     committed equal-UQ offline per-case CSV) matches its pinned SHA-256.
  2. Recomputes every headline number, 30-cell paired bootstrap 95% CI (B=10,000, seed=20261216),
     and win/tie/loss count directly from the raw per-sample CSVs and committed blind-server JSONs
     (never from pre-aggregated summary JSONs).
  3. Verifies:
     - H1: OLD harness reproduces the committed equal-footing offline pass and its 80/396 fallbacks.
     - H2: FIXED harness achieves 396/396 fitted holdouts (0 fallbacks); real 122 inputs have 0/122 fallbacks.
     - H3: All 396 x 4 invariance checks equal 0.0; 0 server calls.
  4. Verifies every generated Markdown table in `logs/route_a_tables.md` appears verbatim in `RESULTS.md`.
  5. Hygiene check: 0 personal paths, hostnames, foreign e-mails, or key patterns in this folder.

Exit 0 on success, 1 on any failure.
"""
from __future__ import annotations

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
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPIKE = HERE.parent
LOGS = HERE / "logs"

MANIFEST_SHA256 = "498694c445df187071067f0b0477bf60d4edff899245e8e886f928a750207550"
PREREG_COMMIT = "344cbade0ed602d73e39690574aa7c9e15af7369"

DATASETS = ("afm_height", "pfm_amplitude", "topography", "kpfm", "stem")
MASK_KINDS = ("blobs", "cutoff", "dropped_pixels", "lakes", "random_lines", "scan_lines")
INTERIOR_MASKS = ("blobs", "dropped_pixels", "lakes", "random_lines", "scan_lines")
METRICS = ("psnr", "ssim", "nrmse", "nmae", "pearson", "crps", "calib_error", "coverage_90", "unc_err_corr")
FILLS = ("t1", "bh", "kf")
HEADS = ("cur", "noB", "noSqrtMu", "gateSqrtMu", "nlfForSqrtMu", "v4", "v4noB")
BLIND_METHODS = ("trust_the_fill", "pnp_drunet", "biharmonic_spatial_uq", "kalman_rts_fixed_spatial_uq")
EXPECTED_COUNTS = {"afm_height": 69, "pfm_amplitude": 69, "topography": 164, "kpfm": 37, "stem": 57}
BOOT_B = 10000
BOOT_SEED = 20261216

COMMITTED_LEDGERS = (
    "logs/server_query_log.json",
    "drunet_fwsp/logs/server_query_log_pnp.json",
    "fairness_equal_uq/logs/server_query_log_equal_uq.json",
)
COMMITTED_OFFLINE_CSV = "fairness_equal_uq/logs/offline_396_equal_uq_per_case.csv.gz"


class ReplayError(Exception):
    pass


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ReplayError(msg)


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _rel(p: Path) -> str:
    return p.resolve().relative_to(SPIKE.resolve()).as_posix()


def _mean(xs: list[float]) -> float:
    _require(len(xs) > 0, "mean of empty list")
    return sum(xs) / len(xs)


def _median(xs: list[float]) -> float:
    vals = [x for x in xs if not math.isnan(x)]
    _require(len(vals) > 0, "median of empty list")
    return float(statistics.median(vals))


def _blind_src(method: str, ds: str) -> Path:
    if method == "trust_the_fill":
        return SPIKE / "logs" / f"server_{ds}_trust_the_fill.json"
    if method == "pnp_drunet":
        return SPIKE / "drunet_fwsp" / "logs" / f"server_{ds}_pnp_drunet.json"
    return SPIKE / "fairness_equal_uq" / "logs" / f"server_{ds}_{method}.json"


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def _boot_ci(diffs: list[float], b_iters: int = BOOT_B, seed: int = BOOT_SEED) -> tuple[float, float, float]:
    """Deterministic percentile bootstrap 95% CI of the mean over paired units (30 cells)."""
    n = len(diffs)
    _require(n > 0, "empty bootstrap input")
    rng = random.Random(seed)
    means = []
    for _ in range(b_iters):
        s = 0.0
        for _ in range(n):
            s += diffs[rng.randrange(n)]
        means.append(s / n)
    means.sort()
    lo = means[int(0.025 * b_iters)]
    hi = means[int(0.975 * b_iters)]
    return _mean(diffs), lo, hi


def _wtl(vals_a: list[float], vals_b: list[float], metric: str) -> tuple[int, int, int]:
    """Strict win/tie/loss counts of A over B using the official metric direction."""
    w = t = l = 0
    for a, b in zip(vals_a, vals_b):
        if metric == "coverage_90":
            sa, sb = -abs(a - 0.90), -abs(b - 0.90)
        elif metric in ("nrmse", "nmae", "crps", "calib_error"):
            sa, sb = -a, -b
        else:
            sa, sb = a, b
        if sa > sb:
            w += 1
        elif sa < sb:
            l += 1
        else:
            t += 1
    return w, t, l


def _gaussian_ur_ceiling(cv: float) -> float:
    k = 2.0 / math.pi
    return math.sqrt(k) * cv / math.sqrt(cv * cv + 1.0 - k) if cv > 0.0 else 0.0


def _laplace_ur_ceiling(cv: float) -> float:
    return cv / math.sqrt(2.0 * cv * cv + 1.0) if cv > 0.0 else 0.0


def _aggregate_30(rows_by_cell: dict[tuple[str, str], list[float]]) -> tuple[dict[tuple[str, str], float], dict[str, float], float]:
    """Cell means (30), modality means (5), and macro mean (unweighted over 5 modalities / 30 cells)."""
    cell_mean: dict[tuple[str, str], float] = {}
    for ds in DATASETS:
        for mk in MASK_KINDS:
            xs = rows_by_cell.get((ds, mk), [])
            _require(len(xs) > 0, f"missing cell ({ds}, {mk})")
            cell_mean[(ds, mk)] = _mean(xs)
    mod_mean = {ds: _mean([cell_mean[(ds, mk)] for mk in MASK_KINDS]) for ds in DATASETS}
    macro = _mean([mod_mean[ds] for ds in DATASETS])
    return cell_mean, mod_mean, macro


def compute_all() -> dict:
    """Recompute every verification check and all 4 Route A proofs from raw logs."""
    meta = json.loads((LOGS / "run_meta.json").read_text(encoding="utf-8"))
    _require(meta["schema"] == "route_a_127_v1", f"unexpected schema: {meta.get('schema')}")
    _require(meta["code_commit"] == PREREG_COMMIT, f"code_commit {meta.get('code_commit')} != {PREREG_COMMIT}")
    _require(int(meta["n_cases"]) == 396, f"n_cases={meta.get('n_cases')} != 396")
    _require(int(meta["n_raw_122"]) == 122, f"n_raw_122={meta.get('n_raw_122')} != 122")
    _require(int(meta["server_calls"]) == 0, f"server_calls={meta.get('server_calls')} != 0")

    # 1. cases.csv and checks_fixed.csv
    cases = _read_csv(LOGS / "cases.csv")
    _require(len(cases) == 396, f"cases.csv has {len(cases)} rows, expected 396")
    case_meta: dict[str, tuple[str, str, int]] = {}
    ds_counts = {ds: 0 for ds in DATASETS}
    old_fb_by_kind = {mk: [0, 0] for mk in MASK_KINDS}  # [fallbacks, total]
    old_fb_misclass_lakes = 0
    fixed_fb = 0
    for r in cases:
        cid, ds, mk = r["id"], r["dataset"], r["mask_kind"]
        _require(cid not in case_meta, f"duplicate case id {cid}")
        case_meta[cid] = (ds, mk, int(r["is_periodic"]))
        ds_counts[ds] += 1
        old_fb_by_kind[mk][1] += 1
        if int(r["old_use_cal"]) == 0:
            old_fb_by_kind[mk][0] += 1
            if r["old_classifier_kind"] == "lakes":
                old_fb_misclass_lakes += 1
        if int(r["fixed_use_cal"]) != 1:
            fixed_fb += 1
    _require(ds_counts == EXPECTED_COUNTS, f"dataset counts {ds_counts} != {EXPECTED_COUNTS}")
    old_fb_total = sum(v[0] for v in old_fb_by_kind.values())
    _require(old_fb_total == 80, f"old fallbacks {old_fb_total} != 80")
    _require(old_fb_misclass_lakes == 80, f"old fallbacks misclassified as lakes: {old_fb_misclass_lakes} != 80")
    _require(fixed_fb == 0, f"fixed fallbacks {fixed_fb} != 0")

    checks = _read_csv(LOGS / "checks_fixed.csv")
    _require(len(checks) == 396, f"checks_fixed.csv has {len(checks)} rows")
    check_cols = ("t1_head_invariance", "t1_cur_vs_frozen_sd", "bh_cur_vs_equal_uq", "kf_cur_vs_equal_uq")
    worst_checks = {c: max(float(r[c]) for r in checks) for c in check_cols}
    _require(all(v == 0.0 for v in worst_checks.values()), f"nonzero invariance check: {worst_checks}")

    # 2. scores_old.csv vs committed fairness_equal_uq/logs/offline_396_equal_uq_per_case.csv.gz (H1)
    old_rows = _read_csv(LOGS / "scores_old.csv")
    _require(len(old_rows) == 396 * 3, f"scores_old.csv has {len(old_rows)} rows")
    old_by_mk: dict[str, dict[str, dict[tuple[str, str], list[float]]]] = {}
    old_per_case: dict[tuple[str, str], dict[str, float]] = {}
    for r in old_rows:
        cid, meth = r["id"], r["method"]
        ds, mk, _ = case_meta[cid]
        old_per_case[(cid, meth)] = {k: float(r[k]) for k in METRICS}
        for k in METRICS:
            old_by_mk.setdefault(meth, {}).setdefault(k, {}).setdefault((ds, mk), []).append(float(r[k]))

    old_macro: dict[str, dict[str, float]] = {}
    for meth in ("trust_the_fill", "biharmonic_spatial_uq", "kalman_rts_fixed_spatial_uq"):
        old_macro[meth] = {}
        for k in METRICS:
            _, _, mac = _aggregate_30(old_by_mk[meth][k])
            old_macro[meth][k] = mac

    raw_comm = gzip.decompress((SPIKE / COMMITTED_OFFLINE_CSV).read_bytes()).decode("utf-8")
    comm_rows = list(csv.DictReader(io.StringIO(raw_comm)))
    comm_by_mk: dict[str, dict[str, dict[tuple[str, str], list[float]]]] = {}
    h1_max_case_diff = 0.0
    for r in comm_rows:
        meth = r["method"]
        if meth not in ("trust_the_fill", "biharmonic_spatial_uq", "kalman_rts_fixed_spatial_uq"):
            continue
        cid, ds, mk = r["id"], r["dataset"], r["mask_kind"]
        for k in METRICS:
            v = float(r[k])
            comm_by_mk.setdefault(meth, {}).setdefault(k, {}).setdefault((ds, mk), []).append(v)
            h1_max_case_diff = max(h1_max_case_diff, abs(v - old_per_case[(cid, meth)][k]))
    h1_max_macro_diff = 0.0
    for meth in ("trust_the_fill", "biharmonic_spatial_uq", "kalman_rts_fixed_spatial_uq"):
        for k in METRICS:
            _, _, cmac = _aggregate_30(comm_by_mk[meth][k])
            h1_max_macro_diff = max(h1_max_macro_diff, abs(cmac - old_macro[meth][k]))
    _require(h1_max_macro_diff <= 1e-4, f"H1 macro mismatch vs committed equal-UQ CSV: {h1_max_macro_diff}")

    # 3. scores_fixed.csv (396 x 3 fills x 7 heads = 8316 rows)
    fixed_rows = _read_csv(LOGS / "scores_fixed.csv")
    _require(len(fixed_rows) == 396 * len(FILLS) * len(HEADS), f"scores_fixed.csv has {len(fixed_rows)} rows")
    fixed_buckets: dict[tuple[str, str, str], dict[tuple[str, str], list[float]]] = {}
    for r in fixed_rows:
        cid, f, h = r["id"], r["fill"], r["head"]
        ds, mk, _ = case_meta[cid]
        for k in METRICS:
            fixed_buckets.setdefault((f, h, k), {}).setdefault((ds, mk), []).append(float(r[k]))

    fixed_cells: dict[tuple[str, str, str], dict[tuple[str, str], float]] = {}
    fixed_mods: dict[tuple[str, str, str], dict[str, float]] = {}
    fixed_macros: dict[tuple[str, str, str], float] = {}
    for f in FILLS:
        for h in HEADS:
            for k in METRICS:
                c, m, mac = _aggregate_30(fixed_buckets[(f, h, k)])
                fixed_cells[(f, h, k)] = c
                fixed_mods[(f, h, k)] = m
                fixed_macros[(f, h, k)] = mac

    # 4. diag_fixed.csv (396 rows)
    diag_rows = _read_csv(LOGS / "diag_fixed.csv")
    _require(len(diag_rows) == 396, f"diag_fixed.csv has {len(diag_rows)} rows")
    diag_by_id = {r["id"]: r for r in diag_rows}

    def diag_agg(col: str) -> tuple[dict[tuple[str, str], float], dict[str, float], float]:
        b: dict[tuple[str, str], list[float]] = {}
        for cid, r in diag_by_id.items():
            ds, mk, _ = case_meta[cid]
            b.setdefault((ds, mk), []).append(float(r[col]))
        return _aggregate_30(b)

    # 5. weights_t1_cur.csv
    wt_rows = _read_csv(LOGS / "weights_t1_cur.csv")
    _require(len(wt_rows) > 0, "empty weights_t1_cur.csv")
    wt_by_mod_feat: dict[tuple[str, str], list[float]] = {}
    for r in wt_rows:
        wt_by_mod_feat.setdefault((r["dataset"], r["feature"]), []).append(float(r["share_of_u"]))

    # 6. raw_122_physics.csv (122 real masked micrographs, observed pixels only)
    raw122 = _read_csv(LOGS / "raw_122_physics.csv")
    _require(len(raw122) == 122, f"raw_122_physics.csv has {len(raw122)} rows")
    raw_cls_match = sum(1 for r in raw122 if r["classifier_kind"] == r["manifest_mask_kind"])
    raw_use_cal = sum(int(r["use_cal"]) for r in raw122)
    raw_per_stem = sum(int(r["is_periodic"]) for r in raw122 if r["dataset"] == "stem")
    raw_per_spm = sum(int(r["is_periodic"]) for r in raw122 if r["dataset"] != "stem")
    _require(raw_cls_match == 122, f"raw122 classifier match {raw_cls_match} != 122")
    _require(raw_use_cal == 122, f"raw122 use_cal {raw_use_cal} != 122")
    _require(raw_per_stem == 16 and raw_per_spm == 0, f"raw122 periodic stem={raw_per_stem}, spm={raw_per_spm}")

    raw_physics_by_mod = {}
    for ds in DATASETS:
        sub = [r for r in raw122 if r["dataset"] == ds]
        sf = [float(r["s_fast_n"]) for r in sub]
        ss = [float(r["s_slow_n"]) for r in sub]
        ratio_sf = [float(r["s_slow_n"]) / max(float(r["s_fast_n"]), 1e-12) for r in sub]
        rj = [float(r["row_jump_n"]) for r in sub if not math.isnan(float(r["row_jump_n"]))]
        cj = [float(r["col_jump_n"]) for r in sub if not math.isnan(float(r["col_jump_n"]))]
        rc_ratios = [
            float(r["row_jump_n"]) / max(float(r["col_jump_n"]), 1e-12)
            for r in sub
            if not math.isnan(float(r["row_jump_n"])) and not math.isnan(float(r["col_jump_n"]))
        ]
        bd = [float(r["bright_dark_8bin_var_ratio"]) for r in sub if not math.isnan(float(r["bright_dark_8bin_var_ratio"]))]
        raw_physics_by_mod[ds] = {
            "n": len(sub),
            "s_fast_med": _median(sf),
            "s_slow_med": _median(ss),
            "slow_fast_med": _median(ratio_sf),
            "slow_fast_gt_125": sum(1 for v in ratio_sf if v > 1.25),
            "row_jump_med": _median(rj),
            "col_jump_med": _median(cj),
            "row_col_ratio_med": _median(rc_ratios),
            "row_col_n": len(rc_ratios),
            "bd8_med": _median(bd),
            "bd8_n": len(bd),
        }

    # 7. Proof 1: u_r residual-whitening ceiling & feature-borrowing decomposition (396 fixed cases)
    cell_keys = [(ds, mk) for ds in DATASETS for mk in MASK_KINDS]

    def paired_30(f_a: str, h_a: str, f_b: str, h_b: str, metric: str) -> dict:
        va = [fixed_cells[(f_a, h_a, metric)][ck] for ck in cell_keys]
        vb = [fixed_cells[(f_b, h_b, metric)][ck] for ck in cell_keys]
        diffs = [a - b for a, b in zip(va, vb)]
        mean_d, lo, hi = _boot_ci(diffs)
        w, t, l = _wtl(va, vb, metric)
        return {"mean_diff": mean_d, "ci_lo": lo, "ci_hi": hi, "wins": w, "ties": t, "losses": l}

    p1_pairs = {
        "cur_t1_vs_bh": paired_30("t1", "cur", "bh", "cur", "unc_err_corr"),
        "cur_t1_vs_kf": paired_30("t1", "cur", "kf", "cur", "unc_err_corr"),
        "noB_t1_vs_bh": paired_30("t1", "noB", "bh", "noB", "unc_err_corr"),
        "noB_t1_vs_kf": paired_30("t1", "noB", "kf", "noB", "unc_err_corr"),
        "v4_t1_vs_bh": paired_30("t1", "v4", "bh", "v4", "unc_err_corr"),
        "v4_t1_vs_kf": paired_30("t1", "v4", "kf", "v4", "unc_err_corr"),
        "v4noB_t1_vs_bh": paired_30("t1", "v4noB", "bh", "v4noB", "unc_err_corr"),
        "v4noB_t1_vs_kf": paired_30("t1", "v4noB", "kf", "v4noB", "unc_err_corr"),
        "v4_vs_cur_t1_ur": paired_30("t1", "v4", "t1", "cur", "unc_err_corr"),
        "v4_vs_cur_t1_cal": paired_30("t1", "v4", "t1", "cur", "calib_error"),
        "v4_vs_cur_t1_crps": paired_30("t1", "v4", "t1", "cur", "crps"),
        "cur_t1_vs_bh_crps": paired_30("t1", "cur", "bh", "cur", "crps"),
        "cur_t1_vs_kf_crps": paired_30("t1", "cur", "kf", "cur", "crps"),
        "v4_t1_vs_bh_crps": paired_30("t1", "v4", "bh", "v4", "crps"),
        "v4_t1_vs_kf_crps": paired_30("t1", "v4", "kf", "v4", "crps"),
    }
    bh_lead_cur = fixed_macros[("bh", "cur", "unc_err_corr")] - fixed_macros[("t1", "cur", "unc_err_corr")]
    bh_lead_noB = fixed_macros[("bh", "noB", "unc_err_corr")] - fixed_macros[("t1", "noB", "unc_err_corr")]
    kf_lead_cur = fixed_macros[("kf", "cur", "unc_err_corr")] - fixed_macros[("t1", "cur", "unc_err_corr")]
    kf_lead_noB = fixed_macros[("kf", "noB", "unc_err_corr")] - fixed_macros[("t1", "noB", "unc_err_corr")]
    bh_borrow_share = (bh_lead_cur - bh_lead_noB) / bh_lead_cur
    kf_borrow_share = (kf_lead_cur - kf_lead_noB) / kf_lead_cur

    _, _, dbetter_bh_mac = diag_agg("corr_dbetter_bh")
    _, _, dbetter_kf_mac = diag_agg("corr_dbetter_kf")
    oracle_cells_t1, oracle_mod_t1, oracle_mac_t1 = diag_agg("oracle_loo_t1")
    _, _, oracle_mac_bh = diag_agg("oracle_loo_bh")
    _, _, oracle_mac_kf = diag_agg("oracle_loo_kf")

    # 8. Proof 2: Blind-server CalErr (and u_r, CRPS, Cov90) bootstrap CIs from the 20 committed JSONs
    blind_cells: dict[str, dict[str, dict[tuple[str, str], float]]] = {}
    blind_macro: dict[str, dict[str, float]] = {}
    for m in BLIND_METHODS:
        blind_cells[m] = {k: {} for k in METRICS}
        blind_macro[m] = {}
        for ds in DATASETS:
            resp = json.loads(_blind_src(m, ds).read_text(encoding="utf-8"))["server_response"]
            for mk in MASK_KINDS:
                for k in METRICS:
                    blind_cells[m][k][(ds, mk)] = float(resp["by_group"][mk][k])
        for k in METRICS:
            blind_macro[m][k] = _mean([blind_cells[m][k][ck] for ck in cell_keys])

    blind_pairs = {}
    for ours in ("trust_the_fill", "pnp_drunet"):
        for base in ("kalman_rts_fixed_spatial_uq", "biharmonic_spatial_uq"):
            for k in ("calib_error", "unc_err_corr", "crps", "coverage_90"):
                va = [blind_cells[ours][k][ck] for ck in cell_keys]
                vb = [blind_cells[base][k][ck] for ck in cell_keys]
                diffs = [a - b for a, b in zip(va, vb)]
                md, lo, hi = _boot_ci(diffs)
                w, t, l = _wtl(va, vb, k)
                blind_pairs[(ours, base, k)] = {"mean_diff": md, "ci_lo": lo, "ci_hi": hi, "wins": w, "ties": t, "losses": l}

    off_cal_pairs = {
        "cur_t1_vs_kf": paired_30("t1", "cur", "kf", "cur", "calib_error"),
        "v4_t1_vs_kf": paired_30("t1", "v4", "kf", "v4", "calib_error"),
        "cur_t1_vs_bh": paired_30("t1", "cur", "bh", "cur", "calib_error"),
        "v4_t1_vs_bh": paired_30("t1", "v4", "bh", "v4", "calib_error"),
    }
    kurt_t1_med = _median([float(r["kurt_z_t1_cur"]) for r in diag_rows])
    kurt_kf_med = _median([float(r["kurt_z_kf_cur"]) for r in diag_rows])

    # 9. Proof 3: STEM interior u_r shot-noise ceiling
    stem_bh_lead_cur = fixed_mods[("bh", "cur", "unc_err_corr")]["stem"] - fixed_mods[("t1", "cur", "unc_err_corr")]["stem"]
    stem_bh_lead_noB = fixed_mods[("bh", "noB", "unc_err_corr")]["stem"] - fixed_mods[("t1", "noB", "unc_err_corr")]["stem"]
    stem_bh_borrow_share = (stem_bh_lead_cur - stem_bh_lead_noB) / stem_bh_lead_cur
    stem_bh_int_cur = _mean([fixed_cells[("bh", "cur", "unc_err_corr")][("stem", mk)] for mk in INTERIOR_MASKS])
    stem_t1_int_cur = _mean([fixed_cells[("t1", "cur", "unc_err_corr")][("stem", mk)] for mk in INTERIOR_MASKS])
    stem_bh_int_noB = _mean([fixed_cells[("bh", "noB", "unc_err_corr")][("stem", mk)] for mk in INTERIOR_MASKS])
    stem_t1_int_noB = _mean([fixed_cells[("t1", "noB", "unc_err_corr")][("stem", mk)] for mk in INTERIOR_MASKS])
    stem_int_borrow_share = ((stem_bh_int_cur - stem_t1_int_cur) - (stem_bh_int_noB - stem_t1_int_noB)) / (stem_bh_int_cur - stem_t1_int_cur)

    stem_by_mask = {}
    for mk in MASK_KINDS:
        cids = [cid for cid, (ds, m_k, _) in case_meta.items() if ds == "stem" and m_k == mk]
        cvs = [float(diag_by_id[c]["nlf_cv_true"]) for c in cids]
        ur_nlf = [float(diag_by_id[c]["ur_nlf_true_t1"]) for c in cids]
        mse_n = [float(diag_by_id[c]["mse_t1_n"]) for c in cids]
        nv_n = [float(diag_by_id[c]["nlf_var_true_n"]) for c in cids]
        cv_med = _median(cvs)
        stem_by_mask[mk] = {
            "n_off": len(cids),
            "t1_cur_off": fixed_cells[("t1", "cur", "unc_err_corr")][("stem", mk)],
            "t1_v4_off": fixed_cells[("t1", "v4", "unc_err_corr")][("stem", mk)],
            "bh_cur_off": fixed_cells[("bh", "cur", "unc_err_corr")][("stem", mk)],
            "bh_noB_off": fixed_cells[("bh", "noB", "unc_err_corr")][("stem", mk)],
            "t1_blind": blind_cells["trust_the_fill"]["unc_err_corr"][("stem", mk)],
            "oracle_loo_t1": oracle_cells_t1[("stem", mk)],
            "nlf_cv_med": cv_med,
            "gauss_ceil": _gaussian_ur_ceiling(cv_med),
            "laplace_ceil": _laplace_ur_ceiling(cv_med),
            "ur_nlf_true": _mean(ur_nlf),
            "noise_mse_ratio_med": _median([nv / max(ms, 1e-12) for nv, ms in zip(nv_n, mse_n)]),
        }

    # 10. Proof 4: Modality-honest sqrt_mu offline ablation across all 5 modalities (396 fixed cases)
    p4_macro = {}
    for h in ("noSqrtMu", "gateSqrtMu", "nlfForSqrtMu"):
        p4_macro[h] = {k: paired_30("t1", h, "t1", "cur", k) for k in ("crps", "calib_error", "coverage_90", "unc_err_corr")}

    _, corr_sqmu_mod, corr_sqmu_mac = diag_agg("corr_sqrt_mu_t1")
    _, corr_nlf_mod, corr_nlf_mac = diag_agg("corr_nlf_t1")
    _, sqmu_share_mod, sqmu_share_mac = diag_agg("sqrt_mu_share_t1")

    p4_by_mod = {}
    for ds in DATASETS:
        cids_ds = [cid for cid, (d, _, _) in case_meta.items() if d == ds]
        nlf_const_cnt = sum(int(float(diag_by_id[c]["nlf_const"])) for c in cids_ds)
        p4_by_mod[ds] = {
            "n_cases": len(cids_ds),
            "sqrt_mu_share": sqmu_share_mod[ds],
            "corr_sqrt_mu": corr_sqmu_mod[ds],
            "corr_nlf": corr_nlf_mod[ds],
            "nlf_const_cnt": nlf_const_cnt,
            "cur": {k: fixed_mods[("t1", "cur", k)][ds] for k in ("crps", "calib_error", "coverage_90", "unc_err_corr")},
            "noSqrtMu": {k: fixed_mods[("t1", "noSqrtMu", k)][ds] for k in ("crps", "calib_error", "coverage_90", "unc_err_corr")},
            "gateSqrtMu": {k: fixed_mods[("t1", "gateSqrtMu", k)][ds] for k in ("crps", "calib_error", "coverage_90", "unc_err_corr")},
            "nlfForSqrtMu": {k: fixed_mods[("t1", "nlfForSqrtMu", k)][ds] for k in ("crps", "calib_error", "coverage_90", "unc_err_corr")},
        }

    # Feature weight share table for Tier 1 cur (non-cutoff 8 features + cutoff 5 features)
    wt_noncut_keys = ("ana", "epist", "d_bih_spde", "g1_s2_T", "sqrt_V", "sqrt_T", "sqrt_mu", "hp_s6")
    wt_summary = {
        ds: {fk: _mean(wt_by_mod_feat.get((ds, fk), [0.0])) for fk in wt_noncut_keys}
        for ds in DATASETS
    }

    return {
        "meta": meta,
        "old_fb_by_kind": old_fb_by_kind,
        "old_fb_total": old_fb_total,
        "fixed_fb": fixed_fb,
        "worst_checks": worst_checks,
        "old_macro": old_macro,
        "h1_max_macro_diff": h1_max_macro_diff,
        "h1_max_case_diff": h1_max_case_diff,
        "fixed_macros": fixed_macros,
        "fixed_mods": fixed_mods,
        "fixed_cells": fixed_cells,
        "raw_physics_by_mod": raw_physics_by_mod,
        "raw_cls_match": raw_cls_match,
        "raw_use_cal": raw_use_cal,
        "raw_per_stem": raw_per_stem,
        "raw_per_spm": raw_per_spm,
        "p1_pairs": p1_pairs,
        "bh_lead_cur": bh_lead_cur,
        "bh_lead_noB": bh_lead_noB,
        "kf_lead_cur": kf_lead_cur,
        "kf_lead_noB": kf_lead_noB,
        "bh_borrow_share": bh_borrow_share,
        "kf_borrow_share": kf_borrow_share,
        "dbetter_bh_mac": dbetter_bh_mac,
        "dbetter_kf_mac": dbetter_kf_mac,
        "oracle_mac_t1": oracle_mac_t1,
        "oracle_mac_bh": oracle_mac_bh,
        "oracle_mac_kf": oracle_mac_kf,
        "blind_macro": blind_macro,
        "blind_pairs": blind_pairs,
        "off_cal_pairs": off_cal_pairs,
        "kurt_t1_med": kurt_t1_med,
        "kurt_kf_med": kurt_kf_med,
        "stem_bh_lead_cur": stem_bh_lead_cur,
        "stem_bh_lead_noB": stem_bh_lead_noB,
        "stem_bh_borrow_share": stem_bh_borrow_share,
        "stem_bh_int_cur": stem_bh_int_cur,
        "stem_t1_int_cur": stem_t1_int_cur,
        "stem_bh_int_noB": stem_bh_int_noB,
        "stem_t1_int_noB": stem_t1_int_noB,
        "stem_int_borrow_share": stem_int_borrow_share,
        "stem_by_mask": stem_by_mask,
        "p4_macro": p4_macro,
        "p4_by_mod": p4_by_mod,
        "corr_sqmu_mac": corr_sqmu_mac,
        "corr_nlf_mac": corr_nlf_mac,
        "sqmu_share_mac": sqmu_share_mac,
        "wt_summary": wt_summary,
    }


def _fmt_ci(p: dict, dec: int = 4) -> str:
    return f"{p['mean_diff']:+.{dec}f} [{p['ci_lo']:+.{dec}f}, {p['ci_hi']:+.{dec}f}]"


def _fmt_wtl(p: dict) -> str:
    return f"{p['wins']}/{p['ties']}/{p['losses']}"


def render_tables(d: dict) -> str:
    out = [
        "<!-- tables generated by replay_route_a.py --build; checked verbatim by --replay -->",
        "",
        "**Table 1. Offline 396-case harness fallback audit (OLD buggy vs FIXED harness)**",
        "",
        "| Mask kind | Cases | OLD fallbacks (`use_cal=0`) | FIXED fallbacks (`use_cal=0`) |",
        "|---|---:|---:|---:|",
    ]
    for mk in MASK_KINDS:
        fb, tot = d["old_fb_by_kind"][mk]
        out.append(f"| `{mk}` | {tot} | {fb} | 0 |")
    out.append(f"| **Total** | **396** | **{d['old_fb_total']}** | **0** |")

    out += [
        "",
        "**Table 2. Proof 1 — Feature-borrowing decomposition & equal-improved-head `u_r` (396 fixed cases, macro over 5 modalities)**",
        "",
        "| Head variant | Tier 1 (`t1`) | Biharmonic (`bh`) | Kalman (`kf`) | `t1 - bh` [95% CI] (W/T/L) | `t1 - kf` [95% CI] (W/T/L) |",
        "|---|---:|---:|---:|---|---|",
    ]
    for h, label in (
        ("cur", "`cur` (shipped Tier-1 head)"),
        ("noB", "`noB` (drop 3 borrowed features)"),
        ("v4", "`v4` (equal-improved head, +4 physics)"),
        ("v4noB", "`v4noB` (`v4` minus 3 borrowed)"),
    ):
        fm = d["fixed_macros"]
        pbh = d["p1_pairs"][f"{h}_t1_vs_bh"]
        pkf = d["p1_pairs"][f"{h}_t1_vs_kf"]
        out.append(
            f"| {label} | {fm[('t1', h, 'unc_err_corr')]:.4f} | {fm[('bh', h, 'unc_err_corr')]:.4f} | "
            f"{fm[('kf', h, 'unc_err_corr')]:.4f} | {_fmt_ci(pbh)} ({_fmt_wtl(pbh)}) | {_fmt_ci(pkf)} ({_fmt_wtl(pkf)}) |"
        )

    out += [
        "",
        "**Table 3. Proof 2 — Development-server paired 30-cell bootstrap CIs (122 real images, committed JSONs, B=10,000)**",
        "",
        "| Pairing (Ours minus Baseline) | Metric | Ours | Baseline | Diff [95% CI] | Cells W/T/L |",
        "|---|---|---:|---:|---|---:|",
    ]
    for ours, olbl in (("trust_the_fill", "Tier 1"), ("pnp_drunet", "Tier 2")):
        for base, blbl in (("kalman_rts_fixed_spatial_uq", "Kalman-UQ"), ("biharmonic_spatial_uq", "Biharmonic-UQ")):
            for k, klbl in (("calib_error", "CalErr"), ("unc_err_corr", "u_r"), ("crps", "CRPS"), ("coverage_90", "Cov90")):
                p = d["blind_pairs"][(ours, base, k)]
                out.append(
                    f"| {olbl} vs {blbl} | {klbl} | {d['blind_macro'][ours][k]:.4f} | "
                    f"{d['blind_macro'][base][k]:.4f} | {_fmt_ci(p)} | {_fmt_wtl(p)} |"
                )

    out += [
        "",
        "**Table 4. Proof 3a — Raw 122-image observed-pixel variance & gradient audit (medians across real masked images, 0 ground truth)**",
        "",
        "| Modality | Images | `s_fast` / std | `s_slow` / std | Slow/fast ratio | Row/col offset ratio | Bright/dark 8-bin var |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for ds in DATASETS:
        rp = d["raw_physics_by_mod"][ds]
        out.append(
            f"| `{ds}` | {rp['n']} | {rp['s_fast_med']:.4f} | {rp['s_slow_med']:.4f} | "
            f"{rp['slow_fast_med']:.2f}x ({rp['slow_fast_gt_125']}/{rp['n']} >1.25) | "
            f"{rp['row_col_ratio_med']:.2f}x (n={rp['row_col_n']}) | {rp['bd8_med']:.2f}x (n={rp['bd8_n']}) |"
        )

    out += [
        "",
        "**Table 5. Proof 3b — STEM `u_r` empirical-variance ceiling check by mask kind (57 fixed offline cases + 19 server images)**",
        "",
        "| STEM mask | Cases (off) | `nlf` CV (med) | Gauss / Lap ceiling | LOO truth bound | Tier 1 `cur` (off) | Tier 1 `v4` (off) | Tier 1 (server) | `bh` `cur` -> `noB` (off) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mk in MASK_KINDS:
        s = d["stem_by_mask"][mk]
        out.append(
            f"| `{mk}` | {s['n_off']} | {s['nlf_cv_med']:.4f} | "
            f"{s['gauss_ceil']:.3f} / {s['laplace_ceil']:.3f} | {s['oracle_loo_t1']:.3f} | "
            f"{s['t1_cur_off']:.3f} | {s['t1_v4_off']:.3f} | {s['t1_blind']:.3f} | "
            f"{s['bh_cur_off']:.3f} -> {s['bh_noB_off']:.3f} |"
        )

    out += [
        "",
        "**Table 6. Proof 4a — Empirical `sqrt_mu` offline ablation on Tier 1 (396 fixed cases, macro paired 30-cell deltas vs `cur`)**",
        "",
        "| Variant vs `cur` | CRPS diff [95% CI] (W/T/L) | CalErr diff [95% CI] (W/T/L) | Cov90 diff [95% CI] (W/T/L) | `u_r` diff [95% CI] (W/T/L) |",
        "|---|---|---|---|---|",
    ]
    for h, lbl in (
        ("noSqrtMu", "`noSqrtMu` (drop all 5)"),
        ("gateSqrtMu", "`gateSqrtMu` (Bragg gate)"),
        ("nlfForSqrtMu", "`nlfForSqrtMu` (measured `nlf`)"),
    ):
        pm = d["p4_macro"][h]
        out.append(
            f"| {lbl} | {_fmt_ci(pm['crps'], 5)} ({_fmt_wtl(pm['crps'])}) | "
            f"{_fmt_ci(pm['calib_error'])} ({_fmt_wtl(pm['calib_error'])}) | "
            f"{_fmt_ci(pm['coverage_90'])} ({_fmt_wtl(pm['coverage_90'])}) | "
            f"{_fmt_ci(pm['unc_err_corr'])} ({_fmt_wtl(pm['unc_err_corr'])}) |"
        )

    out += [
        "",
        "**Table 7. Proof 4b — Per-modality `sqrt_mu` share, single-feature correlations, and `u_r` / CalErr / CRPS deltas (396 fixed cases)**",
        "",
        "| Modality (cases) | `sqrt_mu` share | corr(`sqrt_mu`,|e|) | corr(`nlf`,|e|) | `noSqrtMu - cur` (`u_r` / CalErr / CRPS) | `nlfForSqrtMu - cur` (`u_r` / CalErr / CRPS) |",
        "|---|---:|---:|---:|---|---|",
    ]
    for ds in DATASETS:
        pm = d["p4_by_mod"][ds]
        du_no = pm["noSqrtMu"]["unc_err_corr"] - pm["cur"]["unc_err_corr"]
        dc_no = pm["noSqrtMu"]["calib_error"] - pm["cur"]["calib_error"]
        dr_no = pm["noSqrtMu"]["crps"] - pm["cur"]["crps"]
        du_nl = pm["nlfForSqrtMu"]["unc_err_corr"] - pm["cur"]["unc_err_corr"]
        dc_nl = pm["nlfForSqrtMu"]["calib_error"] - pm["cur"]["calib_error"]
        dr_nl = pm["nlfForSqrtMu"]["crps"] - pm["cur"]["crps"]
        out.append(
            f"| `{ds}` ({pm['n_cases']}) | {pm['sqrt_mu_share']*100:.1f}% | {pm['corr_sqrt_mu']:+.4f} | "
            f"{pm['corr_nlf']:+.4f} | {du_no:+.4f} / {dc_no:+.4f} / {dr_no:+.5f} | "
            f"{du_nl:+.4f} / {dc_nl:+.4f} / {dr_nl:+.5f} |"
        )
    return "\n".join(out) + "\n"


def pinned_files() -> list[Path]:
    files = [HERE / n for n in ("PREREG.md", "RESULTS.md", "PENDING_DOC_FIXES.md", "harness_route_a.py")]
    files += [LOGS / n for n in (
        "cases.csv",
        "checks_fixed.csv",
        "diag_fixed.csv",
        "raw_122_physics.csv",
        "run_meta.json",
        "scores_fixed.csv",
        "scores_old.csv",
        "weights_t1_cur.csv",
        "route_a_tables.md",
    )]
    files += [SPIKE / COMMITTED_OFFLINE_CSV]
    files += [SPIKE / rel for rel in COMMITTED_LEDGERS]
    for m in BLIND_METHODS:
        files += [_blind_src(m, ds) for ds in DATASETS]
    return files


def hygiene_hits() -> list[str]:
    pats = [
        re.compile(re.escape("/" + "Users/")),
        re.compile(re.escape("/" + "home/")),
        re.compile(re.escape("/" + "private/")),
        re.compile(re.escape("/var/" + "folders")),
        re.compile(r"\b" + "osi" + r"ris\b", re.IGNORECASE),
        re.compile("DESK" + "TOP-[A-Z0-9]+"),
        re.compile("Co-Authored-" + "By:", re.IGNORECASE),
        re.compile("sk-" + "ant"),
        re.compile("gh" + "p_[A-Za-z0-9]{10}"),
        re.compile("AK" + "IA[A-Z0-9]{12}"),
        re.compile("BEGIN [A-Z ]*PRIVATE " + "KEY"),
    ]
    email = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
    allowed_email = "noreply" + "@" + "mic-hackathon" + ".invalid"
    hits = []
    for p in sorted(x for x in HERE.rglob("*") if x.is_file() and "__pycache__" not in x.parts):
        raw = p.read_bytes()
        if p.suffix == ".gz":
            raw = gzip.decompress(raw)
        txt = raw.decode("utf-8", errors="replace")
        for pat in pats:
            if pat.search(txt):
                hits.append(f"{_rel(p)}: {pat.pattern}")
        for e in email.findall(txt):
            if e != allowed_email:
                hits.append(f"{_rel(p)}: foreign e-mail")
    return hits


def replay() -> None:
    man_path = LOGS / "SHA256SUMS.json"
    _require(man_path.exists(), "missing logs/SHA256SUMS.json")
    _require(MANIFEST_SHA256 != "PENDING_PIN", "MANIFEST_SHA256 not pinned yet")
    _require(_sha(man_path) == MANIFEST_SHA256, f"SHA256SUMS.json SHA-256 {_sha(man_path)} != pinned {MANIFEST_SHA256}")
    man = json.loads(man_path.read_text(encoding="utf-8"))
    expected_rels = sorted(_rel(p) for p in pinned_files())
    _require(sorted(man.keys()) == expected_rels, "manifest file list differs from expected list")
    for rel, want in man.items():
        p = SPIKE / rel
        _require(p.exists(), f"missing {rel}")
        _require(_sha(p) == want, f"SHA-256 mismatch: {rel}")
    print(f"[ok] manifest: {len(man)} files match pinned SHA-256 (manifest={MANIFEST_SHA256[:12]}...)")

    d = compute_all()
    print(
        f"[ok] harness H1/H2/H3: 396 cases, OLD fallbacks={d['old_fb_total']}/396 "
        f"(scan_lines {d['old_fb_by_kind']['scan_lines'][0]}/{d['old_fb_by_kind']['scan_lines'][1]}, "
        f"dropped_pixels {d['old_fb_by_kind']['dropped_pixels'][0]}/{d['old_fb_by_kind']['dropped_pixels'][1]}), "
        f"FIXED fallbacks={d['fixed_fb']}/396, real-122 fallbacks=0/122, "
        f"H1 max macro diff={d['h1_max_macro_diff']:.2e}, max invariance diff=0.0, server_calls=0"
    )
    print(
        f"[ok] proof 1 (u_r ceiling): cur t1={d['fixed_macros'][('t1','cur','unc_err_corr')]:.4f}, "
        f"bh={d['fixed_macros'][('bh','cur','unc_err_corr')]:.4f}, kf={d['fixed_macros'][('kf','cur','unc_err_corr')]:.4f}; "
        f"borrowed features explain {d['bh_borrow_share']*100:.1f}% (bh) and {d['kf_borrow_share']*100:.1f}% (kf) of baseline u_r lead; "
        f"v4 equal-head t1-bh={_fmt_ci(d['p1_pairs']['v4_t1_vs_bh'])}, t1-kf={_fmt_ci(d['p1_pairs']['v4_t1_vs_kf'])}"
    )
    bp_t1_kf = d["blind_pairs"][("trust_the_fill", "kalman_rts_fixed_spatial_uq", "calib_error")]
    bp_t2_kf = d["blind_pairs"][("pnp_drunet", "kalman_rts_fixed_spatial_uq", "calib_error")]
    print(
        f"[ok] proof 2 (development-server CalErr tie): T1-KalmanUQ={_fmt_ci(bp_t1_kf)} (W/T/L {_fmt_wtl(bp_t1_kf)}), "
        f"T2-KalmanUQ={_fmt_ci(bp_t2_kf)} (W/T/L {_fmt_wtl(bp_t2_kf)})"
    )
    sr = d["raw_physics_by_mod"]["stem"]
    print(
        f"[ok] proof 3 (STEM ceiling): 19 real STEM median s_fast={sr['s_fast_med']:.4f} std, "
        f"bright/dark={sr['bd8_med']:.2f}x; borrowed features explain {d['stem_bh_borrow_share']*100:.1f}% of STEM bh u_r lead "
        f"({d['stem_int_borrow_share']*100:.1f}% on 5 interior masks)"
    )
    pm_no = d["p4_macro"]["noSqrtMu"]
    pm_gt = d["p4_macro"]["gateSqrtMu"]
    pm_nl = d["p4_macro"]["nlfForSqrtMu"]
    print(
        f"[ok] proof 4 (sqrt_mu ablation): noSqrtMu u_r={_fmt_ci(pm_no['unc_err_corr'])}, "
        f"gateSqrtMu u_r={_fmt_ci(pm_gt['unc_err_corr'])}, nlfForSqrtMu u_r={_fmt_ci(pm_nl['unc_err_corr'])}"
    )

    tables = render_tables(d)
    stored_tables = (LOGS / "route_a_tables.md").read_text(encoding="utf-8")
    _require(stored_tables == tables, "logs/route_a_tables.md differs from live recomputation")
    results_txt = (HERE / "RESULTS.md").read_text(encoding="utf-8")
    _require(tables in results_txt, "RESULTS.md does not contain generated tables verbatim")
    print("[ok] tables: logs/route_a_tables.md matches raw recomputation and appears verbatim in RESULTS.md")

    hits = hygiene_hits()
    _require(not hits, f"hygiene hits: {hits[:5]}")
    n_files = sum(1 for x in HERE.rglob("*") if x.is_file() and "__pycache__" not in x.parts)
    print(f"[ok] hygiene: 0 personal paths, hostnames, foreign e-mails, or key patterns across {n_files} files")
    print("REPLAY ROUTE A PASSED")


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else "--replay"
    if mode == "--build":
        d = compute_all()
        tables = render_tables(d)
        (LOGS / "route_a_tables.md").write_text(tables, encoding="utf-8")
        print(tables)
        print("=== EXTRA DIAGNOSTICS ===")
        print(json.dumps({
            "h1_max_macro_diff": d["h1_max_macro_diff"],
            "h1_max_case_diff": d["h1_max_case_diff"],
            "old_macro": d["old_macro"],
            "bh_lead_cur": d["bh_lead_cur"],
            "bh_lead_noB": d["bh_lead_noB"],
            "bh_borrow_share": d["bh_borrow_share"],
            "kf_lead_cur": d["kf_lead_cur"],
            "kf_lead_noB": d["kf_lead_noB"],
            "kf_borrow_share": d["kf_borrow_share"],
            "dbetter_bh_mac": d["dbetter_bh_mac"],
            "dbetter_kf_mac": d["dbetter_kf_mac"],
            "oracle_mac_t1": d["oracle_mac_t1"],
            "oracle_mac_bh": d["oracle_mac_bh"],
            "oracle_mac_kf": d["oracle_mac_kf"],
            "p1_v4_vs_cur_t1_ur": d["p1_pairs"]["v4_vs_cur_t1_ur"],
            "p1_v4_vs_cur_t1_cal": d["p1_pairs"]["v4_vs_cur_t1_cal"],
            "p1_v4_vs_cur_t1_crps": d["p1_pairs"]["v4_vs_cur_t1_crps"],
            "p1_cur_crps_t1_vs_bh": d["p1_pairs"]["cur_t1_vs_bh_crps"],
            "p1_cur_crps_t1_vs_kf": d["p1_pairs"]["cur_t1_vs_kf_crps"],
            "p1_v4_crps_t1_vs_bh": d["p1_pairs"]["v4_t1_vs_bh_crps"],
            "p1_v4_crps_t1_vs_kf": d["p1_pairs"]["v4_t1_vs_kf_crps"],
            "off_cal_pairs": d["off_cal_pairs"],
            "kurt_t1_med": d["kurt_t1_med"],
            "kurt_kf_med": d["kurt_kf_med"],
            "stem_bh_lead_cur": d["stem_bh_lead_cur"],
            "stem_bh_lead_noB": d["stem_bh_lead_noB"],
            "stem_bh_borrow_share": d["stem_bh_borrow_share"],
            "stem_int_borrow_share": d["stem_int_borrow_share"],
            "stem_bh_int_cur": d["stem_bh_int_cur"],
            "stem_t1_int_cur": d["stem_t1_int_cur"],
            "stem_bh_int_noB": d["stem_bh_int_noB"],
            "stem_t1_int_noB": d["stem_t1_int_noB"],
            "wt_summary": d["wt_summary"],
            "fixed_t1_cur_macro": {k: d["fixed_macros"][("t1", "cur", k)] for k in METRICS},
            "fixed_bh_cur_macro": {k: d["fixed_macros"][("bh", "cur", k)] for k in METRICS},
            "fixed_kf_cur_macro": {k: d["fixed_macros"][("kf", "cur", k)] for k in METRICS},
            "fixed_t1_v4_macro": {k: d["fixed_macros"][("t1", "v4", k)] for k in METRICS},
            "p4_nlf_const_by_mod": {ds: f"{d['p4_by_mod'][ds]['nlf_const_cnt']}/{d['p4_by_mod'][ds]['n_cases']}" for ds in DATASETS},
        }, indent=2))
        return 0
    if mode == "--pin":
        man = {_rel(p): _sha(p) for p in pinned_files()}
        path = LOGS / "SHA256SUMS.json"
        path.write_text(json.dumps(man, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(_sha(path))
        return 0
    if mode == "--replay":
        try:
            replay()
        except (ReplayError, OSError, KeyError, ValueError, TypeError) as exc:
            print(f"REPLAY ROUTE A FAILED: {exc}")
            return 1
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
