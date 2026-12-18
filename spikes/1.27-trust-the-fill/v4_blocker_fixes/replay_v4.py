#!/usr/bin/env python3
"""
Pure-stdlib tamper-verified offline + blind-server + judge-doc replay for Challenge 1.27 v4.2.

    python3 -O spikes/1.27-trust-the-fill/v4_blocker_fixes/replay_v4.py --replay
    python3 -O spikes/1.27-trust-the-fill/v4_blocker_fixes/replay_v4.py --replay --with-parity

Design guarantees (`-O`-safe, zero third-party packages for `--replay`, zero network, Python 3.9+ & 3.13+):
  1. Verifies SHA-256 of `logs/SHA256SUMS.json` == `MANIFEST_SHA256` and every pinned raw log,
     script, protocol, figure case JSON (`logs/spatial_uq_cases_v4.json`), and prior committed
     server log matches its pinned SHA-256.
  2. Never depends on pre-aggregated summary JSONs: recomputes EVERY offline 396-case metric
     (including `constant_floor`, `gp_matern_2d_mlfit`, `biharmonic_pnp_drunet_eqcut`), 81-image
     source-clustered offline bootstrap CIs, 396-case edge-vs-interior Cov90 table, 10-image MNAR
     table, 10-image KQ9 doubled-noise table, blind-server 9-metric macro table, 30-cell paired
     bootstrap CIs, and 25 non-cutoff vs 5 cutoff split directly from raw CSVs and server JSONs.
  3. Uses recursive `math.isclose(..., rel_tol=1e-12, abs_tol=1e-12)` for all float checks (immune
     to Python 3.9 vs 3.12+ Neumaier `sum()` 1-ULP differences).
  4. Verifies `logs/server_query_log_v4.json`: 35 rows (20 original v4 + 5 v4.1 bug-fixed GP +
     5 v4.2 ML-fit GP + 5 v4.2 cutoff-parity biharmonic+DRUNet), 1 attempt each, `maps_per_group == 0`.
  5. Recomputes the integrity audit strictly from raw per-image/per-case CSVs (never reads
     `logs/integrity_v4.json`, so deleting summary JSONs does not break replay): `0/396`
     calibrated fallbacks (`offline_396_v4_per_case.csv.gz`), `122/122` real mask exact &
     122-image empirical `fit_nlf` collapse audit (`nlf_routing_122_per_image.csv`), `KQ3`
     pass (`6/6`, 60 rows) & `KQ11 == ValueError` (`6/6`, 6 rows; `kq3_kq11_per_case.csv`),
     exact 122-image `== bound` clip audit (`clip_audit_122_per_image.csv`, Tier-1 `304/6/9`
     + Tier-2 `12/13/10`), and full 122-image single-threaded CPU timing (`cpu_timing_122_per_image.csv`).
  6. Judge-doc verification (closing Claude F-4): parses `README.md`, `spikes/1.27-trust-the-fill/README.md`,
     `submission_pack/SUMMARY_2PAGE.md`, and `submission_pack/VIDEO_SCRIPT_120S.md` directly and fails
     loudly if any checked headline number, clip count, call count, Kalman-RTS citation label,
     or script/blurb word count disagrees with raw recomputation. Since v4.3 (`verify_raw_claims`), the MNAR, KQ9,
     edge/interior Cov90, constant-floor, clip and timing numbers in the docs and the hero-figure subtitle are compared
     with unrounded raw-log values rounded once to the printed precision.
  7. `--with-parity` (optional, requires `requirements.txt`): runs HEAD V4 `trust_the_fill_reconstruct`
     on both synthetic parity images and asserts PSNR, CRPS, and `u_r` match pinned V4 references.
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
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
SPIKE = HERE.parent
REPO = SPIKE.parent.parent
LOGS = HERE / "logs"

MANIFEST_SHA256 = "3ae319a4da2ec1ded506805b71519ba2c0f5cedfa7c231fba89512e58f9c0707"

DATASETS = ("afm_height", "pfm_amplitude", "topography", "kpfm", "stem")
MASK_KINDS = ("blobs", "cutoff", "dropped_pixels", "lakes", "random_lines", "scan_lines")
NONCUT_MASKS = ("blobs", "dropped_pixels", "lakes", "random_lines", "scan_lines")
METRICS = ("psnr", "ssim", "nrmse", "nmae", "pearson", "crps", "calib_error", "coverage_90", "unc_err_corr")
N_IMAGES = {"afm_height": 21, "pfm_amplitude": 21, "topography": 51, "kpfm": 10, "stem": 19}

V4_ORIG_METHODS = ("trust_the_fill_v4", "pnp_drunet_v4", "biharmonic_pnp_drunet", "gp_matern_2d")
V42_NEW_METHODS = ("gp_matern_2d_mlfit", "biharmonic_pnp_drunet_eqcut")
V4_BLIND_METHODS = V4_ORIG_METHODS + V42_NEW_METHODS
ARCHIVED_BUGGY_GP = "gp_matern_2d_v4_buggy"
PRIOR_BLIND_METHODS = (
    "trust_the_fill",
    "pnp_drunet",
    "biharmonic_spatial_uq",
    "kalman_rts_fixed_spatial_uq",
    "kalman_rts_fixed",
    "biharmonic_cal",
    "linear",
)
OFFLINE_METHODS = (
    "constant_floor",
    "trust_the_fill_v4",
    "pnp_drunet_v4",
    "gp_matern_2d_mlfit",
    "biharmonic_pnp_drunet_eqcut",
    "gp_matern_2d",
    "biharmonic_pnp_drunet",
    "biharmonic_noB_uq",
    "kalman_noB_uq",
)
MNAR_REGIMES = ("mar_20", "mnar_highgrad_20", "mar_75")
MNAR_METHODS = ("constant_floor", "trust_the_fill_v4", "gp_matern_2d_mlfit", "gp_matern_2d", "biharmonic_noB_uq", "kalman_noB_uq")
OOD_METHODS = ("trust_the_fill_v4", "gp_matern_2d_mlfit", "kalman_noB_uq", "kalman_rts_fixed", "constant_floor")
OOD_REGIMES = ("tilted_dropouts_35", "elliptical_voids", "cutoff_22", "mnar_sigmoid_20")
KQ9_LEVELS = ("clean", "noise_2x")
KQ9_METHODS = ("trust_the_fill_v4", "gp_matern_2d_mlfit", "gp_matern_2d", "kalman_noB_uq")
CLIP_COUNT_FIELDS = (
    "total_missing_px",
    "bih_skimage_internal_clip_px",
    "bih_strict_oob_px",
    "kalman_at_bound_px",
    "tier1_final_at_bound_px",
    "tier2_pnp_01_at_bound_px",
    "tier2_tta_01_at_bound_px",
    "tier2_final_at_bound_px",
)

PRIOR_LEDGERS = (
    "logs/server_query_log.json",
    "drunet_fwsp/logs/server_query_log_pnp.json",
    "fairness_equal_uq/logs/server_query_log_equal_uq.json",
)
FROZEN_DRUNET_SHA = "ebafe4afd74c74bdea135380fa1ee6a5e5f24f6260f9dbd4feddb067498ec156"
SYNTHETIC_V4_PARITY_REFS = {
    "crystal_cutoff_lockin": {"crps": 0.039548, "psnr": 24.342881, "unc_err_corr": 0.558503},
    "si_1e10_random_lines": {"crps": 0.001101, "psnr": 49.948307, "unc_err_corr": 0.910208},
}
BOOT_B = 10000
BOOT_SEED = 20261216


class ReplayError(Exception):
    pass


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ReplayError(msg)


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


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _rel(p: Path) -> str:
    return p.resolve().relative_to(SPIKE.resolve()).as_posix()


def _load(p: Path) -> Any:
    return json.loads(p.read_text(encoding="utf-8"))


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def _approx_equal(a: object, b: object, rel_tol: float = 1e-12, abs_tol: float = 1e-12) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if isinstance(a, int) and isinstance(b, int):
            return a == b
        return math.isclose(float(a), float(b), rel_tol=rel_tol, abs_tol=abs_tol)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_approx_equal(a[k], b[k], rel_tol, abs_tol) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_approx_equal(x, y, rel_tol, abs_tol) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def _better(metric: str, a: float, b: float) -> int:
    if metric == "coverage_90":
        a, b = -abs(a - 0.90), -abs(b - 0.90)
    elif metric in ("nrmse", "nmae", "crps", "calib_error"):
        a, b = -a, -b
    return 1 if a > b else (-1 if a < b else 0)


def _blind_src(method: str, ds: str) -> Path:
    if method == "gp_matern_2d":
        return LOGS / f"server_{ds}_gp_matern_2d_fixed.json"
    if method == ARCHIVED_BUGGY_GP:
        return LOGS / f"server_{ds}_gp_matern_2d.json"
    if method in V4_BLIND_METHODS:
        return LOGS / f"server_{ds}_{method}.json"
    if method == "pnp_drunet":
        return SPIKE / "drunet_fwsp" / "logs" / f"server_{ds}_pnp_drunet.json"
    if method in ("biharmonic_spatial_uq", "kalman_rts_fixed_spatial_uq"):
        return SPIKE / "fairness_equal_uq" / "logs" / f"server_{ds}_{method}.json"
    return SPIKE / "logs" / f"server_{ds}_{method}.json"


def _paired_boot(diffs: list[float], metric: str, a_vals: list[float], b_vals: list[float], expect_n: int) -> dict[str, Any]:
    n = len(diffs)
    _require(n == expect_n, f"expected {expect_n} paired units, got {n}")
    rng = random.Random(BOOT_SEED)
    boots: list[float] = []
    for _ in range(BOOT_B):
        s = 0.0
        for _j in range(n):
            s += diffs[rng.randrange(n)]
        boots.append(s / n)
    boots.sort()
    lo = boots[int(0.025 * BOOT_B)]
    hi = boots[int(0.975 * BOOT_B)]
    w = t = l = 0
    for av, bv in zip(a_vals, b_vals):
        r = _better(metric, av, bv)
        if r > 0:
            w += 1
        elif r < 0:
            l += 1
        else:
            t += 1
    return {"diff": _mean(diffs), "lo": lo, "hi": hi, "w": w, "t": t, "l": l, "n": n}


def per_image_audits() -> dict[str, Any]:
    """Recompute the 122-image clip, timing, routing/NLF, and KQ3/KQ11 audits strictly from raw per-image/per-case CSVs."""
    clip_rows = list(csv.DictReader((LOGS / "clip_audit_122_per_image.csv").open(encoding="utf-8")))
    tim_rows = list(csv.DictReader((LOGS / "cpu_timing_122_per_image.csv").open(encoding="utf-8")))
    nlf_rows = list(csv.DictReader((LOGS / "nlf_routing_122_per_image.csv").open(encoding="utf-8")))
    kq_rows = list(csv.DictReader((LOGS / "kq3_kq11_per_case.csv").open(encoding="utf-8")))
    n_total = sum(N_IMAGES.values())
    for name, rows in (
        ("clip_audit_122_per_image.csv", clip_rows),
        ("cpu_timing_122_per_image.csv", tim_rows),
        ("nlf_routing_122_per_image.csv", nlf_rows),
    ):
        _require(len(rows) == n_total, f"{name}: {len(rows)} rows != {n_total}")
        ids = {(r["dataset"], r["source_id"]) for r in rows}
        _require(len(ids) == n_total, f"{name}: duplicate (dataset, source_id) rows")
        for ds in DATASETS:
            n_ds = sum(1 for r in rows if r["dataset"] == ds)
            _require(n_ds == N_IMAGES[ds], f"{name}: {ds} has {n_ds} rows != {N_IMAGES[ds]}")
    kind_clip = {(r["dataset"], r["source_id"]): r["mask_kind"] for r in clip_rows}
    kind_tim = {(r["dataset"], r["source_id"]): r["mask_kind"] for r in tim_rows}
    kind_nlf = {(r["dataset"], r["source_id"]): r["manifest_mask_kind"] for r in nlf_rows}
    _require(kind_clip == kind_tim == kind_nlf, "clip, timing, and nlf_routing CSVs disagree on image ids or mask kinds")

    clip: dict[str, Any] = {"n_images": len(clip_rows)}
    for k in CLIP_COUNT_FIELDS:
        clip[k] = sum(int(r[k]) for r in clip_rows)
    clip["by_dataset"] = {
        ds: {k: sum(int(r[k]) for r in clip_rows if r["dataset"] == ds) for k in CLIP_COUNT_FIELDS} for ds in DATASETS
    }

    secs = [float(r["seconds"]) for r in tim_rows]
    timing: dict[str, Any] = {
        "n_images": len(secs),
        "median": statistics.median(secs),
        "mean": _mean(secs),
        "max": max(secs),
        "min": min(secs),
        "total": sum(secs),
        "by_dataset": {},
    }
    for ds in DATASETS:
        x = [float(r["seconds"]) for r in tim_rows if r["dataset"] == ds]
        timing["by_dataset"][ds] = {"n_images": len(x), "median": statistics.median(x), "mean": _mean(x), "max": max(x)}

    nlf: dict[str, dict[str, Any]] = {}
    for ds in DATASETS:
        sub = [r for r in nlf_rows if r["dataset"] == ds]
        ratios = [float(r["nlf_p95_p5_sigma"]) for r in sub]
        nlf[ds] = {
            "n_images": len(sub),
            "const_b_c_zero": sum(1 for r in sub if float(r["nlf_b"]) <= 1e-12 and float(r["nlf_c"]) <= 1e-12),
            "b_pos": sum(1 for r in sub if float(r["nlf_b"]) > 1e-12),
            "c_pos": sum(1 for r in sub if float(r["nlf_c"]) > 1e-12),
            "a_zero_floor": sum(1 for r in sub if float(r["nlf_a"]) <= 1e-12),
            "median_p95_p5_sigma": statistics.median(ratios),
            "max_p95_p5_sigma": max(ratios),
        }
    routing = {
        "n_images": len(nlf_rows),
        "real_122_mask_exact": sum(int(r["mask_exact"]) for r in nlf_rows),
        "real_122_fallbacks": sum(1 - int(r["use_cal"]) for r in nlf_rows),
    }

    kq3: dict[str, dict[str, Any]] = {}
    kq11: dict[str, dict[str, Any]] = {}
    for m in V4_BLIND_METHODS:
        m3 = [r for r in kq_rows if r["check"] == "kq3" and r["method"] == m]
        m11 = [r for r in kq_rows if r["check"] == "kq11" and r["method"] == m]
        _require(len(m3) == 10, f"kq3_kq11_per_case.csv: expected 10 KQ3 rows for {m}, got {len(m3)}")
        _require(len(m11) == 1, f"kq3_kq11_per_case.csv: expected 1 KQ11 row for {m}, got {len(m11)}")
        nf = sum(int(r["nonfinite"]) for r in m3)
        max_nan = max(max(float(r["dmu_0_vs_nan"]), float(r["dsd_0_vs_nan"])) for r in m3)
        max_1e9 = max(max(float(r["dmu_0_vs_1e9"]), float(r["dsd_0_vs_1e9"])) for r in m3)
        max_rev = max(max(float(r["dmu_reverse"]), float(r["dsd_reverse"])) for r in m3)
        tol = 5e-4 if m == "gp_matern_2d_mlfit" else 0.0
        kq3[m] = {
            "n_images": len(m3),
            "nonfinite": nf,
            "max_nan": max_nan,
            "max_1e9": max_1e9,
            "max_rev": max_rev,
            "pass": (nf == 0 and max_nan <= tol and max_1e9 <= tol and max_rev <= tol),
        }
        kq11[m] = {"raised_value_error": int(m11[0]["raised_value_error"]) == 1, "message": m11[0]["error_message"]}

    return {"clip": clip, "timing": timing, "nlf": nlf, "routing": routing, "kq3": kq3, "kq11": kq11}


def compute_all() -> dict[str, Any]:
    raw_off = gzip.decompress((LOGS / "offline_396_v4_per_case.csv.gz").read_bytes()).decode("utf-8")
    off_rows = list(csv.DictReader(io.StringIO(raw_off)))
    _require(len(off_rows) == 396 * len(OFFLINE_METHODS), f"offline CSV rows {len(off_rows)} != {396 * len(OFFLINE_METHODS)}")

    off_cells: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    off_macro: dict[str, dict[str, float]] = {}
    off_by_src: dict[str, dict[str, dict[str, float]]] = {}
    off_fb: dict[str, int] = {}
    for m in OFFLINE_METHODS:
        m_rows = [r for r in off_rows if r["method"] == m]
        _require(len(m_rows) == 396, f"offline {m}: {len(m_rows)} rows != 396")
        if m != "constant_floor":
            off_fb[m] = sum(1 for r in m_rows if int(r["use_cal"]) == 0)
            _require(off_fb[m] == 0, f"offline {m}: {off_fb[m]} unfitted fallbacks")
        else:
            off_fb[m] = 0
        _require(sum(1 for r in m_rows if int(r["reset_ok"]) == 1) == 396, f"offline {m}: reset_ok != 396")
        off_cells[m] = {}
        by_ds: dict[str, dict[str, float]] = {}
        for ds in DATASETS:
            off_cells[m][ds] = {}
            for mk in MASK_KINDS:
                g = [r for r in m_rows if r["dataset"] == ds and r["mask_kind"] == mk]
                _require(len(g) > 0, f"offline empty cell ({m}, {ds}, {mk})")
                off_cells[m][ds][mk] = {k: _mean([float(r[k]) for r in g]) for k in METRICS}
            by_ds[ds] = {k: _mean([off_cells[m][ds][mk][k] for mk in MASK_KINDS]) for k in METRICS}
        off_macro[m] = {k: _mean([by_ds[ds][k] for ds in DATASETS]) for k in METRICS}

        sids = sorted({r["source_id"] for r in m_rows})
        _require(len(sids) == 81, f"expected 81 unique source images, got {len(sids)}")
        off_by_src[m] = {
            s: {k: _mean([float(r[k]) for r in m_rows if r["source_id"] == s]) for k in METRICS}
            for s in sids
        }

    # Edge vs interior Cov90 on 396 offline cases (trust_the_fill_v4)
    ei_rows = list(csv.DictReader((LOGS / "edge_interior_cov90_396.csv").open(encoding="utf-8")))
    _require(len(ei_rows) == 396, f"edge/interior rows {len(ei_rows)} != 396")
    ei_agg: dict[str, dict[str, Any]] = {}
    for mk in MASK_KINDS:
        sub = [r for r in ei_rows if r["mask_kind"] == mk]
        all_v = [float(r["cov90_all"]) for r in sub if r["cov90_all"]]
        edge_v = [float(r["cov90_edge"]) for r in sub if r["cov90_edge"]]
        int_v = [float(r["cov90_interior"]) for r in sub if r["cov90_interior"]]
        ei_agg[mk] = {
            "n_cases": len(sub),
            "n_edge_px": sum(int(r["n_edge"]) for r in sub),
            "n_int_px": sum(int(r["n_interior"]) for r in sub),
            "cov90_all": _mean(all_v),
            "cov90_edge": _mean(edge_v),
            "cov90_interior": _mean(int_v) if int_v else float("nan"),
        }

    # MNAR 10-image stress test
    mnar_rows = list(csv.DictReader((LOGS / "mnar_stress_10.csv").open(encoding="utf-8")))
    _require(len(mnar_rows) == 10 * len(MNAR_REGIMES) * len(MNAR_METHODS), f"MNAR rows {len(mnar_rows)} unexpected")
    mnar_agg: dict[str, dict[str, dict[str, float]]] = {}
    for reg in MNAR_REGIMES:
        mnar_agg[reg] = {}
        for m in MNAR_METHODS:
            sub = [r for r in mnar_rows if r["regime"] == reg and r["method"] == m]
            _require(len(sub) == 10, f"MNAR ({reg}, {m}): {len(sub)} rows != 10")
            mnar_agg[reg][m] = {k: _mean([float(r[k]) for r in sub]) for k in METRICS}
    for gm in ("gp_matern_2d", "gp_matern_2d_mlfit"):
        _require(mnar_agg["mar_20"][gm]["psnr"] > mnar_agg["mar_75"][gm]["psnr"], f"{gm} failed mar_20 > mar_75")

    # KQ9 doubled-noise sweep
    kq9_rows = list(csv.DictReader((LOGS / "kq9_noise_sweep_10.csv").open(encoding="utf-8")))
    _require(len(kq9_rows) == 10 * len(KQ9_LEVELS) * len(KQ9_METHODS), f"KQ9 rows {len(kq9_rows)} unexpected")
    kq9_agg: dict[str, dict[str, dict[str, float]]] = {}
    for lvl in KQ9_LEVELS:
        kq9_agg[lvl] = {}
        for m in KQ9_METHODS:
            sub = [r for r in kq9_rows if r["noise_level"] == lvl and r["method"] == m]
            _require(len(sub) == 10, f"KQ9 ({lvl}, {m}): {len(sub)} rows != 10")
            kq9_agg[lvl][m] = {k: _mean([float(r[k]) for r in sub]) for k in METRICS}

    # Blind server recomputation across all 13 methods
    all_blind = V4_BLIND_METHODS + (ARCHIVED_BUGGY_GP,) + PRIOR_BLIND_METHODS
    blind_overall: dict[str, dict[str, dict[str, float]]] = {}
    blind_cells: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    blind_macro: dict[str, dict[str, float]] = {}
    for m in all_blind:
        blind_overall[m] = {}
        blind_cells[m] = {}
        for ds in DATASETS:
            rec = _load(_blind_src(m, ds))
            resp = rec["server_response"]
            _require(rec.get("maps_per_group", 0) == 0 and not resp.get("maps"), f"{m}/{ds}: maps present")
            ov = resp["overall"]
            _require(int(ov["n"]) == N_IMAGES[ds], f"{m}/{ds}: n={ov['n']} != {N_IMAGES[ds]}")
            _require(sorted(resp["by_group"]) == sorted(MASK_KINDS), f"{m}/{ds}: mask groups mismatch")
            blind_cells[m][ds] = {}
            for mk in MASK_KINDS:
                blind_cells[m][ds][mk] = {k: float(resp["by_group"][mk][k]) for k in METRICS}
            for k in METRICS:
                gmean = _mean([blind_cells[m][ds][mk][k] for mk in MASK_KINDS])
                _require(math.isclose(gmean, float(ov[k]), rel_tol=1e-9, abs_tol=1e-9), f"{m}/{ds}/{k}: overall != mean(by_group)")
            blind_overall[m][ds] = {k: float(ov[k]) for k in METRICS}
        blind_macro[m] = {k: _mean([blind_overall[m][ds][k] for ds in DATASETS]) for k in METRICS}

    pairings_blind = [
        ("trust_the_fill_v4", "trust_the_fill"),
        ("pnp_drunet_v4", "pnp_drunet"),
        ("trust_the_fill_v4", "gp_matern_2d_mlfit"),
        ("pnp_drunet_v4", "gp_matern_2d_mlfit"),
        ("pnp_drunet_v4", "biharmonic_pnp_drunet_eqcut"),
        ("trust_the_fill_v4", "biharmonic_pnp_drunet_eqcut"),
        ("pnp_drunet_v4", "biharmonic_pnp_drunet"),
        ("trust_the_fill_v4", "biharmonic_pnp_drunet"),
        ("gp_matern_2d_mlfit", "gp_matern_2d"),
        ("trust_the_fill_v4", "gp_matern_2d"),
        ("pnp_drunet_v4", "gp_matern_2d"),
        ("trust_the_fill_v4", "kalman_rts_fixed_spatial_uq"),
        ("pnp_drunet_v4", "kalman_rts_fixed_spatial_uq"),
        ("trust_the_fill_v4", "biharmonic_spatial_uq"),
    ]
    boot_blind: dict[str, dict[str, dict[str, Any]]] = {}
    for ma, mb in pairings_blind:
        pkey = f"{ma}_vs_{mb}"
        boot_blind[pkey] = {}
        for k in ("psnr", "ssim", "nrmse", "crps", "calib_error", "coverage_90", "unc_err_corr"):
            av = [blind_cells[ma][ds][mk][k] for ds in DATASETS for mk in MASK_KINDS]
            bv = [blind_cells[mb][ds][mk][k] for ds in DATASETS for mk in MASK_KINDS]
            boot_blind[pkey][k] = _paired_boot([a - b for a, b in zip(av, bv)], k, av, bv, 30)

    # Explicit 25 non-cutoff vs 5 cutoff split (closing Gemini E-1)
    split_blind: dict[str, dict[str, dict[str, Any]]] = {}
    for ma, mb in (
        ("pnp_drunet_v4", "biharmonic_pnp_drunet_eqcut"),
        ("pnp_drunet_v4", "biharmonic_pnp_drunet"),
        ("trust_the_fill_v4", "gp_matern_2d_mlfit"),
        ("pnp_drunet_v4", "gp_matern_2d_mlfit"),
    ):
        for tag, masks in (("noncut25", NONCUT_MASKS), ("cutoff5", ("cutoff",))):
            skey = f"{ma}_vs_{mb}__{tag}"
            split_blind[skey] = {}
            for k in ("psnr", "crps", "calib_error", "unc_err_corr"):
                av = [blind_cells[ma][ds][mk][k] for ds in DATASETS for mk in masks]
                bv = [blind_cells[mb][ds][mk][k] for ds in DATASETS for mk in masks]
                split_blind[skey][k] = _paired_boot([a - b for a, b in zip(av, bv)], k, av, bv, len(av))

    # Source-image clustered (n=81) offline bootstrap (closing Claude F-5)
    sids = sorted(off_by_src["trust_the_fill_v4"].keys())
    pairings_src = [
        ("trust_the_fill_v4", "kalman_noB_uq"),
        ("trust_the_fill_v4", "biharmonic_noB_uq"),
        ("trust_the_fill_v4", "gp_matern_2d_mlfit"),
        ("pnp_drunet_v4", "gp_matern_2d_mlfit"),
        ("pnp_drunet_v4", "biharmonic_pnp_drunet_eqcut"),
        ("trust_the_fill_v4", "gp_matern_2d"),
    ]
    boot_src: dict[str, dict[str, dict[str, Any]]] = {}
    for ma, mb in pairings_src:
        pkey = f"{ma}_vs_{mb}"
        boot_src[pkey] = {}
        for k in ("psnr", "crps", "calib_error", "unc_err_corr"):
            av = [off_by_src[ma][s][k] for s in sids]
            bv = [off_by_src[mb][s][k] for s in sids]
            boot_src[pkey][k] = _paired_boot([a - b for a, b in zip(av, bv)], k, av, bv, 81)

    # 1.27-B external OOD raw per-case CSV & frozen split JSON (zero-touch OOD coverage & transfer limits)
    ood_rows = list(csv.DictReader((LOGS / "ood_127b_per_case.csv").open(encoding="utf-8")))
    _require(len(ood_rows) == 3320, f"ood_127b_per_case.csv rows {len(ood_rows)} != 3320")
    ood_split = _load(LOGS / "ood_127b_split.json")
    dtm_afm = [r for r in ood_split["disjointness"] if r["scan_id"].startswith("dtm_") and not r["scan_id"].startswith("dtm_stm")]
    dtm_afm_ov = sum(1 for r in dtm_afm if max(float(r["max_pixel_ncc"]), float(r["max_fft_ncc"])) >= 0.90)
    n_ood_scans = len(ood_split["scans"])
    n_ood_stm = sum(1 for s in ood_split["scans"] if s["group"] == "stm_z")
    n_ood_sicm = sum(1 for s in ood_split["scans"] if s["group"] == "sicm")
    _require(n_ood_scans == n_ood_stm + n_ood_sicm == 34, f"ood_127b_split.json scans {n_ood_scans} != 34")

    ood_crashes = [r for r in ood_rows if int(r["crash"]) == 1]
    ood_crash_cases = sorted({r["case_id"] for r in ood_crashes})
    ood_raw = [r for r in ood_rows if int(r["crash"]) == 0 and r["variant"] == "raw"]
    ood_wcp3 = [r for r in ood_rows if int(r["crash"]) == 0 and r["variant"] == "wcp3"]
    ood_cases_meta = {r["case_id"]: r for r in ood_rows}
    _require(len(ood_cases_meta) == 136, f"ood_127b unique cases {len(ood_cases_meta)} != 136")
    ood_use_cal_fb = sum(1 for r in ood_cases_meta.values() if int(r["use_cal"]) == 0)
    sicm_cases = [r for r in ood_cases_meta.values() if r["group"] == "sicm"]
    stm_cases = [r for r in ood_cases_meta.values() if r["group"] == "stm_z"]
    ood_bragg_sicm_fp = sum(1 for r in sicm_cases if int(r["is_periodic"]) == 1)
    ood_bragg_stm_tp = sum(1 for r in stm_cases if int(r["is_periodic"]) == 1)

    def _agg_ood(sub_rows: list[dict[str, str]]) -> dict[str, Any]:
        return {
            "n": len(sub_rows),
            **{k: _mean([float(r[k]) for r in sub_rows]) for k in ("psnr", "crps", "calib_error", "coverage_90", "unc_err_corr")},
        }

    ood_mar: dict[str, dict[str, Any]] = {}
    ood_mnar: dict[str, dict[str, Any]] = {}
    ood_by_reg: dict[str, dict[str, dict[str, Any]]] = {}
    for m in OOD_METHODS:
        ood_mar[m] = _agg_ood([r for r in ood_raw if int(r["is_mnar"]) == 0 and r["method"] == m])
        ood_mnar[m] = _agg_ood([r for r in ood_raw if int(r["is_mnar"]) == 1 and r["method"] == m])
    for reg in OOD_REGIMES:
        ood_by_reg[reg] = {m: _agg_ood([r for r in ood_raw if r["regime"] == reg and r["method"] == m]) for m in OOD_METHODS}
    ood_wcp3_mnar_t1 = _agg_ood([r for r in ood_wcp3 if int(r["is_mnar"]) == 1 and r["method"] == "trust_the_fill_v4"])

    # Per-regime and per-scan 3-MAR win counts: trust_the_fill_v4 vs kalman_noB_uq (both PSNR and CRPS)
    ood_reg_wins: dict[str, tuple[int, int]] = {}
    for reg in OOD_REGIMES:
        by_c: dict[str, dict[str, dict[str, str]]] = {}
        for r in ood_raw:
            if r["regime"] == reg and r["method"] in ("trust_the_fill_v4", "kalman_noB_uq"):
                by_c.setdefault(r["case_id"], {})[r["method"]] = r
        w = sum(
            1 for pair in by_c.values()
            if float(pair["trust_the_fill_v4"]["psnr"]) > float(pair["kalman_noB_uq"]["psnr"])
            and float(pair["trust_the_fill_v4"]["crps"]) < float(pair["kalman_noB_uq"]["crps"])
        )
        ood_reg_wins[reg] = (w, len(by_c))
    by_scan_mar: dict[tuple[str, str], list[dict[str, str]]] = {}
    for r in ood_raw:
        if int(r["is_mnar"]) == 0 and r["method"] in ("trust_the_fill_v4", "kalman_noB_uq"):
            by_scan_mar.setdefault((r["scan_id"], r["method"]), []).append(r)
    ood_scan_ids = sorted({k[0] for k in by_scan_mar})
    ood_mar_scan_wins = sum(
        1 for s in ood_scan_ids
        if _mean([float(r["psnr"]) for r in by_scan_mar[(s, "trust_the_fill_v4")]]) > _mean([float(r["psnr"]) for r in by_scan_mar[(s, "kalman_noB_uq")]])
        and _mean([float(r["crps"]) for r in by_scan_mar[(s, "trust_the_fill_v4")]]) < _mean([float(r["crps"]) for r in by_scan_mar[(s, "kalman_noB_uq")]])
    )
    ood_127b = {
        "n_scans": n_ood_scans,
        "n_stm": n_ood_stm,
        "n_sicm": n_ood_sicm,
        "dtm_afm_total": len(dtm_afm),
        "dtm_afm_overlap": dtm_afm_ov,
        "n_cases": len(ood_cases_meta),
        "n_crash_rows": len(ood_crashes),
        "n_crash_cases": len(ood_crash_cases),
        "use_cal_fallbacks": ood_use_cal_fb,
        "bragg_sicm_fp": ood_bragg_sicm_fp,
        "bragg_sicm_n": len(sicm_cases),
        "bragg_stm_tp": ood_bragg_stm_tp,
        "bragg_stm_n": len(stm_cases),
        "mar": ood_mar,
        "mnar": ood_mnar,
        "by_regime": ood_by_reg,
        "wcp3_mnar_t1": ood_wcp3_mnar_t1,
        "reg_wins_vs_kal": ood_reg_wins,
        "mar_scan_wins_vs_kal": (ood_mar_scan_wins, len(ood_scan_ids)),
    }

    return {
        "off_macro": off_macro,
        "off_fb": off_fb,
        "ei_agg": ei_agg,
        "mnar_agg": mnar_agg,
        "kq9_agg": kq9_agg,
        "ood_127b": ood_127b,
        "blind_macro": blind_macro,
        "blind_overall": blind_overall,
        "blind_cells": blind_cells,
        "boot_blind": boot_blind,
        "split_blind": split_blind,
        "boot_src": boot_src,
    }


def _f(k: str, v: float) -> str:
    return f"{v:.2f}" if k == "psnr" else f"{v:.4f}"


def build_tables(d: dict[str, Any]) -> str:
    bm = d["blind_macro"]
    om = d["off_macro"]
    ei = d["ei_agg"]
    ma = d["mnar_agg"]
    kq = d["kq9_agg"]
    bb = d["boot_blind"]
    sb = d["split_blind"]
    bs = d["boot_src"]

    out = [
        "<!-- tables generated by replay_v4.py --build; checked verbatim by --replay -->",
        "",
        "**Table 1. Official Development-Server Macro Results (122 Real Images, 5 Modalities x 6 Masks, All 9 Official Metrics; Development / 130 Cumulative Calls)**",
        "",
        "| Method | Category | PSNR | SSIM | NRMSE | NMAE | Pearson | CRPS | CalErr | Cov90 | u_r |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    blind_rows = [
        ("linear", "Baseline floor: 1D vertical linear + uncalibrated EDT"),
        ("trust_the_fill_v4", "Tier 1 v4 (empirical variance feature + SPM aniso, pure CPU)"),
        ("pnp_drunet_v4", "Tier 2 v4 (Tier 1 v4 + frozen DRUNet)"),
        ("gp_matern_2d_mlfit", "External spatial baseline: ML-fit 2D Matern-3/2 GP (Kelley/Ziatdinov 2020 lineage)"),
        ("biharmonic_pnp_drunet_eqcut", "External neural baseline: Biharmonic + frozen DRUNet + ML-fit GP cutoff (0 T1)"),
        ("gp_matern_2d", "External spatial baseline: untuned v4.1 2D Matern-3/2 GP (rule-of-thumb)"),
        ("biharmonic_pnp_drunet", "External neural baseline: Biharmonic + frozen DRUNet + Biharmonic cutoff (0 T1)"),
        (ARCHIVED_BUGGY_GP, "Archived v4 GP baseline (before E-1 tile/nugget bug fix)"),
        ("trust_the_fill", "Prior Tier 1 V3 (committed)"),
        ("pnp_drunet", "Prior Tier 2 V3 (committed)"),
        ("biharmonic_spatial_uq", "Equal-UQ Biharmonic (borrows T1 features)"),
        ("kalman_rts_fixed_spatial_uq", "Kalman-RTS — Reddy & Kalinin 2026, arXiv:2609.10638, re-implementation (+ T1 UQ head)"),
        ("kalman_rts_fixed", "Kalman-RTS — Reddy & Kalinin 2026, arXiv:2609.10638, re-implementation (1-param scale)"),
        ("biharmonic_cal", "Committed Biharmonic (1-param scale)"),
    ]
    for m, cat in blind_rows:
        out.append(f"| `{m}` | {cat} | " + " | ".join(_f(k, bm[m][k]) for k in METRICS) + " |")

    cf = om["constant_floor"]
    bc_t1 = d["blind_cells"]["trust_the_fill_v4"]
    out += [
        "",
        f"**Table 1b. Development-Server Per-Mask Cov90 & CalErr for `trust_the_fill_v4` (122 Real Images, 5-Modality Mean & Min–Max; Offline Zero-Skill `constant_floor` in Table 3 gets CalErr {cf['calib_error']:.4f} / Cov90 {cf['coverage_90']:.4f} at {cf['psnr']:.2f} dB, u_r {cf['unc_err_corr']:.4f})**",
        "",
        "| Mask Kind | Dev-Server Cov90 Mean | Dev-Server Cov90 Min–Max | Dev-Server CalErr Mean |",
        "|---|---:|---:|---:|",
    ]
    for mk in MASK_KINDS:
        covs = [bc_t1[ds][mk]["coverage_90"] for ds in DATASETS]
        cals = [bc_t1[ds][mk]["calib_error"] for ds in DATASETS]
        out.append(f"| `{mk}` | {_mean(covs):.4f} | {min(covs):.4f}–{max(covs):.4f} | {_mean(cals):.4f} |")

    out += [
        "",
        "**Table 2. Development-Server Paired 30-Cell Bootstrap 95% CIs (B=10,000, seed=20261216; diff = A - B)**",
        "",
        "| Pairing (A vs B) | PSNR diff [95% CI] (W/T/L) | CRPS diff [95% CI] (W/T/L) | CalErr diff [95% CI] (W/T/L) | u_r diff [95% CI] (W/T/L) |",
        "|---|---|---|---|---|",
    ]
    for pkey, b in bb.items():
        p, c, ce, ur = b["psnr"], b["crps"], b["calib_error"], b["unc_err_corr"]
        out.append(
            f"| `{pkey}` | {p['diff']:+.3f} [{p['lo']:+.3f}, {p['hi']:+.3f}] ({p['w']}/{p['t']}/{p['l']}) | "
            f"{c['diff']:+.5f} [{c['lo']:+.5f}, {c['hi']:+.5f}] ({c['w']}/{c['t']}/{c['l']}) | "
            f"{ce['diff']:+.4f} [{ce['lo']:+.4f}, {ce['hi']:+.4f}] ({ce['w']}/{ce['t']}/{ce['l']}) | "
            f"{ur['diff']:+.4f} [{ur['lo']:+.4f}, {ur['hi']:+.4f}] ({ur['w']}/{ur['t']}/{ur['l']}) |"
        )

    out += [
        "",
        "**Table 2b. Development-Server Regime Split: 25 Non-Cutoff Cells vs 5 Cutoff Cells (Closing E-1)**",
        "",
        "| Split Pairing (A vs B) | PSNR diff [95% CI] (W/T/L) | CRPS diff [95% CI] (W/T/L) | u_r diff [95% CI] (W/T/L) |",
        "|---|---|---|---|",
    ]
    for skey, b in sb.items():
        p, c, ur = b["psnr"], b["crps"], b["unc_err_corr"]
        out.append(
            f"| `{skey}` | {p['diff']:+.3f} [{p['lo']:+.3f}, {p['hi']:+.3f}] ({p['w']}/{p['t']}/{p['l']}) | "
            f"{c['diff']:+.5f} [{c['lo']:+.5f}, {c['hi']:+.5f}] ({c['w']}/{c['t']}/{c['l']}) | "
            f"{ur['diff']:+.4f} [{ur['lo']:+.4f}, {ur['hi']:+.4f}] ({ur['w']}/{ur['t']}/{ur['l']}) |"
        )

    out += [
        "",
        "**Table 3. Offline 396-Case Fixed-Classifier Macro Results (Row 1 = Zero-Skill Constant Floor; 0/396 Calibrated Fallbacks)**",
        "",
        "| Method | PSNR | SSIM | NRMSE | NMAE | Pearson | CRPS | CalErr | Cov90 | u_r |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in OFFLINE_METHODS:
        out.append(f"| `{m}` | " + " | ".join(_f(k, om[m][k]) for k in METRICS) + " |")

    out += [
        "",
        "**Table 4. Offline Source-Image-Clustered (n=81 Unique Images) Paired Bootstrap 95% CIs (Closing F-5)**",
        "",
        "| Pairing (A vs B) | PSNR diff [95% CI] (W/81) | CRPS diff [95% CI] (W/81) | CalErr diff [95% CI] (W/81) | u_r diff [95% CI] (W/81) |",
        "|---|---|---|---|---|",
    ]
    for pkey, b in bs.items():
        p, c, ce, ur = b["psnr"], b["crps"], b["calib_error"], b["unc_err_corr"]
        out.append(
            f"| `{pkey}` | {p['diff']:+.3f} [{p['lo']:+.3f}, {p['hi']:+.3f}] ({p['w']}/81) | "
            f"{c['diff']:+.5f} [{c['lo']:+.5f}, {c['hi']:+.5f}] ({c['w']}/81) | "
            f"{ce['diff']:+.4f} [{ce['lo']:+.4f}, {ce['hi']:+.4f}] ({ce['w']}/81) | "
            f"{ur['diff']:+.4f} [{ur['lo']:+.4f}, {ur['hi']:+.4f}] ({ur['w']}/81) |"
        )

    out += [
        "",
        "**Table 5. Offline 396-Case Cov90 Split by Edge (<= 2 px) vs Interior (> 2 px) for `trust_the_fill_v4` (Closing F-6)**",
        "",
        "| Mask Kind | Cases | Cov90 All | Cov90 Edge (<= 2 px) | Cov90 Interior (> 2 px) | Interior Pixels |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for mk in MASK_KINDS:
        r = ei[mk]
        out.append(
            f"| `{mk}` | {r['n_cases']} | {r['cov90_all']:.4f} | {r['cov90_edge']:.4f} | "
            f"{r['cov90_interior']:.4f} | {r['n_int_px']} |"
        )

    out += [
        "",
        "**Table 6. Reproducible 10-Image MNAR & High-Missingness Stress Test (2 Clean Images per Modality)**",
        "",
        "| Regime | Method | PSNR | CRPS | CalErr | Cov90 | u_r |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for reg in MNAR_REGIMES:
        for m in MNAR_METHODS:
            r = ma[reg][m]
            out.append(
                f"| `{reg}` | `{m}` | {r['psnr']:.2f} | {r['crps']:.4f} | {r['calib_error']:.4f} | "
                f"{r['coverage_90']:.4f} | {r['unc_err_corr']:.4f} |"
            )

    out += [
        "",
        "**Table 7. Reproducible 10-Image KQ9 Doubled-Noise Stress Test (Clean vs +sqrt(3)*sig_n_obs; Closing F-6 & E-5)**",
        "",
        "| Noise Level | Method | PSNR | CRPS | CalErr | Cov90 | u_r |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for lvl in KQ9_LEVELS:
        for m in KQ9_METHODS:
            r = kq[lvl][m]
            out.append(
                f"| `{lvl}` | `{m}` | {r['psnr']:.2f} | {r['crps']:.4f} | {r['calib_error']:.4f} | "
                f"{r['coverage_90']:.4f} | {r['unc_err_corr']:.4f} |"
            )

    ood = d["ood_127b"]
    out += [
        "",
        f"**Table 8. Side Study 1.27-B Zero-Touch External OOD Coverage & Transfer Limits ({ood['n_scans']} Disjoint Scans: {ood['n_stm']} STM + {ood['n_sicm']} SICM; raw unwrapped methods)**",
        "",
        "| Split | Method | n | PSNR | CRPS | CalErr | Cov90 | u_r |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for split_lbl, tbl in (
        ("ood_mar (3 regimes)", ood["mar"]),
        ("ood_cutoff_22", ood["by_regime"]["cutoff_22"]),
        ("ood_mnar_sigmoid_20", ood["mnar"]),
    ):
        for m in OOD_METHODS:
            r = tbl[m]
            out.append(
                f"| `{split_lbl}` | `{m}` | {r['n']} | {r['psnr']:.2f} | {r['crps']:.4f} | {r['calib_error']:.4f} | "
                f"{r['coverage_90']:.4f} | {r['unc_err_corr']:.4f} |"
            )

    return "\n".join(out) + "\n"


def pinned_files() -> list[Path]:
    files = [
        HERE / "PREREG.md",
        HERE / "PREREG_V4_1.md",
        HERE / "PREREG_V4_2.md",
        HERE / "RESULTS.md",
        HERE / "baselines_v4.py",
        HERE / "run_offline_v4.py",
        HERE / "run_gp_v4_1_and_audit.py",
        HERE / "run_v4_2_audit.py",
        HERE / "eval_server_v4.py",
        LOGS / "offline_396_v4_per_case.csv.gz",
        LOGS / "edge_interior_cov90_396.csv",
        LOGS / "mnar_stress_10.csv",
        LOGS / "kq9_noise_sweep_10.csv",
        LOGS / "ood_127b_per_case.csv",
        LOGS / "ood_127b_split.json",
        LOGS / "clip_audit_122_per_image.csv",
        LOGS / "cpu_timing_122_per_image.csv",
        LOGS / "nlf_routing_122_per_image.csv",
        LOGS / "kq3_kq11_per_case.csv",
        HERE / "run_v4_3_clip_rows.py",
        LOGS / "spatial_uq_cases_v4.json",
        LOGS / "server_query_log_v4.json",
        LOGS / "v4_tables.md",
    ]
    for m in V4_BLIND_METHODS + (ARCHIVED_BUGGY_GP,):
        files += [_blind_src(m, ds) for ds in DATASETS]
    for m in PRIOR_BLIND_METHODS:
        files += [_blind_src(m, ds) for ds in DATASETS]
    for rel in PRIOR_LEDGERS:
        files.append(SPIKE / rel)
    return files


def _printed_like(printed: str, raw: float) -> str:
    """Format an unrounded raw value at the precision a document printed it (thousands separators kept)."""
    if "," in printed:
        return f"{int(round(raw)):,}"
    nd = len(printed.split(".", 1)[1]) if "." in printed else 0
    return f"{raw:.{nd}f}"


def _within_last_digit(raw: float, stored: float) -> bool:
    """True when `raw` agrees with a stored rounded JSON value to within one unit of its last printed digit."""
    txt = repr(float(stored))
    nd = len(txt.split(".", 1)[1]) if "." in txt else 0
    return abs(raw - float(stored)) <= 10.0 ** (-nd)


def verify_raw_claims(d: dict[str, Any], pa: dict[str, Any]) -> int:
    """Compare stress-test, OOD 1.27-B, NLF, clip and timing numbers in judge-facing text against unrounded raw-log values.

    Each claim is a regex with capture groups; every occurrence in every listed file must print the raw value
    rounded once to the precision shown (v4.3, closing Claude F1: never round an already-rounded table value).
    """
    ma = d["mnar_agg"]["mnar_highgrad_20"]
    kq = d["kq9_agg"]["noise_2x"]
    ei = d["ei_agg"]
    cf = d["off_macro"]["constant_floor"]
    ood = d["ood_127b"]
    clip = pa["clip"]
    cb = clip["by_dataset"]
    tm = pa["timing"]
    tb = tm["by_dataset"]
    nlf = pa["nlf"]

    mnar_ms = [m for m in MNAR_METHODS if m != "constant_floor"]
    mnar_cov = (min(ma[m]["coverage_90"] for m in mnar_ms), max(ma[m]["coverage_90"] for m in mnar_ms))
    mnar_cal = (min(ma[m]["calib_error"] for m in mnar_ms), max(ma[m]["calib_error"] for m in mnar_ms))
    ood_ms = [m for m in OOD_METHODS if m != "constant_floor"]
    ood_mnar_cov = (min(ood["mnar"][m]["coverage_90"] for m in ood_ms), max(ood["mnar"][m]["coverage_90"] for m in ood_ms))
    ood_mnar_cal = (min(ood["mnar"][m]["calib_error"] for m in ood_ms), max(ood["mnar"][m]["calib_error"] for m in ood_ms))
    kq_cov = (min(kq[m]["coverage_90"] for m in KQ9_METHODS), max(kq[m]["coverage_90"] for m in KQ9_METHODS))
    kq_cal = (min(kq[m]["calib_error"] for m in KQ9_METHODS), max(kq[m]["calib_error"] for m in KQ9_METHODS))
    edge = (min(ei[mk]["cov90_edge"] for mk in MASK_KINDS), max(ei[mk]["cov90_edge"] for mk in MASK_KINDS))
    for k, mods in (("kalman_at_bound_px", ("afm_height", "pfm_amplitude")), ("tier1_final_at_bound_px", ("afm_height", "topography")),
                    ("tier2_final_at_bound_px", ("afm_height", "topography"))):
        _require(sum(cb[ds][k] for ds in mods) == clip[k], f"{k}: docs list only {mods} but other modalities are non-zero")

    R = REPO / "docs" / "results.md"
    S = SPIKE / "README.md"  # numbers moved to docs/results.md; claims for S are skipped below
    SU = SPIKE / "submission_pack" / "SUMMARY_2PAGE.md"
    V = SPIKE / "submission_pack" / "VIDEO_SCRIPT_120S.md"
    FB = SPIKE / "submission_pack" / "FORM_BLURB.md"
    RV4 = HERE / "RESULTS.md"
    RS = SPIKE / "RESULTS.md"
    MF = SPIKE / "submission_pack" / "make_figures.py"
    DC = SPIKE / "submission_pack" / "make_demo_capture.py"
    D = r"(\d[\d,]*(?:\.\d+)?)"  # one printed number
    # Recompute exact 122-image acquisition budgets from raw clip_audit_122_per_image.csv
    acq_by_mk: dict[str, list[float]] = {}
    with (LOGS / "clip_audit_122_per_image.csv").open("r", encoding="utf-8") as f_acq:
        for r_acq in csv.DictReader(f_acq):
            acq_by_mk.setdefault(r_acq["mask_kind"], []).append(100.0 * (1.0 - int(r_acq["total_missing_px"]) / 65536.0))
    acq_mean_122 = 100.0 * (1.0 - clip["total_missing_px"] / (122 * 65536.0))
    acq_min_122 = min(_mean(v) for v in acq_by_mk.values())
    acq_max_122 = max(_mean(v) for v in acq_by_mk.values())
    claims: list[tuple[str, str, tuple[float, ...], tuple[Path, ...]]] = [
        ("122-img equal acquisition budget mean",
         rf"(?:averaging|at) `?{D}(?:%| percent)`?(?: mean)? acquired",
         (acq_mean_122,), (SU,)),
        ("122-img equal acquisition budget mean (blurb)",
         rf"cells, {D}% acquired\)",
         (acq_mean_122,), (FB,)),
        ("122-img equal acquisition budget min/max range",
         rf"(?:budgets|pixels|from) \(?`?{D}(?:%| percent)`?(?: scan lines)? to `?{D}(?:%| percent)`?",
         (acq_min_122, acq_max_122), (V,)),
        ("MNAR Cov90 range", rf"(?:[Hh]igh-gradient MNAR|mnar_highgrad_20`)[^\n]*?Cov90 {D}[–-]{D}", mnar_cov, (R, S, RV4, RS, DC)),
        ("MNAR CalErr range", rf"(?:[Hh]igh-gradient MNAR|mnar_highgrad_20`)[^\n]*?Cov90 [\d.]+[–-][\d.]+`?, `?CalErr {D}[–-]{D}", mnar_cal, (R, S, RV4, RS)),
        ("hero subtitle MNAR Cov90 range", rf"MNAR edges \({D}-{D}\)", mnar_cov, (MF,)),
        ("OOD 1.27-B split & DTM overlap", rf"`{D}` (?:disjoint )?external scans \(`{D}` 512×512 (?:DTMicroscope )?STM \+ `{D}` (?:200×300/256×256 )?EPFL SICM; `{D}/{D}` public DTMicroscope AFM/PFM",
         (ood["n_scans"], ood["n_stm"], ood["n_sicm"], ood["dtm_afm_overlap"], ood["dtm_afm_total"]), (R, S, RV4)),
        ("OOD 1.27-B MAR raw Tier 1 Cov90/CalErr/PSNR",
         rf"`Cov90 {D}` \(`CalErr {D}`, `(?:PSNR )?{D} dB",
         (ood["mar"]["trust_the_fill_v4"]["coverage_90"], ood["mar"]["trust_the_fill_v4"]["calib_error"], ood["mar"]["trust_the_fill_v4"]["psnr"]), (R, S, RV4)),
        ("OOD 1.27-B routing/Bragg/fallback counts",
         rf"`{D}/{D}` `use_cal` fallbacks, `{D}/{D}` SICM Bragg (?:FP|false positives), (?:and )?`{D}/{D}` STM (?:Bragg )?recall",
         (ood["use_cal_fallbacks"], ood["n_cases"], ood["bragg_sicm_fp"], ood["bragg_sicm_n"], ood["bragg_stm_tp"], ood["bragg_stm_n"]), (R, S, RV4)),
        ("OOD 1.27-B interior/cutoff/3-MAR win counts & cutoff PSNR",
         rf"(?:winning|wins) `{D}/{D}` scans(?: vs `kalman_noB_uq`)? on `tilted_dropouts_35` and `{D}/{D}` on `elliptical_voids`, but (?:losing|loses) on sloped `cutoff_22` \(`{D}/{D}`, `{D} vs {D} dB`; `{D}/{D}`",
         (ood["reg_wins_vs_kal"]["tilted_dropouts_35"][0], ood["reg_wins_vs_kal"]["tilted_dropouts_35"][1],
          ood["reg_wins_vs_kal"]["elliptical_voids"][0], ood["reg_wins_vs_kal"]["elliptical_voids"][1],
          ood["reg_wins_vs_kal"]["cutoff_22"][0], ood["reg_wins_vs_kal"]["cutoff_22"][1],
          ood["by_regime"]["cutoff_22"]["trust_the_fill_v4"]["psnr"], ood["by_regime"]["cutoff_22"]["kalman_noB_uq"]["psnr"],
          ood["mar_scan_wins_vs_kal"][0], ood["mar_scan_wins_vs_kal"][1]), (S, RV4)),
        ("OOD 1.27-B README interior/cutoff/3-MAR win counts & cutoff PSNR",
         rf"winning `{D}/{D}` scans vs `kalman_noB_uq` on both `tilted_dropouts_35` and `elliptical_voids`, but losing on sloped `cutoff_22` \(`{D}/{D}`, `{D} vs {D} dB`; `{D}/{D}`",
         (ood["reg_wins_vs_kal"]["tilted_dropouts_35"][0], ood["reg_wins_vs_kal"]["tilted_dropouts_35"][1],
          ood["reg_wins_vs_kal"]["cutoff_22"][0], ood["reg_wins_vs_kal"]["cutoff_22"][1],
          ood["by_regime"]["cutoff_22"]["trust_the_fill_v4"]["psnr"], ood["by_regime"]["cutoff_22"]["kalman_noB_uq"]["psnr"],
          ood["mar_scan_wins_vs_kal"][0], ood["mar_scan_wins_vs_kal"][1]), (R,)),
        ("OOD 1.27-B MNAR Tier 1 & 4-method Cov90/CalErr + killed WCP",
         rf"\*\*`Cov90 {D}` \(`CalErr {D}`; (?:all 4 physics/learned methods|4-method range) `Cov90 {D}[–-]{D}`, `CalErr {D}[–-]{D}`\)(?: on `30` non-crash OOD MNAR cases)?\*\*[^\n]*?worsened[^\n]*?(?:Cov90 )?{D}`",
         (ood["mnar"]["trust_the_fill_v4"]["coverage_90"], ood["mnar"]["trust_the_fill_v4"]["calib_error"],
          ood_mnar_cov[0], ood_mnar_cov[1], ood_mnar_cal[0], ood_mnar_cal[1], ood["wcp3_mnar_t1"]["coverage_90"]), (R, S, RV4)),
        ("fit_nlf zero-floor counts (PFM + topography)",
         rf"zero (?:noise )?floor `a=0` on `{D}/{D}` PFM and `{D}/{D}` topography",
         (nlf["pfm_amplitude"]["a_zero_floor"], nlf["pfm_amplitude"]["n_images"],
          nlf["topography"]["a_zero_floor"], nlf["topography"]["n_images"]), (R, S, RV4)),
        ("KQ9 2x Cov90 range", rf"2x[^\n]*?Cov90 {D}[–-]{D}", kq_cov, (R, S, RV4, DC)),
        ("KQ9 2x CalErr range", rf"2x[^\n]*?Cov90 [\d.]+[–-][\d.]+`?, `?CalErr {D}[–-]{D}", kq_cal, (R, S, RV4)),
        ("KQ9 2x ML-fit GP vs Tier 1 PSNR", rf"`gp_matern_2d_mlfit` (?:slightly )?edges `trust_the_fill_v4` \(`?{D} vs {D} dB",
         (kq["gp_matern_2d_mlfit"]["psnr"], kq["trust_the_fill_v4"]["psnr"]), (R, RV4)),
        ("interior Cov90 lakes/scan_lines", rf"lakes {D}`?, `?scan_lines {D}", (ei["lakes"]["cov90_interior"], ei["scan_lines"]["cov90_interior"]), (R, S, DC)),
        ("interior Cov90 lakes/scan_lines/blobs", rf"`{D}` on `lakes`, `{D}` on `scan_lines`, `{D}` on `blobs`",
         (ei["lakes"]["cov90_interior"], ei["scan_lines"]["cov90_interior"], ei["blobs"]["cov90_interior"]), (RV4,)),
        ("hero subtitle interior Cov90 lakes", rf"inside lakes \({D}\)", (ei["lakes"]["cov90_interior"],), (MF,)),
        ("edge Cov90 range", rf"<= ?2 px`?: `?{D}[–-]{D}", edge, (R, S, DC)),
        ("edge Cov90 lakes/cutoff", rf"`{D}` on `lakes`, `{D}` on `cutoff`\)", (ei["lakes"]["cov90_edge"], ei["cutoff"]["cov90_edge"]), (RV4,)),
        ("constant floor CalErr/Cov90/PSNR", rf"`CalErr {D}` (?:/|and) `Cov90 {D}`[^\n]*?{D} dB", (cf["calib_error"], cf["coverage_90"], cf["psnr"]), (R, S, RV4)),
        ("constant floor Cov90/CalErr/PSNR", rf"constant_floor gets Cov90 {D} / CalErr {D} at {D} dB", (cf["coverage_90"], cf["calib_error"], cf["psnr"]), (DC,)),
        ("Tier-1 biharmonic clip breakdown",
         rf"`bih_skimage_internal_clip` hits \*\*`{D}`\*\*(?: pixels)? \(`{D}%`: `{D}` AFM, `{D}` PFM, `{D}` topography, `{D}` KPFM, `{D}` STEM\)",
         (clip["bih_skimage_internal_clip_px"], 100.0 * clip["bih_skimage_internal_clip_px"] / clip["total_missing_px"])
         + tuple(cb[ds]["bih_skimage_internal_clip_px"] for ds in DATASETS), (R, S)),
        ("Tier-1 Kalman/final clip breakdown",
         rf"`kalman_at_bound` hits \*\*`{D}`\*\* \(`{D}` AFM, `{D}` PFM\), and `tier1_final_at_bound` hits \*\*`{D}`\*\* \(`{D}` AFM, `{D}` topography\)",
         (clip["kalman_at_bound_px"], cb["afm_height"]["kalman_at_bound_px"], cb["pfm_amplitude"]["kalman_at_bound_px"],
          clip["tier1_final_at_bound_px"], cb["afm_height"]["tier1_final_at_bound_px"], cb["topography"]["tier1_final_at_bound_px"]), (R, S)),
        ("Tier-2 clip breakdown",
         rf"clips hit \*\*`{D}`\*\* \(`pnp_01`\), \*\*`{D}`\*\* \(`out_01`\), and \*\*`{D}`\*\* in final output \(`{D}` AFM, `{D}` topography\)",
         (clip["tier2_pnp_01_at_bound_px"], clip["tier2_tta_01_at_bound_px"], clip["tier2_final_at_bound_px"],
          cb["afm_height"]["tier2_final_at_bound_px"], cb["topography"]["tier2_final_at_bound_px"]), (R, S)),
        ("v4 RESULTS Tier-2 clip breakdown",
         rf"\*\*`{D}` after PnP clip \(`pnp_01`\), `{D}` after TTA clip \(`out_01`\), `{D}` in final output\*\* \(`{D}` `afm_height`, `{D}` `topography`\)",
         (clip["tier2_pnp_01_at_bound_px"], clip["tier2_tta_01_at_bound_px"], clip["tier2_final_at_bound_px"],
          cb["afm_height"]["tier2_final_at_bound_px"], cb["topography"]["tier2_final_at_bound_px"]), (RV4,)),
        ("demo slide clip counts", rf"Tier 1: {D} biharmonic skimage internal, {D} Kalman, {D} final\.\s+Tier 2: {D} pnp_01, {D} tta_01, {D} final",
         (clip["bih_skimage_internal_clip_px"], clip["kalman_at_bound_px"], clip["tier1_final_at_bound_px"],
          clip["tier2_pnp_01_at_bound_px"], clip["tier2_tta_01_at_bound_px"], clip["tier2_final_at_bound_px"]), (DC,)),
        ("total missing px", rf"`?{D}`? missing (?:px|pixels)", (clip["total_missing_px"],), (R, S, DC)),
        ("122-img timing median/mean/max/total", rf"{D} s`? median, `?{D} s`? mean, `?{D} s`? max[^\n]*?\(`?{D} s`? total",
         (tm["median"], tm["mean"], tm["max"], tm["total"]), (S, DC)),
        ("SUMMARY 122-img timing median", rf"Tier 1 runs in `?{D} s`? median",
         (tm["median"],), (SU,)),
        # (SUMMARY no longer prints the AFM cutoff example: Figure 2 dropped its AFM row to keep 2 pages.)
        # (VIDEO_SCRIPT cue no longer prints the AFM cutoff example: Figure 2 shows HAADF-STEM and PFM rows.)
        ("root README 122-img timing",
         rf"`median {D} s`, `mean {D} s`, `max {D} s` \(`{D} s` total; STEM lattice median `{D} s`\)",
         (tm["median"], tm["mean"], tm["max"], tm["total"], tb["stem"]["median"]), (R,)),
        ("v4 RESULTS 122-img timing", rf"`median = {D} s/image`, `mean = {D} s/image`, `max = {D} s` \(`{D} s` total\)",
         (tm["median"], tm["mean"], tm["max"], tm["total"]), (RV4,)),
        ("per-modality mean timing + STEM median",
         rf"`afm_height {D} s`, `pfm_amplitude {D} s`, `topography {D} s`, `kpfm {D} s`, `stem {D} s` \(`median {D} s",
         tuple(tb[ds]["mean"] for ds in ("afm_height", "pfm_amplitude", "topography", "kpfm", "stem")) + (tb["stem"]["median"],), (S, RV4)),
        ("STEM median timing", rf"STEM (?:lattice )?median `?{D} s", (tb["stem"]["median"],), (DC,)),
        ("blurb median timing", rf"(?:running in|in|\() ?{D} seconds median", (tm["median"],), (FB,)),
    ]
    bc_t1 = d["blind_cells"]["trust_the_fill_v4"]
    for mk in MASK_KINDS:
        covs = [bc_t1[ds][mk]["coverage_90"] for ds in DATASETS]
        claims.append((
            f"per-mask Cov90 row ({mk})",
            rf"\|\s*`{mk}`\s*\|\s*`{D}`\s*\(`{D}[–-]{D}`\)\s*\|[^|\n]+\|\s*`{D}`\s*\|\s*`{D}`\s*\|\s*`{D}`\s*\|",
            (_mean(covs), min(covs), max(covs), ei[mk]["cov90_all"], ei[mk]["cov90_edge"], ei[mk]["cov90_interior"]),
            (R, S),
        ))
    n_hits = 0
    for desc, pat, raws, paths in claims:
        # The track README no longer carries numbers (18 Dec rewrite); its claims live in docs/results.md (R).
        paths = tuple(p for p in paths if p is not S)
        if not paths:
            continue
        n_groups = re.compile(pat).groups
        _require(n_groups == len(raws), f"claim [{desc}] has {n_groups} groups but {len(raws)} raw values")
        for path in paths:
            txt = path.read_text(encoding="utf-8")
            hits = re.findall(pat, txt)
            _require(len(hits) > 0, f"raw-claim check [{desc}] found no statement in {path.relative_to(REPO)}")
            for hit in hits:
                hit_t = hit if isinstance(hit, tuple) else (hit,)
                for printed, raw in zip(hit_t, raws):
                    want = _printed_like(printed, raw)
                    _require(printed == want, f"raw-claim check [{desc}] in {path.relative_to(REPO)}: printed {printed}, raw {raw!r} rounds to {want}")
                n_hits += 1
    return n_hits


def verify_judge_docs(d: dict[str, Any], pa: dict[str, Any]) -> None:
    """Verify every key headline number and word count in judge-facing documents (closing Claude F-4)."""
    bm = d["blind_macro"]
    bo = d["blind_overall"]
    bb = d["boot_blind"]
    sb = d["split_blind"]
    bs = d["boot_src"]
    clip = pa["clip"]

    t1 = bm["trust_the_fill_v4"]
    t2 = bm["pnp_drunet_v4"]
    gpml = bm["gp_matern_2d_mlfit"]
    eqc = bm["biharmonic_pnp_drunet_eqcut"]

    t1_psnr = f"{t1['psnr']:.2f}"
    t1_crps = f"{t1['crps']:.4f}"
    t1_cal = f"{t1['calib_error']:.4f}"
    t1_cov = f"{t1['coverage_90']:.4f}"
    t1_ur = f"{t1['unc_err_corr']:.4f}"
    t2_psnr = f"{t2['psnr']:.2f}"
    t2_crps = f"{t2['crps']:.4f}"
    gp_psnr = f"{gpml['psnr']:.2f}"
    gp_crps = f"{gpml['crps']:.4f}"
    eq_psnr = f"{eqc['psnr']:.2f}"
    eq_crps = f"{eqc['crps']:.4f}"

    ur_mods = [f"{bo['trust_the_fill_v4'][ds]['unc_err_corr']:.3f}" for ds in DATASETS]
    med_s = f"{pa['timing']['median']:.2f}"
    mean_s = f"{pa['timing']['mean']:.2f}"
    d_t2_eq_psnr = f"{bb['pnp_drunet_v4_vs_biharmonic_pnp_drunet_eqcut']['psnr']['diff']:+.2f}"
    d_t2_eq_nc = f"{sb['pnp_drunet_v4_vs_biharmonic_pnp_drunet_eqcut__noncut25']['psnr']['diff']:+.2f}"
    d_t2_eq_cut = f"{sb['pnp_drunet_v4_vs_biharmonic_pnp_drunet_eqcut__cutoff5']['psnr']['diff']:+.2f}"
    d_t1_kf_src_ur = f"{bs['trust_the_fill_v4_vs_kalman_noB_uq']['unc_err_corr']['diff']:+.4f}"
    # Server-call totals: count logged calls in every committed ledger on this branch (raw JSON lists).
    ledgers = sorted(p for p in REPO.rglob("server_query_log*.json") if ".git" not in p.parts)
    n_branch_logged = sum(len(json.loads(p.read_text(encoding="utf-8"))) for p in ledgers)
    _require(len(ledgers) == 9 and n_branch_logged == 115, f"expected 115 logged calls in 9 ledgers, got {n_branch_logged} in {len(ledgers)}")
    n_unlogged_triage, n_unmerged_side = 35, 10  # BLIND_LOOKS.md row 0; side-127-next2-server / next3-server row 25
    n_cross_logged = n_branch_logged + n_unmerged_side
    n_cross_hist = n_cross_logged + n_unlogged_triage
    for doc, n_expected in ((REPO / "docs" / "results.md", 3),):
        doc_txt = doc.read_text(encoding="utf-8")
        found = re.findall(r"`(\d+)` logged (?:/ `|\(`)(\d+)` total (?:across all branches|historical\) development-server)", doc_txt)
        found += re.findall(r"= `(\d+)` across all branches", doc_txt)
        _require(len(found) == n_expected, f"{doc.relative_to(REPO)}: expected {n_expected} cross-branch call totals, found {len(found)}")
        for tot in found:
            want = (str(n_cross_logged), str(n_cross_hist)) if isinstance(tot, tuple) else str(n_cross_hist)
            _require(tot == want, f"{doc.relative_to(REPO)}: cross-branch call total {tot} != {want} from ledgers")
    # F2 (v4.3): "Tier 1 only ties ML-fit GP on PSNR and CRPS (95% intervals include 0)" must hold in the raw bootstrap.
    t1gp = bb["trust_the_fill_v4_vs_gp_matern_2d_mlfit"]
    for k in ("psnr", "crps"):
        _require(t1gp[k]["lo"] < 0.0 < t1gp[k]["hi"], f"Tier 1 vs ML-fit GP {k} 95% interval excludes 0; 'ties' wording is wrong")
    t1gp_psnr = f"`{t1gp['psnr']['diff']:+.2f} dB [{t1gp['psnr']['lo']:+.2f}, {t1gp['psnr']['hi']:+.2f}]`"
    t1gp_crps = f"`{t1gp['crps']['diff']:+.5f} [{t1gp['crps']['lo']:+.5f}, {t1gp['crps']['hi']:+.5f}]"
    t1gp_nc = sb["trust_the_fill_v4_vs_gp_matern_2d_mlfit__noncut25"]["psnr"]
    _require(t1gp_nc["hi"] < 0.0, "Tier 1 vs ML-fit GP non-cutoff25 PSNR interval no longer below 0")
    t1gp_nc_str = f"`{t1gp_nc['diff']:+.3f} dB [{t1gp_nc['lo']:+.3f}, {t1gp_nc['hi']:+.3f}]`"

    # Figure 2 caption: raw offline per-case rows (development, 396-case set) and the pinned case JSON
    def _rows_by(path: Path, key: str) -> dict[tuple[str, str], dict[str, str]]:
        with gzip.open(path, "rt", encoding="utf-8") as fh:
            return {(r[key], r["case_id"]): r for r in csv.DictReader(fh)}

    v4_rows = _rows_by(LOGS / "offline_396_v4_per_case.csv.gz", "method")
    h8_rows = _rows_by(SPIKE / "better_method" / "next_dpir_hqs" / "logs" / "offline_396_dpir_hqs8_per_case.csv.gz", "arm")
    suq = {r["case_id"]: r for r in json.loads((LOGS / "spatial_uq_cases_v4.json").read_text(encoding="utf-8"))["rows"]}
    f2 = {}
    for cid in ("stem_0005__cutoff_sub", "pfm_amplitude_0020__lakes"):
        f2[cid] = (float(v4_rows[("kalman_noB_uq", cid)]["psnr"]), float(v4_rows[("trust_the_fill_v4", cid)]["psnr"]),
                   h8_rows[("stack_gp_pnp_drunet_dpir_hqs8", cid)])
    (kf_s, t1_s, h_s), (kf_p, t1_p, h_p) = f2["stem_0005__cutoff_sub"], f2["pfm_amplitude_0020__lakes"]
    _require(abs(float(h_s["psnr"]) - t1_s) < 1e-6, "Fig 2: 8-step headline must equal Tier 1 on the STEM early-cutoff case")
    # STEM row: Kalman-RTS SSIM from the offline log; lock-in on/off from the 57-case STEM ablation log
    with open(SPIKE / "logs" / "stem_lockin_ablation_57_per_case.csv", encoding="utf-8") as fh:
        abl_s = {r["variant"]: r for r in csv.DictReader(fh) if r["case_id"] == "stem_0005__cutoff_sub"}
    _require(sorted(abl_s) == ["no_lockin", "with_lockin"], f"Fig 2: STEM ablation rows {sorted(abl_s)}")
    _require(f"{float(abl_s['with_lockin']['psnr']):.2f}" == f"{t1_s:.2f}", "Fig 2: STEM lock-in ablation PSNR != offline Tier 1 PSNR")
    kf_s_ssim = float(v4_rows[("kalman_noB_uq", "stem_0005__cutoff_sub")]["ssim"])
    t1_s_ssim = float(v4_rows[("trust_the_fill_v4", "stem_0005__cutoff_sub")]["ssim"])
    _require([r["case_id"] for r in suq.values() if r["mask_kind"] != "cutoff"] == ["pfm_amplitude_0020__lakes"],
             "Fig 2 row rule: exactly one pinned case without an early cutoff")
    fig2_pat = (
        rf"HAADF-STEM moiré early cutoff \(rank {suq['stem_0005__cutoff_sub']['rank_in_cell']}\): Kalman-RTS \({kf_s:.2f} dB, SSIM {kf_s_ssim:.3f}\)"
        rf"[^\n]*\({t1_s:.2f} dB vs {float(abl_s['no_lockin']['psnr']):.2f} dB with lock-in off; SSIM {t1_s_ssim:.3f}; "
        rf"90% coverage {float(h_s['coverage_90']):.3f}, calibration error {float(h_s['calib_error']):.4f}\)"
        rf"[^\n]*rank {suq['pfm_amplitude_0020__lakes']['rank_in_cell']};[^\n]*Kalman-RTS {kf_p:.2f} dB, Tier 1 {t1_p:.2f} dB, headline {float(h_p['psnr']):.2f} dB "
        rf"\(90% coverage {float(h_p['coverage_90']):.3f}, calibration error {float(h_p['calib_error']):.4f}\)"
    )


    checks: list[tuple[Path, str, str]] = [
        # Root README.md
        (REPO / "docs" / "results.md", rf"\|\s*\*\*Tier 1 v4\*\*.*`{t1_psnr}`.*`{t1_crps}`.*`{t1_cal}`.*`{t1_cov}`.*`{t1_ur}`", f"README Tier 1 v4 row ({t1_psnr}/{t1_crps}/{t1_ur})"),
        (REPO / "docs" / "results.md", rf"\|\s*\*\*Tier 2 v4\*\*.*`{t2_psnr}`.*`{t2_crps}`", f"README Tier 2 v4 row ({t2_psnr}/{t2_crps})"),
        (REPO / "docs" / "results.md", rf"`gp_matern_2d_mlfit`.*`{gp_psnr}`.*`{gp_crps}`", f"README ML-fit GP row ({gp_psnr}/{gp_crps})"),
        (REPO / "docs" / "results.md", rf"`biharmonic_pnp_drunet_eqcut`.*`{eq_psnr}`.*`{eq_crps}`", f"README eqcut row ({eq_psnr}/{eq_crps})"),
        (REPO / "docs" / "results.md", r"Kalman-RTS \(Reddy and Kalinin,\s*2026,\s*arXiv:2609\.10638\)", "README Kalman-RTS citation label"),
        (REPO / "docs" / "results.md", rf"{clip['bih_skimage_internal_clip_px']}.*{clip['kalman_at_bound_px']}.*{clip['tier1_final_at_bound_px']}", "README exact 304/6/9 clip counts"),
        (REPO / "docs" / "results.md", rf"{clip['tier2_pnp_01_at_bound_px']}.*{clip['tier2_tta_01_at_bound_px']}.*{clip['tier2_final_at_bound_px']}", "README exact Tier-2 clip counts"),
        (REPO / "docs" / "results.md", r"105`?\s*logged", "README 105 logged calls"),
        (REPO / "docs" / "results.md", r"140`?\s*(?:total |cumulative )?historical", "README 140 historical calls"),
        (REPO / "docs" / "results.md", rf"side-127-next2-server[^\n]*side-127-next3-server[^\n]*{n_cross_logged}`?\s*logged[^\n]*{n_cross_hist}`?\s*total historical", f"README cross-branch server calls ({n_cross_logged}/{n_cross_hist})"),
        (REPO / "docs" / "results.md", rf"rows 27–28[^\n]*{n_cross_hist}` across all branches", f"README headline {n_cross_hist} across all branches"),
        (REPO / "BLIND_LOOKS.md", rf"`{n_branch_logged}` logged calls\*\* across 9 committed ledgers[^\n]*`{n_branch_logged + n_unlogged_triage}` total historical calls\*\*[^\n]*`{n_cross_logged}` logged / `{n_cross_hist}` total historical calls", f"BLIND_LOOKS {n_branch_logged}/{n_branch_logged + n_unlogged_triage} branch and {n_cross_logged}/{n_cross_hist} cross-branch totals"),
        (REPO / "docs" / "results.md", r"`replay_v4\.py --replay` 3 runs: `\d+\.\d+ s`, `\d+\.\d+ s`, `\d+\.\d+ s`", "README measured replay timing (3 runs)"),
        (REPO / "docs" / "results.md", re.escape(d_t1_kf_src_ur), f"README 81-image clustered u_r diff ({d_t1_kf_src_ur})"),
        (REPO / "docs" / "results.md", re.escape(d_t2_eq_psnr), f"README Tier 2 vs eqcut PSNR ({d_t2_eq_psnr})"),
        (REPO / "docs" / "results.md", r"30/30\*\* PSNR and CRPS wins[^\n]*ties marginal-likelihood `gp_matern_2d_mlfit` on PSNR \(" + re.escape(t1gp_psnr)
         + r"\) and CRPS \(" + re.escape(t1gp_crps), f"README Tier 1 vs ML-fit GP tie intervals ({t1gp_psnr}, {t1gp_crps})"),
        (REPO / "docs" / "results.md", re.escape(d_t2_eq_nc), f"README 25 non-cutoff PSNR ({d_t2_eq_nc})"),
        (REPO / "docs" / "results.md", re.escape(d_t2_eq_cut), f"README 5 cutoff PSNR ({d_t2_eq_cut})"),
        (REPO / "docs" / "results.md", rf"{ur_mods[0]}.*{ur_mods[1]}.*{ur_mods[2]}.*{ur_mods[3]}.*{ur_mods[4]}", "README per-modality u_r breakdown"),
        # Spike README.md
        # SUMMARY_2PAGE.md (plain-English judge-facing names, every printed number asserted, zero backticks)
        (SPIKE / "submission_pack" / "SUMMARY_2PAGE.md", rf"Tier 1[^\n]*{t1_psnr}[^\n]*{t1['ssim']:.4f}[^\n]*{t1_crps}[^\n]*{t1_cov}", "SUMMARY Tier 1 Table 1 row"),
        (SPIKE / "submission_pack" / "SUMMARY_2PAGE.md", rf"CPU physics \+ DRUNet \(no GP ablation\)[^\n]*{t2_psnr}[^\n]*{t2['ssim']:.4f}[^\n]*{t2_crps}[^\n]*{t2['coverage_90']:.4f}", "SUMMARY Tier 2 Table 1 row"),
        (SPIKE / "submission_pack" / "SUMMARY_2PAGE.md", rf"Standalone 2D Matérn GP \|[^\n]*{gp_psnr}[^\n]*{gpml['ssim']:.4f}[^\n]*{gp_crps}[^\n]*{gpml['coverage_90']:.4f}", "SUMMARY ML-fit GP Table 1 row"),
        (SPIKE / "submission_pack" / "SUMMARY_2PAGE.md", rf"Kalman-RTS re-implementation \(Reddy and Kalinin, 2026\)[^\n]*{bm['kalman_rts_fixed']['psnr']:.2f}[^\n]*{bm['kalman_rts_fixed']['ssim']:.4f}[^\n]*{bm['kalman_rts_fixed']['crps']:.4f}[^\n]*{bm['kalman_rts_fixed']['coverage_90']:.4f}", "SUMMARY Kalman-RTS re-impl. Table 1 row"),
        (SPIKE / "submission_pack" / "SUMMARY_2PAGE.md", rf"{100.0 * (1.0 - clip['total_missing_px'] / (clip['n_images'] * 65536)):.1f}%", "SUMMARY 79.3% pixel-weighted dev budget"),
        (SPIKE / "submission_pack" / "SUMMARY_2PAGE.md", r"Reddy and Kalinin \(2026\)\s*arXiv:2609\.10638", "SUMMARY Reddy and Kalinin 2026 citation"),
        (SPIKE / "submission_pack" / "SUMMARY_2PAGE.md", rf"{med_s}\s*s median", f"SUMMARY 122-img CPU timing ({med_s} median)"),
        (SPIKE / "submission_pack" / "SUMMARY_2PAGE.md", r"gap router matches every development mask", "SUMMARY 122/122 mask classifier match (worded as every development mask)"),
        (SPIKE / "submission_pack" / "SUMMARY_2PAGE.md", r"16 of 19 STEM scans with zero probe-scan false triggers", "SUMMARY Bragg 16/19 STEM & 0/103 SPM (worded as zero probe-scan false triggers)"),
        (SPIKE / "submission_pack" / "SUMMARY_2PAGE.md", fig2_pat, "SUMMARY Fig 2 caption: pinned cases, offline per-case PSNR (Kalman-RTS, Tier 1, 8-step headline), coverage, calibration error"),
        (SPIKE / "submission_pack" / "SUMMARY_2PAGE.md", r"22\.18 to 22\.36 dB \(Figure 2\)", "SUMMARY 57-case STEM lock-in ablation PSNR"),
        (SPIKE / "submission_pack" / "SUMMARY_2PAGE.md", r"Kelley.*2004\.11817", "SUMMARY Kelley 2020 GP citation"),
        (SPIKE / "submission_pack" / "SUMMARY_2PAGE.md", r"Ziatdinov.*2020", "SUMMARY Ziatdinov 2020 GP citation"),
        # VIDEO_SCRIPT_120S.md
        (SPIKE / "submission_pack" / "VIDEO_SCRIPT_120S.md", rf"{_spoken(str(clip['n_images']))} scan development set, the CPU stage reaches {_spoken(t1_psnr)} decibels PSNR", "VIDEO_SCRIPT spoken Tier 1 PSNR on 122 scans"),
        (SPIKE / "submission_pack" / "VIDEO_SCRIPT_120S.md", r"Bragg lock-in on sixteen of nineteen STEM scans", "VIDEO_SCRIPT spoken Bragg 16 of 19 STEM scans"),
        (SPIKE / "submission_pack" / "VIDEO_SCRIPT_120S.md", rf"{_spoken(med_s)} seconds median across {_spoken(str(clip['n_images']))} scans", f"VIDEO_SCRIPT spoken CPU median timing ({med_s} s)"),
        # FORM_BLURB.md
        (SPIKE / "submission_pack" / "FORM_BLURB.md", rf"{t1_psnr}\s*dB.*{t1_crps}", "FORM_BLURB Tier 1 PSNR/CRPS"),
        (SPIKE / "submission_pack" / "FORM_BLURB.md", rf"{100.0 * (1.0 - clip['total_missing_px'] / (clip['n_images'] * 65536)):.1f}%", "FORM_BLURB 79.3% dev budget"),
        # E-4 non-cutoff loss & E-6 / E-7 disclosed method limits in READMEs
        (REPO / "docs" / "results.md", re.escape(t1gp_nc_str), f"README Tier 1 vs ML-fit GP noncut25 loss ({t1gp_nc_str})"),
        (REPO / "docs" / "results.md", r"`gp_mlfit_pnp_drunet`", "README offline gp_mlfit_pnp_drunet control"),
        (REPO / "docs" / "results.md", r"`stack_gp_pnp_drunet`", "README branch candidate stack_gp_pnp_drunet"),
        (REPO / "docs" / "results.md", r"not a clean held-out estimate", "README E-7 non-held-out scope disclosure"),
    ]
    for path, pat, desc in checks:
        _require(path.exists(), f"missing judge doc: {path.name}")
        txt = path.read_text(encoding="utf-8")
        _require(re.search(pat, txt, re.DOTALL) is not None, f"judge-doc check failed [{desc}] in {path.relative_to(REPO)}")

    # Verify forbidden stale phrases / internal draft text absent from judge-facing and secondary docs
    wording_docs = (
        REPO / "docs" / "results.md",
        SPIKE / "README.md",
        SPIKE / "submission_pack" / "SUMMARY_2PAGE.md",
        SPIKE / "submission_pack" / "VIDEO_SCRIPT_120S.md",
        SPIKE / "submission_pack" / "FORM_BLURB.md",
        HERE / "RESULTS.md",
        SPIKE / "RESULTS.md",
        SPIKE / "drunet_fwsp" / "README.md",
        SPIKE / "fairness_equal_uq" / "README.md",
        SPIKE / "fairness_equal_uq" / "RESULTS.md",
        SPIKE / "route_a_physics_proof" / "RESULTS.md",
        SPIKE / "better_method" / "RESULTS.md",
        SPIKE / "submission_pack" / "make_figures.py",
        SPIKE / "submission_pack" / "make_demo_capture.py",
    )
    bad_phrases = (
        "0 / 208,066",
        "16/16 crystalline",
        "6e4 STEM counts",
        "modality-honest NLF",
        "Modality-Honest",
        "Noise-Level Function",
        "noise-level function",
        "noise physics",
        "automatically collapses",
        "awaiting cross-family Tier 2 SHIP",
        "under 0.5 s each",
        "under 15 s",
        "Under 15 s",
        "under 15 seconds",
        "remains untested",
        "85` logged",
        "85 logged",
        "90` logged",
        "90 logged",
        "120 cumulative",
        "120 total historical",
        "125 cumulative",
        "125 total historical",
    )
    for path in wording_docs + (SPIKE / "replay.py",):
        txt = path.read_text(encoding="utf-8")
        for bad in bad_phrases:
            _require(bad not in txt, f"forbidden stale phrase '{bad}' found in {path.relative_to(REPO)}")
    for path in wording_docs:
        txt = path.read_text(encoding="utf-8")
        # Strip valid non-claim uses: filename BLIND_LOOKS.md, "modality-blind", and log filenames (*_blind.csv)
        cleaned = re.sub(
            r"BLIND_LOOKS\.md|modality-blind|fallback_audit_122_blind\.csv",
            "",
            txt,
            flags=re.IGNORECASE,
        )
        m_bl = re.search(r"\bblind\b", cleaned, flags=re.IGNORECASE)
        if m_bl is not None:
            raise ReplayError(f"forbidden 'blind' server wording found in {path.relative_to(REPO)}: {cleaned[max(0, m_bl.start()-30):m_bl.end()+30]!r}")

    # Verify spoken word count in VIDEO_SCRIPT_120S.md and blurb word count in FORM_BLURB.md
    vtxt = (SPIKE / "submission_pack" / "VIDEO_SCRIPT_120S.md").read_text(encoding="utf-8")
    spoken_lines = [ln[2:].strip() for ln in vtxt.splitlines() if ln.startswith("> ")]
    spoken_words = sum(len(ln.split()) for ln in spoken_lines)
    _require(240 <= spoken_words <= 310, f"VIDEO_SCRIPT spoken words {spoken_words} outside [240, 310]")
    m_sw = re.search(r"\(120 [Ss]econds,\s*(\d+)\s*[Ss]poken [Ww]ords\)", vtxt)
    _require(m_sw is not None and int(m_sw.group(1)) == spoken_words, f"VIDEO_SCRIPT header word count mismatch (actual={spoken_words})")

    fb_txt = (SPIKE / "submission_pack" / "FORM_BLURB.md").read_text(encoding="utf-8")
    fb_body = "\n".join(ln.strip() for ln in fb_txt.splitlines() if ln.strip() and not ln.startswith("DRAFT"))
    actual_bw = len(fb_body.split())
    _require(actual_bw <= 150 and "`" not in fb_body, f"FORM_BLURB word count {actual_bw} > 150 or backticks present")

    # Verify zero underscored code identifiers and zero backticks in all 3 judge-facing docs (outside markdown image URLs)
    for jpath in (
        SPIKE / "submission_pack" / "SUMMARY_2PAGE.md",
        SPIKE / "submission_pack" / "VIDEO_SCRIPT_120S.md",
        SPIKE / "submission_pack" / "FORM_BLURB.md",
    ):
        jraw = jpath.read_text(encoding="utf-8")
        _require("`" not in jraw, f"code-formatted backtick found in {jpath.relative_to(REPO)}")
        jclean = re.sub(r"!\[([^\]]*)\]\([^)]+\)", r"\1", jraw)
        unders = re.findall(r"[A-Za-z0-9]+_[A-Za-z0-9_]+", jclean)
        _require(len(unders) == 0, f"underscored code identifier(s) found in {jpath.relative_to(REPO)}: {unders}")

    print(
        f"[ok] judge docs verified: {len(checks)} numeric/label assertions across 5 docs + "
        f"VIDEO_SCRIPT spoken={spoken_words} words, FORM_BLURB={actual_bw} words (0 stale phrases, 0 underscored IDs)"
    )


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


def _run_v4_live_parity() -> None:
    """Execute HEAD V4 `trust_the_fill_reconstruct` on 2 synthetic images; check PSNR, CRPS, and u_r."""
    import numpy as np

    sys.path.insert(0, str(SPIKE))
    from method import trust_the_fill_reconstruct
    from metrics import score_image

    refs = SYNTHETIC_V4_PARITY_REFS

    H, W = 128, 128
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, H), np.linspace(0.0, 1.0, W), indexing="ij")
    terrain = 1e-10 * (
        2.0 * np.sin(2.0 * np.pi * yy) * np.cos(2.0 * np.pi * xx)
        + 1.5 * np.exp(-((yy - 0.4) ** 2 + (xx - 0.6) ** 2) / 0.05)
    )
    rng = np.random.default_rng(12345)
    k1 = 2.0 * np.pi * (12.3 * yy + 6.7 * xx)
    k2 = 2.0 * np.pi * (12.3 * yy - 6.7 * xx)
    k3 = 2.0 * np.pi * (0.0 * yy + 13.4 * xx)
    lattice = 15000.0 + 1800.0 * (np.cos(k1) + np.cos(k2) + np.cos(k3)) + rng.normal(0.0, 220.0, size=(H, W))

    m_rand = np.zeros((H, W), dtype=bool)
    m_rand[[0, 20, 60, 100], :] = True
    m_rand[:, [0, 30, 80]] = True

    m_cut = np.zeros((H, W), dtype=bool)
    m_cut[90:, :] = True

    for tag, truth, mask in (
        ("si_1e10_random_lines", terrain, m_rand),
        ("crystal_cutoff_lockin", lattice, m_cut),
    ):
        mu, sd = trust_the_fill_reconstruct(np.where(mask, np.nan, truth), mask)
        _require(bool(np.isfinite(mu).all() and np.isfinite(sd).all() and (sd >= 0).all()), f"non-finite V4 parity on {tag}")
        sc = score_image(truth, mu, sd, mask)
        ref = refs[tag]
        for k, tol in (("psnr", 1e-3), ("crps", 1e-4), ("unc_err_corr", 1e-3)):
            diff = abs(float(sc[k]) - float(ref[k]))
            _require(diff <= tol, f"V4 parity {tag}.{k}: got {sc[k]:.6f} vs pinned {ref[k]:.6f} (diff={diff:.2e})")
        print(
            f"[ok] live V4 parity ({tag}): PSNR={sc['psnr']:.4f} CRPS={sc['crps']:.6f} u_r={sc['unc_err_corr']:.6f} "
            f"(d_psnr={abs(sc['psnr']-ref['psnr']):.2e}, d_crps={abs(sc['crps']-ref['crps']):.2e}, d_ur={abs(sc['unc_err_corr']-ref['unc_err_corr']):.2e})"
        )


def replay(with_parity: bool = False) -> None:
    man_path = LOGS / "SHA256SUMS.json"
    _require(man_path.exists(), "missing logs/SHA256SUMS.json")
    _require(MANIFEST_SHA256 != "PENDING_PIN", "MANIFEST_SHA256 not pinned yet")
    _require(_sha(man_path) == MANIFEST_SHA256, f"SHA256SUMS.json SHA-256 {_sha(man_path)} != pinned {MANIFEST_SHA256}")
    man = _load(man_path)
    expected_rels = sorted(_rel(p) for p in pinned_files())
    _require(sorted(man.keys()) == expected_rels, "manifest file list differs from expected list")
    for rel, want in man.items():
        p = SPIKE / rel
        _require(p.exists(), f"missing {rel}")
        _require(_sha(p) == want, f"SHA-256 mismatch: {rel}")
    print(f"[ok] manifest: {len(man)} files match pinned SHA-256 (manifest={MANIFEST_SHA256[:12]}...)")

    # Verify v4/v4.1/v4.2 server ledger (35 calls = 20 v4 + 5 v4.1 GP + 5 v4.2 ML-fit GP + 5 v4.2 eqcut)
    ledger = _load(LOGS / "server_query_log_v4.json")
    _require(isinstance(ledger, list) and len(ledger) == 35, f"expected 35 ledger rows, got {len(ledger)}")
    seen_orig, seen_v41, seen_ml, seen_eq = set(), set(), set(), set()
    for i, row in enumerate(ledger, start=1):
        _require(row["query_index"] == i and row["status"] == "ok" and row["attempts"] == 1, f"ledger row {i} invalid")
        p = LOGS / row["log_file"]
        _require(_sha(p) == row["log_sha256"], f"ledger SHA mismatch for {row['log_file']}")
        rec = _load(p)
        _require(rec["maps_per_group"] == 0 and rec["attempts"] == 1, f"{row['log_file']}: maps or retries")
        _require(not rec["server_response"].get("maps"), f"{row['log_file']}: error maps present")
        _require(rec["method"] == row["method"] and rec["dataset"] == row["dataset"], f"{row['log_file']}: label mismatch")
        ov = rec["server_response"]["overall"]
        _require(int(ov["n"]) == N_IMAGES[row["dataset"]], f"{row['log_file']}: n mismatch")
        for k in METRICS:
            _require(_approx_equal(float(row[k]), float(ov[k]), rel_tol=1e-12, abs_tol=1e-12), f"{row['log_file']}: ledger {k} != response")
        if "drunet" in row["method"]:
            _require(rec["frozen_state_dict_sha256"] == FROZEN_DRUNET_SHA, f"{row['log_file']}: DRUNet SHA mismatch")
            _require(rec["weight_sha_checks_passed"] == 2 * N_IMAGES[row["dataset"]], f"{row['log_file']}: weight checks")
        if i <= 20:
            seen_orig.add((row["method"], row["dataset"]))
        elif i <= 25:
            _require(row.get("variant") == "v4.1_bugfixed" and row["method"] == "gp_matern_2d", f"row {i} unexpected v4.1 entry")
            seen_v41.add(row["dataset"])
        elif i <= 30:
            _require(row.get("variant") == "v4.2_mlfit" and row["method"] == "gp_matern_2d_mlfit", f"row {i} unexpected v4.2 mlfit entry")
            seen_ml.add(row["dataset"])
        else:
            _require(row.get("variant") == "v4.2_eqcut" and row["method"] == "biharmonic_pnp_drunet_eqcut", f"row {i} unexpected v4.2 eqcut entry")
            seen_eq.add(row["dataset"])
    _require(seen_orig == {(m, ds) for m in V4_ORIG_METHODS for ds in DATASETS}, "rows 1..20 mismatch")
    _require(seen_v41 == set(DATASETS), "rows 21..25 mismatch")
    _require(seen_ml == set(DATASETS), "rows 26..30 mismatch")
    _require(seen_eq == set(DATASETS), "rows 31..35 mismatch")
    print("[ok] development-server ledger: 35 calls (20 v4 + 5 v4.1 GP + 5 v4.2 ML-fit GP + 5 v4.2 eqcut), 1 attempt each, maps_per_group=0")

    # Verify integrity audit strictly from raw per-image/per-case CSVs (never reads integrity_v4.json)
    pa = per_image_audits()
    clip = pa["clip"]
    tm = pa["timing"]
    rt = pa["routing"]
    nlf = pa["nlf"]
    _require(rt["real_122_mask_exact"] == 122 and rt["real_122_fallbacks"] == 0, "real-122 routing check failed")
    _require(sum(nlf[ds]["n_images"] for ds in DATASETS) == 122, "122-image NLF audit incomplete")
    for m in V4_BLIND_METHODS:
        _require(pa["kq3"][m]["pass"] is True, f"KQ3 failed for {m}: {pa['kq3'][m]}")
        _require(pa["kq11"][m]["raised_value_error"] is True, f"KQ11 failed for {m}")
    print(
        f"[ok] integrity (recomputed from raw per-image/per-case CSVs): 122/122 real mask exact, "
        f"0/122 real fallbacks, KQ3 pass (6/6, 60 raw rows), KQ11=ValueError (6/6, 6 raw rows), "
        f"122-img exact clip (summed from {clip['n_images']} per-image CSV rows): "
        f"T1 bih={clip['bih_skimage_internal_clip_px']}/kal={clip['kalman_at_bound_px']}/fin={clip['tier1_final_at_bound_px']} & "
        f"T2 pnp={clip['tier2_pnp_01_at_bound_px']}/tta={clip['tier2_tta_01_at_bound_px']}/fin={clip['tier2_final_at_bound_px']} "
        f"of {clip['total_missing_px']:,} missing px, "
        f"122-img CPU timing (from {tm['n_images']} per-image CSV rows): median={tm['median']:.2f}s mean={tm['mean']:.2f}s "
        f"max={tm['max']:.2f}s total={tm['total']:.1f}s"
    )

    sc_v4 = _load(LOGS / "spatial_uq_cases_v4.json")
    _require(sc_v4.get("schema") == "spatial_uq_cases_v4/v1" and len(sc_v4.get("rows", [])) == 3, "spatial_uq_cases_v4.json malformed")
    for row in sc_v4["rows"]:
        _require("rank_in_cell" in row and "cell_median_u_r" in row, f"{row.get('case_id')}: missing rank disclosure")
    print("[ok] spatial_uq_cases_v4.json: 3 near-median V4 cases verified with explicit cell rank & median")

    d = compute_all()
    _require(all(v == 0 for v in d["off_fb"].values()), f"offline 396 fallbacks > 0: {d['off_fb']}")
    tables = build_tables(d)
    _require((LOGS / "v4_tables.md").read_text(encoding="utf-8") == tables, "logs/v4_tables.md differs from raw recomputation")
    _require(tables in (HERE / "RESULTS.md").read_text(encoding="utf-8"), "RESULTS.md missing verbatim v4 tables")
    print("[ok] recomputed offline (396 cases, 0/396 calibrated fallbacks + 81-img clustered CIs + edge/int Cov90), MNAR, KQ9, and development-server tables directly from raw logs")
    bm = d["blind_macro"]
    for m in ("trust_the_fill_v4", "pnp_drunet_v4", "gp_matern_2d_mlfit", "biharmonic_pnp_drunet_eqcut", "gp_matern_2d", "biharmonic_pnp_drunet"):
        print(
            f"     {m:<27}: PSNR={bm[m]['psnr']:.2f} SSIM={bm[m]['ssim']:.4f} CRPS={bm[m]['crps']:.4f} "
            f"CalErr={bm[m]['calib_error']:.4f} Cov90={bm[m]['coverage_90']:.4f} u_r={bm[m]['unc_err_corr']:.4f}"
        )

    verify_judge_docs(d, pa)
    n_claims = verify_raw_claims(d, pa)
    print(f"[ok] raw-value claims: {n_claims} printed MNAR/OOD-1.27B/NLF/KQ9/edge-interior/floor/clip/timing statements match raw logs rounded once")

    if with_parity:
        _run_v4_live_parity()

    hits = hygiene_hits()
    _require(not hits, f"hygiene hits: {hits[:5]}")
    n_files = sum(1 for x in HERE.rglob("*") if x.is_file() and "__pycache__" not in x.parts)
    print(f"[ok] hygiene: 0 personal paths, hostnames, foreign e-mails, or keys across {n_files} files")
    print("REPLAY V4 PASSED")


def main() -> int:
    ap = argparse.ArgumentParser(description="Pure-stdlib tamper-verified replay for Challenge 1.27 v4.2.")
    ap.add_argument("--replay", action="store_true", help="Run strict offline verification (default).")
    ap.add_argument("--with-parity", action="store_true", help="Also run live V4 CPU parity (PSNR, CRPS, u_r; needs requirements.txt).")
    ap.add_argument("--build", action="store_true", help="Recompute and write logs/v4_tables.md.")
    ap.add_argument("--pin", action="store_true", help="Write logs/SHA256SUMS.json and print its SHA-256.")
    args = ap.parse_args()
    if args.build:
        d = compute_all()
        tables = build_tables(d)
        (LOGS / "v4_tables.md").write_text(tables, encoding="utf-8")
        print(tables)
        return 0
    if args.pin:
        man = {_rel(p): _sha(p) for p in pinned_files()}
        path = LOGS / "SHA256SUMS.json"
        path.write_text(json.dumps(man, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(_sha(path))
        return 0
    try:
        replay(with_parity=args.with_parity)
    except (ReplayError, OSError, KeyError, ValueError, TypeError) as exc:
        print(f"REPLAY V4 FAILED: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
