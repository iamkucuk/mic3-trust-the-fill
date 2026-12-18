#!/usr/bin/env python3
"""
Full 396-case offline local validation & audit harness for the isolated
`drunet_fwsp` Stage-2 sub-track (ZERO scoring server calls).

Evaluates head-to-head on all 396 local_val cases (5 modalities x 6 mask kinds):
  - `stage1_7eb3504`    : Exact 7eb3504 Stage-1 baseline (read-only)
  - `pnp_drunet_s1unc`  : Variant 1 (PnP-HQS + dihedral TTA DRUNet) + Stage-1 uncertainty
  - `pnp_drunet`        : Variant 1 (PnP-HQS + dihedral TTA DRUNet) + Stage-2 recalibrated uncertainty
  - `drunet_fwsp_s1unc` : Variant 2 (DRUNet + zero-DC null-space FWSP) + Stage-1 uncertainty
  - `drunet_fwsp`       : Variant 2 (DRUNet + zero-DC null-space FWSP) + Stage-2 recalibrated uncertainty

Runs mandatory kill-test & integrity audits:
  1. Per-image full-model SHA-256 weight reset check before AND after all 396 images.
  2. Strict NaN and +1e6 missing-pixel poisoning test across 15 cases (3 per modality,
     covering all 6 mask kinds) asserting max |diff| == 0.0 on both mean and std.
  3. Paired stratified bootstrap 95% CIs (2,000 resamples) vs 7eb3504 Stage-1.
  4. Real MPS and CPU wall-time benchmarks extrapolated to 122 server images.
  5. Strict verification that `../logs/server_query_log.json` is untouched (25 entries).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SPIKE_DIR = HERE.parent
if str(SPIKE_DIR) not in sys.path:
    sys.path.insert(0, str(SPIKE_DIR))
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from local_val import DATASETS, MASK_KINDS, build_val_cases
from metrics import METRICS, aggregate_scores, score_image

from drunet_model import (
    DRUNET_GRAY_FILE_SHA256,
    DRUNET_GRAY_URL,
    DRUNET_LICENSE,
    load_pretrained_drunet,
    state_dict_sha256,
)
from method_drunet_fwsp import reconstruct_stage2_variants
from stage1_bridge import run_stage1_bundle

METHOD_NAMES = (
    "stage1_7eb3504",
    "pnp_drunet_s1unc",
    "pnp_drunet",
    "drunet_fwsp_s1unc",
    "drunet_fwsp",
)
EXPECTED_SERVER_LEDGER_SHA256 = "5df1bdd186692c0d0ea57ef95fbc1349664a6253b17be658063d17c6b3c11e56"
EXPECTED_SERVER_LEDGER_ENTRIES = 25


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _verify_server_ledger_untouched() -> dict[str, Any]:
    ledger_path = SPIKE_DIR / "logs" / "server_query_log.json"
    if not ledger_path.exists():
        raise RuntimeError(f"Missing {ledger_path}")
    sha = _sha256_file(ledger_path)
    entries = json.loads(ledger_path.read_text(encoding="utf-8"))
    n_entries = len(entries) if isinstance(entries, list) else len(entries.get("entries", []))
    if n_entries != EXPECTED_SERVER_LEDGER_ENTRIES or sha != EXPECTED_SERVER_LEDGER_SHA256:
        raise RuntimeError(
            f"server_query_log.json mismatch! entries={n_entries} (expected {EXPECTED_SERVER_LEDGER_ENTRIES}), "
            f"sha={sha} (expected {EXPECTED_SERVER_LEDGER_SHA256})"
        )
    return {"entries": n_entries, "sha256": sha}


def _s1_worker(case: dict[str, Any]) -> tuple[str, dict[str, Any], float]:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    t0 = time.perf_counter()
    b = run_stage1_bundle(case["masked_in"], case["comb_mask"])
    return case["id"], b, time.perf_counter() - t0


def _psnr_of_mean_mse(nrmses: list[float]) -> float:
    mean_nmse = float(np.mean([r * r for r in nrmses]))
    return float(-10.0 * math.log10(max(mean_nmse, 1e-30)))


def _aggregate_extended(rows: list[dict[str, Any]], method: str) -> dict[str, Any]:
    """Compute exact 30-cell equal-weight aggregation + median PSNR & PSNR-of-mean-MSE."""
    by_ds: dict[str, Any] = {}
    for ds in DATASETS:
        ds_rows = [r for r in rows if r["dataset"] == ds]
        per_img = [(r["mask_kind"], r["scores"][method]) for r in ds_rows]
        agg = aggregate_scores(per_img)

        # Add median_psnr and psnr_of_mean_mse per group and per dataset
        for mk, grp in agg["by_group"].items():
            mk_scores = [sc for k, sc in per_img if k == mk]
            grp["median_psnr"] = float(np.median([s["psnr"] for s in mk_scores]))
            grp["psnr_of_mean_mse"] = _psnr_of_mean_mse([s["nrmse"] for s in mk_scores])

        agg["overall"]["median_psnr"] = float(np.median([sc["psnr"] for _, sc in per_img]))
        agg["overall"]["psnr_of_mean_mse"] = float(
            np.mean([agg["by_group"][mk]["psnr_of_mean_mse"] for mk in agg["by_group"]])
        )

        # Round consistently to 6 decimal places
        def _rd(d: dict[str, Any]) -> dict[str, Any]:
            return {k: (int(v) if k == "n" else round(float(v), 6)) for k, v in d.items()}

        by_ds[ds] = {
            "overall": _rd(agg["overall"]),
            "by_group": {g: _rd(v) for g, v in sorted(agg["by_group"].items())},
        }

    ext_metrics = list(METRICS) + ["median_psnr", "psnr_of_mean_mse"]
    macro = {
        m: round(float(np.mean([by_ds[ds]["overall"][m] for ds in DATASETS])), 6)
        for m in ext_metrics
    }
    macro["global_median_psnr"] = round(float(np.median([r["scores"][method]["psnr"] for r in rows])), 6)
    macro["global_psnr_of_mean_mse"] = round(_psnr_of_mean_mse([r["scores"][method]["nrmse"] for r in rows]), 6)
    return {"by_dataset": by_ds, "macro": macro}


def _ur_delta_by_source_half(rows: list[dict[str, Any]], method: str, baseline: str = "stage1_7eb3504") -> dict[str, float]:
    """Macro `u_r` delta vs baseline on two disjoint halves of source images (SHA-256 of `source_id`).

    The uncertainty head was chosen on these same cases; agreement between the halves shows
    how much of the delta is noise.
    """
    out: dict[str, float] = {}
    for half in (0, 1):
        sub = [r for r in rows if int(hashlib.sha256(r["source_id"].encode("utf-8")).hexdigest()[:2], 16) % 2 == half]
        d_ds = []
        for ds in DATASETS:
            ds_rows = [r for r in sub if r["dataset"] == ds]
            if not ds_rows:
                continue
            a_m = aggregate_scores([(r["mask_kind"], r["scores"][method]) for r in ds_rows])["overall"]["unc_err_corr"]
            a_b = aggregate_scores([(r["mask_kind"], r["scores"][baseline]) for r in ds_rows])["overall"]["unc_err_corr"]
            d_ds.append(a_m - a_b)
        out[f"half_{half}"] = round(float(np.mean(d_ds)), 6)
        out[f"half_{half}_n_cases"] = len(sub)
    return out


def _paired_bootstrap_cis(
    rows: list[dict[str, Any]],
    variant: str,
    baseline: str = "stage1_7eb3504",
    n_boot: int = 2000,
    seed: int = 1272026,
) -> dict[str, dict[str, float]]:
    """Stratified paired bootstrap 95% CIs across all 30 (dataset, mask_kind) cells."""
    rng = np.random.default_rng(seed)
    boot_metrics = ["psnr", "ssim", "nrmse", "crps", "calib_error", "coverage_90", "unc_err_corr"]

    # Group rows into the 30 (ds, mk) cells
    cells: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for r in rows:
        cells.setdefault((r["dataset"], r["mask_kind"]), []).append(r)

    # Pre-extract per-cell arrays for fast vectorized bootstrap
    cell_var: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    cell_base: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    for key, c_rows in cells.items():
        cell_var[key] = {m: np.array([r["scores"][variant][m] for r in c_rows], dtype=np.float64) for m in boot_metrics}
        cell_base[key] = {m: np.array([r["scores"][baseline][m] for r in c_rows], dtype=np.float64) for m in boot_metrics}

    deltas: dict[str, np.ndarray] = {m: np.zeros(n_boot, dtype=np.float64) for m in boot_metrics}
    deltas["median_psnr"] = np.zeros(n_boot, dtype=np.float64)
    deltas["psnr_of_mean_mse"] = np.zeros(n_boot, dtype=np.float64)

    for b in range(n_boot):
        ds_var = {m: [] for m in boot_metrics + ["median_psnr", "psnr_of_mean_mse"]}
        ds_base = {m: [] for m in boot_metrics + ["median_psnr", "psnr_of_mean_mse"]}
        for ds in DATASETS:
            mk_var = {m: [] for m in boot_metrics + ["psnr_of_mean_mse"]}
            mk_base = {m: [] for m in boot_metrics + ["psnr_of_mean_mse"]}
            ds_psnrs_v, ds_psnrs_b = [], []
            for mk in MASK_KINDS:
                key = (ds, mk)
                n_c = len(cells[key])
                idx = rng.integers(0, n_c, size=n_c)
                for m in boot_metrics:
                    mk_var[m].append(float(np.mean(cell_var[key][m][idx])))
                    mk_base[m].append(float(np.mean(cell_base[key][m][idx])))
                nv = cell_var[key]["nrmse"][idx]
                nb = cell_base[key]["nrmse"][idx]
                mk_var["psnr_of_mean_mse"].append(float(-10.0 * math.log10(max(float(np.mean(nv * nv)), 1e-30))))
                mk_base["psnr_of_mean_mse"].append(float(-10.0 * math.log10(max(float(np.mean(nb * nb)), 1e-30))))
                ds_psnrs_v.append(cell_var[key]["psnr"][idx])
                ds_psnrs_b.append(cell_base[key]["psnr"][idx])
            for m in boot_metrics + ["psnr_of_mean_mse"]:
                ds_var[m].append(float(np.mean(mk_var[m])))
                ds_base[m].append(float(np.mean(mk_base[m])))
            ds_var["median_psnr"].append(float(np.median(np.concatenate(ds_psnrs_v))))
            ds_base["median_psnr"].append(float(np.median(np.concatenate(ds_psnrs_b))))
        for m in deltas:
            deltas[m][b] = float(np.mean(ds_var[m]) - np.mean(ds_base[m]))

    out: dict[str, dict[str, float]] = {}
    for m, arr in deltas.items():
        lo, hi = np.percentile(arr, [2.5, 97.5])
        out[m] = {
            "mean_delta": round(float(np.mean(arr)), 6),
            "ci95_lo": round(float(lo), 6),
            "ci95_hi": round(float(hi), 6),
            "p_gt_0": round(float(np.mean(arr > 0.0)), 6),
        }
    return out


def _run_poisoning_audit(
    cases: list[dict[str, Any]],
    model,
    frozen_sha: str,
) -> dict[str, Any]:
    """Strict NaN & +1e6 missing-pixel poisoning test on 15 cases (3 per modality, all 6 masks)."""
    selected: list[dict[str, Any]] = []
    seen_masks: set[str] = set()
    for ds_idx, ds in enumerate(DATASETS):
        ds_cases = [c for c in cases if c["dataset"] == ds]
        # Pick 3 distinct mask kinds per modality, rotating across modalities so all 6 masks are covered
        picks = [MASK_KINDS[(ds_idx * 2 + j) % len(MASK_KINDS)] for j in range(3)]
        for mk in picks:
            c = next(x for x in ds_cases if x["mask_kind"] == mk)
            selected.append(c)
            seen_masks.add(mk)

    max_diff_nan = 0.0
    max_diff_pos1e6 = 0.0
    case_records = []
    for c in selected:
        m = c["comb_mask"]
        img_nan = np.where(m, np.nan, c["true_img"]).astype(np.float64)
        img_zero = np.where(m, 0.0, c["true_img"]).astype(np.float64)
        img_1e6 = np.where(m, 1e6, c["true_img"]).astype(np.float64)

        out_zero = reconstruct_stage2_variants(img_zero, m, model, frozen_sha, verify_reset_sha=True)
        out_nan = reconstruct_stage2_variants(img_nan, m, model, frozen_sha, verify_reset_sha=True)
        out_1e6 = reconstruct_stage2_variants(img_1e6, m, model, frozen_sha, verify_reset_sha=True)

        d_nan = 0.0
        d_1e6 = 0.0
        for key in ("pnp_drunet", "drunet_fwsp"):
            for arr0, arr_n, arr_p in zip(out_zero[key], out_nan[key], out_1e6[key]):
                d_nan = max(d_nan, float(np.max(np.abs(arr0 - arr_n))))
                d_1e6 = max(d_1e6, float(np.max(np.abs(arr0 - arr_p))))
        max_diff_nan = max(max_diff_nan, d_nan)
        max_diff_pos1e6 = max(max_diff_pos1e6, d_1e6)
        case_records.append({
            "id": c["id"],
            "dataset": c["dataset"],
            "mask_kind": c["mask_kind"],
            "max_diff_nan": d_nan,
            "max_diff_pos1e6": d_1e6,
            "pass": bool(d_nan == 0.0 and d_1e6 == 0.0),
        })

    passed = (max_diff_nan == 0.0) and (max_diff_pos1e6 == 0.0) and all(r["pass"] for r in case_records)
    if not passed:
        raise RuntimeError(f"NaN/+1e6 poisoning audit FAILED: max_nan={max_diff_nan}, max_1e6={max_diff_pos1e6}")

    return {
        "n_cases": len(selected),
        "modalities_covered": sorted({c["dataset"] for c in selected}),
        "mask_kinds_covered": sorted(seen_masks),
        "max_abs_diff_nan": max_diff_nan,
        "max_abs_diff_pos1e6": max_diff_pos1e6,
        "pass": passed,
        "cases": case_records,
    }


def _benchmark_wall_times(
    cases: list[dict[str, Any]],
    model_mps,
    frozen_sha: str,
    s1_bundles: dict[str, dict[str, Any]],
    s1_cpu_times: dict[str, float],
) -> dict[str, Any]:
    """Measure clean MPS and 1-thread CPU wall times (without SHA overhead) extrapolated to 122 images."""
    # Pick 10 balanced cases (2 per modality) for MPS, and 5 cases (1 per modality) for CPU
    mps_cases = []
    cpu_cases = []
    for ds in DATASETS:
        ds_cs = [c for c in cases if c["dataset"] == ds]
        mps_cases.extend(ds_cs[:2])
        cpu_cases.append(ds_cs[0])

    # Warmup MPS
    _ = reconstruct_stage2_variants(
        mps_cases[0]["masked_in"], mps_cases[0]["comb_mask"], model_mps, frozen_sha,
        stage1_bundle=s1_bundles[mps_cases[0]["id"]], verify_reset_sha=False,
    )
    if torch.backends.mps.is_available():
        torch.mps.synchronize()

    t0 = time.perf_counter()
    for c in mps_cases:
        _ = reconstruct_stage2_variants(
            c["masked_in"], c["comb_mask"], model_mps, frozen_sha,
            stage1_bundle=s1_bundles[c["id"]], verify_reset_sha=False,
        )
    if torch.backends.mps.is_available():
        torch.mps.synchronize()
    mps_s2_per_img = (time.perf_counter() - t0) / len(mps_cases)

    # CPU timing (1-thread)
    model_cpu, sha_cpu, _ = load_pretrained_drunet(device="cpu")
    if sha_cpu != frozen_sha:
        raise RuntimeError("CPU vs MPS frozen weight SHA mismatch!")
    t0 = time.perf_counter()
    for c in cpu_cases:
        _ = reconstruct_stage2_variants(
            c["masked_in"], c["comb_mask"], model_cpu, sha_cpu,
            stage1_bundle=s1_bundles[c["id"]], verify_reset_sha=False,
        )
    cpu_s2_per_img = (time.perf_counter() - t0) / len(cpu_cases)

    s1_mean_1t = float(np.mean(list(s1_cpu_times.values())))
    return {
        "n_mps_bench": len(mps_cases),
        "n_cpu_bench": len(cpu_cases),
        "stage1_cpu_1t_sec_per_img": round(s1_mean_1t, 4),
        "stage2_mps_sec_per_img": round(mps_s2_per_img, 4),
        "stage2_cpu_1t_sec_per_img": round(cpu_s2_per_img, 4),
        "total_mps_1t_stage1_plus_s2_sec_per_122": round(122.0 * (s1_mean_1t + mps_s2_per_img), 1),
        "total_mps_4w_stage1_plus_s2_sec_per_122": round(122.0 * (s1_mean_1t / 4.0 + mps_s2_per_img), 1),
        "total_cpu_1t_stage1_plus_s2_sec_per_122": round(122.0 * (s1_mean_1t + cpu_s2_per_img), 1),
        "total_cpu_4w_stage1_plus_s2_sec_per_122": round(122.0 * (s1_mean_1t + cpu_s2_per_img) / 4.0, 1),
        "mps_allocated_mb": round(float(torch.mps.current_allocated_memory()) / 1e6, 2) if torch.backends.mps.is_available() else 0.0,
    }


def _write_per_case_csv_gz(rows: list[dict[str, Any]], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["case_id", "source_id", "dataset", "mask_kind", "method"] + list(METRICS) + [
        "w_blend", "fwsp_edited", "fwsp_steps_accepted", "used_fallback_cal", "reset_ok"
    ]
    with gzip.open(out_path, "wt", encoding="utf-8", newline="") as gz:
        w = csv.DictWriter(gz, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            meta = r["meta"]
            for m_name in METHOD_NAMES:
                sc = r["scores"][m_name]
                row_d = {
                    "case_id": r["id"],
                    "source_id": r["source_id"],
                    "dataset": r["dataset"],
                    "mask_kind": r["mask_kind"],
                    "method": m_name,
                    "w_blend": round(meta["w_pnp"] if "pnp" in m_name else (meta["w_fwsp"] if "fwsp" in m_name else 0.0), 6),
                    "fwsp_edited": int(meta["fwsp_edited"]) if "fwsp" in m_name else 0,
                    "fwsp_steps_accepted": int(meta["fwsp_steps_accepted"]) if "fwsp" in m_name else 0,
                    "used_fallback_cal": int(meta["used_fallback_cal"]),
                    "reset_ok": int(meta["reset_ok"]),
                }
                for k in METRICS:
                    row_d[k] = round(float(sc[k]), 6)
                w.writerow(row_d)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run full 396-case offline DRUNet+FWSP benchmark (0 server calls).")
    ap.add_argument("--data-dir", required=True, help="Path to local Challenge 1.27 raw data directory.")
    ap.add_argument("--workers", type=int, default=4, help="Max CPU workers for Stage-1 precompute (max 4).")
    ap.add_argument("--device", default="mps", choices=["mps", "cpu"])
    ap.add_argument("--out-json", default=str(HERE / "logs" / "drunet_fwsp_offline.json"))
    ap.add_argument("--out-csv", default=str(HERE / "logs" / "drunet_fwsp_per_case.csv.gz"))
    args = ap.parse_args()

    if args.workers > 4:
        raise SystemExit("ERROR: --workers capped at 4 by compute policy.")

    t_start = time.perf_counter()
    ledger_before = _verify_server_ledger_untouched()

    all_cases: list[dict[str, Any]] = []
    case_counts: dict[str, int] = {}
    for ds in DATASETS:
        ds_cases = build_val_cases(ds, data_dir=args.data_dir)
        case_counts[ds] = len(ds_cases)
        all_cases.extend(ds_cases)
    print(f"Loaded {len(all_cases)} offline local_val cases: {case_counts}", flush=True)

    # Step 1: Precompute Stage-1 bundles across <= 4 CPU workers
    t_s1 = time.perf_counter()
    s1_bundles: dict[str, dict[str, Any]] = {}
    s1_cpu_times: dict[str, float] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        for cid, bundle, dt in ex.map(_s1_worker, all_cases, chunksize=4):
            s1_bundles[cid] = bundle
            s1_cpu_times[cid] = dt
    s1_wall = time.perf_counter() - t_s1
    print(f"Stage-1 precomputed for {len(all_cases)} cases on {args.workers} workers in {s1_wall:.1f}s", flush=True)

    # Step 2: Load frozen 1-ch DRUNet on MPS/CPU and run all 396 cases with strict per-image SHA reset checks
    dev_str = args.device if (args.device == "cpu" or torch.backends.mps.is_available()) else "cpu"
    model, frozen_sha, weights_path = load_pretrained_drunet(device=dev_str)
    print(f"Loaded frozen DRUNet ({weights_path.name}) on {dev_str}, state_sha256={frozen_sha[:16]}...", flush=True)

    rows: list[dict[str, Any]] = []
    reset_passed = 0
    fwsp_edited_count = 0
    fwsp_total_steps = 0
    t_s2 = time.perf_counter()

    for idx, c in enumerate(all_cases, start=1):
        out = reconstruct_stage2_variants(
            c["masked_in"],
            c["comb_mask"],
            model,
            frozen_sha,
            stage1_bundle=s1_bundles[c["id"]],
            verify_reset_sha=True,
        )
        meta = out["meta"]
        if meta["reset_ok"]:
            reset_passed += 1
        if meta["fwsp_edited"]:
            fwsp_edited_count += 1
            fwsp_total_steps += meta["fwsp_steps_accepted"]

        scores = {}
        for m_name, key in (
            ("stage1_7eb3504", "stage1"),
            ("pnp_drunet_s1unc", "pnp_drunet_s1unc"),
            ("pnp_drunet", "pnp_drunet"),
            ("drunet_fwsp_s1unc", "drunet_fwsp_s1unc"),
            ("drunet_fwsp", "drunet_fwsp"),
        ):
            mu, sd = out[key]
            scores[m_name] = score_image(c["true_img"], mu, sd, c["eval_mask"], data_range=c["data_range"])

        rows.append({
            "id": c["id"],
            "source_id": c["source_id"],
            "dataset": c["dataset"],
            "mask_kind": c["mask_kind"],
            "scores": scores,
            "meta": meta,
        })
        if idx % 66 == 0 or idx == len(all_cases):
            print(f"  Progress: {idx}/{len(all_cases)} cases ({time.perf_counter()-t_s2:.1f}s), reset_ok={reset_passed}/{idx}, fwsp_edited={fwsp_edited_count}", flush=True)

    s2_wall = time.perf_counter() - t_s2

    # Step 3: Aggregate all 30 cells + extended metrics + paired bootstrap 95% CIs
    methods_summary = {m: _aggregate_extended(rows, m) for m in METHOD_NAMES}
    bootstrap_cis = {
        m: _paired_bootstrap_cis(rows, variant=m, baseline="stage1_7eb3504", n_boot=2000, seed=1272026)
        for m in METHOD_NAMES if m != "stage1_7eb3504"
    }

    # Count 30-cell CRPS & PSNR wins vs stage1_7eb3504
    cell_wins: dict[str, dict[str, int]] = {}
    for m in METHOD_NAMES:
        if m == "stage1_7eb3504":
            continue
        psnr_w = psnr_t = psnr_l = 0
        crps_w = crps_t = crps_l = 0
        for ds in DATASETS:
            for mk in MASK_KINDS:
                g_m = methods_summary[m]["by_dataset"][ds]["by_group"][mk]
                g_b = methods_summary["stage1_7eb3504"]["by_dataset"][ds]["by_group"][mk]
                dp = g_m["psnr"] - g_b["psnr"]
                dc = g_b["crps"] - g_m["crps"]  # positive means lower (better) CRPS
                if dp > 1e-4:
                    psnr_w += 1
                elif dp < -1e-4:
                    psnr_l += 1
                else:
                    psnr_t += 1
                if dc > 1e-6:
                    crps_w += 1
                elif dc < -1e-6:
                    crps_l += 1
                else:
                    crps_t += 1
        cell_wins[m] = {
            "psnr_wins": psnr_w, "psnr_ties": psnr_t, "psnr_losses": psnr_l,
            "crps_wins": crps_w, "crps_ties": crps_t, "crps_losses": crps_l,
        }

    # Step 4: Strict NaN/+1e6 poisoning audit
    print("Running strict NaN/+1e6 missing-pixel poisoning audit across 15 cases (all 5 modalities x 6 masks)...", flush=True)
    poison_audit = _run_poisoning_audit(all_cases, model, frozen_sha)
    print(f"  Poisoning audit PASS: max_nan={poison_audit['max_abs_diff_nan']}, max_1e6={poison_audit['max_abs_diff_pos1e6']}", flush=True)

    # Step 5: Clean MPS & CPU wall-time benchmarks
    print("Running MPS and 1-thread CPU timing benchmarks...", flush=True)
    timing = _benchmark_wall_times(all_cases, model, frozen_sha, s1_bundles, s1_cpu_times)
    timing["offline_396_stage1_4w_wall_sec"] = round(s1_wall, 1)
    timing["offline_396_stage2_with_sha_wall_sec"] = round(s2_wall, 1)
    timing["offline_total_wall_sec"] = round(time.perf_counter() - t_start, 1)

    # Step 6: Evaluate exact kill-test pass bar
    s1_m = methods_summary["stage1_7eb3504"]["macro"]
    kill_test_bars: dict[str, Any] = {}
    for m in ("pnp_drunet", "drunet_fwsp", "pnp_drunet_s1unc", "drunet_fwsp_s1unc"):
        vm = methods_summary[m]["macro"]
        ci = bootstrap_cis[m]
        d_psnr = round(vm["psnr"] - s1_m["psnr"], 6)
        d_crps = round(vm["crps"] - s1_m["crps"], 6)
        d_cov90 = round(vm["coverage_90"] - s1_m["coverage_90"], 6)
        d_ur = round(vm["unc_err_corr"] - s1_m["unc_err_corr"], 6)
        d_calerr = round(vm["calib_error"] - s1_m["calib_error"], 6)
        psnr_pass = (d_psnr >= 0.30) and (ci["psnr"]["ci95_lo"] > 0.0) and (cell_wins[m]["psnr_losses"] == 0)
        crps_pass = (d_crps < 0.0)
        calerr_pass = (d_calerr < 0.0)
        cov90_pass = abs(vm["coverage_90"] - 0.90) < abs(s1_m["coverage_90"] - 0.90)
        ur_pass = (d_ur >= 0.0)
        reset_pass = (reset_passed == len(all_cases))
        poison_pass = bool(poison_audit["pass"])
        all_pass = bool(psnr_pass and crps_pass and calerr_pass and cov90_pass and ur_pass and reset_pass and poison_pass)
        kill_test_bars[m] = {
            "delta_psnr": d_psnr,
            "psnr_ci95": [ci["psnr"]["ci95_lo"], ci["psnr"]["ci95_hi"]],
            "delta_crps": d_crps,
            "delta_calib_error": d_calerr,
            "delta_coverage_90": d_cov90,
            "delta_unc_err_corr": d_ur,
            "unc_err_corr_ci95": [ci["unc_err_corr"]["ci95_lo"], ci["unc_err_corr"]["ci95_hi"]],
            "delta_unc_err_corr_by_source_half": _ur_delta_by_source_half(rows, m),
            "psnr_bar_ge_030_ci_gt_0_no_cell_loss": psnr_pass,
            "crps_strictly_better": crps_pass,
            "calerr_strictly_better": calerr_pass,
            "cov90_strictly_closer_to_090": cov90_pass,
            "zero_ur_regression": ur_pass,
            "reset_100pct": reset_pass,
            "nan_poison_100pct": poison_pass,
            "ALL_BARS_PASS": all_pass,
        }

    ledger_after = _verify_server_ledger_untouched()
    assert ledger_before == ledger_after

    # Write per-case CSV.gz first so we can record its exact SHA-256 in the JSON summary
    out_csv = Path(args.out_csv)
    _write_per_case_csv_gz(rows, out_csv)

    summary = {
        "schema_version": "1.27_drunet_fwsp_offline_v2",
        "command": f"OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 spikes/1.27-trust-the-fill/drunet_fwsp/eval_offline_396.py --data-dir <data_dir> --workers {args.workers} --device {dev_str}",
        "git_base_commit": "7eb3504",
        "branch": "feat-127-drunet-fwsp",
        "n_cases_total": len(all_cases),
        "case_counts_by_dataset": case_counts,
        "pretrained_checkpoint": {
            "name": "deepinv/drunet_gray",
            "license": DRUNET_LICENSE,
            "url": DRUNET_GRAY_URL,
            "file_sha256": DRUNET_GRAY_FILE_SHA256,
            "state_dict_sha256": frozen_sha,
            "device": dev_str,
        },
        "zero_server_calls_verification": {
            "server_calls_made": 0,
            "server_query_log_entries": ledger_after["entries"],
            "server_query_log_sha256": ledger_after["sha256"],
            "unchanged_from_7eb3504": True,
        },
        "per_image_reset_audit": {
            "cases_checked": len(all_cases),
            "cases_passed": reset_passed,
            "frozen_state_dict_sha256": frozen_sha,
            "pass": bool(reset_passed == len(all_cases)),
            "fwsp_edited_cases": fwsp_edited_count,
            "fwsp_total_steps_accepted": fwsp_total_steps,
        },
        "nan_poison_audit": poison_audit,
        "timing": timing,
        "methods": methods_summary,
        "paired_bootstrap_95ci_vs_stage1": bootstrap_cis,
        "cell_wins_30_vs_stage1": cell_wins,
        "kill_test_bars": kill_test_bars,
        "per_case_csv_gz": out_csv.name,
        "per_case_csv_gz_sha256": _sha256_file(out_csv),
    }

    out_json = Path(args.out_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print("\n=== FULL 396-CASE OFFLINE SUMMARY (0 SERVER CALLS) ===", flush=True)
    hdr = f"{'method':<20} {'PSNR':>7} {'MedPSNR':>8} {'PSNR_MSE':>8} {'SSIM':>7} {'NRMSE':>7} {'CRPS':>7} {'CalErr':>7} {'Cov90':>7} {'u_r':>7}"
    print(hdr)
    print("-" * len(hdr))
    for m in METHOD_NAMES:
        mm = methods_summary[m]["macro"]
        print(
            f"{m:<20} {mm['psnr']:7.3f} {mm['median_psnr']:8.3f} {mm['psnr_of_mean_mse']:8.3f} "
            f"{mm['ssim']:7.4f} {mm['nrmse']:7.4f} {mm['crps']:7.4f} {mm['calib_error']:7.4f} "
            f"{mm['coverage_90']:7.4f} {mm['unc_err_corr']:7.4f}"
        )
    print("\nKill-test bar verdicts:", json.dumps(kill_test_bars, indent=2), flush=True)
    print(f"Wrote {out_json} and {out_csv}", flush=True)


if __name__ == "__main__":
    main()
