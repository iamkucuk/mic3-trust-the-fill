#!/usr/bin/env python3
"""Stage D (F4) offline side study: feature-aware monotone depth-bin sigma calibration.

Strictly offline (network hard-blocked, 0 server calls). Does not modify the blind-scored
method (`stack_gp_pnp_drunet`). Evaluates:
  1. Frozen 396-case MAR offline set (`sha256=5140730264f16b9afffbba78d7a5a75ff1aa1d9967801470ad82210eeea76421`)
  2. Deterministic 25-image high-gradient MNAR stress set (5 images/modality, top-3% Sobel
     gradient dilated 2 px, matching Claude F4 E-13 protocol)

Writes raw per-case CSVs:
  - `logs/offline_396_f4_per_case.csv.gz`
  - `logs/offline_mnar_f4_25_per_case.csv`
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import socket
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, sobel

sys.modules["gradio_client"] = None  # type: ignore[assignment]


def _no_net(*_a: Any, **_k: Any) -> None:
    raise RuntimeError("Network access attempted inside f4_mnar_cal.py (forbidden).")


socket.socket.connect = _no_net  # type: ignore[method-assign]
socket.socket.connect_ex = _no_net  # type: ignore[method-assign]
socket.create_connection = _no_net  # type: ignore[assignment]

HERE = Path(__file__).resolve().parent
SPIKE_DIR = HERE.parent
LOGS = HERE / "logs"
DATASETS = ("afm_height", "pfm_amplitude", "topography", "kpfm", "stem")
FROZEN_STATE_SHA256 = "ebafe4afd74c74bdea135380fa1ee6a5e5f24f6260f9dbd4feddb067498ec156"
EXPECTED_OFFLINE_SHA = "5140730264f16b9afffbba78d7a5a75ff1aa1d9967801470ad82210eeea76421"
BIN_EDGES = (0.0, 1.0, 2.0, 4.0, 8.0, float("inf"))

_CASES: list[dict[str, Any]] = []
_MNAR_CASES: list[dict[str, Any]] = []
_MODEL: Any = None
_SHA: str = ""


def _add_paths() -> None:
    for p in (str(SPIKE_DIR), str(SPIKE_DIR / "drunet_fwsp"), str(SPIKE_DIR / "v4_blocker_fixes"), str(HERE)):
        if p not in sys.path:
            sys.path.insert(0, p)


def _pav_increasing(vals: list[float], weights: list[float]) -> list[float]:
    """Pool-Adjacent-Violators isotonic non-decreasing regression."""
    blocks: list[list[float]] = []  # [sum_wy, sum_w, count]
    for y, w in zip(vals, weights):
        blocks.append([y * w, w, 1.0])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (blocks[-1][0] / blocks[-1][1]):
            b = blocks.pop()
            blocks[-1][0] += b[0]
            blocks[-1][1] += b[1]
            blocks[-1][2] += b[2]
    out: list[float] = []
    for swy, sw, cnt in blocks:
        out.extend([swy / sw] * int(cnt))
    return out


def _highgrad_mask_inside_obs(img: np.ndarray, orig_mask: np.ndarray, top_frac: float = 0.03, dilate_px: int = 2) -> np.ndarray:
    """Select top-`top_frac` Sobel gradient pixels strictly inside observed pixels, dilated by `dilate_px`."""
    m = np.asarray(orig_mask, dtype=bool)
    obs = ~m
    arr = np.asarray(img, dtype=np.float64)
    vals = arr[obs]
    med = float(np.median(vals))
    filled = np.where(obs, arr, med)
    gx = sobel(filled, axis=1, mode="nearest")
    gy = sobel(filled, axis=0, mode="nearest")
    gmag = np.hypot(gx, gy)
    # Only consider interior observed pixels (not directly touching original mask) for gradient peak detection
    safe_obs = obs & (~binary_dilation(m, iterations=1))
    if int(safe_obs.sum()) < 200:
        safe_obs = obs
    thr = float(np.quantile(gmag[safe_obs], 1.0 - top_frac))
    seeds = safe_obs & (gmag >= thr)
    if dilate_px > 0:
        yy, xx = np.ogrid[-dilate_px : dilate_px + 1, -dilate_px : dilate_px + 1]
        struct = (yy * yy + xx * xx) <= (dilate_px * dilate_px)
        cal = binary_dilation(seeds, structure=struct) & obs
    else:
        cal = seeds
    # Cap at 25% of observed pixels so solver still has >=75% observed context
    max_px = int(0.25 * int(obs.sum()))
    if int(cal.sum()) > max_px and max_px >= 40:
        # Shrink to higher quantile
        thr2 = float(np.quantile(gmag[safe_obs], 1.0 - 0.5 * top_frac))
        seeds2 = safe_obs & (gmag >= thr2)
        cal = (binary_dilation(seeds2, structure=struct) & obs) if dilate_px > 0 else seeds2
    return cal


def _bin_index(edt: np.ndarray) -> np.ndarray:
    idx = np.zeros(edt.shape, dtype=np.int32)
    for b in range(len(BIN_EDGES) - 1):
        lo, hi = BIN_EDGES[b], BIN_EDGES[b + 1]
        sel = (edt > lo) & (edt <= hi)
        idx[sel] = b
    return idx


def apply_f4_sigma_calibration(
    img: np.ndarray,
    mask: np.ndarray,
    model: Any,
    frozen_sha: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    """Run baseline `stack_gp_pnp_drunet` and compute F4 feature-aware depth-calibrated `sd_f4`."""
    from method_drunet_fwsp import reconstruct_stage2_variants
    from stage1_bridge import run_stage1_bundle

    m = np.asarray(mask, dtype=bool)
    b = run_stage1_bundle(img, m, stack_gp=True)
    out = reconstruct_stage2_variants(img, m, model, frozen_sha, stage1_bundle=b, fwsp_steps=0, verify_reset_sha=True)
    mu_base, sd_base = out["pnp_drunet"]
    mu_base = np.asarray(mu_base, dtype=np.float64)
    sd_base = np.asarray(sd_base, dtype=np.float64)

    # Build feature-correlated holdout strictly inside ~m
    cal_feat = _highgrad_mask_inside_obs(img, m, top_frac=0.03, dilate_px=2)
    if int(cal_feat.sum()) < 40 or not b["use_cal"]:
        return mu_base, sd_base, mu_base, sd_base.copy(), {"f4_applied": False, "mults": [1.0] * 5}

    # Evaluate Stage-1 stack_gp on m | cal_feat to get feature-correlated residuals
    comb_feat = m | cal_feat
    bf = run_stage1_bundle(img, comb_feat, stack_gp=True)
    err_feat = np.abs(np.asarray(img, dtype=np.float64)[cal_feat] - np.asarray(bf["mu_s1"], dtype=np.float64)[cal_feat])
    sd_feat = np.maximum(np.asarray(bf["sd_s1"], dtype=np.float64)[cal_feat], 1e-6 * max(float(np.ptp(img[~m])), 1e-12))
    edt_feat = distance_transform_edt(comb_feat)[cal_feat]

    # Also get MAR holdout residuals from Stage-1 bundle on cal_mar
    cal_mar = np.asarray(b["cal"], dtype=bool)
    err_mar = np.abs(np.asarray(img, dtype=np.float64)[cal_mar] - np.asarray(b["mu_cal_s1"], dtype=np.float64)[cal_mar])
    sd_mar = np.maximum(np.asarray(b["sd_cal_s1"], dtype=np.float64)[cal_mar], 1e-6 * max(float(np.ptp(img[~m])), 1e-12))
    edt_mar = distance_transform_edt(m | cal_mar)[cal_mar]

    # Union standardized ratios (equal weight between MAR and feature-correlated holdouts per depth bin)
    z_feat = err_feat / sd_feat
    z_mar = err_mar / sd_mar
    bf_idx = _bin_index(edt_feat)
    bm_idx = _bin_index(edt_mar)

    raw_mults: list[float] = []
    weights: list[float] = []
    # Global union q90 fallback for empty deep bins
    q90_global_feat = float(np.quantile(z_feat, 0.90)) / 1.645
    q90_global_mar = float(np.quantile(z_mar, 0.90)) / 1.645
    q90_global = max(1.0, 0.5 * (q90_global_feat + q90_global_mar))

    for b_i in range(len(BIN_EDGES) - 1):
        zf_b = z_feat[bf_idx == b_i]
        zm_b = z_mar[bm_idx == b_i]
        nf, nm = len(zf_b), len(zm_b)
        if nf >= 15 and nm >= 15:
            mf = float(np.quantile(zf_b, 0.90)) / 1.645
            mm = float(np.quantile(zm_b, 0.90)) / 1.645
            # Union of MAR and feature-correlated holdouts (50/50)
            raw_mults.append(max(1.0, 0.5 * (mf + mm)))
            weights.append(float(nf + nm))
        elif nf >= 15:
            raw_mults.append(max(1.0, float(np.quantile(zf_b, 0.90)) / 1.645))
            weights.append(float(nf))
        elif nm >= 15:
            raw_mults.append(max(1.0, float(np.quantile(zm_b, 0.90)) / 1.645))
            weights.append(float(nm))
        else:
            raw_mults.append(raw_mults[-1] if raw_mults else q90_global)
            weights.append(1.0)

    iso_mults = [float(np.clip(v, 1.0, 3.0)) for v in _pav_increasing(raw_mults, weights)]
    edt_m = distance_transform_edt(m)
    m_idx = _bin_index(edt_m)
    mult_map = np.ones_like(sd_base, dtype=np.float64)
    for b_i, mv in enumerate(iso_mults):
        mult_map[m & (m_idx == b_i)] = mv
    sd_f4 = np.where(m, sd_base * mult_map, sd_base)
    return mu_base, sd_base, mu_base, sd_f4, {"f4_applied": True, "mults": [round(x, 4) for x in iso_mults], "n_cal_feat": int(cal_feat.sum())}


def build_mnar_25_cases(data_dir: str) -> list[dict[str, Any]]:
    """5 lowest-missing-fraction scans per modality with deterministic top-3% Sobel gradient dilated 2 px MNAR mask."""
    _add_paths()
    import scoring_client as ch

    cases: list[dict[str, Any]] = []
    for ds in DATASETS:
        data, _ = ch.load_data(ds, data_dir=data_dir)
        ranked = sorted(data.items(), key=lambda kv: (float(np.mean(kv[1]["mask"])), kv[0]))[:5]
        for sid, rec in ranked:
            orig_img = np.asarray(rec["masked"], dtype=np.float64)
            orig_m = np.asarray(rec["mask"], dtype=bool)
            obs = ~orig_m
            eval_m = _highgrad_mask_inside_obs(orig_img, orig_m, top_frac=0.03, dilate_px=2)
            comb_m = orig_m | eval_m
            masked_in = orig_img.copy()
            masked_in[comb_m] = np.nan
            data_range = float(np.max(orig_img[obs]) - np.min(orig_img[obs]))
            cases.append({
                "id": f"{sid}__mnar_hg3_d2",
                "dataset": ds,
                "source_id": sid,
                "mask_kind": "mnar_hg3_d2",
                "true_img": orig_img,
                "masked_in": masked_in,
                "comb_mask": comb_m,
                "eval_mask": eval_m,
                "data_range": data_range,
            })
    return cases


def _init_worker(data_dir: str, device: str) -> None:
    global _CASES, _MNAR_CASES, _MODEL, _SHA
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[v] = "1"
    _add_paths()
    import torch
    torch.set_num_threads(1)
    from drunet_model import load_pretrained_drunet
    from run_offline_better import build_all_cases

    _MODEL, _SHA, _ = load_pretrained_drunet(device=device)
    if _SHA != FROZEN_STATE_SHA256:
        raise RuntimeError(f"DRUNet SHA {_SHA} != {FROZEN_STATE_SHA256}")
    _CASES = build_all_cases(data_dir)
    _MNAR_CASES = build_mnar_25_cases(data_dir)


def _eval_case(case: dict[str, Any]) -> list[dict[str, Any]]:
    from run_offline_better import _row

    t0 = time.perf_counter()
    mu_b, sd_b, mu_f4, sd_f4, meta = apply_f4_sigma_calibration(case["masked_in"], case["comb_mask"], _MODEL, _SHA)
    dt = time.perf_counter() - t0
    return [
        _row("stack_gp_pnp_drunet", case, mu_b, sd_b, dt, {"mask_kind": case["mask_kind"]}),
        _row("stack_gp_pnp_drunet_f4", case, mu_f4, sd_f4, dt, {"mask_kind": case["mask_kind"], **meta}),
    ]


def _run_mar_one(idx: int) -> list[dict[str, Any]]:
    return _eval_case(_CASES[idx])


def _run_mnar_one(idx: int) -> list[dict[str, Any]]:
    return _eval_case(_MNAR_CASES[idx])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/raw/1.27")
    ap.add_argument("--out-dir", default=str(LOGS))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    _add_paths()
    import multiprocessing as mp
    from run_offline_better import COLS, build_all_cases, offline_set_sha256

    cases = build_all_cases(args.data_dir)
    got_sha = offline_set_sha256(cases)
    if got_sha != EXPECTED_OFFLINE_SHA:
        raise RuntimeError(f"Offline set SHA mismatch: {got_sha} != {EXPECTED_OFFLINE_SHA}")
    mnar_cases = build_mnar_25_cases(args.data_dir)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== Stage D (F4) Offline Evaluation (396 MAR + {len(mnar_cases)} MNAR, workers={args.workers}, device={args.device}) ===", flush=True)
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    mar_rows: list[dict[str, Any]] = []
    mnar_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx, initializer=_init_worker,
                             initargs=(args.data_dir, args.device)) as ex:
        for i, chunk in enumerate(ex.map(_run_mnar_one, range(len(mnar_cases))), start=1):
            mnar_rows.extend(chunk)
        print(f"[F4 MNAR] {len(mnar_cases)}/{len(mnar_cases)} done ({time.perf_counter() - t0:.1f}s)", flush=True)
        for i, chunk in enumerate(ex.map(_run_mar_one, range(len(cases))), start=1):
            mar_rows.extend(chunk)
            if i % 40 == 0 or i == len(cases):
                print(f"[F4 MAR] {i}/{len(cases)} done ({time.perf_counter() - t0:.1f}s)", flush=True)

    mp_path = out_dir / "offline_mnar_f4_25_per_case.csv"
    with open(mp_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for r in mnar_rows:
            w.writerow({k: (repr(float(r[k])) if isinstance(r[k], float) else r[k]) for k in COLS})

    mar_path = out_dir / "offline_396_f4_per_case.csv.gz"
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=COLS)
    w.writeheader()
    for r in mar_rows:
        w.writerow({k: (repr(float(r[k])) if isinstance(r[k], float) else r[k]) for k in COLS})
    mar_path.write_bytes(gzip.compress(buf.getvalue().encode("utf-8"), mtime=0))
    print(f"STAGE_D_F4_DONE ({time.perf_counter() - t0:.1f}s) -> {mp_path.name}, {mar_path.name}", flush=True)


if __name__ == "__main__":
    main()
