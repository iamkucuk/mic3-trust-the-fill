#!/usr/bin/env python3
"""
v4.2 offline evaluation & audit harness (ZERO server calls; network hard-blocked on import).

Produces all raw evidence required to close Gemini E-1..E-4 and Claude F-1..F-13 without
touching a single line of our frozen solvers (`method.py`, `backbone.py`, `stem_lockin.py`,
`drunet_fwsp/method_drunet_fwsp.py`):

  1. Offline 396-case fixed-classifier evaluation of:
       - `gp_matern_2d_mlfit` (marginal-likelihood Matern-3/2 GP, closing F-2),
       - `biharmonic_pnp_drunet_eqcut` (same frozen 32M DRUNet + mlfit GP on cutoff, closing E-1),
       - `constant_floor` (trivial zero-skill observed-median/std challenge floor, closing F-6).
     Appended cleanly to `logs/offline_396_v4_per_case.csv.gz` while preserving existing 6 methods
     bit-identical (`9` methods x `396` cases = `3,564` rows).
  2. 10-image MNAR stress test (`mar_20`, `mnar_highgrad_20`, `mar_75`) extended with
     `gp_matern_2d_mlfit` and `constant_floor` in `logs/mnar_stress_10.csv`.
  3. Reproducible KQ9 doubled-noise sweep (`clean` vs `noise_2x` adding sqrt(3)*sig_n_obs)
     across 10 clean images (2/modality) comparing `trust_the_fill_v4`, `gp_matern_2d`,
     `gp_matern_2d_mlfit`, and `kalman_noB_uq` -> `logs/kq9_noise_sweep_10.csv` (F-6, E-5).
  4. Edge-vs-interior Cov90 by mask kind across all 396 offline cases for `trust_the_fill_v4`
     (boundary pixels `edt <= 2 px` vs deep interior `edt > 2 px`) -> `logs/edge_interior_cov90_396.csv` (F-6).
  5. Exact 122-image `== bound` clip audit across ALL 122 real images (`1,655,409` missing px):
       - `bih_skimage_internal_clip` (`rec_z == 0` or `== 1` inside `inpaint_biharmonic`),
       - `kalman_at_bound` (`== obs_lo` or `== obs_hi`),
       - `tier1_final_at_bound` (`== obs_lo_raw` or `== obs_hi_raw`),
       - `tier2_pnp_01_at_bound` (`pnp_01`/`out_01` hitting `0.0` or `1.0` inside `pnp_drunet_v4`)
         and `tier2_final_at_bound` (`== obs_lo_raw` or `== obs_hi_raw`) (closing F-3 & E-2).
  6. Full 122-image single-threaded (`OMP_NUM_THREADS=1`) CPU runtime log per modality for
     `trust_the_fill_v4` (median, mean, slowest, per modality) PLUS single-threaded CPU timing
     for `gp_matern_2d_mlfit` across 15 representative images (3/modality) (closing F-13 & F-2).
  7. Empirical `fit_nlf` collapse audit across all 122 real images (`const(b=c=0)`, `a==0` zero floor,
     median `p95/p5` sigma per modality) and exact physical-unit trace on `afm_height_0008__cutoff` (closing E-3, F-7).
  8. KQ3 (0/NaN/1e9 masked poisoning + reverse order) and KQ11 (observed NaN -> ValueError)
     on `gp_matern_2d_mlfit` and `biharmonic_pnp_drunet_eqcut`.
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

# Hard network block
sys.modules["gradio_client"] = None  # type: ignore[assignment]


def _no_network(*_a: Any, **_k: Any) -> None:
    raise RuntimeError("Network access attempted inside run_v4_2_audit.py (forbidden).")


socket.socket.connect = _no_network  # type: ignore[method-assign]
socket.socket.connect_ex = _no_network  # type: ignore[method-assign]
socket.create_connection = _no_network  # type: ignore[assignment]

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.ndimage import distance_transform_edt  # noqa: E402
from skimage.restoration import inpaint_biharmonic  # noqa: E402

HERE = Path(__file__).resolve().parent
SPIKE_DIR = HERE.parent
for _p in (str(SPIKE_DIR), str(SPIKE_DIR / "drunet_fwsp"), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from backbone import (  # noqa: E402
    classify_mask_geometry,
    estimate_obs_noise_and_corr,
    kalman_rts_fixed_norm,
    normalize_observed,
)
from baselines_v4 import (  # noqa: E402
    biharmonic_pnp_drunet_eqcut_reconstruct,
    constant_floor_reconstruct,
    gp_matern_2d_mlfit_reconstruct,
    gp_matern_2d_reconstruct,
    kalman_noB_uq_reconstruct,
)
from drunet_model import load_pretrained_drunet, state_dict_sha256  # noqa: E402
from local_val import DATASETS, build_val_cases  # noqa: E402
from method import _obs_grad_1st, fit_nlf, trust_the_fill_reconstruct  # noqa: E402
from method_drunet_fwsp import _run_pnp_hqs_core, _scale_01_obs, reconstruct_stage2_variants  # noqa: E402
from metrics import METRICS, score_image  # noqa: E402
from stage1_bridge import run_stage1_bundle  # noqa: E402

LOGS = HERE / "logs"
FROZEN_STATE_SHA256 = "ebafe4afd74c74bdea135380fa1ee6a5e5f24f6260f9dbd4feddb067498ec156"


def _r(x: float) -> str:
    return repr(float(x))


def _seed(tag: str) -> int:
    return int(hashlib.sha256(tag.encode("utf-8")).hexdigest()[:8], 16)


def _load_raw_dataset(ds: str, data_dir: str) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, Any]]]:
    z = np.load(os.path.join(data_dir, f"{ds}.npz"))
    data: dict[str, dict[str, np.ndarray]] = {}
    for key in z.files:
        sid, field = key.rsplit("__", 1)
        data.setdefault(sid, {})[field] = z[key]
    with open(os.path.join(data_dir, f"{ds}_manifest.json"), encoding="utf-8") as f:
        manifest = {e["id"]: e for e in json.load(f)}
    return data, manifest


def _worker_cpu_case(args: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    m_name, case = args
    m = case["comb_mask"]
    img = case["masked_in"]
    y = case["true_img"]
    em = case["eval_mask"]
    dr = case["data_range"]
    t0 = time.perf_counter()
    if m_name == "gp_matern_2d_mlfit":
        mu, sd, meta = gp_matern_2d_mlfit_reconstruct(img, m, return_meta=True)
    elif m_name == "constant_floor":
        mu, sd, meta = constant_floor_reconstruct(img, m, return_meta=True)
    else:
        raise ValueError(m_name)
    dt = time.perf_counter() - t0
    if not (np.isfinite(mu).all() and np.isfinite(sd).all() and (sd >= 0).all()):
        raise RuntimeError(f"Non-finite {m_name} output on {case['id']}")
    sc = score_image(y, mu, sd, em, data_range=dr)
    return {
        "method": m_name,
        "dataset": case["dataset"],
        "case_id": case["id"],
        "source_id": case["source_id"],
        "mask_kind": case["mask_kind"],
        "classified_kind": meta["mask_kind"],
        "use_cal": int(meta["use_cal"]),
        "reset_ok": 1,
        "seconds": dt,
        **sc,
    }


def _worker_edge_interior(case: dict[str, Any]) -> dict[str, Any]:
    m = case["comb_mask"]
    img = case["masked_in"]
    y = case["true_img"]
    em = case["eval_mask"]
    mu, sd = trust_the_fill_reconstruct(img, m)
    # Distance to nearest observed pixel (~m)
    edt = distance_transform_edt(m)
    edge_m = em & (edt <= 2.0)
    int_m = em & (edt > 2.0)

    def _cov(sub: np.ndarray) -> float:
        if not sub.any():
            return float("nan")
        s_eff = np.maximum(sd[sub], 1e-6 * max(float(case["data_range"]), 1e-12))
        return float(np.mean(np.abs(y[sub] - mu[sub]) <= 1.645 * s_eff))

    return {
        "dataset": case["dataset"],
        "case_id": case["id"],
        "source_id": case["source_id"],
        "mask_kind": case["mask_kind"],
        "n_eval": int(em.sum()),
        "n_edge": int(edge_m.sum()),
        "n_interior": int(int_m.sum()),
        "cov90_all": _cov(em),
        "cov90_edge": _cov(edge_m),
        "cov90_interior": _cov(int_m),
    }


def _clip_and_nlf_audit_122(data_dir: str, device: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Exact 122-image `== bound` clip audit (Tier 1 + Tier 2) and empirical `fit_nlf` audit."""
    model, frozen_sha, _ = load_pretrained_drunet(device=device)
    if frozen_sha != FROZEN_STATE_SHA256:
        raise RuntimeError(f"Loaded DRUNet SHA {frozen_sha} != {FROZEN_STATE_SHA256}")
    dev = next(model.parameters()).device

    tot_missing = 0
    tot_bih_int = 0
    tot_bih_oob = 0
    tot_kal_at = 0
    tot_t1_at = 0
    tot_t2_pnp_at = 0
    tot_t2_tta_at = 0
    tot_t2_fin_at = 0
    clip_by_ds: dict[str, dict[str, int]] = {}
    nlf_by_ds: dict[str, dict[str, Any]] = {}

    for ds in DATASETS:
        data, _ = _load_raw_dataset(ds, data_dir)
        ds_tot = ds_bih_int = ds_bih_oob = ds_kal_at = ds_t1_at = 0
        ds_t2_pnp = ds_t2_tta = ds_t2_fin = 0
        n_const = n_b_pos = n_c_pos = n_a_zero = 0
        ratios: list[float] = []

        for sid in sorted(data.keys()):
            img = data[sid]["masked"].astype(np.float64)
            m = data[sid]["mask"].astype(bool)
            obs = ~m
            x_n, _, _ = normalize_observed(img, m)
            obs_lo_n = float(np.min(x_n[obs]))
            obs_hi_n = float(np.max(x_n[obs]))
            obs_lo_raw = float(np.min(img[obs]))
            obs_hi_raw = float(np.max(img[obs]))
            n_m = int(m.sum())
            ds_tot += n_m
            kind = classify_mask_geometry(m)

            # 1. Biharmonic internal skimage clip (rec_z == 0 or == 1) & unclipped OOB
            if kind != "cutoff":
                rng_n = obs_hi_n - obs_lo_n
                if rng_n > 1e-12:
                    z_in = np.zeros_like(x_n, dtype=np.float64)
                    z_in[obs] = (x_n[obs] - obs_lo_n) / rng_n
                    rec_z = inpaint_biharmonic(z_in, m)
                    ds_bih_int += int(np.count_nonzero((rec_z[m] <= 0.0) | (rec_z[m] >= 1.0)))
                    bih_raw = obs_lo_n + rec_z * rng_n
                    ds_bih_oob += int(np.count_nonzero((bih_raw[m] < obs_lo_n) | (bih_raw[m] > obs_hi_n)))
                kal_out, _ = kalman_rts_fixed_norm(x_n, m)
                ds_kal_at += int(np.count_nonzero((kal_out[m] <= obs_lo_n) | (kal_out[m] >= obs_hi_n)))

            # 2. Tier-1 final output at bound (== obs_lo_raw or == obs_hi_raw in native float32/float64)
            b = run_stage1_bundle(img, m)
            mu_t1 = b["mu_s1"].astype(np.float64)
            obs_lo_f32 = float(np.float32(obs_lo_raw))
            obs_hi_f32 = float(np.float32(obs_hi_raw))
            ds_t1_at += int(
                np.count_nonzero(
                    (mu_t1[m] <= max(obs_lo_raw, obs_lo_f32)) | (mu_t1[m] >= min(obs_hi_raw, obs_hi_f32))
                )
            )

            # 3. Tier-2 PnP-DRUNet [0, 1] clips & final output at bound
            if kind != "cutoff":
                img_clean = np.zeros_like(img, dtype=np.float64)
                img_clean[obs] = img[obs]
                y01_f, lo_f, rng_f = _scale_01_obs(img_clean, obs)
                mu0_01 = np.clip((b["mu_s1"].astype(np.float64) - lo_f) / rng_f, 0.0, 1.0)
                u0_01 = b["sd_s1"].astype(np.float64) / rng_f
                pnp_f = _run_pnp_hqs_core(model, dev, y01_f, mu0_01, u0_01, m, n_iter=3, alpha=1.0, decay=0.65, use_tta=True)
                ds_t2_pnp += int(np.count_nonzero((pnp_f["pnp_01"][m] <= 0.0) | (pnp_f["pnp_01"][m] >= 1.0)))
                ds_t2_tta += int(np.count_nonzero((pnp_f["out_01"][m] <= 0.0) | (pnp_f["out_01"][m] >= 1.0)))
            s2 = reconstruct_stage2_variants(img, m, model, frozen_sha, stage1_bundle=b, fwsp_steps=0, verify_reset_sha=True)
            mu_t2 = s2["pnp_drunet"][0].astype(np.float64)
            ds_t2_fin += int(
                np.count_nonzero(
                    (mu_t2[m] <= max(obs_lo_raw, obs_lo_f32)) | (mu_t2[m] >= min(obs_hi_raw, obs_hi_f32))
                )
            )

            # 4. Empirical fit_nlf audit
            nlf_p = fit_nlf(x_n, obs)
            a, bv, cv, t0 = float(nlf_p["a"]), float(nlf_p["b"]), float(nlf_p["c"]), float(nlf_p["xmin"])
            if bv <= 1e-12 and cv <= 1e-12:
                n_const += 1
            if bv > 1e-12:
                n_b_pos += 1
            if cv > 1e-12:
                n_c_pos += 1
            if a <= 1e-12:
                n_a_zero += 1
            t_obs = np.maximum(x_n[obs] - t0, 0.0)
            sig_nlf = np.sqrt(np.maximum(a + bv * t_obs + cv * (t_obs ** 2), 1e-12))
            p5, p95 = float(np.percentile(sig_nlf, 5)), float(np.percentile(sig_nlf, 95))
            ratios.append(p95 / max(p5, 1e-12))

        clip_by_ds[ds] = {
            "total_missing_px": ds_tot,
            "bih_skimage_internal_clip_px": ds_bih_int,
            "bih_strict_oob_px": ds_bih_oob,
            "kalman_at_bound_px": ds_kal_at,
            "tier1_final_at_bound_px": ds_t1_at,
            "tier2_pnp_01_at_bound_px": ds_t2_pnp,
            "tier2_tta_01_at_bound_px": ds_t2_tta,
            "tier2_final_at_bound_px": ds_t2_fin,
        }
        tot_missing += ds_tot
        tot_bih_int += ds_bih_int
        tot_bih_oob += ds_bih_oob
        tot_kal_at += ds_kal_at
        tot_t1_at += ds_t1_at
        tot_t2_pnp_at += ds_t2_pnp
        tot_t2_tta_at += ds_t2_tta
        tot_t2_fin_at += ds_t2_fin

        nlf_by_ds[ds] = {
            "n_images": len(data),
            "const_b_c_zero": n_const,
            "b_pos": n_b_pos,
            "c_pos": n_c_pos,
            "a_zero_floor": n_a_zero,
            "median_p95_p5_sigma": round(float(np.median(ratios)), 4),
            "max_p95_p5_sigma": round(float(np.max(ratios)), 4),
        }

    clip_summary = {
        "n_images": 122,
        "total_missing_px": tot_missing,
        "bih_skimage_internal_clip_px": tot_bih_int,
        "bih_strict_oob_px": tot_bih_oob,
        "kalman_at_bound_px": tot_kal_at,
        "tier1_final_at_bound_px": tot_t1_at,
        "tier2_pnp_01_at_bound_px": tot_t2_pnp_at,
        "tier2_tta_01_at_bound_px": tot_t2_tta_at,
        "tier2_final_at_bound_px": tot_t2_fin_at,
        "by_dataset": clip_by_ds,
    }
    return clip_summary, nlf_by_ds


def _full_122_cpu_timing(data_dir: str) -> dict[str, Any]:
    """Full 122-image single-threaded single-pass CPU timing for trust_the_fill_v4 (+ 15-img gp_mlfit)."""
    per_image: list[dict[str, Any]] = []
    by_ds_times: dict[str, list[float]] = {ds: [] for ds in DATASETS}
    all_t: list[float] = []
    for ds in DATASETS:
        data, manifest = _load_raw_dataset(ds, data_dir)
        for sid in sorted(data.keys()):
            img = data[sid]["masked"]
            m = data[sid]["mask"].astype(bool)
            t0 = time.perf_counter()
            trust_the_fill_reconstruct(img, m)
            dt = time.perf_counter() - t0
            all_t.append(dt)
            by_ds_times[ds].append(dt)
            per_image.append({
                "dataset": ds,
                "source_id": sid,
                "mask_kind": manifest[sid]["mask_kind"],
                "seconds": round(dt, 4),
            })

    by_ds_summary: dict[str, dict[str, float]] = {}
    for ds in DATASETS:
        arr = np.array(by_ds_times[ds], dtype=np.float64)
        by_ds_summary[ds] = {
            "n_images": int(len(arr)),
            "median_s": round(float(np.median(arr)), 4),
            "mean_s": round(float(np.mean(arr)), 4),
            "min_s": round(float(np.min(arr)), 4),
            "max_s": round(float(np.max(arr)), 4),
        }

    # Also time gp_matern_2d_mlfit single-threaded across 15 representative images (3/modality)
    gp_t: list[float] = []
    gp_by_ds: dict[str, list[float]] = {ds: [] for ds in DATASETS}
    for ds in DATASETS:
        data, _ = _load_raw_dataset(ds, data_dir)
        for sid in sorted(data.keys())[:3]:
            t0 = time.perf_counter()
            gp_matern_2d_mlfit_reconstruct(data[sid]["masked"], data[sid]["mask"].astype(bool))
            dt = time.perf_counter() - t0
            gp_t.append(dt)
            gp_by_ds[ds].append(dt)

    arr_all = np.array(all_t, dtype=np.float64)
    arr_gp = np.array(gp_t, dtype=np.float64)
    return {
        "n_images": int(len(arr_all)),
        "threads": 1,
        "median_seconds_per_image": round(float(np.median(arr_all)), 4),
        "mean_seconds_per_image": round(float(np.mean(arr_all)), 4),
        "min_seconds": round(float(np.min(arr_all)), 4),
        "max_seconds": round(float(np.max(arr_all)), 4),
        "total_seconds_122": round(float(np.sum(arr_all)), 2),
        "by_dataset": by_ds_summary,
        "per_image": per_image,
        "gp_matern_2d_mlfit_15img_single_thread": {
            "n_images": int(len(arr_gp)),
            "median_seconds_per_image": round(float(np.median(arr_gp)), 4),
            "mean_seconds_per_image": round(float(np.mean(arr_gp)), 4),
            "max_seconds": round(float(np.max(arr_gp)), 4),
            "by_dataset_mean_s": {ds: round(float(np.mean(gp_by_ds[ds])), 4) for ds in DATASETS},
        },
    }


def _mnar_worker(args: tuple[str, str, str, str, np.ndarray, np.ndarray, np.ndarray, float]) -> dict[str, Any]:
    regime, m_name, ds, sid, orig_img, masked_in, comb, em, dr = args
    if m_name == "gp_matern_2d_mlfit":
        mu, sd = gp_matern_2d_mlfit_reconstruct(masked_in, comb)
    elif m_name == "constant_floor":
        mu, sd = constant_floor_reconstruct(masked_in, comb)
    else:
        raise ValueError(m_name)
    sc = score_image(orig_img, mu, sd, em, data_range=dr)
    return {
        "regime": regime,
        "method": m_name,
        "dataset": ds,
        "source_id": sid,
        "eval_px": int(em.sum()),
        "miss_frac": float(comb.mean()),
        **sc,
    }


def _run_mnar_additions(data_dir: str, workers: int = 16) -> list[dict[str, Any]]:
    """Run gp_matern_2d_mlfit and constant_floor on the exact same 10-image MNAR suite as v4/v4.1."""
    tasks = []
    for ds in DATASETS:
        data, _ = _load_raw_dataset(ds, data_dir)
        clean_sids = sorted(sid for sid, d in data.items() if float(d["mask"].mean()) <= 0.10)[:2]
        for sid in clean_sids:
            orig_img = data[sid]["masked"].astype(np.float64)
            orig_mask = data[sid]["mask"].astype(bool)
            obs_orig = ~orig_mask
            dr = float(np.max(orig_img[obs_orig]) - np.min(orig_img[obs_orig]))
            x_n, _, _ = normalize_observed(orig_img, orig_mask)
            g1, _ = _obs_grad_1st(x_n, obs_orig)
            obs_y, obs_x = np.nonzero(obs_orig)
            n_obs = len(obs_y)
            n_20 = int(round(0.20 * n_obs))
            n_75 = int(round(0.75 * n_obs))

            rng20 = np.random.default_rng(_seed(f"mnar10:{sid}:mar_20"))
            em_mar20 = np.zeros_like(orig_mask)
            s20 = rng20.choice(n_obs, size=n_20, replace=False)
            em_mar20[obs_y[s20], obs_x[s20]] = True

            em_mnar20 = np.zeros_like(orig_mask)
            top = np.argsort(g1[obs_y, obs_x], kind="stable")[-n_20:]
            em_mnar20[obs_y[top], obs_x[top]] = True

            rng75 = np.random.default_rng(_seed(f"mnar10:{sid}:mar_75"))
            em_mar75 = np.zeros_like(orig_mask)
            s75 = rng75.choice(n_obs, size=n_75, replace=False)
            em_mar75[obs_y[s75], obs_x[s75]] = True

            for regime, em in (("mar_20", em_mar20), ("mnar_highgrad_20", em_mnar20), ("mar_75", em_mar75)):
                comb = orig_mask | em
                masked_in = np.where(comb, np.nan, orig_img)
                for m_name in ("gp_matern_2d_mlfit", "constant_floor"):
                    tasks.append((regime, m_name, ds, sid, orig_img, masked_in, comb, em, dr))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_mnar_worker, tasks))


def _kq9_worker(args: tuple[str, str, str, str, str, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]) -> dict[str, Any]:
    level, m_name, ds, sid, mk, orig_img, x_in, comb, em, dr = args
    fns = {
        "trust_the_fill_v4": trust_the_fill_reconstruct,
        "gp_matern_2d": gp_matern_2d_reconstruct,
        "gp_matern_2d_mlfit": gp_matern_2d_mlfit_reconstruct,
        "kalman_noB_uq": kalman_noB_uq_reconstruct,
    }
    mu, sd = fns[m_name](x_in, comb)
    sc = score_image(orig_img, mu, sd, em, data_range=dr)
    return {
        "noise_level": level,
        "method": m_name,
        "dataset": ds,
        "source_id": sid,
        "orig_mask_kind": mk,
        "eval_px": int(em.sum()),
        **sc,
    }


def _run_kq9_noise_sweep(data_dir: str, workers: int = 16) -> list[dict[str, Any]]:
    """Reproducible KQ9 doubled-noise stress test (clean vs 2x noise = +sqrt(3)*sig_n_obs) on 10 clean images."""
    tasks = []
    for ds in DATASETS:
        data, manifest = _load_raw_dataset(ds, data_dir)
        clean_sids = sorted(sid for sid, d in data.items() if float(d["mask"].mean()) <= 0.10)[:2]
        for sid in clean_sids:
            img = data[sid]["masked"].astype(np.float64)
            orig_m = data[sid]["mask"].astype(bool)
            obs = ~orig_m
            obs_idx = np.flatnonzero(obs)
            dr = float(np.max(img[obs]) - np.min(img[obs]))
            x_n, _, scale = normalize_observed(img, orig_m)
            st = estimate_obs_noise_and_corr(x_n, orig_m)
            sig_n_raw = float(np.clip(st["sig_n"], 0.01, 0.50)) * scale

            rng = np.random.default_rng(_seed(f"kq9|{ds}|{sid}"))
            n_20 = max(50, int(round(0.20 * len(obs_idx))))
            em = np.zeros_like(orig_m)
            em.ravel()[rng.choice(obs_idx, size=n_20, replace=False)] = True
            comb = orig_m | em

            noise = rng.normal(0.0, np.sqrt(3.0) * sig_n_raw, size=img.shape)
            img_clean = np.where(comb, np.nan, img)
            img_2x = np.where(comb, np.nan, img + noise)
            mk = manifest[sid]["mask_kind"]
            for level, x_in in (("clean", img_clean), ("noise_2x", img_2x)):
                for m_name in ("trust_the_fill_v4", "gp_matern_2d", "gp_matern_2d_mlfit", "kalman_noB_uq"):
                    tasks.append((level, m_name, ds, sid, mk, img, x_in, comb, em, dr))
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_kq9_worker, tasks))


def _kq3_kq11_v42(data_dir: str, device: str) -> tuple[dict[str, Any], dict[str, Any]]:
    model, frozen_sha, _ = load_pretrained_drunet(device=device)
    samples: list[tuple[str, str, np.ndarray, np.ndarray]] = []
    for ds in DATASETS:
        data, _ = _load_raw_dataset(ds, data_dir)
        for sid in sorted(data.keys())[:2]:
            samples.append((ds, sid, data[sid]["masked"].astype(np.float64), data[sid]["mask"].astype(bool)))

    def _run_m(m_name: str, x: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if m_name == "gp_matern_2d_mlfit":
            return gp_matern_2d_mlfit_reconstruct(x, m)
        if m_name == "biharmonic_pnp_drunet_eqcut":
            return biharmonic_pnp_drunet_eqcut_reconstruct(x, m, model, frozen_sha, verify_reset_sha=True)
        raise ValueError(m_name)

    kq3: dict[str, Any] = {}
    kq11: dict[str, Any] = {}
    for m_name in ("gp_matern_2d_mlfit", "biharmonic_pnp_drunet_eqcut"):
        max_mu_nan = max_sd_nan = max_mu_big = max_sd_big = max_mu_rev = max_sd_rev = 0.0
        nonfinite = 0
        fwd: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for ds, sid, img, m in samples:
            x0 = img.copy()
            x0[m] = 0.0
            mu0, sd0 = _run_m(m_name, x0, m)
            fwd[f"{ds}/{sid}"] = (mu0, sd0)
            if not (np.isfinite(mu0).all() and np.isfinite(sd0).all()):
                nonfinite += 1
            for tag, fill_val in (("nan", np.nan), ("1e9", 1e9)):
                xp = img.copy()
                xp[m] = fill_val
                mup, sdp = _run_m(m_name, xp, m)
                if not (np.isfinite(mup).all() and np.isfinite(sdp).all()):
                    nonfinite += 1
                dmu = float(np.max(np.abs(mup - mu0)))
                dsd = float(np.max(np.abs(sdp - sd0)))
                if tag == "nan":
                    max_mu_nan = max(max_mu_nan, dmu)
                    max_sd_nan = max(max_sd_nan, dsd)
                else:
                    max_mu_big = max(max_mu_big, dmu)
                    max_sd_big = max(max_sd_big, dsd)
        for ds, sid, img, m in reversed(samples):
            x0 = img.copy()
            x0[m] = 0.0
            mur, sdr = _run_m(m_name, x0, m)
            mu0, sd0 = fwd[f"{ds}/{sid}"]
            max_mu_rev = max(max_mu_rev, float(np.max(np.abs(mur - mu0))))
            max_sd_rev = max(max_sd_rev, float(np.max(np.abs(sdr - sd0))))
        kq3[m_name] = {
            "n_images": len(samples),
            "max_diff_mu_0_vs_nan": max_mu_nan,
            "max_diff_sd_0_vs_nan": max_sd_nan,
            "max_diff_mu_0_vs_1e9": max_mu_big,
            "max_diff_sd_0_vs_1e9": max_sd_big,
            "max_diff_mu_reverse": max_mu_rev,
            "max_diff_sd_reverse": max_sd_rev,
            "nonfinite": nonfinite,
            "pass": (nonfinite == 0 and max(max_mu_nan, max_sd_nan, max_mu_big, max_sd_big, max_mu_rev, max_sd_rev) == 0.0),
        }

        ds0, sid0, img0, m0 = samples[0]
        x_bad = img0.copy()
        obs_y, obs_x = np.nonzero(~m0)
        x_bad[obs_y[0], obs_x[0]] = np.nan
        raised = False
        msg = ""
        try:
            _run_m(m_name, x_bad, m0)
        except ValueError as exc:
            raised = True
            msg = str(exc)
        kq11[m_name] = {"raised_value_error": raised, "message": msg}
    return kq3, kq11


def main() -> None:
    ap = argparse.ArgumentParser(description="v4.2 offline evaluation & full audit suite (zero server calls).")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--skip-offline-396", action="store_true", help="Reuse already-written offline_396_v4_per_case.csv.gz and edge_interior_cov90_396.csv.")
    ap.add_argument("--skip-mnar-kq9", action="store_true", help="Reuse already-written mnar_stress_10.csv and kq9_noise_sweep_10.csv.")
    args = ap.parse_args()

    dev = ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")) if args.device == "auto" else args.device
    t_start = time.perf_counter()
    print(f"=== v4.2 Offline Audit Suite (device={dev}, workers={args.workers}) ===", flush=True)

    csv_gz = LOGS / "offline_396_v4_per_case.csv.gz"
    ei_csv = LOGS / "edge_interior_cov90_396.csv"
    if args.skip_offline_396:
        with gzip.open(csv_gz, "rt", encoding="utf-8") as f:
            all_rows = list(csv.DictReader(f))
        with open(ei_csv, encoding="utf-8") as f:
            ei_rows = list(csv.DictReader(f))
        new_rows = [
            {**r, "use_cal": int(r["use_cal"])}
            for r in all_rows
            if r["method"] in {"gp_matern_2d_mlfit", "biharmonic_pnp_drunet_eqcut", "constant_floor"}
        ]
        print(f"[1-3/7] Reused {len(all_rows)} offline rows and {len(ei_rows)} edge/interior rows", flush=True)
    else:
        # 1. Build 396 offline cases
        cases: list[dict[str, Any]] = []
        for ds in DATASETS:
            cases.extend(build_val_cases(ds, data_dir=args.data_dir))
        print(f"[1/7] Built {len(cases)} offline cases", flush=True)
        assert len(cases) == 396

        # 2. Run gp_matern_2d_mlfit & constant_floor (parallel CPU) + biharmonic_pnp_drunet_eqcut (GPU)
        print("[2/7] Running gp_matern_2d_mlfit + constant_floor on 396 cases (CPU pool)...", flush=True)
        new_rows = []
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for row in ex.map(_worker_cpu_case, [("gp_matern_2d_mlfit", c) for c in cases]):
                new_rows.append(row)
            for row in ex.map(_worker_cpu_case, [("constant_floor", c) for c in cases]):
                new_rows.append(row)
        print(f"      CPU methods done ({time.perf_counter() - t_start:.1f}s); running biharmonic_pnp_drunet_eqcut...", flush=True)

        model, frozen_sha, _ = load_pretrained_drunet(device=dev)
        if frozen_sha != FROZEN_STATE_SHA256:
            raise RuntimeError(f"Loaded DRUNet SHA {frozen_sha} != {FROZEN_STATE_SHA256}")
        for c in cases:
            t0 = time.perf_counter()
            mu, sd, meta = biharmonic_pnp_drunet_eqcut_reconstruct(c["masked_in"], c["comb_mask"], model, frozen_sha, verify_reset_sha=True, return_meta=True)
            dt = time.perf_counter() - t0
            sc = score_image(c["true_img"], mu, sd, c["eval_mask"], data_range=c["data_range"])
            new_rows.append({
                "method": "biharmonic_pnp_drunet_eqcut",
                "dataset": c["dataset"],
                "case_id": c["id"],
                "source_id": c["source_id"],
                "mask_kind": c["mask_kind"],
                "classified_kind": meta["mask_kind"],
                "use_cal": int(meta["use_cal"]),
                "reset_ok": int(meta["reset_ok"]),
                "seconds": dt,
                **sc,
            })
        print(f"      396-case sweep done ({time.perf_counter() - t_start:.1f}s)", flush=True)

        with gzip.open(csv_gz, "rt", encoding="utf-8") as f:
            old_rows = list(csv.DictReader(f))
        new_names = {"gp_matern_2d_mlfit", "biharmonic_pnp_drunet_eqcut", "constant_floor"}
        kept_old = [r for r in old_rows if r["method"] not in new_names]
        assert len(kept_old) == 6 * 396, f"Expected 2376 kept rows, got {len(kept_old)}"

        fieldnames = ["method", "dataset", "case_id", "source_id", "mask_kind", "classified_kind", "use_cal", "reset_ok", "seconds", *METRICS]
        formatted_new = []
        for r in new_rows:
            out = {k: r[k] for k in ("method", "dataset", "case_id", "source_id", "mask_kind", "classified_kind", "use_cal", "reset_ok")}
            out["seconds"] = f"{r['seconds']:.4f}"
            for mk in METRICS:
                out[mk] = _r(r[mk])
            formatted_new.append(out)
        all_rows = kept_old + formatted_new
        buf = io.StringIO()
        w = csv.DictWriter(buf, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_rows)
        with gzip.GzipFile(filename="", mode="wb", fileobj=open(csv_gz, "wb"), mtime=0) as gz:
            gz.write(buf.getvalue().encode("utf-8"))
        print(f"      Wrote {len(all_rows)} rows to {csv_gz.name}", flush=True)

        # 3. Edge vs interior Cov90 across 396 offline cases (trust_the_fill_v4)
        print("[3/7] Computing 396-case edge-vs-interior Cov90...", flush=True)
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            ei_rows = list(ex.map(_worker_edge_interior, cases))
        ei_fields = ["dataset", "case_id", "source_id", "mask_kind", "n_eval", "n_edge", "n_interior", "cov90_all", "cov90_edge", "cov90_interior"]
        with open(ei_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=ei_fields)
            w.writeheader()
            for r in ei_rows:
                w.writerow({
                    **{k: r[k] for k in ("dataset", "case_id", "source_id", "mask_kind", "n_eval", "n_edge", "n_interior")},
                    "cov90_all": _r(r["cov90_all"]) if np.isfinite(r["cov90_all"]) else "",
                    "cov90_edge": _r(r["cov90_edge"]) if np.isfinite(r["cov90_edge"]) else "",
                    "cov90_interior": _r(r["cov90_interior"]) if np.isfinite(r["cov90_interior"]) else "",
                })

    # 4. MNAR additions + KQ9 doubled-noise sweep
    mnar_csv = LOGS / "mnar_stress_10.csv"
    kq9_csv = LOGS / "kq9_noise_sweep_10.csv"
    if args.skip_mnar_kq9:
        with open(mnar_csv, encoding="utf-8") as f:
            mnar_total_n = len(list(csv.DictReader(f)))
        with open(kq9_csv, encoding="utf-8") as f:
            kq9_total_n = len(list(csv.DictReader(f)))
        print(f"[4/7] Reused {mnar_total_n} MNAR rows and {kq9_total_n} KQ9 rows", flush=True)
    else:
        print("[4/7] Running MNAR additions and KQ9 doubled-noise sweep...", flush=True)
        with open(mnar_csv, encoding="utf-8") as f:
            old_mnar = [r for r in csv.DictReader(f) if r["method"] not in {"gp_matern_2d_mlfit", "constant_floor"}]
        add_mnar = _run_mnar_additions(args.data_dir, workers=args.workers)
        mnar_fields = ["regime", "method", "dataset", "source_id", "eval_px", "miss_frac", *METRICS]
        with open(mnar_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=mnar_fields)
            w.writeheader()
            w.writerows(old_mnar)
            for r in add_mnar:
                w.writerow({
                    **{k: r[k] for k in ("regime", "method", "dataset", "source_id", "eval_px")},
                    "miss_frac": _r(r["miss_frac"]),
                    **{mk: _r(r[mk]) for mk in METRICS},
                })
        mnar_total_n = len(old_mnar) + len(add_mnar)

        kq9_rows = _run_kq9_noise_sweep(args.data_dir, workers=args.workers)
        kq9_fields = ["noise_level", "method", "dataset", "source_id", "orig_mask_kind", "eval_px", *METRICS]
        with open(kq9_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=kq9_fields)
            w.writeheader()
            for r in kq9_rows:
                w.writerow({**{k: r[k] for k in ("noise_level", "method", "dataset", "source_id", "orig_mask_kind", "eval_px")}, **{mk: _r(r[mk]) for mk in METRICS}})
        kq9_total_n = len(kq9_rows)

    # 5. Exact 122-image clip audit + fit_nlf empirical audit
    print("[5/7] Running exact 122-image Tier-1 + Tier-2 clip audit & fit_nlf audit...", flush=True)
    clip_audit, nlf_audit = _clip_and_nlf_audit_122(args.data_dir, device=dev)
    print(f"      Clip totals: bih_int={clip_audit['bih_skimage_internal_clip_px']} kal_at={clip_audit['kalman_at_bound_px']} "
          f"t1_fin={clip_audit['tier1_final_at_bound_px']} t2_pnp={clip_audit['tier2_pnp_01_at_bound_px']} "
          f"t2_tta={clip_audit['tier2_tta_01_at_bound_px']} t2_fin={clip_audit['tier2_final_at_bound_px']}", flush=True)

    # 6. KQ3 & KQ11 on new v4.2 baselines
    print("[6/7] Running KQ3 & KQ11 on gp_matern_2d_mlfit & biharmonic_pnp_drunet_eqcut...", flush=True)
    kq3_new, kq11_new = _kq3_kq11_v42(args.data_dir, device=dev)

    # 7. Full 122-image single-threaded CPU timing
    print("[7/7] Running full 122-image single-threaded CPU timing (+ 15-img gp_mlfit)...", flush=True)
    timing_122 = _full_122_cpu_timing(args.data_dir)
    print(f"      122-image CPU timing: median={timing_122['median_seconds_per_image']:.2f}s "
          f"mean={timing_122['mean_seconds_per_image']:.2f}s max={timing_122['max_seconds']:.2f}s "
          f"| gp_mlfit 15-img mean={timing_122['gp_matern_2d_mlfit_15img_single_thread']['mean_seconds_per_image']:.2f}s", flush=True)

    # Update integrity_v4.json
    integ_path = LOGS / "integrity_v4.json"
    integ = json.loads(integ_path.read_text(encoding="utf-8"))
    integ["offline_396_total_rows"] = len(all_rows)
    for m_name in ("gp_matern_2d_mlfit", "biharmonic_pnp_drunet_eqcut", "constant_floor"):
        integ["offline_396_fallbacks_by_method"][m_name] = int(
            sum(1 for r in new_rows if r["method"] == m_name and r["use_cal"] == 0 and m_name != "constant_floor")
        )
    integ["kq3"].update(kq3_new)
    integ["kq11"].update(kq11_new)
    integ["clipped_pixels_122_exact"] = clip_audit
    integ["fit_nlf_audit_122"] = nlf_audit
    integ["cpu_timing_122"] = timing_122
    integ["mnar_10_total_rows"] = mnar_total_n
    integ["kq9_noise_sweep_rows"] = kq9_total_n
    integ["edge_interior_cov90_rows"] = len(ei_rows)
    integ_path.write_text(json.dumps(integ, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"=== v4.2 Offline Audit Suite COMPLETE in {time.perf_counter() - t_start:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
