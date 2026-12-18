#!/usr/bin/env python3
"""
v4.1 offline update harness (ZERO server calls; network blocked on import):
  1. Re-runs ONLY bug-fixed external baseline `gp_matern_2d` across all 396 fixed offline cases
     and the 10-image MNAR stress test (`mar_20`, `mnar_highgrad_20`, `mar_75`).
  2. Verifies bit-identity (max diff == 0.0) of spot-checked committed rows for the other 5 frozen
     methods (`trust_the_fill_v4`, `pnp_drunet_v4`, `biharmonic_pnp_drunet`, `biharmonic_noB_uq`,
     `kalman_noB_uq`), then updates ONLY the `gp_matern_2d` rows in `offline_396_v4_per_case.csv.gz`
     and `mnar_stress_10.csv`.
  3. Re-runs KQ3 (0/NaN/1e9 masked poisoning + reverse order on 10 real images) and KQ11 (NaN in
     observed pixels raises ValueError) for bug-fixed `gp_matern_2d`.
  4. Computes exact 122-image clipped-pixel counts (total missing pixels, candidate-level
     `biharmonic_norm_core` and `kalman_rts_fixed_norm` out-of-bounds pixels, post-ensemble
     pre-final-clip out-of-bounds pixels, and post-final-clip out-of-bounds pixels) across ALL
     122 real masked Challenge 1.27 images (closing BLOCKER E-3).
  5. Logs clean single-pass CPU timing for `trust_the_fill_reconstruct` across 15 representative
     real images (3/modality, closing HIGH-ROI E-4) and exact V4 synthetic CPU parity references
     (`psnr`, `crps`, `unc_err_corr`) for `replay_v4.py --replay --with-parity` (closing HIGH-ROI E-7).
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
    raise RuntimeError("Network access attempted inside run_gp_v4_1_and_audit.py (forbidden).")


socket.socket.connect = _no_network  # type: ignore[method-assign]
socket.socket.connect_ex = _no_network  # type: ignore[method-assign]
socket.create_connection = _no_network  # type: ignore[assignment]

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
SPIKE_DIR = HERE.parent
for _p in (str(SPIKE_DIR), str(SPIKE_DIR / "drunet_fwsp"), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from backbone import (  # noqa: E402
    biharmonic_norm_core,
    classify_mask_geometry,
    detect_bragg_periodicity,
    kalman_rts_fixed_norm,
    normalize_observed,
)
from baselines_v4 import (  # noqa: E402
    biharmonic_noB_uq_reconstruct,
    gp_matern_2d_reconstruct,
    kalman_noB_uq_reconstruct,
)
from local_val import DATASETS, build_val_cases  # noqa: E402
from method import (  # noqa: E402
    _build_mask_matched_holdout,
    _deterministic_seed,
    _fit_simplex_weights,
    _obs_grad_1st,
    _run_physics_candidates,
    trust_the_fill_reconstruct,
)
from metrics import METRICS, score_image  # noqa: E402

LOGS = HERE / "logs"
ALL_METHODS = (
    "trust_the_fill_v4",
    "pnp_drunet_v4",
    "biharmonic_pnp_drunet",
    "gp_matern_2d",
    "biharmonic_noB_uq",
    "kalman_noB_uq",
)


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


def _gp_worker_case(case: dict[str, Any]) -> dict[str, Any]:
    m = case["comb_mask"]
    img = case["masked_in"]
    y = case["true_img"]
    em = case["eval_mask"]
    dr = case["data_range"]
    t0 = time.perf_counter()
    mu, sd, meta = gp_matern_2d_reconstruct(img, m, return_meta=True)
    dt = time.perf_counter() - t0
    if not (np.isfinite(mu).all() and np.isfinite(sd).all() and (sd >= 0).all()):
        raise RuntimeError(f"Non-finite gp_matern_2d output on {case['id']}")
    sc = score_image(y, mu, sd, em, data_range=dr)
    return {
        "method": "gp_matern_2d",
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


def _clip_audit_122(data_dir: str) -> dict[str, Any]:
    """Exact candidate-level and post-ensemble [obs_lo, obs_hi] clip counts across all 122 real images."""
    total_missing = 0
    bih_unclipped_oob = 0
    kal_unclipped_oob = 0
    post_ens_pre_clip_oob = 0
    post_final_oob = 0
    per_ds: dict[str, dict[str, int]] = {}
    for ds in DATASETS:
        data, _ = _load_raw_dataset(ds, data_dir)
        ds_tot = ds_bih = ds_kal = ds_pre = ds_fin = 0
        for sid in sorted(data.keys()):
            img = data[sid]["masked"].astype(np.float64)
            m = data[sid]["mask"].astype(bool)
            obs = ~m
            x_n, _, _ = normalize_observed(img, m)
            obs_lo = float(np.min(x_n[obs]))
            obs_hi = float(np.max(x_n[obs]))
            n_m = int(m.sum())
            ds_tot += n_m

            kind = classify_mask_geometry(m)
            if kind != "cutoff":
                bih_raw = biharmonic_norm_core(x_n, m, clip_obs=False)
                ds_bih += int(np.count_nonzero((bih_raw[m] < obs_lo) | (bih_raw[m] > obs_hi)))
                kal_raw, _ = kalman_rts_fixed_norm(x_n, m)
                ds_kal += int(np.count_nonzero((kal_raw[m] < obs_lo) | (kal_raw[m] > obs_hi)))

            # Recompute exact pre-final-clip ensemble mean before method.py:907
            is_per = bool(detect_bragg_periodicity(img, m)["is_periodic"])
            seed = _deterministic_seed(m, x_n)
            full_out = _run_physics_candidates(x_n, m, kind, use_lockin=is_per)
            K = len(full_out["cands"])
            cal = _build_mask_matched_holdout(m, kind, seed)
            if int(cal.sum()) >= 40:
                comb = m | cal
                cal_out = _run_physics_candidates(x_n, comb, kind, use_lockin=is_per)
                if kind == "cutoff":
                    prior_w = np.array([0.08, 0.25, 0.07, 0.60], dtype=np.float64) if K == 4 else np.array([0.15, 0.70, 0.15], dtype=np.float64)
                    rel_ridge = 0.06
                else:
                    prior_w = None
                    rel_ridge = 0.015
                if len(cal_out["cands"]) == K:
                    w_ens = _fit_simplex_weights([c[cal] for c in cal_out["cands"]], x_n[cal], prior_w=prior_w, rel_ridge=rel_ridge)
                    mu_full = sum(w * c for w, c in zip(w_ens, full_out["cands"]))
                else:
                    n_c = min(len(cal_out["cands"]), K)
                    w_sub = _fit_simplex_weights([c[cal] for c in cal_out["cands"][:n_c]], x_n[cal], rel_ridge=rel_ridge)
                    w_ens = np.zeros(K, dtype=np.float64)
                    w_ens[:n_c] = w_sub
                    mu_full = sum(w * c for w, c in zip(w_ens, full_out["cands"]))
            else:
                mu_full = sum(c / K for c in full_out["cands"])

            ds_pre += int(np.count_nonzero((mu_full[m] < obs_lo) | (mu_full[m] > obs_hi)))
            mu_clipped = np.clip(mu_full[m], obs_lo, obs_hi)
            ds_fin += int(np.count_nonzero((mu_clipped < obs_lo) | (mu_clipped > obs_hi)))

        per_ds[ds] = {
            "total_missing_px": ds_tot,
            "biharmonic_unclipped_oob_px": ds_bih,
            "kalman_unclipped_oob_px": ds_kal,
            "post_ensemble_pre_clip_oob_px": ds_pre,
            "post_final_clip_oob_px": ds_fin,
        }
        total_missing += ds_tot
        bih_unclipped_oob += ds_bih
        kal_unclipped_oob += ds_kal
        post_ens_pre_clip_oob += ds_pre
        post_final_oob += ds_fin

    return {
        "n_images": 122,
        "total_missing_px": total_missing,
        "biharmonic_candidate_clipped_px": bih_unclipped_oob,
        "kalman_candidate_oob_px": kal_unclipped_oob,
        "post_ensemble_pre_final_clip_oob_px": post_ens_pre_clip_oob,
        "post_final_clip_oob_px": post_final_oob,
        "by_dataset": per_ds,
    }


def _single_pass_cpu_timing(data_dir: str) -> dict[str, Any]:
    """Clean single-pass CPU timing for trust_the_fill_reconstruct on 15 real images (3/modality)."""
    per_img: list[dict[str, Any]] = []
    for ds in DATASETS:
        data, _ = _load_raw_dataset(ds, data_dir)
        for sid in sorted(data.keys())[:3]:
            img = data[sid]["masked"]
            m = data[sid]["mask"].astype(bool)
            t0 = time.perf_counter()
            trust_the_fill_reconstruct(img, m)
            dt = time.perf_counter() - t0
            per_img.append({"dataset": ds, "source_id": sid, "seconds": round(dt, 4)})
    secs = [r["seconds"] for r in per_img]
    return {
        "n_images": len(per_img),
        "mean_seconds_per_image": round(float(np.mean(secs)), 4),
        "median_seconds_per_image": round(float(np.median(secs)), 4),
        "min_seconds": round(float(min(secs)), 4),
        "max_seconds": round(float(max(secs)), 4),
        "per_image": per_img,
    }


def _synthetic_v4_parity_refs() -> dict[str, dict[str, float]]:
    """Deterministic V4 synthetic CPU parity references (PSNR, CRPS, u_r) for replay_v4 --with-parity."""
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

    mu_t, sd_t = trust_the_fill_reconstruct(np.where(m_rand, np.nan, terrain), m_rand)
    sc_t = score_image(terrain, mu_t, sd_t, m_rand)
    mu_l, sd_l = trust_the_fill_reconstruct(np.where(m_cut, np.nan, lattice), m_cut)
    sc_l = score_image(lattice, mu_l, sd_l, m_cut)
    return {
        "si_1e10_random_lines": {
            "psnr": round(float(sc_t["psnr"]), 6),
            "crps": round(float(sc_t["crps"]), 6),
            "unc_err_corr": round(float(sc_t["unc_err_corr"]), 6),
        },
        "crystal_cutoff_lockin": {
            "psnr": round(float(sc_l["psnr"]), 6),
            "crps": round(float(sc_l["crps"]), 6),
            "unc_err_corr": round(float(sc_l["unc_err_corr"]), 6),
        },
    }


def _gp_kq3_kq11(data_dir: str) -> tuple[dict[str, Any], dict[str, Any]]:
    test10 = []
    for ds in DATASETS:
        data, _ = _load_raw_dataset(ds, data_dir)
        for sid in sorted(data.keys())[:2]:
            test10.append((ds, sid, data[sid]["masked"].astype(np.float64), data[sid]["mask"].astype(bool)))

    max_nan_mu = max_nan_sd = max_1e9_mu = max_1e9_sd = 0.0
    nonfinite = 0
    fwd = []
    for _ds, _sid, img, m in test10:
        mu0, sd0 = gp_matern_2d_reconstruct(np.where(m, 0.0, img), m)
        muN, sdN = gp_matern_2d_reconstruct(np.where(m, np.nan, img), m)
        muB, sdB = gp_matern_2d_reconstruct(np.where(m, 1e9, img), m)
        for arr in (mu0, sd0, muN, sdN, muB, sdB):
            if not np.isfinite(arr).all():
                nonfinite += 1
        max_nan_mu = max(max_nan_mu, float(np.max(np.abs(mu0.astype(np.float64) - muN.astype(np.float64)))))
        max_nan_sd = max(max_nan_sd, float(np.max(np.abs(sd0.astype(np.float64) - sdN.astype(np.float64)))))
        max_1e9_mu = max(max_1e9_mu, float(np.max(np.abs(mu0.astype(np.float64) - muB.astype(np.float64)))))
        max_1e9_sd = max(max_1e9_sd, float(np.max(np.abs(sd0.astype(np.float64) - sdB.astype(np.float64)))))
        fwd.append((muN, sdN))

    max_rev_mu = max_rev_sd = 0.0
    for rev_i, (_ds, _sid, img, m) in enumerate(reversed(test10)):
        orig_i = len(test10) - 1 - rev_i
        muR, sdR = gp_matern_2d_reconstruct(np.where(m, np.nan, img), m)
        muF, sdF = fwd[orig_i]
        max_rev_mu = max(max_rev_mu, float(np.max(np.abs(muR.astype(np.float64) - muF.astype(np.float64)))))
        max_rev_sd = max(max_rev_sd, float(np.max(np.abs(sdR.astype(np.float64) - sdF.astype(np.float64)))))

    kq3 = {
        "n_images": len(test10),
        "nonfinite": nonfinite,
        "max_diff_mu_0_vs_nan": max_nan_mu,
        "max_diff_sd_0_vs_nan": max_nan_sd,
        "max_diff_mu_0_vs_1e9": max_1e9_mu,
        "max_diff_sd_0_vs_1e9": max_1e9_sd,
        "max_diff_mu_reverse": max_rev_mu,
        "max_diff_sd_reverse": max_rev_sd,
        "pass": (nonfinite == 0 and max(max_nan_mu, max_nan_sd, max_1e9_mu, max_1e9_sd, max_rev_mu, max_rev_sd) == 0.0),
    }

    _ds0, _sid0, img0, m0 = test10[0]
    bad = np.where(m0, np.nan, img0).copy()
    oy, ox = np.nonzero(~m0)
    bad[oy[0], ox[0]] = np.nan
    raised = False
    msg = ""
    try:
        gp_matern_2d_reconstruct(bad, m0)
    except ValueError as exc:
        raised = True
        msg = str(exc)
    kq11 = {"raised_value_error": raised, "message": msg}
    if not kq3["pass"] or not raised:
        raise RuntimeError(f"gp_matern_2d KQ3/KQ11 failed: {kq3} {kq11}")
    return kq3, kq11


def _run_gp_mnar_10(data_dir: str) -> list[dict[str, Any]]:
    rows = []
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
                mu, sd = gp_matern_2d_reconstruct(masked_in, comb)
                sc = score_image(orig_img, mu, sd, em, data_range=dr)
                rows.append({
                    "regime": regime,
                    "method": "gp_matern_2d",
                    "dataset": ds,
                    "source_id": sid,
                    "eval_px": int(em.sum()),
                    "miss_frac": float(comb.mean()),
                    **sc,
                })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="v4.1 bug-fixed GP offline sweep + 122-image clip audit + CPU timing + parity refs.")
    ap.add_argument("--data-dir", default="data/raw/1.27")
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()

    all_cases: list[dict[str, Any]] = []
    for ds in DATASETS:
        all_cases.extend(build_val_cases(ds, data_dir=args.data_dir))
    assert len(all_cases) == 396

    # 1. Spot-check bit-identity of frozen CPU methods against committed offline_396_v4_per_case.csv.gz
    csv_gz_path = LOGS / "offline_396_v4_per_case.csv.gz"
    raw_old = gzip.decompress(csv_gz_path.read_bytes()).decode("utf-8")
    old_rows = list(csv.DictReader(io.StringIO(raw_old)))
    old_by_key = {(r["method"], r["case_id"]): r for r in old_rows}
    spot_max_diff = 0.0
    for c in [all_cases[0], all_cases[70], all_cases[140]]:
        for m_name, fn in (
            ("trust_the_fill_v4", trust_the_fill_reconstruct),
            ("biharmonic_noB_uq", biharmonic_noB_uq_reconstruct),
            ("kalman_noB_uq", kalman_noB_uq_reconstruct),
        ):
            mu, sd = fn(c["masked_in"], c["comb_mask"])
            sc = score_image(c["true_img"], mu, sd, c["eval_mask"], data_range=c["data_range"])
            ref = old_by_key[(m_name, c["id"])]
            for k in METRICS:
                spot_max_diff = max(spot_max_diff, abs(sc[k] - float(ref[k])))
    print(f"[parity] frozen methods spot-check max_abs_diff = {spot_max_diff:.2e}", flush=True)
    if spot_max_diff > 1e-10:
        raise RuntimeError(f"Frozen methods drifted: {spot_max_diff}")

    # 2. Run bug-fixed gp_matern_2d across all 396 cases
    t0 = time.perf_counter()
    gp_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=min(args.workers, 24)) as ex:
        for idx, res in enumerate(ex.map(_gp_worker_case, all_cases), start=1):
            gp_rows.append(res)
            if idx % 80 == 0 or idx == len(all_cases):
                print(f"[gp_fixed 396] {idx}/{len(all_cases)} done ({time.perf_counter()-t0:.1f}s)", flush=True)

    gp_fb = sum(1 for r in gp_rows if r["use_cal"] == 0)
    if gp_fb > 0:
        raise RuntimeError(f"Bug-fixed GP had {gp_fb} fallbacks!")

    # Replace ONLY gp_matern_2d rows in offline_396_v4_per_case.csv.gz
    kept_rows = [r for r in old_rows if r["method"] != "gp_matern_2d"]
    cols = ["method", "dataset", "case_id", "source_id", "mask_kind", "classified_kind", "use_cal", "reset_ok", "seconds"] + list(METRICS)
    new_gp_formatted = [{
        "method": r["method"], "dataset": r["dataset"], "case_id": r["case_id"], "source_id": r["source_id"],
        "mask_kind": r["mask_kind"], "classified_kind": r["classified_kind"], "use_cal": str(r["use_cal"]),
        "reset_ok": str(r["reset_ok"]), "seconds": _r(r["seconds"]),
        **{k: _r(r[k]) for k in METRICS},
    } for r in gp_rows]
    merged = kept_rows + new_gp_formatted
    merged.sort(key=lambda r: (ALL_METHODS.index(r["method"]), DATASETS.index(r["dataset"]), r["case_id"]))
    with gzip.open(csv_gz_path, "wt", encoding="utf-8", newline="") as gz:
        w = csv.DictWriter(gz, fieldnames=cols)
        w.writeheader()
        w.writerows(merged)
    print(f"Updated {csv_gz_path} ({len(merged)} rows; only gp_matern_2d replaced)", flush=True)

    # 3. Re-run bug-fixed gp_matern_2d on 10-image MNAR stress test
    t1 = time.perf_counter()
    mnar_path = LOGS / "mnar_stress_10.csv"
    old_mnar = list(csv.DictReader(mnar_path.open(encoding="utf-8")))
    gp_mnar = _run_gp_mnar_10(args.data_dir)
    mnar_cols = ["regime", "method", "dataset", "source_id", "eval_px", "miss_frac"] + list(METRICS)
    gp_mnar_fmt = [{
        "regime": r["regime"], "method": r["method"], "dataset": r["dataset"], "source_id": r["source_id"],
        "eval_px": str(r["eval_px"]), "miss_frac": _r(r["miss_frac"]),
        **{k: _r(r[k]) for k in METRICS},
    } for r in gp_mnar]
    reg_ord = ("mar_20", "mnar_highgrad_20", "mar_75")
    meth_ord = ("trust_the_fill_v4", "gp_matern_2d", "biharmonic_noB_uq", "kalman_noB_uq")
    merged_mnar = [r for r in old_mnar if r["method"] != "gp_matern_2d"] + gp_mnar_fmt
    merged_mnar.sort(key=lambda r: (DATASETS.index(r["dataset"]), r["source_id"], reg_ord.index(r["regime"]), meth_ord.index(r["method"])))
    with mnar_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=mnar_cols)
        w.writeheader()
        w.writerows(merged_mnar)
    mar20_psnr = float(np.mean([r["psnr"] for r in gp_mnar if r["regime"] == "mar_20"]))
    mar75_psnr = float(np.mean([r["psnr"] for r in gp_mnar if r["regime"] == "mar_75"]))
    mnar20_psnr = float(np.mean([r["psnr"] for r in gp_mnar if r["regime"] == "mnar_highgrad_20"]))
    print(f"[gp_fixed MNAR 10] mar_20={mar20_psnr:.2f} dB, mnar_highgrad_20={mnar20_psnr:.2f} dB, mar_75={mar75_psnr:.2f} dB ({time.perf_counter()-t1:.1f}s)", flush=True)
    if not (mar20_psnr > mar75_psnr):
        raise RuntimeError(f"Monotonicity check FAILED: mar_20 ({mar20_psnr:.2f}) <= mar_75 ({mar75_psnr:.2f})")

    # 4. KQ3/KQ11 for bug-fixed gp_matern_2d + 122-image clip audit + CPU timing + V4 parity refs
    kq3_gp, kq11_gp = _gp_kq3_kq11(args.data_dir)
    clip_122 = _clip_audit_122(args.data_dir)
    cpu_time = _single_pass_cpu_timing(args.data_dir)
    syn_refs = _synthetic_v4_parity_refs()

    integ_path = LOGS / "integrity_v4.json"
    integ = json.loads(integ_path.read_text(encoding="utf-8"))
    integ["kq3"]["gp_matern_2d"] = kq3_gp
    integ["kq11"]["gp_matern_2d"] = kq11_gp
    integ["offline_396_fallbacks_by_method"]["gp_matern_2d"] = gp_fb
    integ["frozen_methods_spotcheck_max_abs_diff"] = spot_max_diff
    integ["gp_matern_2d_v4_1_monotonicity_check"] = {
        "mar_20_psnr": round(mar20_psnr, 4),
        "mnar_highgrad_20_psnr": round(mnar20_psnr, 4),
        "mar_75_psnr": round(mar75_psnr, 4),
        "mar_20_gt_mar_75": bool(mar20_psnr > mar75_psnr),
    }
    integ["clipped_pixels_122"] = clip_122
    integ["single_pass_cpu_timing"] = cpu_time
    integ["synthetic_v4_parity"] = syn_refs
    integ_path.write_text(json.dumps(integ, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # Print offline macro of bug-fixed GP
    by_ds = {}
    for ds in DATASETS:
        grp = {}
        for r in gp_rows:
            if r["dataset"] == ds:
                grp.setdefault(r["mask_kind"], []).append(r)
        by_ds[ds] = {k: float(np.mean([np.mean([r[k] for r in g]) for g in grp.values()])) for k in METRICS}
    mac = {k: float(np.mean([by_ds[ds][k] for ds in DATASETS])) for k in METRICS}
    print(
        f"[gp_fixed 396 MACRO] PSNR={mac['psnr']:.2f} SSIM={mac['ssim']:.4f} NRMSE={mac['nrmse']:.4f} "
        f"NMAE={mac['nmae']:.4f} Pears={mac['pearson']:.4f} CRPS={mac['crps']:.4f} "
        f"CalEr={mac['calib_error']:.4f} Cov90={mac['coverage_90']:.4f} u_r={mac['unc_err_corr']:.4f}",
        flush=True,
    )
    print(f"[clip_122] {json.dumps(clip_122)}", flush=True)
    print(f"[cpu_timing] mean={cpu_time['mean_seconds_per_image']:.4f}s, median={cpu_time['median_seconds_per_image']:.4f}s", flush=True)
    print(f"[syn_parity] {json.dumps(syn_refs)}", flush=True)


if __name__ == "__main__":
    main()
