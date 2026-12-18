#!/usr/bin/env python3
"""
Offline 396-case sweep + 10-image MNAR stress test + KQ3/KQ11 integrity harness for v4 blocker fixes.

ZERO network / scoring-server calls (blocks `gradio_client` and `socket.connect` on import).
Evaluates all 6 methods across all 396 self-masked cases (`local_val.build_val_cases`):
  1. `trust_the_fill_v4`     (shipped Tier-1 v4: NLF + directional SPM anisotropy + fixed mask classifier)
  2. `pnp_drunet_v4`         (shipped Tier-2 calling Tier-1 v4 + frozen DRUNet)
  3. `biharmonic_pnp_drunet` (standalone external pretrained-neural baseline: biharmonic + frozen DRUNet, 0 Tier-1)
  4. `gp_matern_2d`          (standalone external 2D anisotropic Matern-3/2 GP / Kriging + pure-noB UQ)
  5. `biharmonic_noB_uq`     (pure-noB equal-footing biharmonic)
  6. `kalman_noB_uq`         (pure-noB equal-footing Kalman-RTS p00=25)

Also runs:
  - 10-image reproducible MNAR stress test (2 clean images per modality x {mar_20, mnar_highgrad_20, mar_75})
  - KQ3 masked-pixel poisoning (0.0 vs NaN vs 1e9) and reverse-order invariance across 10 real images (4 methods)
  - KQ11 fail-loud ValueError check on NaN inside observed pixels (~mask) across all 4 methods
  - Real-122 mask classifier accuracy + 0/122 fallback check and 0/396 offline fallback check.

Writes raw per-sample CSVs and integrity JSON to `v4_blocker_fixes/logs/` (full `repr` float precision).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import socket
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

# Block any accidental network / HF Space call in offline harness
sys.modules["gradio_client"] = None  # type: ignore[assignment]


def _no_network(*_a: Any, **_k: Any) -> None:
    raise RuntimeError("Network access attempted inside run_offline_v4.py (forbidden).")


socket.socket.connect = _no_network  # type: ignore[method-assign]
socket.socket.connect_ex = _no_network  # type: ignore[method-assign]
socket.create_connection = _no_network  # type: ignore[assignment]

import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
SPIKE_DIR = HERE.parent
for _p in (str(SPIKE_DIR), str(SPIKE_DIR / "drunet_fwsp"), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from backbone import classify_mask_geometry, normalize_observed  # noqa: E402
from baselines_v4 import (  # noqa: E402
    biharmonic_noB_uq_reconstruct,
    biharmonic_pnp_drunet_reconstruct,
    gp_matern_2d_reconstruct,
    kalman_noB_uq_reconstruct,
)
from drunet_model import load_pretrained_drunet, state_dict_sha256  # noqa: E402
from local_val import DATASETS, MASK_KINDS, build_val_cases  # noqa: E402
from method import (  # noqa: E402
    _build_mask_matched_holdout,
    _deterministic_seed,
    _obs_grad_1st,
    trust_the_fill_reconstruct,
)
from method_drunet_fwsp import reconstruct_stage2_variants  # noqa: E402
from metrics import METRICS, score_image  # noqa: E402
from stage1_bridge import run_stage1_bundle  # noqa: E402

LOGS = HERE / "logs"
CPU_METHODS = ("trust_the_fill_v4", "gp_matern_2d", "biharmonic_noB_uq", "kalman_noB_uq")
GPU_METHODS = ("pnp_drunet_v4", "biharmonic_pnp_drunet")
ALL_METHODS = ("trust_the_fill_v4", "pnp_drunet_v4", "biharmonic_pnp_drunet", "gp_matern_2d", "biharmonic_noB_uq", "kalman_noB_uq")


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


def _cpu_worker_case(case: dict[str, Any]) -> list[dict[str, Any]]:
    """Run all 4 CPU methods on one 396-suite case."""
    m = case["comb_mask"]
    img = case["masked_in"]
    y = case["true_img"]
    em = case["eval_mask"]
    dr = case["data_range"]
    out_rows: list[dict[str, Any]] = []

    # Check Stage-1 v4 + exact fallback status
    t0 = time.perf_counter()
    b = run_stage1_bundle(img, m)
    dt_t1 = time.perf_counter() - t0
    sc_t1 = score_image(y, b["mu_s1"], b["sd_s1"], em, data_range=dr)
    out_rows.append({
        "method": "trust_the_fill_v4",
        "dataset": case["dataset"],
        "case_id": case["id"],
        "source_id": case["source_id"],
        "mask_kind": case["mask_kind"],
        "classified_kind": b["mask_kind"],
        "use_cal": int(b["use_cal"]),
        "reset_ok": 1,
        "seconds": dt_t1,
        **sc_t1,
    })

    for m_name, fn in (
        ("gp_matern_2d", gp_matern_2d_reconstruct),
        ("biharmonic_noB_uq", biharmonic_noB_uq_reconstruct),
        ("kalman_noB_uq", kalman_noB_uq_reconstruct),
    ):
        t0 = time.perf_counter()
        mu, sd, meta = fn(img, m, return_meta=True)
        dt = time.perf_counter() - t0
        if not (np.isfinite(mu).all() and np.isfinite(sd).all() and (sd >= 0).all()):
            raise RuntimeError(f"Non-finite output for {m_name} on {case['id']}")
        sc = score_image(y, mu, sd, em, data_range=dr)
        out_rows.append({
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
        })
    return out_rows


def _run_gpu_case_batch(cases: list[dict[str, Any]], device: str) -> list[dict[str, Any]]:
    """Run both pretrained DRUNet methods (`pnp_drunet_v4`, `biharmonic_pnp_drunet`) on GPU/MPS/CPU."""
    model, frozen_sha, _ = load_pretrained_drunet(device=device)
    rows: list[dict[str, Any]] = []
    t_all = time.perf_counter()
    for idx, case in enumerate(cases, start=1):
        m = case["comb_mask"]
        img = case["masked_in"]
        y = case["true_img"]
        em = case["eval_mask"]
        dr = case["data_range"]

        # 1. pnp_drunet_v4 (Tier-1 v4 + frozen DRUNet)
        t0 = time.perf_counter()
        b = run_stage1_bundle(img, m)
        out_s2 = reconstruct_stage2_variants(
            img, m, model, frozen_sha, stage1_bundle=b, fwsp_steps=0, verify_reset_sha=True
        )
        dt_pnp = time.perf_counter() - t0
        mu_pnp, sd_pnp = out_s2["pnp_drunet"]
        if not (np.isfinite(mu_pnp).all() and np.isfinite(sd_pnp).all() and (sd_pnp >= 0).all()):
            raise RuntimeError(f"Non-finite output for pnp_drunet_v4 on {case['id']}")
        sc_pnp = score_image(y, mu_pnp, sd_pnp, em, data_range=dr)
        rows.append({
            "method": "pnp_drunet_v4",
            "dataset": case["dataset"],
            "case_id": case["id"],
            "source_id": case["source_id"],
            "mask_kind": case["mask_kind"],
            "classified_kind": b["mask_kind"],
            "use_cal": int(b["use_cal"]),
            "reset_ok": int(out_s2["meta"]["reset_ok"]),
            "seconds": dt_pnp,
            **sc_pnp,
        })

        # 2. biharmonic_pnp_drunet (standalone Biharmonic + same frozen DRUNet, 0 Tier-1)
        t0 = time.perf_counter()
        mu_bp, sd_bp, meta_bp = biharmonic_pnp_drunet_reconstruct(
            img, m, model, frozen_sha, verify_reset_sha=True, return_meta=True
        )
        dt_bp = time.perf_counter() - t0
        if not (np.isfinite(mu_bp).all() and np.isfinite(sd_bp).all() and (sd_bp >= 0).all()):
            raise RuntimeError(f"Non-finite output for biharmonic_pnp_drunet on {case['id']}")
        sc_bp = score_image(y, mu_bp, sd_bp, em, data_range=dr)
        rows.append({
            "method": "biharmonic_pnp_drunet",
            "dataset": case["dataset"],
            "case_id": case["id"],
            "source_id": case["source_id"],
            "mask_kind": case["mask_kind"],
            "classified_kind": meta_bp["mask_kind"],
            "use_cal": int(meta_bp["use_cal"]),
            "reset_ok": int(meta_bp["reset_ok"]),
            "seconds": dt_bp,
            **sc_bp,
        })

        if idx % 40 == 0 or idx == len(cases):
            print(f"[gpu] {idx}/{len(cases)} cases done ({time.perf_counter()-t_all:.1f}s)", flush=True)
    return rows


def run_mnar_stress_10(data_dir: str) -> list[dict[str, Any]]:
    """Reproducible 10-image MNAR stress test (2 clean images/modality x {mar_20, mnar_highgrad_20, mar_75})."""
    rows: list[dict[str, Any]] = []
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

            # Regime 1: MAR 20% random control
            rng20 = np.random.default_rng(_seed(f"mnar10:{sid}:mar_20"))
            sel_mar20 = rng20.choice(n_obs, size=n_20, replace=False)
            em_mar20 = np.zeros_like(orig_mask)
            em_mar20[obs_y[sel_mar20], obs_x[sel_mar20]] = True

            # Regime 2: MNAR 20% highest observed gradient magnitude (edges / domain walls / particles)
            g_vals = g1[obs_y, obs_x]
            top_idx = np.argsort(g_vals, kind="stable")[-n_20:]
            em_mnar20 = np.zeros_like(orig_mask)
            em_mnar20[obs_y[top_idx], obs_x[top_idx]] = True

            # Regime 3: MAR 75% high missingness stress
            rng75 = np.random.default_rng(_seed(f"mnar10:{sid}:mar_75"))
            sel_mar75 = rng75.choice(n_obs, size=n_75, replace=False)
            em_mar75 = np.zeros_like(orig_mask)
            em_mar75[obs_y[sel_mar75], obs_x[sel_mar75]] = True

            for regime, em in (
                ("mar_20", em_mar20),
                ("mnar_highgrad_20", em_mnar20),
                ("mar_75", em_mar75),
            ):
                comb = orig_mask | em
                masked_in = np.where(comb, np.nan, orig_img)
                for m_name, fn in (
                    ("trust_the_fill_v4", trust_the_fill_reconstruct),
                    ("gp_matern_2d", gp_matern_2d_reconstruct),
                    ("biharmonic_noB_uq", biharmonic_noB_uq_reconstruct),
                    ("kalman_noB_uq", kalman_noB_uq_reconstruct),
                ):
                    mu, sd = fn(masked_in, comb)
                    sc = score_image(orig_img, mu, sd, em, data_range=dr)
                    rows.append({
                        "regime": regime,
                        "method": m_name,
                        "dataset": ds,
                        "source_id": sid,
                        "eval_px": int(em.sum()),
                        "miss_frac": float(comb.mean()),
                        **sc,
                    })
    return rows


def run_integrity_checks(data_dir: str, device: str) -> dict[str, Any]:
    """Verify real-122 routing/0-fallbacks, KQ3 poisoning/order invariance, and KQ11 fail-loud."""
    model, frozen_sha, _ = load_pretrained_drunet(device=device)

    # 1. Real 122 mask classifier + fallback check
    real_exact = 0
    real_fallbacks = 0
    test10: list[tuple[str, str, np.ndarray, np.ndarray]] = []
    for ds in DATASETS:
        data, man = _load_raw_dataset(ds, data_dir)
        sids = sorted(data.keys())
        for i, sid in enumerate(sids):
            img = data[sid]["masked"].astype(np.float64)
            m = data[sid]["mask"].astype(bool)
            k = classify_mask_geometry(m)
            if k == man[sid]["mask_kind"]:
                real_exact += 1
            x_n, _, _ = normalize_observed(img, m)
            cal = _build_mask_matched_holdout(m, k, _deterministic_seed(m, x_n))
            if int(cal.sum()) < 40:
                real_fallbacks += 1
            if i < 2:
                test10.append((ds, sid, img, m))

    def _run_one(m_name: str, img_in: np.ndarray, m_in: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if m_name == "trust_the_fill_v4":
            return trust_the_fill_reconstruct(img_in, m_in)
        if m_name == "pnp_drunet_v4":
            out = reconstruct_stage2_variants(img_in, m_in, model, frozen_sha, fwsp_steps=0, verify_reset_sha=True)
            return out["pnp_drunet"]
        if m_name == "biharmonic_pnp_drunet":
            return biharmonic_pnp_drunet_reconstruct(img_in, m_in, model, frozen_sha, verify_reset_sha=True)
        if m_name == "gp_matern_2d":
            return gp_matern_2d_reconstruct(img_in, m_in)
        raise ValueError(m_name)

    kq3: dict[str, Any] = {}
    kq11: dict[str, Any] = {}
    for m_name in ("trust_the_fill_v4", "pnp_drunet_v4", "biharmonic_pnp_drunet", "gp_matern_2d"):
        max_nan_mu = 0.0
        max_nan_sd = 0.0
        max_1e9_mu = 0.0
        max_1e9_sd = 0.0
        fwd_outs: list[tuple[np.ndarray, np.ndarray]] = []
        nonfinite = 0
        for _ds, _sid, img, m in test10:
            mu0, sd0 = _run_one(m_name, np.where(m, 0.0, img), m)
            muN, sdN = _run_one(m_name, np.where(m, np.nan, img), m)
            muB, sdB = _run_one(m_name, np.where(m, 1e9, img), m)
            for arr in (mu0, sd0, muN, sdN, muB, sdB):
                if not np.isfinite(arr).all():
                    nonfinite += 1
            max_nan_mu = max(max_nan_mu, float(np.max(np.abs(mu0.astype(np.float64) - muN.astype(np.float64)))))
            max_nan_sd = max(max_nan_sd, float(np.max(np.abs(sd0.astype(np.float64) - sdN.astype(np.float64)))))
            max_1e9_mu = max(max_1e9_mu, float(np.max(np.abs(mu0.astype(np.float64) - muB.astype(np.float64)))))
            max_1e9_sd = max(max_1e9_sd, float(np.max(np.abs(sd0.astype(np.float64) - sdB.astype(np.float64)))))
            fwd_outs.append((muN, sdN))

        max_rev_mu = 0.0
        max_rev_sd = 0.0
        for rev_i, (_ds, _sid, img, m) in enumerate(reversed(test10)):
            orig_i = len(test10) - 1 - rev_i
            muR, sdR = _run_one(m_name, np.where(m, np.nan, img), m)
            muF, sdF = fwd_outs[orig_i]
            max_rev_mu = max(max_rev_mu, float(np.max(np.abs(muR.astype(np.float64) - muF.astype(np.float64)))))
            max_rev_sd = max(max_rev_sd, float(np.max(np.abs(sdR.astype(np.float64) - sdF.astype(np.float64)))))

        kq3[m_name] = {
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

        # KQ11: Inject NaN into observed pixel (~m) -> MUST raise ValueError loudly!
        _ds0, _sid0, img0, m0 = test10[0]
        bad = np.where(m0, np.nan, img0).copy()
        oy, ox = np.nonzero(~m0)
        bad[oy[0], ox[0]] = np.nan
        raised_valerr = False
        err_msg = ""
        try:
            _run_one(m_name, bad, m0)
        except ValueError as exc:
            raised_valerr = True
            err_msg = str(exc)
        kq11[m_name] = {"raised_value_error": raised_valerr, "message": err_msg}
        if not raised_valerr:
            raise RuntimeError(f"KQ11 FAILED for {m_name}: NaN in observed pixel did not raise ValueError!")

    # Also verify KQ3 exactness for every method
    for m_name, res in kq3.items():
        if not res["pass"]:
            raise RuntimeError(f"KQ3 FAILED for {m_name}: {res}")

    return {
        "real_122_mask_exact": real_exact,
        "real_122_fallbacks": real_fallbacks,
        "frozen_drunet_sha256": frozen_sha,
        "post_check_drunet_sha256": state_dict_sha256(model),
        "kq3": kq3,
        "kq11": kq11,
        "server_calls": 0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run 396-case v4 offline sweep + MNAR + KQ3/KQ11 (0 server calls).")
    ap.add_argument("--data-dir", default="data/raw/1.27")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    if args.device == "auto":
        dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        dev = args.device
    print(f"=== Offline v4 Sweep (device={dev}, cpu_workers={args.workers}, 0 server calls) ===", flush=True)
    LOGS.mkdir(parents=True, exist_ok=True)

    # 1. Build all 396 fixed cases
    all_cases: list[dict[str, Any]] = []
    for ds in DATASETS:
        all_cases.extend(build_val_cases(ds, data_dir=args.data_dir))
    assert len(all_cases) == 396, f"Expected 396 cases, got {len(all_cases)}"

    # 2. Run 4 CPU methods in parallel
    t0 = time.perf_counter()
    cpu_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=min(args.workers, 24)) as ex:
        for idx, res in enumerate(ex.map(_cpu_worker_case, all_cases), start=1):
            cpu_rows.extend(res)
            if idx % 60 == 0 or idx == len(all_cases):
                print(f"[cpu] {idx}/{len(all_cases)} cases done ({time.perf_counter()-t0:.1f}s)", flush=True)

    # 3. Run 2 GPU DRUNet methods sequentially on GPU
    gpu_rows = _run_gpu_case_batch(all_cases, device=dev)

    all_rows = cpu_rows + gpu_rows
    all_rows.sort(key=lambda r: (ALL_METHODS.index(r["method"]), DATASETS.index(r["dataset"]), r["case_id"]))

    # Verify 0/396 unfitted fallbacks on every method!
    fb_by_method = {m: sum(1 for r in all_rows if r["method"] == m and r["use_cal"] == 0) for m in ALL_METHODS}
    print("Offline 396 fallbacks by method:", fb_by_method, flush=True)
    if any(v > 0 for v in fb_by_method.values()):
        raise RuntimeError(f"Unfitted fallbacks detected in offline 396 suite: {fb_by_method}")

    # Write compressed raw per-case CSV (full repr float precision)
    cols = ["method", "dataset", "case_id", "source_id", "mask_kind", "classified_kind", "use_cal", "reset_ok", "seconds"] + list(METRICS)
    csv_gz_path = LOGS / "offline_396_v4_per_case.csv.gz"
    with gzip.open(csv_gz_path, "wt", encoding="utf-8", newline="") as gz:
        w = csv.writer(gz)
        w.writerow(cols)
        for r in all_rows:
            w.writerow([
                r["method"], r["dataset"], r["case_id"], r["source_id"], r["mask_kind"],
                r["classified_kind"], r["use_cal"], r["reset_ok"], _r(r["seconds"]),
                *[_r(r[k]) for k in METRICS],
            ])
    print(f"Wrote {len(all_rows)} rows -> {csv_gz_path}", flush=True)

    # 4. Run 10-image MNAR stress test
    t_mnar = time.perf_counter()
    mnar_rows = run_mnar_stress_10(args.data_dir)
    mnar_cols = ["regime", "method", "dataset", "source_id", "eval_px", "miss_frac"] + list(METRICS)
    mnar_path = LOGS / "mnar_stress_10.csv"
    with mnar_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(mnar_cols)
        for r in mnar_rows:
            w.writerow([
                r["regime"], r["method"], r["dataset"], r["source_id"], r["eval_px"], _r(r["miss_frac"]),
                *[_r(r[k]) for k in METRICS],
            ])
    print(f"Wrote {len(mnar_rows)} MNAR rows -> {mnar_path} ({time.perf_counter()-t_mnar:.1f}s)", flush=True)

    # 5. Run KQ3 / KQ11 / real-122 integrity audit
    t_int = time.perf_counter()
    integ = run_integrity_checks(args.data_dir, device=dev)
    integ["offline_396_fallbacks_by_method"] = fb_by_method
    integ["offline_396_total_rows"] = len(all_rows)
    integ["mnar_10_total_rows"] = len(mnar_rows)
    integ_path = LOGS / "integrity_v4.json"
    integ_path.write_text(json.dumps(integ, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote integrity audit -> {integ_path} ({time.perf_counter()-t_int:.1f}s)", flush=True)

    # Print quick macro summary
    print("\n=== OFFLINE 396 MACRO SUMMARY (5 modalities x 6 mask kinds) ===")
    for m_name in ALL_METHODS:
        m_rows = [r for r in all_rows if r["method"] == m_name]
        by_ds = {}
        for ds in DATASETS:
            grp = {}
            for r in m_rows:
                if r["dataset"] == ds:
                    grp.setdefault(r["mask_kind"], []).append(r)
            by_ds[ds] = {k: float(np.mean([np.mean([r[k] for r in g]) for g in grp.values()])) for k in METRICS}
        mac = {k: float(np.mean([by_ds[ds][k] for ds in DATASETS])) for k in METRICS}
        print(
            f"{m_name:<22} PSNR={mac['psnr']:5.2f} SSIM={mac['ssim']:.4f} NRMSE={mac['nrmse']:.4f} "
            f"NMAE={mac['nmae']:.4f} Pears={mac['pearson']:.4f} CRPS={mac['crps']:.4f} "
            f"CalEr={mac['calib_error']:.4f} Cov90={mac['coverage_90']:.4f} u_r={mac['unc_err_corr']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
