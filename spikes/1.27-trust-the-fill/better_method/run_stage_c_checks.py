#!/usr/bin/env python3
"""Stage C offline confirming checks (0 server calls, network hard-blocked):

  1. --phase nlf-zero : Forces `nlf` feature to 0.0 on `afm_height`, `topography`, and `kpfm`
                        (Claude F7 / Gemini E-5 confirming check; never modifies blind-scored
                        solver code) for both `trust_the_fill_v4` and `stack_gp_pnp_drunet`,
                        writing `logs/offline_stage_c_nlf_zero_per_case.csv.gz`.
  2. --phase fallbacks: Counts every quiet-fallback trigger per image across all 122 blind
                        images and all 396 offline cases (`backbone.py` std_zero/iqr_zero/zero_var,
                        `method.py:307` slsqp_fail, `method.py:475-481` dir_noise_fallback,
                        `baselines_v4.py:480-481` gp_chol_fail), writing raw CSVs.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import os
import socket
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

sys.modules["gradio_client"] = None  # type: ignore[assignment]


def _no_net(*_a: Any, **_k: Any) -> None:
    raise RuntimeError("Network access attempted inside run_stage_c_checks.py (forbidden).")


socket.socket.connect = _no_net  # type: ignore[method-assign]
socket.socket.connect_ex = _no_net  # type: ignore[method-assign]
socket.create_connection = _no_net  # type: ignore[assignment]

HERE = Path(__file__).resolve().parent
SPIKE_DIR = HERE.parent
LOGS = HERE / "logs"
NLF_TARGET_DS = ("afm_height", "topography", "kpfm")
DATASETS = ("afm_height", "pfm_amplitude", "topography", "kpfm", "stem")
FROZEN_STATE_SHA256 = "ebafe4afd74c74bdea135380fa1ee6a5e5f24f6260f9dbd4feddb067498ec156"

_CASES: list[dict[str, Any]] = []
_MODEL: Any = None
_SHA: str = ""
_DATA_CACHE: dict[str, tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, Any]]]] = {}


def _add_paths() -> None:
    for p in (str(SPIKE_DIR), str(SPIKE_DIR / "drunet_fwsp"), str(SPIKE_DIR / "v4_blocker_fixes"), str(HERE)):
        if p not in sys.path:
            sys.path.insert(0, p)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _init_nlf_worker(data_dir: str, device: str) -> None:
    global _CASES, _MODEL, _SHA
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[v] = "1"
    _add_paths()
    import torch
    torch.set_num_threads(1)
    import method
    from drunet_model import load_pretrained_drunet
    from run_offline_better import build_all_cases

    # Force nlf contribution to 0.0 inside this offline confirming check only
    method.nlf_sigma = lambda p, vals: np.zeros_like(np.asarray(vals, dtype=np.float64))  # type: ignore[assignment]

    _MODEL, _SHA, _ = load_pretrained_drunet(device=device)
    if _SHA != FROZEN_STATE_SHA256:
        raise RuntimeError(f"Loaded DRUNet SHA {_SHA} != {FROZEN_STATE_SHA256}")
    _CASES = [c for c in build_all_cases(data_dir) if c["dataset"] in NLF_TARGET_DS]


def _run_nlf_one(idx: int) -> list[dict[str, Any]]:
    from method_drunet_fwsp import reconstruct_stage2_variants
    from run_offline_better import _row
    from stage1_bridge import run_stage1_bundle

    case = _CASES[idx]
    img, m = case["masked_in"], case["comb_mask"]
    rows: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    b1 = run_stage1_bundle(img, m, stack_gp=False)
    dt1 = time.perf_counter() - t0
    rows.append(_row("trust_the_fill_v4_nlf0", case, b1["mu_s1"], b1["sd_s1"], dt1, {"mask_kind": b1["mask_kind"], "nlf_forced_zero": True}))

    t0 = time.perf_counter()
    bs = run_stage1_bundle(img, m, stack_gp=True)
    out = reconstruct_stage2_variants(img, m, _MODEL, _SHA, stage1_bundle=bs, fwsp_steps=0, verify_reset_sha=True)
    dts = time.perf_counter() - t0
    mu2, sd2 = out["pnp_drunet"]
    rows.append(_row("stack_gp_pnp_drunet_nlf0", case, mu2, sd2, dts, {"mask_kind": bs["mask_kind"], "nlf_forced_zero": True}))
    return rows


def phase_nlf_zero(data_dir: str, out_csv_gz: Path, workers: int, device: str) -> None:
    _add_paths()
    import multiprocessing as mp
    from run_offline_better import COLS, build_all_cases

    target_cases = [c for c in build_all_cases(data_dir) if c["dataset"] in NLF_TARGET_DS]
    print(f"=== Stage C #9 Offline NLF=0 Confirming Check (n={len(target_cases)} cases on {NLF_TARGET_DS}, workers={workers}) ===", flush=True)
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_init_nlf_worker,
                             initargs=(data_dir, device)) as ex:
        for i, chunk in enumerate(ex.map(_run_nlf_one, range(len(target_cases))), start=1):
            rows.extend(chunk)
            if i % 40 == 0 or i == len(target_cases):
                print(f"[nlf0] {i}/{len(target_cases)} cases done ({time.perf_counter() - t0:.1f}s)", flush=True)

    out_csv_gz.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=COLS)
    w.writeheader()
    for r in rows:
        w.writerow({k: (repr(float(r[k])) if isinstance(r[k], float) else r[k]) for k in COLS})
    out_csv_gz.write_bytes(gzip.compress(buf.getvalue().encode("utf-8"), mtime=0))
    print(f"Wrote {out_csv_gz} ({len(rows)} rows, {time.perf_counter() - t0:.1f}s, sha256={_sha256_file(out_csv_gz)})", flush=True)


def _init_fb_worker(data_dir: str) -> None:
    global _CASES, _DATA_CACHE
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[v] = "1"
    _add_paths()
    import scoring_client as ch
    from run_offline_better import build_all_cases

    _CASES = build_all_cases(data_dir)
    _DATA_CACHE = {ds: ch.load_data(ds, data_dir=data_dir) for ds in DATASETS}


def _audit_one_image(img: np.ndarray, m: np.ndarray) -> dict[str, int]:
    """Instrument all 4 quiet-fallback paths during `run_stage1_bundle(..., stack_gp=True)`."""
    import backbone
    import baselines_v4
    import method
    import scipy.linalg
    import scipy.optimize
    from stage1_bridge import run_stage1_bundle

    counts = {
        "norm_std_zero": 0,
        "norm_iqr_zero": 0,
        "norm_zero_var": 0,
        "slsqp_fail_fallback": 0,
        "slsqp_sum_zero": 0,
        "dir_noise_both_none": 0,
        "dir_noise_one_none": 0,
        "gp_chol_fail": 0,
    }

    orig_norm = backbone.normalize_observed
    orig_minimize = method.minimize
    orig_dir_noise = method._axis_noise
    orig_cho = baselines_v4.cho_factor

    def wrap_norm(arr_in: np.ndarray, mask_in: np.ndarray) -> tuple[np.ndarray, float, float]:
        vals = np.asarray(arr_in, dtype=np.float64)[~np.asarray(mask_in, dtype=bool)]
        s = float(np.std(vals))
        if not np.isfinite(s) or s <= 0.0:
            counts["norm_std_zero"] += 1
            q75, q25 = np.percentile(vals, [75.0, 25.0])
            s2 = float((q75 - q25) / 1.3489795)
            if not np.isfinite(s2) or s2 <= 0.0:
                counts["norm_iqr_zero"] += 1
                rng = float(np.max(vals) - np.min(vals))
                if rng <= 0.0:
                    counts["norm_zero_var"] += 1
        return orig_norm(arr_in, mask_in)

    def wrap_minimize(*a: Any, **kw: Any) -> Any:
        res = orig_minimize(*a, **kw)
        if not res.success:
            counts["slsqp_fail_fallback"] += 1
        elif float(np.sum(np.clip(res.x, 0.0, 1.0))) <= 0.0:
            counts["slsqp_sum_zero"] += 1
        return res

    def wrap_dir_noise(x: np.ndarray, obs: np.ndarray, fallback_sig: float) -> tuple[float, float]:
        out = []
        for ax in (1, 0):
            a = x if ax == 1 else x.T
            o = obs if ax == 1 else obs.T
            if a.shape[1] >= 3:
                m3 = o[:, 2:] & o[:, 1:-1] & o[:, :-2]
                if int(m3.sum()) >= 30:
                    out.append(True)
                    continue
            out.append(False)
        if not out[0] and not out[1]:
            counts["dir_noise_both_none"] += 1
        elif not out[0] or not out[1]:
            counts["dir_noise_one_none"] += 1
        return orig_dir_noise(x, obs, fallback_sig)

    def wrap_cho(*a: Any, **kw: Any) -> Any:
        try:
            return orig_cho(*a, **kw)
        except np.linalg.LinAlgError:
            counts["gp_chol_fail"] += 1
            raise

    backbone.normalize_observed = wrap_norm
    method.normalize_observed = wrap_norm
    baselines_v4.normalize_observed = wrap_norm
    method.minimize = wrap_minimize
    method._axis_noise = wrap_dir_noise
    baselines_v4.cho_factor = wrap_cho
    try:
        run_stage1_bundle(img, m, stack_gp=True)
    finally:
        backbone.normalize_observed = orig_norm
        method.normalize_observed = orig_norm
        baselines_v4.normalize_observed = orig_norm
        method.minimize = orig_minimize
        method._axis_noise = orig_dir_noise
        baselines_v4.cho_factor = orig_cho
    return counts


def _fb_blind_one(args: tuple[str, str]) -> dict[str, Any]:
    ds, sid = args
    data, manifest = _DATA_CACHE[ds]
    c = _audit_one_image(data[sid]["masked"], data[sid]["mask"].astype(bool))
    return {"dataset": ds, "id": sid, "mask_kind": manifest[sid]["mask_kind"], **c}


def _fb_offline_one(idx: int) -> dict[str, Any]:
    case = _CASES[idx]
    c = _audit_one_image(case["masked_in"], case["comb_mask"])
    return {"dataset": case["dataset"], "id": case["id"], "mask_kind": case["mask_kind"], **c}


def phase_fallbacks(data_dir: str, out_dir: Path, workers: int) -> None:
    _add_paths()
    import multiprocessing as mp
    import scoring_client as ch
    from run_offline_better import build_all_cases

    blind_tasks = []
    for ds in DATASETS:
        data, _ = ch.load_data(ds, data_dir=data_dir)
        for sid in sorted(data):
            blind_tasks.append((ds, sid))
    n_off = len(build_all_cases(data_dir))
    cols = [
        "dataset", "id", "mask_kind",
        "norm_std_zero", "norm_iqr_zero", "norm_zero_var",
        "slsqp_fail_fallback", "slsqp_sum_zero",
        "dir_noise_both_none", "dir_noise_one_none", "gp_chol_fail",
    ]
    print(f"=== Stage C #8 Quiet-Fallback Audit (122 blind + {n_off} offline, workers={workers}) ===", flush=True)
    t0 = time.perf_counter()
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_init_fb_worker,
                             initargs=(data_dir,)) as ex:
        blind_rows = list(ex.map(_fb_blind_one, blind_tasks))
        print(f"[fallbacks] 122 blind images done ({time.perf_counter() - t0:.1f}s)", flush=True)
        off_rows = list(ex.map(_fb_offline_one, range(n_off)))
        print(f"[fallbacks] {n_off} offline cases done ({time.perf_counter() - t0:.1f}s)", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    bp = out_dir / "fallback_audit_122_blind.csv"
    with open(bp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(blind_rows)

    op = out_dir / "fallback_audit_396_offline.csv.gz"
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=cols)
    w.writeheader()
    w.writerows(off_rows)
    op.write_bytes(gzip.compress(buf.getvalue().encode("utf-8"), mtime=0))

    for label, rows in (("BLIND 122", blind_rows), ("OFFLINE 396", off_rows)):
        totals = {k: sum(int(r[k]) for r in rows) for k in cols[3:]}
        imgs_hit = {k: sum(1 for r in rows if int(r[k]) > 0) for k in cols[3:]}
        print(f"[{label}] totals={totals}", flush=True)
        print(f"[{label}] images_hit={imgs_hit}", flush=True)
    print(f"Wrote {bp.name} and {op.name} ({time.perf_counter() - t0:.1f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=("nlf-zero", "fallbacks", "both"))
    ap.add_argument("--data-dir", default="data/raw/1.27")
    ap.add_argument("--out-dir", default=str(LOGS))
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    if args.phase in ("nlf-zero", "both"):
        phase_nlf_zero(args.data_dir, out_dir / "offline_stage_c_nlf_zero_per_case.csv.gz", args.workers, args.device)
    if args.phase in ("fallbacks", "both"):
        phase_fallbacks(args.data_dir, out_dir, args.workers)


if __name__ == "__main__":
    main()
