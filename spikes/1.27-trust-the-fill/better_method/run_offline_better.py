#!/usr/bin/env python3
"""Offline 396-case run for the 1.27 better-method study (0 server calls).

Arms (all on the same 396 `local_val.build_val_cases` cases, same scorer, same process):
  baselines : trust_the_fill_v4, pnp_drunet_v4, gp_matern_2d_mlfit, kalman_noB_uq,
              biharmonic_pnp_drunet_eqcut
  cand. 1   : stack_gp                 (Tier 1 v4 + GP-mlfit blend member + 2 GP sigma features)
  cand. 2   : stack_gp_pnp_drunet      (Tier 2 v4 pipeline started from stack_gp)
  control 2 : gp_mlfit_pnp_drunet      (same DRUNet steps started from GP-mlfit; zero Tier-1 code)
  cand. 3   : tier1_depthcal, gp_mlfit_depthcal (depth-matched holdout + 2-bin sigma scale)

Writes one raw row per (arm, case) to `<out-dir>/offline_396_better_per_case.csv.gz`
(full `repr` precision) and the run record to `<out-dir>/run_record.json`.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import platform
import socket
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

sys.modules["gradio_client"] = None  # type: ignore[assignment]


def _no_network(*_a: Any, **_k: Any) -> None:
    raise RuntimeError("Network access attempted inside run_offline_better.py (forbidden).")


socket.socket.connect = _no_network  # type: ignore[method-assign]
socket.socket.connect_ex = _no_network  # type: ignore[method-assign]
socket.create_connection = _no_network  # type: ignore[assignment]

import numpy as np  # noqa: E402
from scipy.ndimage import distance_transform_edt  # noqa: E402

HERE = Path(__file__).resolve().parent
SPIKE_DIR = HERE.parent
for _p in (str(SPIKE_DIR), str(SPIKE_DIR / "drunet_fwsp"), str(SPIKE_DIR / "v4_blocker_fixes"), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from local_val import DATASETS, build_val_cases  # noqa: E402
from metrics import METRICS, score_image  # noqa: E402

ARMS = (
    "trust_the_fill_v4", "pnp_drunet_v4", "gp_matern_2d_mlfit", "kalman_noB_uq", "biharmonic_pnp_drunet_eqcut",
    "stack_gp", "stack_gp_pnp_drunet", "gp_mlfit_pnp_drunet", "tier1_depthcal", "gp_mlfit_depthcal",
)
COLS = ["arm", "dataset", "case_id", "source_id", "mask_kind", "classified_kind", "seconds"] + list(METRICS) + [
    "n_edge", "n_interior", "cov90_edge", "cov90_interior", "meta_json",
]

_CASES: list[dict[str, Any]] = []
_MODEL: Any = None
_SHA: str = ""


def build_all_cases(data_dir: str) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for ds in DATASETS:
        cases.extend(build_val_cases(ds, data_dir=data_dir))
    if len(cases) != 396:
        raise RuntimeError(f"Expected 396 offline cases, got {len(cases)}")
    return cases


def offline_set_sha256(cases: list[dict[str, Any]]) -> str:
    """Hash of the frozen offline set: ids, input masks, eval masks, truth images, data ranges."""
    h = hashlib.sha256()
    for c in cases:
        h.update(c["id"].encode("utf-8"))
        h.update(np.packbits(c["comb_mask"]).tobytes())
        h.update(np.packbits(c["eval_mask"]).tobytes())
        h.update(np.ascontiguousarray(c["true_img"], dtype=np.float64).tobytes())
        h.update(repr(float(c["data_range"])).encode("utf-8"))
    return h.hexdigest()


def _init_worker(data_dir: str, device: str) -> None:
    global _CASES, _MODEL, _SHA
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    import torch

    torch.set_num_threads(1)
    from drunet_model import load_pretrained_drunet

    _CASES = build_all_cases(data_dir)
    _MODEL, _SHA, _ = load_pretrained_drunet(device=device)


def _edge_interior(case: dict[str, Any], mu: np.ndarray, sd: np.ndarray) -> dict[str, Any]:
    """Same definition as `run_v4_2_audit._worker_edge_interior` (edge: <= 2 px from observed)."""
    em = case["eval_mask"]
    edt = distance_transform_edt(case["comb_mask"])
    out: dict[str, Any] = {}
    for name, sub in (("edge", em & (edt <= 2.0)), ("interior", em & (edt > 2.0))):
        out[f"n_{name}"] = int(sub.sum())
        if sub.any():
            s_eff = np.maximum(sd[sub], 1e-6 * max(float(case["data_range"]), 1e-12))
            out[f"cov90_{name}"] = float(np.mean(np.abs(case["true_img"][sub] - mu[sub]) <= 1.645 * s_eff))
        else:
            out[f"cov90_{name}"] = float("nan")
    return out


def _row(arm: str, case: dict[str, Any], mu: np.ndarray, sd: np.ndarray, seconds: float, meta: dict[str, Any]) -> dict[str, Any]:
    mu = np.asarray(mu, dtype=np.float64)
    sd = np.asarray(sd, dtype=np.float64)
    if not (np.isfinite(mu).all() and np.isfinite(sd).all() and (sd >= 0).all()):
        raise RuntimeError(f"Non-finite or negative output for {arm} on {case['id']}")
    sc = score_image(case["true_img"], mu, sd, case["eval_mask"], data_range=case["data_range"])
    return {
        "arm": arm, "dataset": case["dataset"], "case_id": case["id"], "source_id": case["source_id"],
        "mask_kind": case["mask_kind"], "classified_kind": meta.get("mask_kind", ""), "seconds": seconds,
        **sc, **_edge_interior(case, mu, sd), "meta_json": json.dumps(meta, sort_keys=True, default=float),
    }


def run_case(idx: int, arms: tuple[str, ...]) -> list[dict[str, Any]]:
    from baselines_v4 import (
        biharmonic_pnp_drunet_eqcut_reconstruct,
        gp_matern_2d_mlfit_reconstruct,
        gp_mlfit_pnp_drunet_reconstruct,
        kalman_noB_uq_reconstruct,
    )
    from depth_cal import gp_mlfit_depthcal_reconstruct, tier1_depthcal_reconstruct
    from method_drunet_fwsp import reconstruct_stage2_variants
    from stage1_bridge import run_stage1_bundle

    case = _CASES[idx]
    img, m = case["masked_in"], case["comb_mask"]
    rows: list[dict[str, Any]] = []
    bundles: dict[str, tuple[dict[str, Any], float]] = {}

    def bundle(stack: bool) -> tuple[dict[str, Any], float]:
        key = "stack" if stack else "tier1"
        if key not in bundles:
            t0 = time.perf_counter()
            b = run_stage1_bundle(img, m, stack_gp=stack)
            bundles[key] = (b, time.perf_counter() - t0)
        return bundles[key]

    for arm in arms:
        if arm in ("trust_the_fill_v4", "stack_gp"):
            b, dt = bundle(arm == "stack_gp")
            meta = {"mask_kind": b["mask_kind"], "use_cal": int(b["use_cal"]), "cand_names": b["cand_names"], "weights": b["weights"]}
            rows.append(_row(arm, case, b["mu_s1"], b["sd_s1"], dt, meta))
        elif arm in ("pnp_drunet_v4", "stack_gp_pnp_drunet"):
            b, dt_b = bundle(arm == "stack_gp_pnp_drunet")
            t0 = time.perf_counter()
            out = reconstruct_stage2_variants(img, m, _MODEL, _SHA, stage1_bundle=b, fwsp_steps=0, verify_reset_sha=True)
            dt = dt_b + time.perf_counter() - t0
            mu, sd = out["pnp_drunet"]
            meta = {"mask_kind": b["mask_kind"], "use_cal": int(b["use_cal"]), "w_pnp": out["meta"]["w_pnp"],
                    "reset_ok": int(out["meta"]["reset_ok"]), "used_fallback_cal": int(out["meta"]["used_fallback_cal"])}
            rows.append(_row(arm, case, mu, sd, dt, meta))
        else:
            t0 = time.perf_counter()
            if arm == "gp_matern_2d_mlfit":
                mu, sd, meta = gp_matern_2d_mlfit_reconstruct(img, m, return_meta=True)
            elif arm == "kalman_noB_uq":
                mu, sd, meta = kalman_noB_uq_reconstruct(img, m, return_meta=True)
            elif arm == "biharmonic_pnp_drunet_eqcut":
                mu, sd, meta = biharmonic_pnp_drunet_eqcut_reconstruct(img, m, _MODEL, _SHA, verify_reset_sha=True, return_meta=True)
            elif arm == "gp_mlfit_pnp_drunet":
                mu, sd, meta = gp_mlfit_pnp_drunet_reconstruct(img, m, _MODEL, _SHA, verify_reset_sha=True, return_meta=True)
            elif arm == "tier1_depthcal":
                mu, sd, meta = tier1_depthcal_reconstruct(img, m)
            elif arm == "gp_mlfit_depthcal":
                mu, sd, meta = gp_mlfit_depthcal_reconstruct(img, m)
            else:
                raise ValueError(f"Unknown arm: {arm}")
            rows.append(_row(arm, case, mu, sd, time.perf_counter() - t0, meta))
    return rows


def _run_case_star(args: tuple[int, tuple[str, ...]]) -> list[dict[str, Any]]:
    return run_case(*args)


def main() -> None:
    ap = argparse.ArgumentParser(description="1.27 better-method offline 396-case run (0 server calls).")
    ap.add_argument("--data-dir", default="data/raw/1.27")
    ap.add_argument("--out-dir", default=str(HERE / "logs"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--case-indices", default="", help="Comma list of case indices (smoke test only).")
    ap.add_argument("--print-hash", action="store_true", help="Print the offline-set hash and exit.")
    args = ap.parse_args()

    cases = build_all_cases(args.data_dir)
    set_hash = offline_set_sha256(cases)
    n_sources = len({c["source_id"] for c in cases})
    print(f"offline_set: {len(cases)} cases, {n_sources} source images, sha256={set_hash}", flush=True)
    if args.print_hash:
        return

    arms = tuple(a for a in args.arms.split(",") if a)
    for a in arms:
        if a not in ARMS:
            raise ValueError(f"Unknown arm {a}")
    idxs = [int(i) for i in args.case_indices.split(",") if i] if args.case_indices else list(range(len(cases)))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    import multiprocessing as mp

    t_start = time.time()
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx, initializer=_init_worker,
                             initargs=(args.data_dir, args.device)) as ex:
        for n_done, res in enumerate(ex.map(_run_case_star, [(i, arms) for i in idxs]), start=1):
            rows.extend(res)
            if n_done % 20 == 0 or n_done == len(idxs):
                print(f"[run] {n_done}/{len(idxs)} cases done ({time.perf_counter() - t0:.1f}s)", flush=True)
    wall = time.perf_counter() - t0

    rows.sort(key=lambda r: (ARMS.index(r["arm"]), DATASETS.index(r["dataset"]), r["case_id"]))
    csv_path = out_dir / "offline_396_better_per_case.csv.gz"
    with gzip.open(csv_path, "wt", encoding="utf-8", newline="") as gz:
        w = csv.writer(gz)
        w.writerow(COLS)
        for r in rows:
            w.writerow([repr(float(r[c])) if isinstance(r[c], float) else r[c] for c in COLS])
    print(f"Wrote {len(rows)} rows -> {csv_path.name} (wall {wall:.1f}s)", flush=True)

    import scipy
    import torch

    record = {
        "command": " ".join(["python3"] + sys.argv),
        "host": "remote GPU host",
        "python": platform.python_version(),
        "numpy": np.__version__, "scipy": scipy.__version__, "torch": torch.__version__,
        "device": args.device, "workers": args.workers, "arms": list(arms), "n_cases": len(idxs),
        "offline_set_sha256": set_hash, "n_sources": n_sources,
        "start_unix": t_start, "wall_seconds": wall, "rows": len(rows), "server_calls": 0,
        "per_case_csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
    }
    (out_dir / "run_record.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(record, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
