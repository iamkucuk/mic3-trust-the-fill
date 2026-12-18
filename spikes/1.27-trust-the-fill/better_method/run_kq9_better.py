#!/usr/bin/env python3
"""
KQ9 noise-scaling diagnostic for `stack_gp_pnp_drunet` vs `gp_mlfit_pnp_drunet` and baselines
(closing Claude R2 F3: x0.5 / x1 / x2 noise-in-truth and team noise-in-input on the 10-image KQ9 set).

Zero network access (`gradio_client` and sockets blocked). Scores with challenge `scoring.py`.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import os
import socket
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

sys.modules["gradio_client"] = None  # type: ignore[assignment]


def _no_network(*_a: Any, **_k: Any) -> None:
    raise RuntimeError("Network access forbidden inside KQ9 diagnostic.")


socket.socket.connect = _no_network  # type: ignore[method-assign]
socket.socket.connect_ex = _no_network  # type: ignore[method-assign]
socket.create_connection = _no_network  # type: ignore[assignment]

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

HERE = Path(__file__).resolve().parent
SPIKE_DIR = HERE.parent
for _p in (str(SPIKE_DIR), str(SPIKE_DIR / "drunet_fwsp"), str(SPIKE_DIR / "v4_blocker_fixes"), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import scoring_client as ch  # noqa: E402
from backbone import estimate_obs_noise_and_corr, normalize_observed  # noqa: E402
from baselines_v4 import (  # noqa: E402
    constant_floor_reconstruct,
    gp_matern_2d_mlfit_reconstruct,
    gp_mlfit_pnp_drunet_reconstruct,
)
from drunet_model import load_pretrained_drunet  # noqa: E402
from local_val import make_synthetic_mask  # noqa: E402
from method import trust_the_fill_reconstruct  # noqa: E402
from method_drunet_fwsp import reconstruct_stage2_variants  # noqa: E402
from metrics import METRICS  # noqa: E402
from stage1_bridge import run_stage1_bundle  # noqa: E402

DATASETS = ("afm_height", "pfm_amplitude", "topography", "kpfm", "stem")
ARMS = ("stack_gp_pnp_drunet", "gp_mlfit_pnp_drunet", "gp_matern_2d_mlfit", "trust_the_fill_v4", "constant_floor")
STRUCT_KINDS = ("blobs", "scan_lines", "lakes", "dropped_pixels", "random_lines", "blobs", "lakes", "scan_lines", "random_lines", "blobs")
EXPECTED_SCORING_SHA256 = "2bee22fc14e705e2ca66b0d639fd414814cb3f605b985a8837e5e0f4c4b2076f"

_MODEL: Any = None
_SHA: str = ""
_ORG: Any = None


def _seed(tag: str) -> int:
    return int(hashlib.sha256(tag.encode("utf-8")).hexdigest()[:8], 16)


def _load_org(path: str) -> Any:
    p = Path(path)
    got = hashlib.sha256(p.read_bytes()).hexdigest()
    if got != EXPECTED_SCORING_SHA256:
        raise RuntimeError(f"Challenge scoring.py SHA mismatch: {got}")
    spec = importlib.util.spec_from_file_location("organizer_scoring", str(p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _init(scoring_py: str) -> None:
    global _MODEL, _SHA, _ORG
    torch.set_num_threads(1)
    _ORG = _load_org(scoring_py)
    _MODEL, _SHA, _ = load_pretrained_drunet(device="cpu")


def _run_task(task: dict[str, Any]) -> list[dict[str, Any]]:
    x_in = task["x_in"]
    comb = task["comb"]
    ev = task["ev"]
    truth = task["truth"]
    rows = []
    for arm in ARMS:
        if arm == "stack_gp_pnp_drunet":
            b = run_stage1_bundle(x_in, comb, stack_gp=True)
            mu, sd = reconstruct_stage2_variants(x_in, comb, _MODEL, _SHA, stage1_bundle=b, fwsp_steps=0, verify_reset_sha=True)["pnp_drunet"]
        elif arm == "gp_mlfit_pnp_drunet":
            mu, sd = gp_mlfit_pnp_drunet_reconstruct(x_in, comb, _MODEL, _SHA)
        elif arm == "gp_matern_2d_mlfit":
            mu, sd = gp_matern_2d_mlfit_reconstruct(x_in, comb)
        elif arm == "trust_the_fill_v4":
            mu, sd = trust_the_fill_reconstruct(x_in, comb)
        elif arm == "constant_floor":
            mu, sd = constant_floor_reconstruct(x_in, comb)
        else:
            raise ValueError(arm)
        mu64 = np.asarray(mu, dtype=np.float64)
        sd64 = np.asarray(sd, dtype=np.float64)
        sc = _ORG.score_one(mu64[ev], sd64[ev], truth, ev)
        rows.append({
            "construction": task["construction"],
            "noise_level": task["noise_level"],
            "dataset": task["dataset"],
            "source_id": task["source_id"],
            "mask_kind": task["mask_kind"],
            "method": arm,
            "eval_px": int(ev.sum()),
            **{m: float(sc[m]) for m in METRICS},
        })
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--organizer-scoring-py", required=True)
    ap.add_argument("--out-csv", default=str(HERE / "logs/kq9_better_noise_sweep.csv"))
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    if args.workers > 12:
        raise ValueError("Refusing >12 workers")
    _load_org(args.organizer_scoring_py)

    clean_items = []
    for ds in DATASETS:
        data, man = ch.load_data(ds, args.data_dir)
        sids = sorted(sid for sid, d in data.items() if float(d["mask"].mean()) <= 0.10)[:2]
        for sid in sids:
            clean_items.append((ds, sid, man[sid]["mask_kind"], data[sid]["masked"].astype(np.float64), data[sid]["mask"].astype(bool)))

    tasks = []
    # Noise-in-truth construction (k = 0.5, 1.0, 2.0, matching Claude R2 KQ9 on the 10-image KQ9 set)
    for idx, ((ds, sid, _mk, img, om), kind) in enumerate(zip(clean_items, STRUCT_KINDS)):
        fill = np.where(om, np.median(img[~om]), img)
        base = gaussian_filter(fill, 0.8)
        lap = (img[1:-1, 2:] + img[1:-1, :-2] - 2.0 * img[1:-1, 1:-1])[~(om[1:-1, 2:] | om[1:-1, :-2] | om[1:-1, 1:-1])] / np.sqrt(6.0)
        sig = 1.4826 * float(np.median(np.abs(lap - np.median(lap))))
        eps = np.random.default_rng(7 + idx).standard_normal(img.shape)
        syn = make_synthetic_mask(img.shape, kind, 1000 + idx)
        ev = syn & ~om
        comb = om | ev
        for k_val in (0.5, 1.0, 2.0):
            truth = base + k_val * sig * eps
            x_in = np.where(comb, np.nan, truth).astype(np.float32)
            tasks.append({
                "construction": "noise_in_truth", "noise_level": f"k{k_val:.1f}",
                "dataset": ds, "source_id": sid, "mask_kind": kind,
                "truth": truth, "x_in": x_in, "comb": comb, "ev": ev,
            })

    print(f"Launching {len(tasks)} KQ9 tasks x {len(ARMS)} arms on {args.workers} CPU workers...", flush=True)
    t0 = time.perf_counter()
    all_rows = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init, initargs=(args.organizer_scoring_py,)) as ex:
        for res in ex.map(_run_task, tasks):
            all_rows.extend(res)

    cols = ["construction", "noise_level", "dataset", "source_id", "mask_kind", "method", "eval_px"] + list(METRICS)
    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in all_rows:
            w.writerow([repr(r[c]) if isinstance(r[c], float) else r[c] for c in cols])
    print(f"KQ9 DONE: {len(all_rows)} rows in {time.perf_counter() - t0:.1f}s -> {out.name}", flush=True)


if __name__ == "__main__":
    main()
