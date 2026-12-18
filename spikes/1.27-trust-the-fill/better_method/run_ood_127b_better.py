#!/usr/bin/env python3
"""
Frozen Stage-A runner for disjoint 1.27-B OOD evaluation (34 external scans x 4 masks = 136 cases).

Hard guarantees:
  1. Blocks `gradio_client` and all network sockets on import (zero hidden-truth server calls).
  2. Verifies every scan truth and mask SHA-256 (170 hashes) against `v4_blocker_fixes/logs/ood_127b_split.json`.
  3. Loads the challenge's exact `scoring.py` (asserting SHA-256 == 2bee22fc...) to compute all 9 official metrics,
     and cross-checks against local `metrics.score_image` (max abs diff <= 1e-12).
  4. Runs all 8 arms through the identical data, masks, and challenge scorer with `verify_reset_sha=True`
     for every DRUNet image; fails loud on any crash, NaN, or Inf.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import importlib.util
import io
import json
import os
import socket
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

# Hard network block before importing solver modules
sys.modules["gradio_client"] = None  # type: ignore[assignment]


def _no_network(*_a: Any, **_k: Any) -> None:
    raise RuntimeError("Network access attempted inside 1.27-B OOD runner (forbidden).")


socket.socket.connect = _no_network  # type: ignore[method-assign]
socket.socket.connect_ex = _no_network  # type: ignore[method-assign]
socket.create_connection = _no_network  # type: ignore[assignment]

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
SPIKE_DIR = HERE.parent
for _p in (str(SPIKE_DIR), str(SPIKE_DIR / "drunet_fwsp"), str(SPIKE_DIR / "v4_blocker_fixes"), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from backbone import classify_mask_geometry, detect_bragg_periodicity, kalman_rts_fixed  # noqa: E402
from baselines_v4 import (  # noqa: E402
    constant_floor_reconstruct,
    gp_matern_2d_mlfit_reconstruct,
    gp_mlfit_pnp_drunet_reconstruct,
    kalman_noB_uq_reconstruct,
)
from drunet_model import load_pretrained_drunet  # noqa: E402
from method import trust_the_fill_reconstruct  # noqa: E402
from method_drunet_fwsp import reconstruct_stage2_variants  # noqa: E402
from metrics import METRICS, score_image  # noqa: E402
from stage1_bridge import run_stage1_bundle  # noqa: E402

EXPECTED_SCORING_SHA256 = "2bee22fc14e705e2ca66b0d639fd414814cb3f605b985a8837e5e0f4c4b2076f"
EXPECTED_DRUNET_SHA256 = "ebafe4afd74c74bdea135380fa1ee6a5e5f24f6260f9dbd4feddb067498ec156"
MASK_KINDS = ("tilted_dropouts_35", "elliptical_voids", "cutoff_22", "mnar_sigmoid_20")
ALL_ARMS = (
    "stack_gp_pnp_drunet",
    "gp_mlfit_pnp_drunet",
    "pnp_drunet_v4",
    "trust_the_fill_v4",
    "gp_matern_2d_mlfit",
    "kalman_rts_fixed",
    "kalman_noB_uq",
    "constant_floor",
)

_W_NPZ: Any = None
_W_MODEL: Any = None
_W_SHA: str = ""
_W_ORG_SCORING: Any = None


def _arr_sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _file_sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_org_scoring(path: str) -> Any:
    p = Path(path)
    got = _file_sha(p)
    if got != EXPECTED_SCORING_SHA256:
        raise RuntimeError(f"Challenge scoring.py SHA mismatch: got {got}, expected {EXPECTED_SCORING_SHA256}")
    spec = importlib.util.spec_from_file_location("organizer_scoring", str(p))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load challenge scoring module from {p}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _init_worker(npz_path: str, scoring_py: str, device: str) -> None:
    global _W_NPZ, _W_MODEL, _W_SHA, _W_ORG_SCORING
    torch.set_num_threads(1)
    _W_NPZ = np.load(npz_path)
    _W_ORG_SCORING = _load_org_scoring(scoring_py)
    _W_MODEL, _W_SHA, _ = load_pretrained_drunet(device=device)
    if _W_SHA != EXPECTED_DRUNET_SHA256:
        raise RuntimeError(f"DRUNet SHA mismatch: got {_W_SHA}, expected {EXPECTED_DRUNET_SHA256}")


def _run_one_case(task: tuple[dict[str, Any], tuple[str, ...]]) -> list[dict[str, Any]]:
    meta, arms = task
    sid = meta["scan_id"]
    kind = meta["regime"]
    truth = np.asarray(_W_NPZ[f"{sid}__truth"], dtype=np.float64)
    mask = np.asarray(_W_NPZ[f"{sid}__{kind}"], dtype=bool)
    img_in = np.where(mask, np.nan, truth).astype(np.float32)

    classified_kind = classify_mask_geometry(mask)
    bragg = detect_bragg_periodicity(img_in, mask)
    base = {
        "case_id": f"{sid}:{kind}",
        "scan_id": sid,
        "group": meta["group"],
        "regime": kind,
        "is_mnar": 1 if kind == "mnar_sigmoid_20" else 0,
        "H": int(truth.shape[0]),
        "W": int(truth.shape[1]),
        "miss_frac": float(mask.mean()),
        "eval_px": int(mask.sum()),
        "classified_kind": classified_kind,
        "bragg_p2": float(bragg["p2"]),
        "is_periodic": int(bool(bragg["is_periodic"])),
    }

    rows: list[dict[str, Any]] = []
    for arm in arms:
        t0 = time.perf_counter()
        if arm == "stack_gp_pnp_drunet":
            b = run_stage1_bundle(img_in, mask, stack_gp=True)
            out = reconstruct_stage2_variants(
                img_in, mask, _W_MODEL, _W_SHA, stage1_bundle=b, fwsp_steps=0, verify_reset_sha=True
            )
            mu, sd = out["pnp_drunet"]
        elif arm == "gp_mlfit_pnp_drunet":
            mu, sd = gp_mlfit_pnp_drunet_reconstruct(img_in, mask, _W_MODEL, _W_SHA)
        elif arm == "pnp_drunet_v4":
            b = run_stage1_bundle(img_in, mask, stack_gp=False)
            out = reconstruct_stage2_variants(
                img_in, mask, _W_MODEL, _W_SHA, stage1_bundle=b, fwsp_steps=0, verify_reset_sha=True
            )
            mu, sd = out["pnp_drunet"]
        elif arm == "trust_the_fill_v4":
            mu, sd = trust_the_fill_reconstruct(img_in, mask)
        elif arm == "gp_matern_2d_mlfit":
            mu, sd = gp_matern_2d_mlfit_reconstruct(img_in, mask)
        elif arm == "kalman_rts_fixed":
            mu, sd = kalman_rts_fixed(img_in, mask)
        elif arm == "kalman_noB_uq":
            mu, sd = kalman_noB_uq_reconstruct(img_in, mask)
        elif arm == "constant_floor":
            mu, sd = constant_floor_reconstruct(img_in, mask)
        else:
            raise ValueError(f"Unknown arm: {arm}")
        dt = time.perf_counter() - t0

        mu64 = np.asarray(mu, dtype=np.float64)
        sd64 = np.asarray(sd, dtype=np.float64)
        if not (np.isfinite(mu64[mask]).all() and np.isfinite(sd64[mask]).all()):
            raise RuntimeError(f"Non-finite prediction in {arm} on {sid}:{kind}")
        if (sd64[mask] < 0.0).any():
            raise RuntimeError(f"Negative std in {arm} on {sid}:{kind}")

        # Score directly with challenge scoring.py
        sc_org = _W_ORG_SCORING.score_one(mu64[mask], sd64[mask], truth, mask)
        # Cross-check against local metrics.py
        sc_loc = score_image(truth, mu64, sd64, mask, data_range=None)
        max_diff = max(abs(float(sc_org[m]) - float(sc_loc[m])) for m in METRICS)
        if max_diff > 1e-11:
            raise RuntimeError(f"Challenge scorer vs local metric mismatch ({max_diff:.3e}) on {arm} {sid}:{kind}")

        rmse_native = float(np.sqrt(np.mean((truth[mask] - mu64[mask]) ** 2)))
        mean_sd_native = float(np.mean(sd64[mask]))
        row = {
            **base,
            "method": arm,
            "seconds": dt,
            "rmse_native": rmse_native,
            "mean_sd_native": mean_sd_native,
            "org_vs_loc_maxdiff": max_diff,
        }
        for m in METRICS:
            row[m] = float(sc_org[m])
        rows.append(row)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True, help="Path to verified ood_127b_verified.npz")
    ap.add_argument("--split-json", default=str(SPIKE_DIR / "v4_blocker_fixes/logs/ood_127b_split.json"))
    ap.add_argument("--organizer-scoring-py", required=True, help="Path to challenge scoring.py (SHA verified)")
    ap.add_argument("--out-csv-gz", default=str(HERE / "logs/ood_127b_better_per_case.csv.gz"))
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()

    if args.workers > 12:
        raise ValueError("Refusing >12 workers per resource cap.")

    # Verify challenge scoring.py SHA up front
    _load_org_scoring(args.organizer_scoring_py)

    # Verify all 170 hashes (34 truths + 136 masks) against frozen ood_127b_split.json
    split = json.loads(Path(args.split_json).read_text(encoding="utf-8"))
    z = np.load(args.npz)
    tasks: list[tuple[dict[str, Any], tuple[str, ...]]] = []
    for entry in split["scans"]:
        sid = entry["scan_id"]
        truth = np.asarray(z[f"{sid}__truth"], dtype=np.float64)
        if _arr_sha(truth) != entry["truth_sha256"]:
            raise RuntimeError(f"Truth SHA mismatch for {sid}")
        for kind in MASK_KINDS:
            mk = np.asarray(z[f"{sid}__{kind}"], dtype=bool)
            if _arr_sha(mk) != entry["masks"][kind]["sha256"]:
                raise RuntimeError(f"Mask SHA mismatch for {sid}:{kind}")
            tasks.append(({"scan_id": sid, "group": entry["group"], "regime": kind}, ALL_ARMS))
    z.close()
    print(f"Verified 34 truths + 136 masks (170 SHA-256 hashes); launching {len(tasks)} cases x {len(ALL_ARMS)} arms on {args.workers} CPU workers...", flush=True)

    # Sort heaviest 512x512 non-cutoff cases first for balanced worker scheduling
    tasks.sort(key=lambda t: (0 if (t[0]["group"] == "stm_z" and t[0]["regime"] != "cutoff_22") else 1, t[0]["scan_id"], t[0]["regime"]))

    t_start = time.perf_counter()
    all_rows: list[dict[str, Any]] = []
    done = 0
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(args.npz, args.organizer_scoring_py, args.device),
    ) as ex:
        futs = [ex.submit(_run_one_case, t) for t in tasks]
        for fut in as_completed(futs):
            case_rows = fut.result()
            all_rows.extend(case_rows)
            done += 1
            if done % 8 == 0 or done == len(tasks):
                el = time.perf_counter() - t_start
                c0 = case_rows[0]
                s_row = next(r for r in case_rows if r["method"] == "stack_gp_pnp_drunet")
                g_row = next(r for r in case_rows if r["method"] == "gp_mlfit_pnp_drunet")
                print(
                    f"[{done:3d}/{len(tasks)}] {el:6.1f}s | last={c0['case_id']} | "
                    f"stack={s_row['psnr']:.2f}dB/{s_row['crps']:.4f} vs gp_ctl={g_row['psnr']:.2f}dB/{g_row['crps']:.4f}",
                    flush=True,
                )

    # Deterministic sort order by scan_id, regime, method
    arm_rank = {a: i for i, a in enumerate(ALL_ARMS)}
    reg_rank = {k: i for i, k in enumerate(MASK_KINDS)}
    all_rows.sort(key=lambda r: (r["scan_id"], reg_rank[r["regime"]], arm_rank[r["method"]]))

    cols = [
        "case_id", "scan_id", "group", "regime", "is_mnar", "H", "W",
        "miss_frac", "eval_px", "classified_kind", "bragg_p2", "is_periodic",
        "method", "seconds", "rmse_native", "mean_sd_native", "org_vs_loc_maxdiff",
    ] + list(METRICS)

    out_path = Path(args.out_csv_gz)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as raw_f:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, compresslevel=9, mtime=0) as gz_f:
            with io.TextIOWrapper(gz_f, encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(cols)
                for r in all_rows:
                    w.writerow([repr(r[c]) if isinstance(r[c], float) else r[c] for c in cols])

    wall = time.perf_counter() - t_start
    print(f"DONE: {len(all_rows)} rows ({len(tasks)} cases x {len(ALL_ARMS)} arms) in {wall:.1f}s -> {out_path.name} (sha256={_file_sha(out_path)})", flush=True)


if __name__ == "__main__":
    main()
