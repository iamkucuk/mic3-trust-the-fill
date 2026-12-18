#!/usr/bin/env python3
"""
One offline pass of the equal-footing control on the 396 local_val self-masked cases
(5 modalities x 6 mask kinds, built by `../local_val.build_val_cases`). ZERO server calls.

Scores, per case, on the self-masked pixels only:
  - `biharmonic_spatial_uq`, `kalman_rts_fixed_spatial_uq` (this control, `equal_uq.py`);
  - references: `biharmonic_cal`, `kalman_rts_fixed` (committed calibrated baselines) and
    Tier-1 `trust_the_fill` (exact, via the read-only `stage1_bridge`).

Integrity checks (a failure stops the run; metric values never do):
  1. 396 cases built.
  2. Equal-UQ means are bit-identical to the committed baseline functions (max |diff| == 0.0).
  3. Head invariance: the unchanged head fitted to Tier 1's own holdout residuals reproduces
     Tier 1's std exactly (max |diff| == 0.0) on every case.
  4. Missing-pixel poisoning on ALL 396 cases: masked pixels set to NaN (the pass itself),
     0.0 and +1e6 give identical mean and std (max |diff| == 0.0) for both equal-UQ methods.
  5. Every output is finite, std >= 0.
  6. The two committed server ledgers are unchanged (SHA-256 before and after).

Writes `logs/offline_396_equal_uq.json` and `logs/offline_396_equal_uq_per_case.csv.gz`.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
SPIKE_DIR = HERE.parent
for _p in (str(HERE), str(SPIKE_DIR), str(SPIKE_DIR / "drunet_fwsp")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from local_val import DATASETS, MASK_KINDS, _biharmonic_cal_local, build_val_cases  # noqa: E402
from metrics import METRICS, aggregate_scores, score_image  # noqa: E402

LOGS = HERE / "logs"
EQ_METHODS = ("biharmonic_spatial_uq", "kalman_rts_fixed_spatial_uq")
REF_METHODS = ("biharmonic_cal", "kalman_rts_fixed", "trust_the_fill")
ALL_METHODS = EQ_METHODS + REF_METHODS
LEDGERS = {
    "logs/server_query_log.json": "18cce5beb689956ade77ce5ffbb4badb1c8f371cc8ce6118e4047f310997725c",
    "drunet_fwsp/logs/server_query_log_pnp.json": "ea4985f6bb2822d0a3e2476f82404a6da82ac01e524e7a7a6e42e50c7ee94a24",
}


def _check_ledgers() -> dict[str, str]:
    got = {}
    for rel, want in LEDGERS.items():
        sha = hashlib.sha256((SPIKE_DIR / rel).read_bytes()).hexdigest()
        if sha != want:
            raise RuntimeError(f"{rel} changed: {sha} != {want}")
        got[rel] = sha
    return got


def _max_abs(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return float("inf")
    return float(np.max(np.abs(a - b))) if a.size else 0.0


def _worker(case: dict[str, Any]) -> dict[str, Any]:
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    from equal_uq import equal_uq_from_bundle, tier1_invariance_maxdiff
    from eval_server import kalman_rts_fixed_cal_baseline
    from stage1_bridge import run_stage1_bundle

    t0 = time.perf_counter()
    m = case["comb_mask"]
    img_nan = case["masked_in"]
    b = run_stage1_bundle(img_nan, m)
    outs: dict[str, tuple[np.ndarray, np.ndarray]] = {"trust_the_fill": (b["mu_s1"], b["sd_s1"])}
    metas = {}
    for meth in EQ_METHODS:
        mu, sd, meta = equal_uq_from_bundle(b, m, meth)
        outs[meth] = (mu, sd)
        metas[meth] = meta
    outs["biharmonic_cal"] = _biharmonic_cal_local(img_nan, m)
    outs["kalman_rts_fixed"] = kalman_rts_fixed_cal_baseline(img_nan, m)

    checks = {
        "mean_eq_biharmonic": _max_abs(outs["biharmonic_spatial_uq"][0], outs["biharmonic_cal"][0]),
        "mean_eq_kalman": _max_abs(outs["kalman_rts_fixed_spatial_uq"][0], outs["kalman_rts_fixed"][0]),
        "head_invariance_tier1_std": tier1_invariance_maxdiff(b, m),
    }
    # Poisoning: same case with masked pixels set to 0.0 and +1e6 instead of NaN.
    d_zero = 0.0
    d_1e6 = 0.0
    for fill_val, key in ((0.0, "zero"), (1e6, "pos1e6")):
        img_p = np.where(m, fill_val, case["true_img"]).astype(np.float64)
        bp = run_stage1_bundle(img_p, m)
        for meth in EQ_METHODS:
            mu_p, sd_p, _ = equal_uq_from_bundle(bp, m, meth)
            d = max(_max_abs(mu_p, outs[meth][0]), _max_abs(sd_p, outs[meth][1]))
            if key == "zero":
                d_zero = max(d_zero, d)
            else:
                d_1e6 = max(d_1e6, d)
    checks["poison_zero_vs_nan"] = d_zero
    checks["poison_pos1e6_vs_nan"] = d_1e6
    finite_ok = all(
        bool(np.isfinite(mu).all() and np.isfinite(sd).all() and (sd >= 0).all()) for mu, sd in outs.values()
    )

    scores = {
        meth: score_image(case["true_img"], mu, sd, case["eval_mask"], data_range=case["data_range"])
        for meth, (mu, sd) in outs.items()
    }
    return {
        "id": case["id"],
        "dataset": case["dataset"],
        "mask_kind": case["mask_kind"],
        "use_cal": bool(b["use_cal"]),
        "checks": checks,
        "finite_ok": finite_ok,
        "clip_changed_px": {meth: metas[meth]["clip_changed_px"] for meth in EQ_METHODS},
        "scores": scores,
        "seconds": time.perf_counter() - t0,
    }


def _strip_case(c: dict[str, Any]) -> dict[str, Any]:
    return {k: c[k] for k in ("id", "dataset", "mask_kind", "true_img", "masked_in", "comb_mask", "eval_mask", "data_range")}


def main() -> None:
    ap = argparse.ArgumentParser(description="Offline 396-case pass of the equal-footing UQ control (0 server calls).")
    ap.add_argument("--data-dir", required=True, help="Directory with the 5 masked <dataset>.npz files and manifests.")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    out_json = LOGS / "offline_396_equal_uq.json"
    out_csv = LOGS / "offline_396_equal_uq_per_case.csv.gz"
    if out_json.exists() or out_csv.exists():
        raise SystemExit("Refusing to run: the single offline pass is already recorded.")
    ledgers_before = _check_ledgers()

    cases: list[dict[str, Any]] = []
    for ds in DATASETS:
        cases.extend(_strip_case(c) for c in build_val_cases(ds, data_dir=args.data_dir))
    if len(cases) != 396:
        raise RuntimeError(f"Expected 396 local_val cases, built {len(cases)}")

    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows = list(ex.map(_worker, cases, chunksize=2))
    wall = time.perf_counter() - t0

    checks_max = {k: max(r["checks"][k] for r in rows) for k in rows[0]["checks"]}
    n_finite_fail = sum(not r["finite_ok"] for r in rows)
    clip_changed = {m: sum(r["clip_changed_px"][m] for r in rows) for m in EQ_METHODS}
    integrity_pass = all(v == 0.0 for v in checks_max.values()) and n_finite_fail == 0
    ledgers_after = _check_ledgers()

    by_method: dict[str, Any] = {}
    for meth in ALL_METHODS:
        by_ds = {}
        for ds in DATASETS:
            per = [(r["mask_kind"], r["scores"][meth]) for r in rows if r["dataset"] == ds]
            by_ds[ds] = aggregate_scores(per)
        macro = {k: float(np.mean([by_ds[ds]["overall"][k] for ds in DATASETS])) for k in METRICS}
        by_method[meth] = {"macro": macro, "by_dataset": by_ds}

    n_cases = {ds: {mk: sum(1 for r in rows if r["dataset"] == ds and r["mask_kind"] == mk) for mk in MASK_KINDS} for ds in DATASETS}
    summary = {
        "schema_version": "1.27_equal_uq_offline_v1",
        "n_cases": len(rows),
        "n_cases_by_dataset_mask": n_cases,
        "n_use_cal_false": sum(not r["use_cal"] for r in rows),
        "server_calls": 0,
        "aggregation": "per dataset: mean over images within each mask kind, then mean over the mask kinds present; macro = mean over 5 datasets",
        "integrity": {
            "pass": integrity_pass,
            "max_abs_diff": checks_max,
            "n_cases_nonfinite_or_negative_std": n_finite_fail,
            "holdout_clip_changed_px_total": clip_changed,
            "poisoning_cases": len(rows),
            "server_ledgers_sha256_before": ledgers_before,
            "server_ledgers_sha256_after": ledgers_after,
        },
        "wall_seconds": round(wall, 1),
        "workers": args.workers,
        "methods": by_method,
    }
    LOGS.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["id", "dataset", "mask_kind", "method", *METRICS])
    for r in sorted(rows, key=lambda x: x["id"] + x["dataset"]):
        for meth in ALL_METHODS:
            w.writerow([r["id"], r["dataset"], r["mask_kind"], meth, *[repr(float(r["scores"][meth][k])) for k in METRICS]])
    with open(out_csv, "wb") as fh:
        with gzip.GzipFile(fileobj=fh, mode="wb", mtime=0) as gz:
            gz.write(buf.getvalue().encode("utf-8"))

    print(json.dumps(summary["integrity"], indent=1))
    for meth in ALL_METHODS:
        mac = by_method[meth]["macro"]
        print(f"{meth:<28} " + " ".join(f"{k}={mac[k]:.4f}" for k in METRICS))
    if not integrity_pass:
        raise SystemExit("INTEGRITY FAILED (see JSON). Stop: no server pass.")


if __name__ == "__main__":
    main()
