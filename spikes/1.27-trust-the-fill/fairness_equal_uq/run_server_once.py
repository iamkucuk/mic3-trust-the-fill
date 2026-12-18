#!/usr/bin/env python3
"""
Single blind scoring-server pass of the equal-footing control (pre-registered in PREREG.md).

Protocol (run once; no tuning, no retries):
  1. Refuses to run if any of the 10 target logs or the ledger already exists, or if the
     offline 396-case pass is missing or did not pass its integrity checks.
  2. Infers BOTH methods on all 122 real masked images (5 modalities) and validates every
     prediction with `scoring_client.pack_predictions` BEFORE the first server call.
  3. Makes exactly ONE `scoring_client.check` call per (method, modality): 2 x 5 = 10 calls,
     `show_maps=False, maps_per_group=0`, 1 attempt each. A failed call is written to the
     ledger and the run stops (no retry).
  4. Writes each server response verbatim to `logs/server_<ds>_<method>.json` and a 10-row
     ledger to `logs/server_query_log_equal_uq.json`. The two committed ledgers
     (`../logs/server_query_log.json`, `../drunet_fwsp/logs/server_query_log_pnp.json`)
     are only read (SHA-256 checked before and after), never written.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
SPIKE_DIR = HERE.parent
for _p in (str(HERE), str(SPIKE_DIR), str(SPIKE_DIR / "drunet_fwsp")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import scoring_client as ch  # noqa: E402
from equal_uq import equal_uq_from_bundle  # noqa: E402
from run_offline_396 import _check_ledgers  # noqa: E402
from stage1_bridge import run_stage1_bundle  # noqa: E402

DATASETS = ("afm_height", "pfm_amplitude", "topography", "kpfm", "stem")
EQ_METHODS = ("biharmonic_spatial_uq", "kalman_rts_fixed_spatial_uq")
METRICS = ("psnr", "ssim", "nrmse", "nmae", "pearson", "crps", "calib_error", "coverage_90", "unc_err_corr")
LOGS = HERE / "logs"
LEDGER = LOGS / "server_query_log_equal_uq.json"


def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _payload_sha256(payload: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for k in sorted(payload):
        h.update(k.encode("utf-8"))
        h.update(np.ascontiguousarray(payload[k], dtype=np.float32).tobytes())
    return h.hexdigest()


def _infer_dataset(ds: str, data_dir: str) -> dict[str, dict[str, Any]]:
    data, manifest = ch.load_data(ds, data_dir=data_dir)
    preds: dict[str, dict[str, dict[str, np.ndarray]]] = {m: {} for m in EQ_METHODS}
    n_use_cal_false = 0
    t0 = time.perf_counter()
    for sid in sorted(data):
        mask = data[sid]["mask"].astype(bool)
        b = run_stage1_bundle(data[sid]["masked"], mask)
        n_use_cal_false += int(not b["use_cal"])
        for meth in EQ_METHODS:
            mu, sd, _ = equal_uq_from_bundle(b, mask, meth)
            preds[meth][sid] = {"mean": mu, "std": sd}
    infer_s = round(time.perf_counter() - t0, 3)
    kinds: dict[str, int] = {}
    for sid in data:
        kinds[manifest[sid]["mask_kind"]] = kinds.get(manifest[sid]["mask_kind"], 0) + 1
    out = {}
    for meth in EQ_METHODS:
        payload = ch.pack_predictions(preds[meth], data)  # raises on missing ids, wrong shapes, NaN/inf, std < 0
        out[meth] = {
            "preds": preds[meth],
            "n_images": len(data),
            "n_use_cal_false": n_use_cal_false,
            "mask_kind_counts": dict(sorted(kinds.items())),
            "infer_seconds_both_methods": infer_s,
            "payload_sha256": _payload_sha256(payload),
        }
    return out


def run_blind(data_dir: str) -> None:
    targets = [LOGS / f"server_{ds}_{m}.json" for m in EQ_METHODS for ds in DATASETS] + [LEDGER]
    existing = [p.name for p in targets if p.exists()]
    if existing:
        raise SystemExit(f"Refusing to run: blind pass already recorded ({existing}).")
    off = LOGS / "offline_396_equal_uq.json"
    if not off.exists() or not json.loads(off.read_text(encoding="utf-8"))["integrity"]["pass"]:
        raise SystemExit("Refusing to run: offline 396-case pass missing or its integrity checks failed.")
    ledgers_before = _check_ledgers()

    inferred: dict[str, dict[str, Any]] = {}
    for ds in DATASETS:
        inferred[ds] = _infer_dataset(ds, data_dir)
        print(f"[infer] {ds}: {inferred[ds][EQ_METHODS[0]]['n_images']} images", flush=True)

    ledger: list[dict[str, Any]] = []
    for meth in EQ_METHODS:
        for ds in DATASETS:
            inf = inferred[ds][meth]
            ts = _utc()
            t1 = time.perf_counter()
            try:
                result = ch.check(inf["preds"], ds, data_dir=data_dir, verbose=False, show_maps=False, maps_per_group=0)
            except Exception as exc:  # recorded, then re-raised: no retry is allowed
                ledger.append({"query_index": len(ledger) + 1, "timestamp_utc": ts, "dataset": ds,
                               "method": meth, "status": "failed", "attempts": 1, "error": str(exc)})
                LEDGER.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
                raise
            server_s = round(time.perf_counter() - t1, 3)
            if result.get("maps"):
                raise RuntimeError(f"{ds}: server returned error maps although maps_per_group=0")
            record = {
                "dataset": ds,
                "method": meth,
                "protocol": "fairness_equal_uq/PREREG.md",
                "timestamp_utc": ts,
                "scoring_space": ch.SCORING_SPACE,
                "maps_per_group": 0,
                "attempts": 1,
                "n_images": inf["n_images"],
                "n_use_cal_false": inf["n_use_cal_false"],
                "mask_kind_counts": inf["mask_kind_counts"],
                "infer_seconds_both_methods": inf["infer_seconds_both_methods"],
                "server_seconds": server_s,
                "payload_sha256": inf["payload_sha256"],
                "server_response": result,
            }
            out_file = LOGS / f"server_{ds}_{meth}.json"
            out_file.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            ov = result["overall"]
            ledger.append({
                "query_index": len(ledger) + 1,
                "timestamp_utc": ts,
                "dataset": ds,
                "method": meth,
                "status": "ok",
                "attempts": 1,
                "n_images": ov["n"],
                **{k: ov[k] for k in METRICS},
                "log_file": out_file.name,
                "log_sha256": _sha256_file(out_file),
            })
            LEDGER.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
            print(f"[server] {meth} {ds}: PSNR={ov['psnr']:.3f} CRPS={ov['crps']:.4f} "
                  f"CalErr={ov['calib_error']:.4f} Cov90={ov['coverage_90']:.4f} u_r={ov['unc_err_corr']:.4f}",
                  flush=True)

    ledgers_after = _check_ledgers()
    if ledgers_after != ledgers_before:
        raise RuntimeError("A committed server ledger changed during the pass.")
    print(f"Blind pass done: {len(ledger)} server calls recorded in {LEDGER.name}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Single blind server pass of the equal-footing UQ control.")
    ap.add_argument("--data-dir", required=True, help="Directory with the 5 masked <dataset>.npz files and manifests.")
    run_blind(ap.parse_args().data_dir)


if __name__ == "__main__":
    main()
