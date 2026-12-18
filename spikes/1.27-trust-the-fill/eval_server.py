#!/usr/bin/env python3
"""
Official Challenge 1.27 Hidden-Truth Server Evaluation Runner.

Evaluates clean reference baselines (`linear`, `biharmonic`, `kalman_rts_guarded`)
and our unified zero-leakage multi-modal + STEM Lock-In method (`trust_the_fill`)
against the official Hugging Face scoring Space (`adityaraghavan98/mic-hackathon-1.27-scoring`).

Strict honesty & zero-leakage protocol:
  - Always passes `show_maps=False, maps_per_group=0` (ground-truth error maps
    are never downloaded or viewed).
  - Logs every single server call verbatim to `logs/server_<dataset>_<method>.json`
    and records an immutable query ledger in `logs/server_query_log.json`.
  - Never writes personal paths, hostnames, or raw dataset arrays into logs.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import scoring_client as ch
from backbone import (
    biharmonic_baseline,
    classify_mask_geometry,
    denormalize,
    detect_bragg_periodicity,
    kalman_rts_fixed_norm,
    kalman_rts_guarded_baseline,
    linear_baseline,
    normalize_observed,
)
from local_val import _biharmonic_cal_local
from method import _build_mask_matched_holdout, _deterministic_seed, trust_the_fill_reconstruct
from metrics import METRICS

DATASETS = ["afm_height", "pfm_amplitude", "topography", "kpfm", "stem"]


def kalman_rts_fixed_cal_baseline(img: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Method key `kalman_rts_fixed`: holdout-calibrated wrapper over `backbone.kalman_rts_fixed_norm` (p00=25), not the plain smoother.

    Fair calibrated Kalman-RTS baseline: p00=25.0 + intersection-safe 2nd pass + 1-param RMS holdout std calibration.
    """
    m = np.asarray(mask, dtype=bool)
    x_n, center, scale = normalize_observed(img, m)
    rec_n, std_n = kalman_rts_fixed_norm(x_n, m)
    kind = classify_mask_geometry(m)
    cal = _build_mask_matched_holdout(m, kind, _deterministic_seed(m, x_n))
    if int(cal.sum()) >= 40:
        comb = m | cal
        rec_cal, std_cal = kalman_rts_fixed_norm(x_n, comb)
        err = np.abs(x_n[cal] - rec_cal[cal])
        u = np.maximum(std_cal[cal], 1e-6)
        s = float(np.clip(np.sqrt(np.mean(err * err)) / (np.sqrt(np.mean(u * u)) + 1e-12), 0.25, 4.0))
    else:
        s = 1.0
    std_out = s * std_n
    std_out[~m] = 0.0
    return denormalize(rec_n, std_out, center, scale)


METHODS: dict[str, tuple[str, Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]]] = {
    "linear": ("baseline", linear_baseline),
    "biharmonic": ("baseline", biharmonic_baseline),
    "biharmonic_cal": ("baseline", _biharmonic_cal_local),
    "kalman_rts_guarded": ("baseline", kalman_rts_guarded_baseline),
    # `kalman_rts_fixed` = holdout-calibrated wrapper over backbone.kalman_rts_fixed_norm (p00=25), see docstring above.
    "kalman_rts_fixed": ("baseline", kalman_rts_fixed_cal_baseline),
    "trust_the_fill": ("method_milestone", trust_the_fill_reconstruct),
}


def _check_with_retry(
    predictions: dict,
    dataset: str,
    data_dir: str,
    max_retries: int = 3,
    attempt_log: list[dict] | None = None,
) -> tuple[dict, int]:
    last_err = None
    for attempt in range(1, max_retries + 1):
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        try:
            res = ch.check(
                predictions,
                dataset,
                data_dir=data_dir,
                verbose=False,
                show_maps=False,
                maps_per_group=0,
            )
            if attempt_log is not None:
                attempt_log.append({"attempt": attempt, "timestamp_utc": ts, "status": "ok"})
            return res, attempt
        except Exception as exc:
            last_err = exc
            if attempt_log is not None:
                attempt_log.append(
                    {"attempt": attempt, "timestamp_utc": ts, "status": "error", "error": str(exc)}
                )
            if attempt < max_retries:
                time.sleep(2.0 * attempt)
    raise RuntimeError(f"Server check failed after {max_retries} attempts for {dataset}: {last_err}")


def _load_query_log(log_path: Path) -> list[dict]:
    if log_path.exists():
        return json.loads(log_path.read_text(encoding="utf-8"))
    return []


def run_eval(
    methods: list[str],
    datasets: list[str],
    data_dir: str,
    logs_dir: Path,
    skip_existing: bool = False,
) -> None:
    logs_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = logs_dir / "server_query_log.json"
    ledger = _load_query_log(ledger_path)

    for method_name in methods:
        if method_name not in METHODS:
            raise ValueError(f"Unknown method: {method_name}")
        category, fn = METHODS[method_name]

        for ds in datasets:
            out_file = logs_dir / f"server_{ds}_{method_name}.json"
            if skip_existing and out_file.exists():
                print(f"[SKIP] {ds} / {method_name} already logged at {out_file.name}")
                continue

            data, manifest = ch.load_data(ds, data_dir=data_dir)
            t0 = time.perf_counter()
            preds: dict[str, dict[str, np.ndarray]] = {}
            route_stats = {"n_images": len(data), "n_periodic": 0, "mask_match": 0}

            for sid in sorted(data):
                img = data[sid]["masked"]
                mask = data[sid]["mask"].astype(bool)
                if method_name == "trust_the_fill":
                    mu, sd, meta = trust_the_fill_reconstruct(img, mask, return_meta=True)
                    if meta["is_periodic"]:
                        route_stats["n_periodic"] += 1
                    if meta["mask_kind"] == manifest[sid]["mask_kind"]:
                        route_stats["mask_match"] += 1
                else:
                    mu, sd = fn(img, mask)
                    if classify_mask_geometry(mask) == manifest[sid]["mask_kind"]:
                        route_stats["mask_match"] += 1
                    if detect_bragg_periodicity(img, mask)["is_periodic"]:
                        route_stats["n_periodic"] += 1
                preds[sid] = {"mean": mu, "std": sd}

            infer_s = round(time.perf_counter() - t0, 3)

            t1 = time.perf_counter()
            attempt_log: list[dict] = []
            try:
                result, n_attempts = _check_with_retry(
                    preds, ds, data_dir=data_dir, attempt_log=attempt_log
                )
            except Exception as exc:
                ledger.append({
                    "query_index": len(ledger) + 1,
                    "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "dataset": ds,
                    "method": method_name,
                    "category": category,
                    "status": "failed",
                    "attempts": len(attempt_log),
                    "attempt_log": attempt_log,
                    "error": str(exc),
                })
                ledger_path.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
                raise
            server_s = round(time.perf_counter() - t1, 3)

            # Strip any accidental maps field (should be absent when maps_per_group=0)
            result_clean = {k: v for k, v in result.items() if k != "maps"}
            record = {
                "dataset": ds,
                "method": method_name,
                "category": category,
                "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "scoring_space": ch.SCORING_SPACE,
                "maps_per_group": 0,
                "attempts": n_attempts,
                "attempt_log": attempt_log,
                "infer_seconds": infer_s,
                "server_seconds": server_s,
                "route_stats": route_stats,
                "server_response": result_clean,
            }
            out_file.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")

            ov = result_clean["overall"]
            ledger.append({
                "query_index": len(ledger) + 1,
                "timestamp_utc": record["timestamp_utc"],
                "dataset": ds,
                "method": method_name,
                "category": category,
                "n_images": ov["n"],
                "attempts": n_attempts,
                "infer_seconds": infer_s,
                "server_seconds": server_s,
                "psnr": round(float(ov["psnr"]), 4),
                "ssim": round(float(ov["ssim"]), 4),
                "nrmse": round(float(ov["nrmse"]), 4),
                "crps": round(float(ov["crps"]), 4),
                "calib_error": round(float(ov["calib_error"]), 4),
                "coverage_90": round(float(ov["coverage_90"]), 4),
                "unc_err_corr": round(float(ov["unc_err_corr"]), 4),
                "log_file": out_file.name,
            })
            ledger_path.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")

            print(
                f"[{method_name:<18} | {ds:<13}] "
                f"PSNR={ov['psnr']:6.2f} SSIM={ov['ssim']:.4f} NRMSE={ov['nrmse']:.4f} "
                f"CRPS={ov['crps']:.4f} CalErr={ov['calib_error']:.4f} Cov90={ov['coverage_90']:.4f} "
                f"u_r={ov['unc_err_corr']:.4f} (infer={infer_s:.1f}s, srv={server_s:.1f}s)"
            )


def main() -> None:
    ap = argparse.ArgumentParser(description="Run Challenge 1.27 hidden-truth server evaluations.")
    ap.add_argument(
        "--methods",
        nargs="+",
        default=["linear", "biharmonic", "kalman_rts_guarded", "trust_the_fill"],
        choices=list(METHODS.keys()),
    )
    ap.add_argument("--datasets", nargs="+", default=DATASETS, choices=DATASETS)
    ap.add_argument("--data-dir", default="data/raw/1.27")
    ap.add_argument("--logs-dir", default=str(HERE / "logs"))
    ap.add_argument("--skip-existing", action="store_true")
    args = ap.parse_args()
    run_eval(args.methods, args.datasets, args.data_dir, Path(args.logs_dir), skip_existing=args.skip_existing)


if __name__ == "__main__":
    main()
