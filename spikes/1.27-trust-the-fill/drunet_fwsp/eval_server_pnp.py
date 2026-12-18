#!/usr/bin/env python3
"""
One-shot blind server evaluation of the frozen Stage-2 `pnp_drunet` variant (Challenge 1.27).

Protocol (authorized once; no tuning, no retries):
  1. Refuses to run if `logs/server_query_log_pnp.json` or any `logs/server_<ds>_pnp_drunet.json`
     already exists, so a second pass cannot happen by accident.
  2. Runs frozen `pnp_drunet` on all 122 real masked images (5 modalities) BEFORE any server
     call, asserting the full-model `state_dict` SHA-256 equals the frozen checkpoint before
     and after every image, and validating every prediction with `scoring_client.pack_predictions`.
  3. Makes exactly ONE `scoring_client.check` call per modality (5 calls total) with
     `show_maps=False, maps_per_group=0`. Any failure is recorded in the ledger and the run stops.
  4. Writes each server response verbatim to `logs/server_<ds>_pnp_drunet.json` and a 5-row
     ledger to `logs/server_query_log_pnp.json`. The 7eb3504 ledger `../logs/server_query_log.json`
     is only read (SHA-256 checked before and after), never written.

`--compare` (no server calls) writes `logs/server_pnp_drunet_comparison.json`: the 30
(modality x mask) cells of the 5 blind `pnp_drunet` responses next to the committed 7eb3504
`trust_the_fill` responses (`../logs/`) and the `kalman_rts_fixed` responses stored in git
commit `0d9fb81` (read with `git show`, blob SHA-256 recorded).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SPIKE_DIR = HERE.parent
for p in (str(SPIKE_DIR), str(HERE)):
    if p not in sys.path:
        sys.path.insert(0, p)

import scoring_client as ch

from drunet_model import load_pretrained_drunet, state_dict_sha256
from method_drunet_fwsp import reconstruct_stage2_variants

DATASETS = ("afm_height", "pfm_amplitude", "topography", "kpfm", "stem")
MASK_KINDS = ("blobs", "cutoff", "dropped_pixels", "lakes", "random_lines", "scan_lines")
METRICS = ("psnr", "ssim", "nrmse", "nmae", "pearson", "crps", "calib_error", "coverage_90", "unc_err_corr")
FROZEN_STATE_SHA256 = "ebafe4afd74c74bdea135380fa1ee6a5e5f24f6260f9dbd4feddb067498ec156"
MAIN_LEDGER_SHA256 = "5df1bdd186692c0d0ea57ef95fbc1349664a6253b17be658063d17c6b3c11e56"
METHOD_COMMIT = "24358c3"
KALMAN_FIXED_COMMIT = "0d9fb81"
LOGS = HERE / "logs"
LEDGER = LOGS / "server_query_log_pnp.json"


def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_main_ledger() -> None:
    got = _sha256_file(SPIKE_DIR / "logs" / "server_query_log.json")
    if got != MAIN_LEDGER_SHA256:
        raise RuntimeError(f"7eb3504 server_query_log.json changed: {got}")


def _payload_sha256(payload: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for k in sorted(payload):
        h.update(k.encode("utf-8"))
        h.update(np.ascontiguousarray(payload[k], dtype=np.float32).tobytes())
    return h.hexdigest()


def _infer_dataset(ds: str, data_dir: str, model, frozen_sha: str) -> dict[str, Any]:
    data, manifest = ch.load_data(ds, data_dir=data_dir)
    preds: dict[str, dict[str, np.ndarray]] = {}
    w_pnp: list[float] = []
    t0 = time.perf_counter()
    for sid in sorted(data):
        if state_dict_sha256(model) != frozen_sha:
            raise RuntimeError(f"{ds}/{sid}: weight SHA mismatch before image")
        out = reconstruct_stage2_variants(
            data[sid]["masked"], data[sid]["mask"].astype(bool), model, frozen_sha, verify_reset_sha=True
        )
        if state_dict_sha256(model) != frozen_sha:
            raise RuntimeError(f"{ds}/{sid}: weight SHA mismatch after image")
        mu, sd = out["pnp_drunet"]
        preds[sid] = {"mean": np.asarray(mu, dtype=np.float64), "std": np.asarray(sd, dtype=np.float64)}
        w_pnp.append(float(out["meta"]["w_pnp"]))
    payload = ch.pack_predictions(preds, data)  # raises on missing ids, wrong shapes, NaN/inf, std < 0
    kinds: dict[str, int] = {}
    for sid in data:
        kinds[manifest[sid]["mask_kind"]] = kinds.get(manifest[sid]["mask_kind"], 0) + 1
    return {
        "preds": preds,
        "n_images": len(data),
        "mask_kind_counts": dict(sorted(kinds.items())),
        "weight_sha_checks_passed": 2 * len(data),
        "mean_w_pnp": round(float(np.mean(w_pnp)), 6),
        "infer_seconds": round(time.perf_counter() - t0, 3),
        "payload_sha256": _payload_sha256(payload),
    }


def run_blind(data_dir: str) -> None:
    targets = [LOGS / f"server_{ds}_pnp_drunet.json" for ds in DATASETS] + [LEDGER]
    existing = [p.name for p in targets if p.exists()]
    if existing:
        raise SystemExit(f"Refusing to run: blind pass already recorded ({existing}).")
    _check_main_ledger()

    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
    model, frozen_sha, _ = load_pretrained_drunet(device=dev)
    if frozen_sha != FROZEN_STATE_SHA256:
        raise RuntimeError(f"Loaded weights SHA {frozen_sha} != frozen {FROZEN_STATE_SHA256}")

    # All inference and validation first: no server call happens unless all 122 predictions are valid.
    inferred = {}
    for ds in DATASETS:
        inferred[ds] = _infer_dataset(ds, data_dir, model, frozen_sha)
        print(f"[infer] {ds}: {inferred[ds]['n_images']} images in {inferred[ds]['infer_seconds']:.1f}s", flush=True)

    ledger: list[dict[str, Any]] = []
    for ds in DATASETS:
        inf = inferred[ds]
        ts = _utc()
        t1 = time.perf_counter()
        try:
            result = ch.check(inf["preds"], ds, data_dir=data_dir, verbose=False, show_maps=False, maps_per_group=0)
        except Exception as exc:  # recorded, then re-raised: no retry is allowed
            ledger.append({"query_index": len(ledger) + 1, "timestamp_utc": ts, "dataset": ds,
                           "method": "pnp_drunet", "status": "failed", "attempts": 1, "error": str(exc)})
            LEDGER.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
            raise
        server_s = round(time.perf_counter() - t1, 3)
        if result.get("maps"):
            raise RuntimeError(f"{ds}: server returned error maps although maps_per_group=0")
        record = {
            "dataset": ds,
            "method": "pnp_drunet",
            "method_commit": METHOD_COMMIT,
            "timestamp_utc": ts,
            "scoring_space": ch.SCORING_SPACE,
            "maps_per_group": 0,
            "attempts": 1,
            "n_images": inf["n_images"],
            "mask_kind_counts": inf["mask_kind_counts"],
            "frozen_state_dict_sha256": frozen_sha,
            "weight_sha_checks_passed": inf["weight_sha_checks_passed"],
            "mean_w_pnp": inf["mean_w_pnp"],
            "infer_seconds": inf["infer_seconds"],
            "server_seconds": server_s,
            "payload_sha256": inf["payload_sha256"],
            "server_response": result,
        }
        out_file = LOGS / f"server_{ds}_pnp_drunet.json"
        out_file.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        ov = result["overall"]
        ledger.append({
            "query_index": len(ledger) + 1,
            "timestamp_utc": ts,
            "dataset": ds,
            "method": "pnp_drunet",
            "status": "ok",
            "attempts": 1,
            "n_images": ov["n"],
            **{m: ov[m] for m in METRICS},
            "log_file": out_file.name,
            "log_sha256": _sha256_file(out_file),
        })
        LEDGER.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
        print(f"[server] {ds}: PSNR={ov['psnr']:.3f} CRPS={ov['crps']:.4f} CalErr={ov['calib_error']:.4f} "
              f"Cov90={ov['coverage_90']:.4f} u_r={ov['unc_err_corr']:.4f}", flush=True)

    _check_main_ledger()
    print(f"Blind pass done: {len(ledger)} server calls recorded in {LEDGER.name}", flush=True)


def _git_show_json(commit: str, path: str) -> tuple[dict[str, Any], str]:
    raw = subprocess.check_output(["git", "-C", str(HERE), "show", f"{commit}:{path}"])
    return json.loads(raw), hashlib.sha256(raw).hexdigest()


def run_compare() -> None:
    methods: dict[str, dict[str, Any]] = {"pnp_drunet": {}, "trust_the_fill": {}, "kalman_rts_fixed": {}}
    sources: dict[str, dict[str, str]] = {"pnp_drunet": {}, "trust_the_fill": {}, "kalman_rts_fixed": {}}
    for ds in DATASETS:
        p = LOGS / f"server_{ds}_pnp_drunet.json"
        methods["pnp_drunet"][ds] = json.loads(p.read_text(encoding="utf-8"))["server_response"]
        sources["pnp_drunet"][ds] = _sha256_file(p)
        q = SPIKE_DIR / "logs" / f"server_{ds}_trust_the_fill.json"
        methods["trust_the_fill"][ds] = json.loads(q.read_text(encoding="utf-8"))["server_response"]
        sources["trust_the_fill"][ds] = _sha256_file(q)
        rec, sha = _git_show_json(KALMAN_FIXED_COMMIT, f"spikes/1.27-trust-the-fill/logs/server_{ds}_kalman_rts_fixed.json")
        methods["kalman_rts_fixed"][ds] = rec["server_response"]
        sources["kalman_rts_fixed"][ds] = sha

    cells = {m: {ds: {mk: {k: methods[m][ds]["by_group"][mk][k] for k in METRICS} for mk in MASK_KINDS}
                 for ds in DATASETS} for m in methods}
    overall = {m: {ds: {k: methods[m][ds]["overall"][k] for k in METRICS} for ds in DATASETS} for m in methods}
    macro = {m: {k: float(np.mean([overall[m][ds][k] for ds in DATASETS])) for k in METRICS} for m in methods}

    def _better(metric: str, a: float, b: float) -> int:
        if metric == "coverage_90":
            a, b = -abs(a - 0.90), -abs(b - 0.90)
        elif metric in ("nrmse", "nmae", "crps", "calib_error"):
            a, b = -a, -b
        return 1 if a > b else (-1 if a < b else 0)

    wins: dict[str, dict[str, dict[str, int]]] = {}
    for ref in ("trust_the_fill", "kalman_rts_fixed"):
        wins[ref] = {}
        for k in METRICS:
            cnt = {"wins": 0, "ties": 0, "losses": 0}
            for ds in DATASETS:
                for mk in MASK_KINDS:
                    r = _better(k, cells["pnp_drunet"][ds][mk][k], cells[ref][ds][mk][k])
                    cnt["wins" if r > 0 else ("losses" if r < 0 else "ties")] += 1
            wins[ref][k] = cnt
    out = {
        "schema_version": "1.27_pnp_drunet_server_comparison_v1",
        "metrics": list(METRICS),
        "comparison_rule": "cell win = strictly better value (higher PSNR/SSIM/Pearson/u_r, lower NRMSE/NMAE/CRPS/CalErr, Cov90 closer to 0.90); exact equality = tie",
        "sources_sha256": sources,
        "kalman_rts_fixed_source": f"git show {KALMAN_FIXED_COMMIT}:spikes/1.27-trust-the-fill/logs/server_<ds>_kalman_rts_fixed.json",
        "macro_mean_over_5_modalities": macro,
        "overall_by_modality": overall,
        "cells_30": cells,
        "pnp_drunet_cell_wins_30": wins,
    }
    path = LOGS / "server_pnp_drunet_comparison.json"
    path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    for m in methods:
        print(m, {k: round(v, 4) for k, v in macro[m].items()})
    print(json.dumps(wins, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description="One-shot blind server evaluation of frozen pnp_drunet.")
    ap.add_argument("--data-dir", help="Directory with the 5 masked <dataset>.npz files and manifests.")
    ap.add_argument("--compare", action="store_true", help="Build the 30-cell comparison JSON (no server calls).")
    args = ap.parse_args()
    if args.compare:
        run_compare()
    elif args.data_dir:
        run_blind(args.data_dir)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
