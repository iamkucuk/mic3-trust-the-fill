#!/usr/bin/env python3
"""Development-server 122-image equal-wrapper control evaluation (`gp_mlfit_pnp_drunet_dpir_hqs8`).

Runs the committed `gp_mlfit_pnp_drunet` control (zero Tier-1 code, ML-fit GP init + analytic GP std,
`gp_matern_2d_mlfit` cutoff bypass) through the exact promoted 8-step `hqs_mode="dpir_hqs8"` wrapper
across all 122 development-server images (`5` calls, `maps_per_group=0`, `1` attempt each) for strict
Rule 5 equal-wrapper parity against promoted `stack_gp_pnp_drunet_dpir_hqs8` and `hier_stack`.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import random
import socket
import statistics
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
BETTER_DIR = HERE.parent
SPIKE_DIR = BETTER_DIR.parent
REPO_DIR = SPIKE_DIR.parent.parent
BETTER_LOGS = BETTER_DIR / "logs"
NEXT_LOGS = BETTER_DIR / "next_dpir_hqs" / "logs"
LOGS = HERE / "logs"
PREDS_DIR = HERE / "preds_122_gp_ctl_hqs8"
LEDGER = LOGS / "server_query_log_gp_ctl_hqs8.json"

DATASETS = ("afm_height", "pfm_amplitude", "topography", "kpfm", "stem")
MASK_KINDS = ("blobs", "cutoff", "dropped_pixels", "lakes", "random_lines", "scan_lines")
N_IMAGES = {"afm_height": 21, "pfm_amplitude": 21, "topography": 51, "kpfm": 10, "stem": 19}
METRICS = ("nrmse", "nmae", "psnr", "ssim", "pearson", "crps", "calib_error", "coverage_90", "unc_err_corr")
METHOD_NAME = "gp_mlfit_pnp_drunet_dpir_hqs8"
CONTROL_3STEP = "gp_mlfit_pnp_drunet"
PROMOTED_NAME = "stack_gp_pnp_drunet_dpir_hqs8"
HIER_NAME = "stack_gp_pnp_drunet_dpir_hqs8_hier_stack"
ANCHOR_NAME = "stack_gp_pnp_drunet"
FROZEN_CTL_COMMIT = "d14eeb26316513aef289ea1ef4c6df7b8a293993"
FROZEN_STATE_SHA256 = "ebafe4afd74c74bdea135380fa1ee6a5e5f24f6260f9dbd4feddb067498ec156"
BOOT_B = 10_000
BOOT_SEED = 20261216

_MODEL: Any = None
_SHA: str = ""
_DATA_CACHE: dict[str, tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]] = {}


def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def _payload_sha256(payload: dict[str, Any]) -> str:
    import numpy as np

    h = hashlib.sha256()
    for k in sorted(payload):
        h.update(k.encode("utf-8"))
        h.update(np.ascontiguousarray(payload[k], dtype=np.float32).tobytes())
    return h.hexdigest()


def _add_paths() -> None:
    for p in (str(SPIKE_DIR), str(SPIKE_DIR / "drunet_fwsp"), str(SPIKE_DIR / "v4_blocker_fixes"), str(BETTER_DIR)):
        if p not in sys.path:
            sys.path.insert(0, p)


def _init_infer_worker(data_dir: str, device: str, weights_path: str | None) -> None:
    global _MODEL, _SHA, _DATA_CACHE
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = "1"
    _add_paths()
    import torch
    torch.set_num_threads(1)
    from drunet_model import load_pretrained_drunet
    import scoring_client as ch

    _MODEL, _SHA, _ = load_pretrained_drunet(device=device, weights_path=weights_path)
    if _SHA != FROZEN_STATE_SHA256:
        raise RuntimeError(f"Loaded DRUNet SHA {_SHA} != {FROZEN_STATE_SHA256}")
    _DATA_CACHE = {ds: ch.load_data(ds, data_dir=data_dir) for ds in DATASETS}


def _infer_one(args: tuple[str, str]) -> dict[str, Any]:
    ds, sid = args
    import numpy as np
    from baselines_v4 import gp_mlfit_pnp_drunet_reconstruct
    from drunet_model import state_dict_sha256

    data, manifest = _DATA_CACHE[ds]
    img = data[sid]["masked"]
    m = data[sid]["mask"].astype(bool)

    if state_dict_sha256(_MODEL) != _SHA:
        raise RuntimeError(f"{ds}/{sid}: pre-image weight SHA mismatch")
    t0 = time.perf_counter()
    mu, sd, meta = gp_mlfit_pnp_drunet_reconstruct(
        img, m, _MODEL, _SHA,
        verify_reset_sha=True,
        return_meta=True,
        hqs_mode="dpir_hqs8",
    )
    dt = time.perf_counter() - t0
    if state_dict_sha256(_MODEL) != _SHA:
        raise RuntimeError(f"{ds}/{sid}: post-image weight SHA mismatch")

    mu64 = np.asarray(mu, dtype=np.float64)
    sd64 = np.asarray(sd, dtype=np.float64)
    if not (np.isfinite(mu64).all() and np.isfinite(sd64).all() and (sd64 >= 0).all()):
        raise RuntimeError(f"{ds}/{sid}: non-finite or negative prediction")

    obs = ~m
    obs_lo_raw = float(np.min(img[obs]))
    obs_hi_raw = float(np.max(img[obs]))
    obs_lo_f32 = float(np.float32(obs_lo_raw))
    obs_hi_f32 = float(np.float32(obs_hi_raw))
    at_bound = int(np.count_nonzero((mu64[m] <= max(obs_lo_raw, obs_lo_f32)) | (mu64[m] >= min(obs_hi_raw, obs_hi_f32))))

    return {
        "dataset": ds,
        "source_id": sid,
        "mask_kind": manifest[sid]["mask_kind"],
        "classified_kind": str(meta["mask_kind"]),
        "seconds": dt,
        "n_missing": int(m.sum()),
        "at_bound_px": at_bound,
        "w_pnp": float(meta["w_pnp"]),
        "use_cal": int(bool(meta.get("use_cal", True))),
        "reset_ok": int(bool(meta["reset_ok"])),
        "hqs_mode": str(meta["hqs_mode"]),
        "mean_m": mu64[m].astype(np.float32),
        "std_m": sd64[m].astype(np.float32),
    }


def phase_infer(data_dir: str, out_dir: Path, workers: int, device: str, weights_path: str | None) -> None:
    if workers < 1 or workers > 6:
        raise ValueError(f"--workers must be in [1, 6], got {workers}")

    sys.modules["gradio_client"] = None  # type: ignore[assignment]

    def _no_net(*_a: Any, **_k: Any) -> None:
        raise RuntimeError("Network access attempted during --phase infer (forbidden).")

    socket.socket.connect = _no_net  # type: ignore[method-assign]
    socket.socket.connect_ex = _no_net  # type: ignore[method-assign]
    socket.create_connection = _no_net  # type: ignore[assignment]

    _add_paths()
    import multiprocessing as mp
    import numpy as np
    import scipy
    import scoring_client as ch
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    tasks: list[tuple[str, str]] = []
    ds_data: dict[str, tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]] = {}
    for ds in DATASETS:
        data, manifest = ch.load_data(ds, data_dir=data_dir)
        if len(data) != N_IMAGES[ds]:
            raise RuntimeError(f"{ds}: expected {N_IMAGES[ds]} images, got {len(data)}")
        ds_data[ds] = (data, manifest)
        for sid in sorted(data):
            tasks.append((ds, sid))

    print(f"=== Dev-Server 122-Image Control Inference ({METHOD_NAME}, n={len(tasks)}, workers={workers}, device={device}) ===", flush=True)
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=ctx,
        initializer=_init_infer_worker,
        initargs=(data_dir, device, weights_path),
    ) as ex:
        for i, res in enumerate(ex.map(_infer_one, tasks), start=1):
            results.append(res)
            if i % 20 == 0 or i == len(tasks):
                print(f"[infer] {i}/{len(tasks)} images done ({time.perf_counter() - t0:.1f}s)", flush=True)
    wall = time.perf_counter() - t0

    by_ds: dict[str, list[dict[str, Any]]] = {ds: [] for ds in DATASETS}
    for r in results:
        by_ds[r["dataset"]].append(r)

    ds_manifest: dict[str, Any] = {}
    for ds in DATASETS:
        data, manifest = ds_data[ds]
        preds: dict[str, dict[str, Any]] = {}
        kinds: dict[str, int] = {}
        t_sum = 0.0
        for r in by_ds[ds]:
            sid = r["source_id"]
            m = data[sid]["mask"].astype(bool)
            mu_full = np.zeros(m.shape, dtype=np.float32)
            sd_full = np.zeros(m.shape, dtype=np.float32)
            mu_full[m] = r["mean_m"]
            sd_full[m] = r["std_m"]
            preds[sid] = {"mean": mu_full, "std": sd_full}
            kinds[manifest[sid]["mask_kind"]] = kinds.get(manifest[sid]["mask_kind"], 0) + 1
            t_sum += float(r["seconds"])
        payload = ch.pack_predictions(preds, data)
        npz_path = out_dir / f"{ds}_{METHOD_NAME}.npz"
        np.savez_compressed(npz_path, **payload)
        ds_manifest[ds] = {
            "npz_file": npz_path.name,
            "npz_sha256": _sha256_file(npz_path),
            "payload_sha256": _payload_sha256(payload),
            "n_images": len(data),
            "mask_kind_counts": dict(sorted(kinds.items())),
            "infer_seconds_sum": round(t_sum, 3),
            "weight_sha_checks_passed": 2 * len(data),
            "at_bound_px": sum(int(r["at_bound_px"]) for r in by_ds[ds]),
            "total_missing_px": sum(int(r["n_missing"]) for r in by_ds[ds]),
        }
        print(f"[pack] {ds} ({len(data)} imgs): sum_t={t_sum:.1f}s payload_sha={ds_manifest[ds]['payload_sha256'][:12]}", flush=True)

    csv_path = out_dir / "infer_122_gp_ctl_hqs8_per_image.csv"
    cols = [
        "dataset", "source_id", "mask_kind", "classified_kind",
        "seconds", "n_missing", "at_bound_px", "w_pnp", "use_cal", "reset_ok", "hqs_mode",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in results:
            w.writerow({k: (repr(float(r[k])) if isinstance(r[k], float) else r[k]) for k in cols})

    meta = {
        "method": METHOD_NAME,
        "hqs_mode": "dpir_hqs8",
        "evidence_level": "development",
        "method_commit": FROZEN_CTL_COMMIT,
        "frozen_state_dict_sha256": FROZEN_STATE_SHA256,
        "host": "remote GPU host",
        "device": device,
        "workers": workers,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "torch": torch.__version__,
        "wall_seconds": wall,
        "n_images_total": len(results),
        "timestamp_utc": _utc(),
        "per_image_csv": csv_path.name,
        "per_image_csv_sha256": _sha256_file(csv_path),
        "datasets": ds_manifest,
    }
    (out_dir / "manifest.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Inference complete in {wall:.1f}s -> {out_dir.name}/manifest.json", flush=True)


def _verify_frozen_code() -> None:
    paths = [
        "spikes/1.27-trust-the-fill/method.py",
        "spikes/1.27-trust-the-fill/backbone.py",
        "spikes/1.27-trust-the-fill/drunet_fwsp/method_drunet_fwsp.py",
        "spikes/1.27-trust-the-fill/v4_blocker_fixes/baselines_v4.py",
    ]
    diff = subprocess.check_output(
        ["git", "-C", str(REPO_DIR), "diff", FROZEN_CTL_COMMIT, "--", *paths],
        text=True,
    )
    if diff.strip():
        raise RuntimeError(f"Solver code differs from frozen commit {FROZEN_CTL_COMMIT[:7]}; refusing server score.")


def phase_score(preds_dir: Path) -> None:
    import numpy as np

    _verify_frozen_code()
    LOGS.mkdir(parents=True, exist_ok=True)
    targets = [LOGS / f"server_{ds}_{METHOD_NAME}.json" for ds in DATASETS] + [LEDGER]
    existing = [p.name for p in targets if p.exists()]
    if existing:
        raise SystemExit(f"Refusing to run: server scoring already recorded ({existing}).")

    manifest = json.loads((preds_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest["method"] != METHOD_NAME or manifest["method_commit"] != FROZEN_CTL_COMMIT:
        raise RuntimeError("Manifest method or commit mismatch.")
    for ds in DATASETS:
        dm = manifest["datasets"][ds]
        npz_path = preds_dir / dm["npz_file"]
        if _sha256_file(npz_path) != dm["npz_sha256"]:
            raise RuntimeError(f"NPZ SHA mismatch for {ds}")
        z = np.load(npz_path)
        payload = {k: z[k] for k in z.files}
        if _payload_sha256(payload) != dm["payload_sha256"]:
            raise RuntimeError(f"Payload SHA mismatch for {ds}")
        for k, arr in payload.items():
            if not np.isfinite(arr).all():
                raise RuntimeError(f"Non-finite entry in {ds}:{k}")
            if k.endswith("__std") and (arr < 0).any():
                raise RuntimeError(f"Negative std in {ds}:{k}")

    _add_paths()
    import scoring_client as ch
    from gradio_client import handle_file

    print(
        f"=== Development-Server Scoring ({METHOD_NAME}, commit={FROZEN_CTL_COMMIT[:12]}, 5 calls, maps_per_group=0) ===",
        flush=True,
    )
    ledger: list[dict[str, Any]] = []
    for ds in DATASETS:
        dm = manifest["datasets"][ds]
        npz_path = preds_dir / dm["npz_file"]
        ts = _utc()
        t0 = time.perf_counter()
        result = ch._server().predict(handle_file(str(npz_path)), ds, 0, api_name="/score")
        server_s = round(time.perf_counter() - t0, 3)
        if isinstance(result, str):
            result = json.loads(result)
        if "error" in result:
            raise RuntimeError(result["error"])
        if result.get("maps"):
            raise RuntimeError(f"{ds}: server returned maps although maps_per_group=0")
        rec = {
            "dataset": ds,
            "method": METHOD_NAME,
            "hqs_mode": "dpir_hqs8",
            "evidence_level": "development",
            "method_commit": FROZEN_CTL_COMMIT,
            "timestamp_utc": ts,
            "scoring_space": ch.SCORING_SPACE,
            "maps_per_group": 0,
            "attempts": 1,
            "n_images": dm["n_images"],
            "mask_kind_counts": dm["mask_kind_counts"],
            "frozen_state_dict_sha256": manifest["frozen_state_dict_sha256"],
            "weight_sha_checks_passed": dm["weight_sha_checks_passed"],
            "infer_seconds": dm["infer_seconds_sum"],
            "server_seconds": server_s,
            "payload_sha256": dm["payload_sha256"],
            "server_response": result,
        }
        out_file = LOGS / f"server_{ds}_{METHOD_NAME}.json"
        out_file.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        ov = result["overall"]
        ledger.append({
            "query_index": len(ledger) + 1,
            "timestamp_utc": ts,
            "dataset": ds,
            "method": METHOD_NAME,
            "method_commit": FROZEN_CTL_COMMIT,
            "evidence_level": "development",
            "status": "ok",
            "attempts": 1,
            "n_images": ov["n"],
            **{k: ov[k] for k in METRICS},
            "log_file": out_file.name,
            "log_sha256": _sha256_file(out_file),
        })
        LEDGER.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
        print(
            f"[server {len(ledger)}/5] {METHOD_NAME:<30} {ds:<13}: "
            f"PSNR={ov['psnr']:5.2f} CRPS={ov['crps']:.4f} CalEr={ov['calib_error']:.4f} "
            f"Cov90={ov['coverage_90']:.4f} u_r={ov['unc_err_corr']:.4f} ({server_s:.2f}s)",
            flush=True,
        )
    print(f"Development-server scoring complete: 5 calls logged in {LEDGER.name}", flush=True)


def _better(metric: str, a: float, b: float) -> int:
    if metric == "coverage_90":
        a, b = -abs(a - 0.90), -abs(b - 0.90)
    elif metric in ("nrmse", "nmae", "crps", "calib_error"):
        a, b = -a, -b
    return 1 if a > b else (-1 if a < b else 0)


def _paired_boot_cells(av: list[float], bv: list[float], metric: str) -> dict[str, Any]:
    diffs = [a - b for a, b in zip(av, bv)]
    n = len(diffs)
    rng = random.Random(BOOT_SEED)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(BOOT_B))
    w = sum(1 for a, b in zip(av, bv) if _better(metric, a, b) > 0)
    l = sum(1 for a, b in zip(av, bv) if _better(metric, a, b) < 0)
    return {
        "diff": _mean(diffs),
        "lo": boots[int(0.025 * BOOT_B)],
        "hi": boots[int(0.975 * BOOT_B)],
        "w": w, "t": n - w - l, "l": l, "n": n,
    }


def _server_path(method: str, ds: str) -> Path:
    if method in (METHOD_NAME, HIER_NAME):
        return LOGS / f"server_{ds}_{method}.json"
    if method == PROMOTED_NAME:
        return NEXT_LOGS / f"server_{ds}_{PROMOTED_NAME}.json"
    return BETTER_LOGS / f"server_{ds}_{method}.json"


def phase_analyze() -> None:
    methods = (HIER_NAME, PROMOTED_NAME, METHOD_NAME, ANCHOR_NAME, CONTROL_3STEP)
    cells: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    macro: dict[str, dict[str, float]] = {}
    by_ds: dict[str, dict[str, dict[str, float]]] = {}
    for m in methods:
        cells[m] = {}
        by_ds[m] = {}
        for ds in DATASETS:
            rec = json.loads(_server_path(m, ds).read_text(encoding="utf-8"))
            resp = rec["server_response"]
            if rec.get("maps_per_group", 0) != 0 or resp.get("maps"):
                raise RuntimeError(f"{m}/{ds}: maps present")
            ov = resp["overall"]
            if int(ov["n"]) != N_IMAGES[ds]:
                raise RuntimeError(f"{m}/{ds}: n mismatch")
            cells[m][ds] = {mk: {k: float(resp["by_group"][mk][k]) for k in METRICS} for mk in MASK_KINDS}
            for k in METRICS:
                gm = _mean([cells[m][ds][mk][k] for mk in MASK_KINDS])
                if not math.isclose(gm, float(ov[k]), rel_tol=1e-9, abs_tol=1e-9):
                    raise RuntimeError(f"{m}/{ds}/{k}: overall != mean(by_group)")
            by_ds[m][ds] = {k: float(ov[k]) for k in METRICS}
        macro[m] = {k: _mean([by_ds[m][ds][k] for ds in DATASETS]) for k in METRICS}

    print("== Development Server 30-Cell Macro (8-Step Equal-Wrapper Parity, development) ==")
    print("method".ljust(42) + "".join(k[:8].rjust(10) for k in METRICS))
    for m in methods:
        print(m.ljust(42) + "".join(f"{macro[m][k]:10.5f}" for k in METRICS))

    pairs = [
        (PROMOTED_NAME, METHOD_NAME),
        (HIER_NAME, METHOD_NAME),
        (METHOD_NAME, CONTROL_3STEP),
    ]
    print(f"\n== Equal-Wrapper Paired 30-Cell Bootstrap (B={BOOT_B}, seed={BOOT_SEED}) ==")
    for a, b in pairs:
        print(f"\n--- {a} - {b} ---")
        print(f"{'metric':14s} {'A':>10s} {'B':>10s} {'diff':>10s} {'CI_lo':>10s} {'CI_hi':>10s}  {'W/T/L':>9s}")
        for k in METRICS:
            av = [cells[a][ds][mk][k] for ds in DATASETS for mk in MASK_KINDS]
            bv = [cells[b][ds][mk][k] for ds in DATASETS for mk in MASK_KINDS]
            r = _paired_boot_cells(av, bv, k)
            print(
                f"{k:14s} {macro[a][k]:10.5f} {macro[b][k]:10.5f} "
                f"{r['diff']:+10.5f} {r['lo']:+10.5f} {r['hi']:+10.5f}  {r['w']:2d}/{r['t']:2d}/{r['l']:2d}"
            )

    noncut = [mk for mk in MASK_KINDS if mk != "cutoff"]
    print(f"\n== 25 Non-Cutoff vs 5 Cutoff Equal-Wrapper Splits (B={BOOT_B}, seed={BOOT_SEED}) ==")
    for a, b in pairs:
        for label, mks in (("non_cutoff_25", noncut), ("cutoff_5", ["cutoff"])):
            parts = []
            for k in ("psnr", "ssim", "crps", "calib_error", "coverage_90", "unc_err_corr"):
                av = [cells[a][ds][mk][k] for ds in DATASETS for mk in mks]
                bv = [cells[b][ds][mk][k] for ds in DATASETS for mk in mks]
                r = _paired_boot_cells(av, bv, k)
                parts.append(f"{k}={r['diff']:+.5f} [{r['lo']:+.5f},{r['hi']:+.5f}] ({r['w']}W/{r['t']}T/{r['l']}L)")
            print(f"{a} - {b} [{label}]: " + "; ".join(parts))

    cutoff_ctl_max = max(
        abs(cells[METHOD_NAME][ds]["cutoff"][k] - cells[CONTROL_3STEP][ds]["cutoff"][k])
        for ds in DATASETS for k in METRICS
    )
    print(f"\ncutoff_max_abs_diff (gp_ctl_hqs8 vs gp_ctl_3step) = {cutoff_ctl_max:.3e}")

    csv_path = LOGS / "infer_122_gp_ctl_hqs8_per_image.csv"
    if csv_path.exists():
        inf_rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
        secs = [float(r["seconds"]) for r in inf_rows]
        at_b = sum(int(r["at_bound_px"]) for r in inf_rows)
        tot_m = sum(int(r["n_missing"]) for r in inf_rows)
        r_ok = sum(int(r["reset_ok"]) for r in inf_rows)
        u_ok = sum(int(r["use_cal"]) for r in inf_rows)
        print(
            f"\n== 122-Image Control Runtime & Integrity ==\n"
            f"  n={len(inf_rows)} reset_ok={r_ok}/{len(inf_rows)} use_cal={u_ok}/{len(inf_rows)} "
            f"mean={_mean(secs):.3f}s median={statistics.median(secs):.3f}s max={max(secs):.3f}s sum={sum(secs):.2f}s | at_bound={at_b}/{tot_m:,}"
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=("infer", "score", "analyze"))
    ap.add_argument("--data-dir", default="data/raw/1.27")
    ap.add_argument("--preds-dir", default=str(PREDS_DIR))
    ap.add_argument("--weights-path", default=None)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.phase == "infer":
        phase_infer(args.data_dir, Path(args.preds_dir), args.workers, args.device, args.weights_path)
    elif args.phase == "score":
        phase_score(Path(args.preds_dir))
    else:
        phase_analyze()


if __name__ == "__main__":
    main()
