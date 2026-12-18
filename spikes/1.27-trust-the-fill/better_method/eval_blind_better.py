#!/usr/bin/env python3
"""Single authorized blind scoring for frozen Candidate 2 (`stack_gp_pnp_drunet`, commit 54aa81b).

Strictly follows PREREG.md section 5 (at most ONE blind scoring in total, only for a single
candidate frozen after clearing its offline pass bar; 5 HF Space calls, maps_per_group=0,
1 attempt each).

Phases:
  --phase infer   : Runs on the remote GPU host (network hard-blocked, 8 workers, CUDA),
                    validates all 122 predictions via `scoring_client.pack_predictions`,
                    and writes packed `.npz` payloads + manifest + per-image timing CSV.
  --phase score   : Submits the 5 pre-validated `.npz` payloads ONCE to HF Space
                    (maps_per_group=0, 1 attempt each), refusing to overwrite any existing log.
  --phase analyze : Recomputes 30-cell blind macro metrics and 30-cell paired bootstrap CIs
                    (B=10,000, seed=20261216, matching `v4_blocker_fixes/replay_v4.py`)
                    against logged blind baselines directly from raw server JSONs.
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
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

HERE = Path(__file__).resolve().parent
SPIKE_DIR = HERE.parent
V4_LOGS = SPIKE_DIR / "v4_blocker_fixes" / "logs"
LOGS = HERE / "logs"
PREDS_DIR = HERE / "preds_122"
LEDGER = LOGS / "server_query_log_better.json"

DATASETS = ("afm_height", "pfm_amplitude", "topography", "kpfm", "stem")
MASK_KINDS = ("blobs", "cutoff", "dropped_pixels", "lakes", "random_lines", "scan_lines")
N_IMAGES = {"afm_height": 21, "pfm_amplitude": 21, "topography": 51, "kpfm": 10, "stem": 19}
METRICS = ("nrmse", "nmae", "psnr", "ssim", "pearson", "crps", "calib_error", "coverage_90", "unc_err_corr")
METHOD_NAME = "stack_gp_pnp_drunet"
FROZEN_METHOD_COMMIT = "54aa81be24192f8bf7cf381884b474c8ad606b4c"
FROZEN_STATE_SHA256 = "ebafe4afd74c74bdea135380fa1ee6a5e5f24f6260f9dbd4feddb067498ec156"
BOOT_B = 10_000
BOOT_SEED = 20261216

_MODEL: Any = None
_SHA: str = ""
_DATA_CACHE: dict[str, tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, Any]]]] = {}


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


def _add_paths() -> None:
    for p in (str(SPIKE_DIR), str(SPIKE_DIR / "drunet_fwsp"), str(SPIKE_DIR / "v4_blocker_fixes"), str(HERE)):
        if p not in sys.path:
            sys.path.insert(0, p)


def _init_infer_worker(data_dir: str, device: str) -> None:
    global _MODEL, _SHA, _DATA_CACHE
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    _add_paths()
    import torch
    torch.set_num_threads(1)
    from drunet_model import load_pretrained_drunet
    import scoring_client as ch

    _MODEL, _SHA, _ = load_pretrained_drunet(device=device)
    if _SHA != FROZEN_STATE_SHA256:
        raise RuntimeError(f"Loaded DRUNet SHA {_SHA} != {FROZEN_STATE_SHA256}")
    _DATA_CACHE = {ds: ch.load_data(ds, data_dir=data_dir) for ds in DATASETS}


def _infer_one(args: tuple[str, str]) -> dict[str, Any]:
    ds, sid = args
    from drunet_model import state_dict_sha256
    from method_drunet_fwsp import reconstruct_stage2_variants
    from stage1_bridge import run_stage1_bundle

    data, manifest = _DATA_CACHE[ds]
    img = data[sid]["masked"]
    m = data[sid]["mask"].astype(bool)

    if state_dict_sha256(_MODEL) != _SHA:
        raise RuntimeError(f"{ds}/{sid}: pre-image weight SHA mismatch")
    t0 = time.perf_counter()
    b = run_stage1_bundle(img, m, stack_gp=True)
    out = reconstruct_stage2_variants(img, m, _MODEL, _SHA, stage1_bundle=b, fwsp_steps=0, verify_reset_sha=True)
    dt = time.perf_counter() - t0
    if state_dict_sha256(_MODEL) != _SHA:
        raise RuntimeError(f"{ds}/{sid}: post-image weight SHA mismatch")

    mu, sd = out["pnp_drunet"]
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
    w_gp = float(b["weights"][b["cand_names"].index("gp_mlfit")]) if "gp_mlfit" in b["cand_names"] else float("nan")

    return {
        "dataset": ds,
        "source_id": sid,
        "mask_kind": manifest[sid]["mask_kind"],
        "classified_kind": b["mask_kind"],
        "seconds": dt,
        "n_missing": int(m.sum()),
        "at_bound_px": at_bound,
        "w_gp": w_gp,
        "w_pnp": float(out["meta"]["w_pnp"]),
        "use_cal": int(b["use_cal"]),
        "reset_ok": int(out["meta"]["reset_ok"]),
        "mean_m": mu64[m].astype(np.float32),
        "std_m": sd64[m].astype(np.float32),
    }


def phase_infer(data_dir: str, out_dir: Path, workers: int, device: str) -> None:
    # Hard-block network during inference
    sys.modules["gradio_client"] = None  # type: ignore[assignment]

    def _no_net(*_a: Any, **_k: Any) -> None:
        raise RuntimeError("Network access attempted during --phase infer (forbidden).")

    socket.socket.connect = _no_net  # type: ignore[method-assign]
    socket.socket.connect_ex = _no_net  # type: ignore[method-assign]
    socket.create_connection = _no_net  # type: ignore[assignment]

    _add_paths()
    import multiprocessing as mp
    import scoring_client as ch
    import scipy
    import torch

    out_dir.mkdir(parents=True, exist_ok=True)
    tasks: list[tuple[str, str]] = []
    ds_data: dict[str, tuple[dict[str, dict[str, np.ndarray]], dict[str, dict[str, Any]]]] = {}
    for ds in DATASETS:
        data, manifest = ch.load_data(ds, data_dir=data_dir)
        if len(data) != N_IMAGES[ds]:
            raise RuntimeError(f"{ds}: expected {N_IMAGES[ds]} images, got {len(data)}")
        ds_data[ds] = (data, manifest)
        for sid in sorted(data):
            tasks.append((ds, sid))

    print(f"=== Blind Inference ({METHOD_NAME}, n={len(tasks)}, workers={workers}, device={device}) ===", flush=True)
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_init_infer_worker,
                             initargs=(data_dir, device)) as ex:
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
        preds: dict[str, dict[str, np.ndarray]] = {}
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

    csv_path = out_dir / "infer_122_per_image.csv"
    cols = ["dataset", "source_id", "mask_kind", "classified_kind", "seconds", "n_missing", "at_bound_px", "w_gp", "w_pnp", "use_cal", "reset_ok"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in results:
            w.writerow({k: (repr(float(r[k])) if isinstance(r[k], float) else r[k]) for k in cols})

    meta = {
        "method": METHOD_NAME,
        "method_commit": FROZEN_METHOD_COMMIT,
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


def _verify_frozen_method_code() -> None:
    """Confirm solver files match the frozen scored commit (allowing only documented post-freeze fail-loud/control/shape-dispatch commits)."""
    paths = [
        "spikes/1.27-trust-the-fill/method.py",
        "spikes/1.27-trust-the-fill/stem_lockin.py",
        "spikes/1.27-trust-the-fill/drunet_fwsp/stage1_bridge.py",
    ]
    diff = subprocess.check_output(["git", "-C", str(SPIKE_DIR.parent.parent), "diff", FROZEN_METHOD_COMMIT, "--", *paths], text=True)
    if diff.strip():
        raise RuntimeError(f"Core candidate solver code differs from frozen commit {FROZEN_METHOD_COMMIT[:7]}; refusing blind score.")
    # Documented zero-diff-on-square-real-scans post-freeze commits:
    # - backbone.py: fail-loud zero-variance guard at 635bbd6 (0/122 blind, 0/396 offline triggers)
    # - baselines_v4.py: restored ana_own=gp_sd for gp_mlfit_pnp_drunet at ca68fc5 (0 diff on candidate)
    # - method_drunet_fwsp.py: non-square H!=W TTA shape dispatch at e1e905e (0 diff on square images)
    diff_guard = subprocess.check_output(
        ["git", "-C", str(SPIKE_DIR.parent.parent), "diff", "e1e905e", "--",
         "spikes/1.27-trust-the-fill/backbone.py",
         "spikes/1.27-trust-the-fill/v4_blocker_fixes/baselines_v4.py",
         "spikes/1.27-trust-the-fill/drunet_fwsp/method_drunet_fwsp.py"],
        text=True,
    )
    if diff_guard.strip():
        raise RuntimeError("backbone.py, baselines_v4.py, or method_drunet_fwsp.py differs from frozen commit e1e905e; refusing blind score.")


def phase_score(preds_dir: Path) -> None:
    _verify_frozen_method_code()
    LOGS.mkdir(parents=True, exist_ok=True)
    targets = [LOGS / f"server_{ds}_{METHOD_NAME}.json" for ds in DATASETS] + [LEDGER]
    existing = [p.name for p in targets if p.exists()]
    if existing:
        raise SystemExit(f"Refusing to run: blind scoring already recorded ({existing}).")

    manifest_path = preds_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest["method"] != METHOD_NAME or manifest["method_commit"] != FROZEN_METHOD_COMMIT:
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

    print(f"=== Single Locked Blind Scoring ({METHOD_NAME}, commit={FROZEN_METHOD_COMMIT[:12]}, 5 calls, maps_per_group=0) ===", flush=True)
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
            "method_commit": FROZEN_METHOD_COMMIT,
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
            "method_commit": FROZEN_METHOD_COMMIT,
            "status": "ok",
            "attempts": 1,
            "n_images": ov["n"],
            **{k: ov[k] for k in METRICS},
            "log_file": out_file.name,
            "log_sha256": _sha256_file(out_file),
        })
        LEDGER.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
        print(
            f"[server {len(ledger)}/5] {METHOD_NAME:<20} {ds:<13}: "
            f"PSNR={ov['psnr']:5.2f} CRPS={ov['crps']:.4f} CalEr={ov['calib_error']:.4f} "
            f"Cov90={ov['coverage_90']:.4f} u_r={ov['unc_err_corr']:.4f} ({server_s:.2f}s)",
            flush=True,
        )
    print(f"Blind scoring complete: 5 calls logged in {LEDGER.name}", flush=True)


def _better(metric: str, a: float, b: float) -> int:
    if metric == "coverage_90":
        a, b = -abs(a - 0.90), -abs(b - 0.90)
    elif metric in ("nrmse", "nmae", "crps", "calib_error"):
        a, b = -a, -b
    return 1 if a > b else (-1 if a < b else 0)


def _paired_boot(av: list[float], bv: list[float], metric: str) -> dict[str, Any]:
    diffs = [a - b for a, b in zip(av, bv)]
    n = len(diffs)
    rng = random.Random(BOOT_SEED)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(BOOT_B))
    w = sum(1 for a, b in zip(av, bv) if _better(metric, a, b) > 0)
    l = sum(1 for a, b in zip(av, bv) if _better(metric, a, b) < 0)
    t = n - w - l
    return {
        "diff": sum(diffs) / n,
        "lo": boots[int(0.025 * BOOT_B)],
        "hi": boots[int(0.975 * BOOT_B)],
        "w": w, "t": t, "l": l, "n": n,
    }


def _blind_path(method: str, ds: str) -> Path:
    if method == METHOD_NAME:
        return LOGS / f"server_{ds}_{METHOD_NAME}.json"
    if method in ("pnp_drunet_v4", "trust_the_fill_v4", "gp_matern_2d_mlfit", "biharmonic_pnp_drunet_eqcut"):
        return V4_LOGS / f"server_{ds}_{method}.json"
    if method == "kalman_rts_fixed_spatial_uq":
        return SPIKE_DIR / "fairness_equal_uq" / "logs" / f"server_{ds}_{method}.json"
    if method == "kalman_rts_fixed":
        return SPIKE_DIR / "logs" / f"server_{ds}_{method}.json"
    raise ValueError(method)


def phase_analyze() -> None:
    methods = (
        METHOD_NAME,
        "pnp_drunet_v4",
        "gp_matern_2d_mlfit",
        "trust_the_fill_v4",
        "biharmonic_pnp_drunet_eqcut",
        "kalman_rts_fixed_spatial_uq",
        "kalman_rts_fixed",
    )
    cells: dict[str, dict[str, dict[str, dict[str, float]]]] = {}
    macro: dict[str, dict[str, float]] = {}
    by_ds: dict[str, dict[str, dict[str, float]]] = {}
    for m in methods:
        cells[m] = {}
        by_ds[m] = {}
        for ds in DATASETS:
            rec = json.loads(_blind_path(m, ds).read_text(encoding="utf-8"))
            resp = rec["server_response"]
            if rec.get("maps_per_group", 0) != 0 or resp.get("maps"):
                raise RuntimeError(f"{m}/{ds}: maps present")
            ov = resp["overall"]
            if int(ov["n"]) != N_IMAGES[ds]:
                raise RuntimeError(f"{m}/{ds}: n mismatch")
            cells[m][ds] = {mk: {k: float(resp["by_group"][mk][k]) for k in METRICS} for mk in MASK_KINDS}
            for k in METRICS:
                gm = sum(cells[m][ds][mk][k] for mk in MASK_KINDS) / 6.0
                if not math.isclose(gm, float(ov[k]), rel_tol=1e-9, abs_tol=1e-9):
                    raise RuntimeError(f"{m}/{ds}/{k}: overall != mean(by_group)")
            by_ds[m][ds] = {k: float(ov[k]) for k in METRICS}
        macro[m] = {k: sum(by_ds[m][ds][k] for ds in DATASETS) / 5.0 for k in METRICS}

    print("== Blind Server Macro (mean over 30 dataset x mask cells, 122 images) ==")
    print("method".ljust(28) + "".join(k[:8].rjust(10) for k in METRICS))
    for m in methods:
        print(m.ljust(28) + "".join(f"{macro[m][k]:10.5f}" for k in METRICS))

    pairs = [
        (METHOD_NAME, "gp_matern_2d_mlfit"),
        (METHOD_NAME, "pnp_drunet_v4"),
        (METHOD_NAME, "trust_the_fill_v4"),
        (METHOD_NAME, "biharmonic_pnp_drunet_eqcut"),
        (METHOD_NAME, "kalman_rts_fixed_spatial_uq"),
        (METHOD_NAME, "kalman_rts_fixed"),
        ("pnp_drunet_v4", "gp_matern_2d_mlfit"),
    ]
    boot: dict[str, Any] = {}
    print(f"\n== Blind Paired 30-Cell Bootstrap (B={BOOT_B}, seed={BOOT_SEED}) ==")
    for a, b in pairs:
        pkey = f"{a} - {b}"
        boot[pkey] = {}
        parts = []
        for k in ("psnr", "crps", "calib_error", "coverage_90", "unc_err_corr"):
            av = [cells[a][ds][mk][k] for ds in DATASETS for mk in MASK_KINDS]
            bv = [cells[b][ds][mk][k] for ds in DATASETS for mk in MASK_KINDS]
            r = _paired_boot(av, bv, k)
            boot[pkey][k] = r
            parts.append(f"{k}={r['diff']:+.5f} [{r['lo']:+.5f},{r['hi']:+.5f}] ({r['w']}/{r['n']})")
        print(f"{pkey}: " + "; ".join(parts))

    # Non-cutoff (25 cells) vs cutoff (5 cells)
    split_res: dict[str, Any] = {}
    print("\n== Blind 25 Non-Cutoff vs 5 Cutoff Cells ==")
    for a, b in ((METHOD_NAME, "gp_matern_2d_mlfit"), (METHOD_NAME, "pnp_drunet_v4")):
        pkey = f"{a} - {b}"
        split_res[pkey] = {}
        for name, mks in (("non_cutoff_25", [mk for mk in MASK_KINDS if mk != "cutoff"]), ("cutoff_5", ["cutoff"])):
            split_res[pkey][name] = {}
            for k in ("psnr", "crps"):
                av = [cells[a][ds][mk][k] for ds in DATASETS for mk in mks]
                bv = [cells[b][ds][mk][k] for ds in DATASETS for mk in mks]
                split_res[pkey][name][k] = _paired_boot(av, bv, k)
            rp = split_res[pkey][name]["psnr"]
            rc = split_res[pkey][name]["crps"]
            print(f"{pkey} [{name}]: PSNR {rp['diff']:+.4f} [{rp['lo']:+.4f},{rp['hi']:+.4f}] ({rp['w']}/{rp['n']}); "
                  f"CRPS {rc['diff']:+.5f} [{rc['lo']:+.5f},{rc['hi']:+.5f}] ({rc['w']}/{rc['n']})")

    # Blueprint's 5 key diagnostic cells
    diag_cells = [
        ("afm_height", "scan_lines"), ("afm_height", "blobs"), ("afm_height", "dropped_pixels"),
        ("afm_height", "lakes"), ("pfm_amplitude", "blobs"), ("stem", "cutoff"),
    ]
    print("\n== Key Diagnostic Blind Cells (PSNR dB) ==")
    diag: dict[str, Any] = {}
    for ds, mk in diag_cells:
        c_gp = cells["gp_matern_2d_mlfit"][ds][mk]["psnr"]
        c_t2 = cells["pnp_drunet_v4"][ds][mk]["psnr"]
        c_c2 = cells[METHOD_NAME][ds][mk]["psnr"]
        diag[f"{ds}/{mk}"] = {"gp_mlfit": c_gp, "pnp_drunet_v4": c_t2, METHOD_NAME: c_c2,
                              "c2_minus_gp": c_c2 - c_gp, "c2_minus_t2": c_c2 - c_t2}
        print(f"  {ds}/{mk:<15}: GP={c_gp:6.2f}  T2={c_t2:6.2f}  Cand2={c_c2:6.2f}  (C2-GP={c_c2-c_gp:+.2f}, C2-T2={c_c2-c_t2:+.2f})")

    out = {
        "method": METHOD_NAME,
        "method_commit": FROZEN_METHOD_COMMIT,
        "boot_b": BOOT_B,
        "boot_seed": BOOT_SEED,
        "macro": macro,
        "by_dataset": by_ds,
        "paired_boot_30": boot,
        "split_25_5": split_res,
        "diagnostic_cells": diag,
    }
    out_path = LOGS / "blind_analysis.json"
    out_path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\nWrote {out_path.name}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=("infer", "score", "analyze"))
    ap.add_argument("--data-dir", default="data/raw/1.27")
    ap.add_argument("--preds-dir", default=str(PREDS_DIR))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.phase == "infer":
        phase_infer(args.data_dir, Path(args.preds_dir), args.workers, args.device)
    elif args.phase == "score":
        phase_score(Path(args.preds_dir))
    else:
        phase_analyze()


if __name__ == "__main__":
    main()
