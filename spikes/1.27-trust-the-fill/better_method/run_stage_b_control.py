#!/usr/bin/env python3
"""Stage B equal-wrapper decisive control (`gp_mlfit_pnp_drunet` with analytic GP `ana_own`).

Evaluates frozen `gp_mlfit_pnp_drunet` (after restoring `ana_own=gp_sd` / `has_ana_own=True`
in `v4_blocker_fixes/baselines_v4.py:812-838`):
  --phase offline : 396 frozen offline cases (0 server calls, network hard-blocked), writing
                    `logs/offline_396_gp_control_ana_per_case.csv.gz`.
  --phase infer   : 122 blind evaluation images (0 server calls, network hard-blocked), writing
                    `preds_122_gp_control/{ds}_gp_mlfit_pnp_drunet.npz`,
                    `logs/infer_122_gp_control_per_image.csv`, and manifest.
  --phase score   : Single locked blind pass (5 HF Space calls, maps_per_group=0, 1 attempt each,
                    zero retries), refusing to overwrite existing server JSONs, appending rows
                    6..10 to `logs/server_query_log_better.json` without touching rows 1..5.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import io
import json
import os
import platform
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
REPO_DIR = SPIKE_DIR.parent.parent
LOGS = HERE / "logs"
PREDS_DIR = HERE / "preds_122_gp_control"
LEDGER = LOGS / "server_query_log_better.json"

DATASETS = ("afm_height", "pfm_amplitude", "topography", "kpfm", "stem")
N_IMAGES = {"afm_height": 21, "pfm_amplitude": 21, "topography": 51, "kpfm": 10, "stem": 19}
METRICS = ("nrmse", "nmae", "psnr", "ssim", "pearson", "crps", "calib_error", "coverage_90", "unc_err_corr")
METHOD_NAME = "gp_mlfit_pnp_drunet"
FROZEN_STATE_SHA256 = "ebafe4afd74c74bdea135380fa1ee6a5e5f24f6260f9dbd4feddb067498ec156"
EXPECTED_OFFLINE_SHA = "5140730264f16b9afffbba78d7a5a75ff1aa1d9967801470ad82210eeea76421"

_MODEL: Any = None
_SHA: str = ""
_CASES: list[dict[str, Any]] = []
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


def _block_network() -> None:
    sys.modules["gradio_client"] = None  # type: ignore[assignment]

    def _no_net(*_a: Any, **_k: Any) -> None:
        raise RuntimeError("Network access attempted during offline/infer phase (forbidden).")

    socket.socket.connect = _no_net  # type: ignore[method-assign]
    socket.socket.connect_ex = _no_net  # type: ignore[method-assign]
    socket.create_connection = _no_net  # type: ignore[assignment]


def _init_offline_worker(data_dir: str, device: str) -> None:
    global _MODEL, _SHA, _CASES
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[v] = "1"
    _add_paths()
    import torch
    torch.set_num_threads(1)
    from drunet_model import load_pretrained_drunet
    from run_offline_better import build_all_cases

    _MODEL, _SHA, _ = load_pretrained_drunet(device=device)
    if _SHA != FROZEN_STATE_SHA256:
        raise RuntimeError(f"Loaded DRUNet SHA {_SHA} != {FROZEN_STATE_SHA256}")
    _CASES = build_all_cases(data_dir)


def _run_offline_one(idx: int) -> dict[str, Any]:
    from baselines_v4 import gp_mlfit_pnp_drunet_reconstruct
    from run_offline_better import _row

    case = _CASES[idx]
    t0 = time.perf_counter()
    mu, sd, meta = gp_mlfit_pnp_drunet_reconstruct(
        case["masked_in"], case["comb_mask"], _MODEL, _SHA,
        verify_reset_sha=True, return_meta=True,
    )
    dt = time.perf_counter() - t0
    return _row(METHOD_NAME, case, mu, sd, dt, meta)


def phase_offline(data_dir: str, out_csv_gz: Path, workers: int, device: str) -> None:
    _block_network()
    _add_paths()
    import multiprocessing as mp
    from run_offline_better import COLS, build_all_cases, offline_set_sha256

    cases = build_all_cases(data_dir)
    got_sha = offline_set_sha256(cases)
    if got_sha != EXPECTED_OFFLINE_SHA:
        raise RuntimeError(f"Offline set SHA mismatch: {got_sha} != {EXPECTED_OFFLINE_SHA}")

    print(f"=== Stage B Offline 396 Cases ({METHOD_NAME} w/ ana_own, workers={workers}, device={device}) ===", flush=True)
    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=ctx, initializer=_init_offline_worker,
                             initargs=(data_dir, device)) as ex:
        for i, row in enumerate(ex.map(_run_offline_one, range(len(cases))), start=1):
            rows.append(row)
            if i % 40 == 0 or i == len(cases):
                print(f"[offline] {i}/{len(cases)} cases done ({time.perf_counter() - t0:.1f}s)", flush=True)

    out_csv_gz.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=COLS)
    w.writeheader()
    for r in rows:
        w.writerow({k: (repr(float(r[k])) if isinstance(r[k], float) else r[k]) for k in COLS})
    out_csv_gz.write_bytes(gzip.compress(buf.getvalue().encode("utf-8"), mtime=0))
    wall = time.perf_counter() - t0
    print(f"Wrote {out_csv_gz} ({len(rows)} rows, {wall:.1f}s, sha256={_sha256_file(out_csv_gz)})", flush=True)


def _init_infer_worker(data_dir: str, device: str) -> None:
    global _MODEL, _SHA, _DATA_CACHE
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[v] = "1"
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
    from baselines_v4 import gp_mlfit_pnp_drunet_reconstruct
    from drunet_model import state_dict_sha256

    data, manifest = _DATA_CACHE[ds]
    img = data[sid]["masked"]
    m = data[sid]["mask"].astype(bool)

    if state_dict_sha256(_MODEL) != _SHA:
        raise RuntimeError(f"{ds}/{sid}: pre-image weight SHA mismatch")
    t0 = time.perf_counter()
    mu, sd, meta = gp_mlfit_pnp_drunet_reconstruct(
        img, m, _MODEL, _SHA, verify_reset_sha=True, return_meta=True,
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
        "classified_kind": meta.get("mask_kind", ""),
        "seconds": dt,
        "n_missing": int(m.sum()),
        "at_bound_px": at_bound,
        "w_pnp": float(meta.get("w_pnp", 0.0)),
        "use_cal": int(meta.get("use_cal", 1)),
        "reset_ok": int(meta.get("reset_ok", 1)),
        "mean_m": mu64[m].astype(np.float32),
        "std_m": sd64[m].astype(np.float32),
    }


def phase_infer(data_dir: str, out_dir: Path, method_commit: str, workers: int, device: str) -> None:
    _block_network()
    _add_paths()
    import multiprocessing as mp
    import scipy
    import scoring_client as ch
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

    print(f"=== Stage B Blind Inference ({METHOD_NAME} w/ ana_own, n={len(tasks)}, workers={workers}, device={device}) ===", flush=True)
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

    csv_path = out_dir / "infer_122_gp_control_per_image.csv"
    cols = ["dataset", "source_id", "mask_kind", "classified_kind", "seconds", "n_missing", "at_bound_px", "w_pnp", "use_cal", "reset_ok"]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in results:
            w.writerow({k: (repr(float(r[k])) if isinstance(r[k], float) else r[k]) for k in cols})

    meta = {
        "method": METHOD_NAME,
        "method_commit": method_commit,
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
    print(f"Inference complete in {wall:.1f}s -> {out_dir}/manifest.json", flush=True)


def phase_score(preds_dir: Path, expected_commit: str) -> None:
    # Verify frozen control code matches expected_commit with 0 diffs
    paths = [
        "spikes/1.27-trust-the-fill/v4_blocker_fixes/baselines_v4.py",
        "spikes/1.27-trust-the-fill/backbone.py",
        "spikes/1.27-trust-the-fill/drunet_fwsp/method_drunet_fwsp.py",
    ]
    diff = subprocess.check_output(["git", "-C", str(REPO_DIR), "diff", expected_commit, "--", *paths], text=True)
    if diff.strip():
        raise RuntimeError(f"Control code differs from frozen commit {expected_commit[:7]}; refusing blind score.")

    targets = [LOGS / f"server_{ds}_{METHOD_NAME}.json" for ds in DATASETS]
    existing = [p.name for p in targets if p.exists()]
    if existing:
        raise SystemExit(f"Refusing to run: blind scoring already recorded ({existing}).")

    manifest = json.loads((preds_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest["method"] != METHOD_NAME or manifest["method_commit"] != expected_commit:
        raise RuntimeError(f"Manifest mismatch: {manifest['method']} / {manifest['method_commit']}")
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

    ledger = json.loads(LEDGER.read_text(encoding="utf-8"))
    if len(ledger) != 5:
        raise RuntimeError(f"Expected 5 existing rows in {LEDGER.name}, got {len(ledger)}")
    orig_prefix = json.dumps(ledger, indent=2)

    _add_paths()
    import scoring_client as ch
    from gradio_client import handle_file

    print(f"=== Single Locked Blind Pass: Control {METHOD_NAME} (commit={expected_commit[:12]}, 5 calls, maps_per_group=0) ===", flush=True)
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
            "method_commit": expected_commit,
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
            "method_commit": expected_commit,
            "status": "ok",
            "attempts": 1,
            "n_images": ov["n"],
            **{k: ov[k] for k in METRICS},
            "log_file": out_file.name,
            "log_sha256": _sha256_file(out_file),
        })
        assert json.dumps(ledger[:5], indent=2) == orig_prefix
        LEDGER.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
        print(
            f"[server {len(ledger)}/10] {METHOD_NAME:<22} {ds:<13}: "
            f"PSNR={ov['psnr']:5.2f} CRPS={ov['crps']:.4f} CalEr={ov['calib_error']:.4f} "
            f"Cov90={ov['coverage_90']:.4f} u_r={ov['unc_err_corr']:.4f} ({server_s:.2f}s)",
            flush=True,
        )
    print(f"Blind control scoring complete: rows 6..10 appended to {LEDGER.name}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=("offline", "infer", "score"))
    ap.add_argument("--data-dir", default="data/raw/1.27")
    ap.add_argument("--out-csv-gz", default=str(LOGS / "offline_396_gp_control_ana_per_case.csv.gz"))
    ap.add_argument("--preds-dir", default=str(PREDS_DIR))
    ap.add_argument("--method-commit", default="")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.phase == "offline":
        phase_offline(args.data_dir, Path(args.out_csv_gz), args.workers, args.device)
    elif args.phase == "infer":
        if not args.method_commit:
            raise SystemExit("--method-commit is required for --phase infer")
        phase_infer(args.data_dir, Path(args.preds_dir), args.method_commit, args.workers, args.device)
    else:
        if not args.method_commit:
            raise SystemExit("--method-commit is required for --phase score")
        phase_score(Path(args.preds_dir), args.method_commit)


if __name__ == "__main__":
    main()
