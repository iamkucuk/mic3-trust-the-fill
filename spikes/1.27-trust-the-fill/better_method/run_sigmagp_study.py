#!/usr/bin/env python3
"""Same-host equal-footing runner for 1.27 side study `sigma-gp` (PREREG_SIGMAGP.md).

Strictly development evaluation (0 hidden-truth server calls, network blocked at import).
Runs the three pre-registered arms on the same host and run:
  1. `stack_gp_pnp_drunet`          (frozen anchor 649bfaa, use_gp_unc_feats=False)
  2. `stack_gp_pnp_drunet_sigmagp`  (variant, use_gp_unc_feats=True)
  3. `gp_mlfit_pnp_drunet`          (equal-wrapper control with ana_own=gp_sd)

Supports streaming JSONL checkpointing, phased `--arms-group {all,stack,control}` execution,
and graceful `--deadline-unix` shutdown with sliding-window future submission so zero worker
processes linger past a quiet-window cutoff.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import gzip
import hashlib
import io
import json
import os
import socket
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from pathlib import Path
from typing import Any

# Hard network block before importing solver modules
sys.modules["gradio_client"] = None  # type: ignore[assignment]


def _no_network(*_a: Any, **_k: Any) -> None:
    raise RuntimeError("Network access attempted inside run_sigmagp_study.py (forbidden).")


socket.socket.connect = _no_network  # type: ignore[method-assign]
socket.socket.connect_ex = _no_network  # type: ignore[method-assign]
socket.create_connection = _no_network  # type: ignore[assignment]

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np  # noqa: E402
from scipy.ndimage import distance_transform_edt  # noqa: E402
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
SPIKE_DIR = HERE.parent
for _p in (str(SPIKE_DIR), str(SPIKE_DIR / "drunet_fwsp"), str(SPIKE_DIR / "v4_blocker_fixes"), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from backbone import classify_mask_geometry, detect_bragg_periodicity, normalize_observed  # noqa: E402
from baselines_v4 import gp_mlfit_pnp_drunet_reconstruct  # noqa: E402
from drunet_model import load_pretrained_drunet  # noqa: E402
from local_val import DATASETS, build_val_cases  # noqa: E402
from method_drunet_fwsp import reconstruct_stage2_variants  # noqa: E402
from metrics import METRICS, score_image  # noqa: E402
from stage1_bridge import run_stage1_bundle  # noqa: E402

EXPECTED_OFFLINE_SHA256 = "5140730264f16b9afffbba78d7a5a75ff1aa1d9967801470ad82210eeea76421"
EXPECTED_DRUNET_SHA256 = "ebafe4afd74c74bdea135380fa1ee6a5e5f24f6260f9dbd4feddb067498ec156"
MAR_REGIMES = ("tilted_dropouts_35", "elliptical_voids", "cutoff_22")
ALL_OOD_REGIMES = ("tilted_dropouts_35", "elliptical_voids", "cutoff_22", "mnar_sigmoid_20")
ARMS = ("stack_gp_pnp_drunet", "stack_gp_pnp_drunet_sigmagp", "gp_mlfit_pnp_drunet")
OFFLINE_COLS = [
    "arm", "dataset", "case_id", "source_id", "mask_kind", "classified_kind",
    "seconds", "max_abs_dmu", "max_abs_dsd",
] + list(METRICS) + ["n_edge", "n_interior", "cov90_edge", "cov90_interior", "meta_json"]
OOD_COLS = [
    "case_id", "scan_id", "group", "regime", "H", "W", "miss_frac", "eval_px",
    "classified_kind", "bragg_p2", "is_periodic", "method", "seconds",
    "max_abs_dmu", "max_abs_dsd", "rmse_native", "mean_sd_native",
] + list(METRICS)

_W_CASES: list[dict[str, Any]] = []
_W_NPZ: Any = None
_W_MODEL: Any = None
_W_SHA: str = ""


def _arr_sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def _file_sha(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_all_offline_cases(data_dir: str) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for ds in DATASETS:
        cases.extend(build_val_cases(ds, data_dir=data_dir))
    if len(cases) != 396:
        raise RuntimeError(f"Expected 396 offline cases, got {len(cases)}")
    h = hashlib.sha256()
    for c in cases:
        h.update(c["id"].encode("utf-8"))
        h.update(np.packbits(c["comb_mask"]).tobytes())
        h.update(np.packbits(c["eval_mask"]).tobytes())
        h.update(np.ascontiguousarray(c["true_img"], dtype=np.float64).tobytes())
        h.update(repr(float(c["data_range"])).encode("utf-8"))
    got = h.hexdigest()
    if got != EXPECTED_OFFLINE_SHA256:
        raise RuntimeError(f"Offline 396-case SHA mismatch: got {got}, expected {EXPECTED_OFFLINE_SHA256}")
    return cases


def _edge_interior(case: dict[str, Any], mu: np.ndarray, sd: np.ndarray) -> dict[str, Any]:
    """Exact match to run_offline_better._edge_interior and edge_interior_cov90_396.csv."""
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


def _check_finite(arm: str, case_id: str, mu: np.ndarray, sd: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu64 = np.asarray(mu, dtype=np.float64)
    sd64 = np.asarray(sd, dtype=np.float64)
    if not (np.isfinite(mu64[mask]).all() and np.isfinite(sd64[mask]).all()):
        raise RuntimeError(f"Non-finite output for {arm} on {case_id}")
    if (sd64[mask] < 0.0).any():
        raise RuntimeError(f"Negative std for {arm} on {case_id}")
    return mu64, sd64


def _init_offline_worker(data_dir: str, device: str) -> None:
    global _W_CASES, _W_MODEL, _W_SHA
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    _W_CASES = build_all_offline_cases(data_dir)
    _W_MODEL, _W_SHA, _ = load_pretrained_drunet(device=device)
    if _W_SHA != EXPECTED_DRUNET_SHA256:
        raise RuntimeError(f"DRUNet SHA mismatch: got {_W_SHA}, expected {EXPECTED_DRUNET_SHA256}")


def _run_offline_case(task: tuple[int, str]) -> list[dict[str, Any]]:
    idx, arms_group = task
    case = _W_CASES[idx]
    img, m = case["masked_in"], case["comb_mask"]
    cid = case["id"]
    rows: list[dict[str, Any]] = []

    if arms_group in ("all", "stack"):
        t0 = time.perf_counter()
        b = run_stage1_bundle(img, m, stack_gp=True)
        out = reconstruct_stage2_variants(
            img, m, _W_MODEL, _W_SHA,
            stage1_bundle=b, fwsp_steps=0, verify_reset_sha=True,
            use_gp_unc_feats=False, also_eval_sigmagp=True,
        )
        dt_stack = time.perf_counter() - t0
        mu_frz, sd_frz = _check_finite("stack_gp_pnp_drunet", cid, *out["pnp_drunet"], m)
        mu_var, sd_var = _check_finite("stack_gp_pnp_drunet_sigmagp", cid, *out["pnp_drunet_sigmagp"], m)
        max_abs_dmu = float(np.max(np.abs(mu_var - mu_frz)))
        max_abs_dsd = float(np.max(np.abs(sd_var - sd_frz)))
        meta_stack = {
            "mask_kind": b["mask_kind"],
            "use_cal": int(b["use_cal"]),
            "w_pnp": float(out["meta"]["w_pnp"]),
            "reset_ok": int(out["meta"]["reset_ok"]),
            "used_fallback_cal": int(out["meta"]["used_fallback_cal"]),
        }
        for arm, mu, sd, dmu, dsd in (
            ("stack_gp_pnp_drunet", mu_frz, sd_frz, 0.0, 0.0),
            ("stack_gp_pnp_drunet_sigmagp", mu_var, sd_var, max_abs_dmu, max_abs_dsd),
        ):
            sc = score_image(case["true_img"], mu, sd, case["eval_mask"], data_range=case["data_range"])
            ei = _edge_interior(case, mu, sd)
            rows.append({
                "arm": arm,
                "dataset": case["dataset"],
                "case_id": cid,
                "source_id": case["source_id"],
                "mask_kind": case["mask_kind"],
                "classified_kind": meta_stack["mask_kind"],
                "seconds": dt_stack,
                "max_abs_dmu": dmu,
                "max_abs_dsd": dsd,
                **sc,
                **ei,
                "meta_json": json.dumps(meta_stack, sort_keys=True, default=float),
            })

    if arms_group in ("all", "control"):
        t1 = time.perf_counter()
        mu_ctl_raw, sd_ctl_raw, meta_ctl = gp_mlfit_pnp_drunet_reconstruct(
            img, m, _W_MODEL, _W_SHA, verify_reset_sha=True, return_meta=True
        )
        dt_ctl = time.perf_counter() - t1
        mu_ctl, sd_ctl = _check_finite("gp_mlfit_pnp_drunet", cid, mu_ctl_raw, sd_ctl_raw, m)
        sc = score_image(case["true_img"], mu_ctl, sd_ctl, case["eval_mask"], data_range=case["data_range"])
        ei = _edge_interior(case, mu_ctl, sd_ctl)
        rows.append({
            "arm": "gp_mlfit_pnp_drunet",
            "dataset": case["dataset"],
            "case_id": cid,
            "source_id": case["source_id"],
            "mask_kind": case["mask_kind"],
            "classified_kind": meta_ctl.get("mask_kind", ""),
            "seconds": dt_ctl,
            "max_abs_dmu": float("nan"),
            "max_abs_dsd": float("nan"),
            **sc,
            **ei,
            "meta_json": json.dumps(meta_ctl, sort_keys=True, default=float),
        })
    return rows


def _init_ood_worker(npz_path: str, device: str) -> None:
    global _W_NPZ, _W_MODEL, _W_SHA
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    _W_NPZ = np.load(npz_path)
    _W_MODEL, _W_SHA, _ = load_pretrained_drunet(device=device)
    if _W_SHA != EXPECTED_DRUNET_SHA256:
        raise RuntimeError(f"DRUNet SHA mismatch: got {_W_SHA}, expected {EXPECTED_DRUNET_SHA256}")


def _run_ood_case(task: tuple[dict[str, Any], str]) -> list[dict[str, Any]]:
    meta, arms_group = task
    sid = meta["scan_id"]
    kind = meta["regime"]
    cid = f"{sid}:{kind}"
    truth = np.asarray(_W_NPZ[f"{sid}__truth"], dtype=np.float64)
    mask = np.asarray(_W_NPZ[f"{sid}__{kind}"], dtype=bool)
    img_in = np.where(mask, np.nan, truth).astype(np.float32)

    classified_kind = classify_mask_geometry(mask)
    bragg = detect_bragg_periodicity(img_in, mask)
    base = {
        "case_id": cid,
        "scan_id": sid,
        "group": meta["group"],
        "regime": kind,
        "H": int(truth.shape[0]),
        "W": int(truth.shape[1]),
        "miss_frac": float(mask.mean()),
        "eval_px": int(mask.sum()),
        "classified_kind": classified_kind,
        "bragg_p2": float(bragg["p2"]),
        "is_periodic": int(bool(bragg["is_periodic"])),
    }

    rows: list[dict[str, Any]] = []
    if arms_group in ("all", "stack"):
        t0 = time.perf_counter()
        b = run_stage1_bundle(img_in, mask, stack_gp=True)
        out = reconstruct_stage2_variants(
            img_in, mask, _W_MODEL, _W_SHA,
            stage1_bundle=b, fwsp_steps=0, verify_reset_sha=True,
            use_gp_unc_feats=False, also_eval_sigmagp=True,
        )
        dt_stack = time.perf_counter() - t0
        mu_frz, sd_frz = _check_finite("stack_gp_pnp_drunet", cid, *out["pnp_drunet"], mask)
        mu_var, sd_var = _check_finite("stack_gp_pnp_drunet_sigmagp", cid, *out["pnp_drunet_sigmagp"], mask)
        max_abs_dmu = float(np.max(np.abs(mu_var - mu_frz)))
        max_abs_dsd = float(np.max(np.abs(sd_var - sd_frz)))
        for arm, mu, sd, dmu, dsd in (
            ("stack_gp_pnp_drunet", mu_frz, sd_frz, 0.0, 0.0),
            ("stack_gp_pnp_drunet_sigmagp", mu_var, sd_var, max_abs_dmu, max_abs_dsd),
        ):
            sc = score_image(truth, mu, sd, mask, data_range=None)
            rows.append({
                **base,
                "method": arm,
                "seconds": dt_stack,
                "max_abs_dmu": dmu,
                "max_abs_dsd": dsd,
                "rmse_native": float(np.sqrt(np.mean((truth[mask] - mu[mask]) ** 2))),
                "mean_sd_native": float(np.mean(sd[mask])),
                **{m: float(sc[m]) for m in METRICS},
            })

    if arms_group in ("all", "control"):
        t1 = time.perf_counter()
        mu_ctl_raw, sd_ctl_raw = gp_mlfit_pnp_drunet_reconstruct(
            img_in, mask, _W_MODEL, _W_SHA, verify_reset_sha=True, return_meta=False
        )
        dt_ctl = time.perf_counter() - t1
        mu_ctl, sd_ctl = _check_finite("gp_mlfit_pnp_drunet", cid, mu_ctl_raw, sd_ctl_raw, mask)
        sc = score_image(truth, mu_ctl, sd_ctl, mask, data_range=None)
        rows.append({
            **base,
            "method": "gp_mlfit_pnp_drunet",
            "seconds": dt_ctl,
            "max_abs_dmu": float("nan"),
            "max_abs_dsd": float("nan"),
            "rmse_native": float(np.sqrt(np.mean((truth[mask] - mu_ctl[mask]) ** 2))),
            "mean_sd_native": float(np.mean(sd_ctl[mask])),
            **{m: float(sc[m]) for m in METRICS},
        })
    return rows


def _write_csv_gz(path: Path, cols: list[str], rows: list[dict[str, Any]]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as raw_f:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, compresslevel=9, mtime=0) as gz_f:
            with io.TextIOWrapper(gz_f, encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(cols)
                for r in rows:
                    w.writerow([repr(r[c]) if isinstance(r[c], float) else r[c] for c in cols])
    return _file_sha(path)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _run_sliding_pool(
    tasks: list[Any],
    worker_fn: Any,
    init_fn: Any,
    init_args: tuple[Any, ...],
    workers: int,
    ckpt_path: Path | None,
    deadline_unix: float,
    log_every: int,
    label: str,
    t_start: float,
) -> tuple[list[dict[str, Any]], bool]:
    """Run tasks with a sliding window of `workers` in-flight futures and per-case JSONL checkpointing."""
    new_rows: list[dict[str, Any]] = []
    stopped_early = False
    ckpt_f = ckpt_path.open("a", encoding="utf-8") if ckpt_path is not None else None
    try:
        with ProcessPoolExecutor(max_workers=workers, initializer=init_fn, initargs=init_args) as ex:
            it = iter(tasks)
            in_flight = set()

            def _submit_next() -> bool:
                if deadline_unix > 0 and time.time() >= deadline_unix:
                    return False
                try:
                    t = next(it)
                except StopIteration:
                    return False
                in_flight.add(ex.submit(worker_fn, t))
                return True

            for _ in range(workers):
                if not _submit_next():
                    break

            done = 0
            while in_flight:
                finished, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                for fut in finished:
                    case_rows = fut.result()
                    new_rows.extend(case_rows)
                    if ckpt_f is not None:
                        for r in case_rows:
                            ckpt_f.write(json.dumps(r, allow_nan=True) + "\n")
                        ckpt_f.flush()
                    done += 1
                    if done % log_every == 0 or done == len(tasks):
                        el = time.perf_counter() - t_start
                        r0 = case_rows[0]
                        arm_k = r0.get("arm", r0.get("method", ""))
                        print(
                            f"[{label} {done:3d}/{len(tasks)}] {el:6.1f}s | last={r0['case_id']} ({arm_k}) "
                            f"u_r={r0['unc_err_corr']:.4f} dmu={r0['max_abs_dmu']}",
                            flush=True,
                        )
                    if not _submit_next():
                        if deadline_unix > 0 and time.time() >= deadline_unix:
                            stopped_early = True
            if done < len(tasks):
                stopped_early = True
    finally:
        if ckpt_f is not None:
            ckpt_f.close()
    return new_rows, stopped_early


def run_parity_checks(data_dir: str, device: str) -> None:
    torch.set_num_threads(1)
    model, sha, _ = load_pretrained_drunet(device=device)
    if sha != EXPECTED_DRUNET_SHA256:
        raise RuntimeError(f"DRUNet SHA mismatch: {sha}")
    cases = build_all_offline_cases(data_dir)
    wanted = [
        ("afm_height", "lakes"),
        ("pfm_amplitude", "blobs"),
        ("topography", "scan_lines"),
        ("kpfm", "dropped_pixels"),
        ("stem", "random_lines"),
        ("afm_height", "cutoff"),
    ]
    picked = [next(x for x in cases if x["dataset"] == ds and x["mask_kind"] == mk) for ds, mk in wanted]

    print("=== PARITY CHECK: independent reconstruct_stage2_variants calls vs also_eval_sigmagp ===", flush=True)
    for c in picked:
        img, m = c["masked_in"], c["comb_mask"]
        b1 = run_stage1_bundle(img, m, stack_gp=True)
        o_frz = reconstruct_stage2_variants(img, m, model, sha, stage1_bundle=b1, fwsp_steps=0, use_gp_unc_feats=False)
        o_var = reconstruct_stage2_variants(img, m, model, sha, stage1_bundle=b1, fwsp_steps=0, use_gp_unc_feats=True)
        o_both = reconstruct_stage2_variants(img, m, model, sha, stage1_bundle=b1, fwsp_steps=0, use_gp_unc_feats=False, also_eval_sigmagp=True)

        mu_f, sd_f = o_frz["pnp_drunet"]
        mu_v, sd_v = o_var["pnp_drunet"]
        mu_bf, sd_bf = o_both["pnp_drunet"]
        mu_bv, sd_bv = o_both["pnp_drunet_sigmagp"]

        d_mu_fv = float(np.max(np.abs(mu_v.astype(np.float64) - mu_f.astype(np.float64))))
        d_mu_bf = float(np.max(np.abs(mu_bf.astype(np.float64) - mu_f.astype(np.float64))))
        d_sd_bf = float(np.max(np.abs(sd_bf.astype(np.float64) - sd_f.astype(np.float64))))
        d_mu_bv = float(np.max(np.abs(mu_bv.astype(np.float64) - mu_v.astype(np.float64))))
        d_sd_bv = float(np.max(np.abs(sd_bv.astype(np.float64) - sd_v.astype(np.float64))))
        d_sd_fv = float(np.max(np.abs(sd_v.astype(np.float64) - sd_f.astype(np.float64))))

        print(
            f"  {c['id']:32s} kind={b1['mask_kind']:14s} | "
            f"dmu(var-frz)={d_mu_fv:.1e} | fastpath_err=(mu_f={d_mu_bf:.1e}, sd_f={d_sd_bf:.1e}, mu_v={d_mu_bv:.1e}, sd_v={d_sd_bv:.1e}) | "
            f"dsd(var-frz)={d_sd_fv:.4e}",
            flush=True,
        )
        if d_mu_fv != 0.0 or d_mu_bf != 0.0 or d_sd_bf != 0.0 or d_mu_bv != 0.0 or d_sd_bv != 0.0:
            raise RuntimeError(f"Parity violation on {c['id']}")
        if b1["mask_kind"] == "cutoff" and d_sd_fv != 0.0:
            raise RuntimeError(f"Cutoff sigma changed on {c['id']}: {d_sd_fv}")
        if b1["mask_kind"] != "cutoff" and d_sd_fv == 0.0:
            raise RuntimeError(f"Non-cutoff sigma did not change on {c['id']} — check flag wiring!")

    print("=== FORCED-FAILURE CHECKS ===", flush=True)
    for label, arr, mk in [
        ("all_masked", np.zeros((32, 32), dtype=np.float32), np.ones((32, 32), dtype=bool)),
        ("zero_variance", np.full((32, 32), 3.14, dtype=np.float32), np.eye(32, dtype=bool)),
        ("nan_in_obs", np.full((32, 32), np.nan, dtype=np.float32), np.eye(32, dtype=bool)),
    ]:
        raised = False
        try:
            normalize_observed(arr, mk)
        except Exception as exc:
            raised = True
            print(f"  [ok] {label}: raised {type(exc).__name__}: {exc}", flush=True)
        if not raised:
            raise RuntimeError(f"Forced failure {label} did NOT raise!")
    print("PARITY & FAIL-LOUD CHECKS PASSED", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("parity", "offline396", "ood34mar", "merge"), required=True)
    ap.add_argument("--arms-group", choices=("all", "stack", "control"), default="all")
    ap.add_argument("--data-dir", default="data/raw/1.27")
    ap.add_argument("--npz", default="")
    ap.add_argument("--split-json", default=str(SPIKE_DIR / "v4_blocker_fixes/logs/ood_127b_split.json"))
    ap.add_argument("--checkpoint-jsonl", default="")
    ap.add_argument("--merge-jsonl", default="", help="Comma-separated JSONL files to merge into --out-csv-gz.")
    ap.add_argument("--merge-kind", choices=("offline396", "ood34mar"), default="offline396")
    ap.add_argument("--out-csv-gz", default="")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--deadline-unix", type=float, default=0.0)
    args = ap.parse_args()

    if args.workers > 6:
        raise ValueError(f"Refusing >6 workers per compute limit (got {args.workers}).")

    if args.mode == "parity":
        run_parity_checks(args.data_dir, args.device)
        return

    if args.mode == "merge":
        paths = [Path(p) for p in args.merge_jsonl.split(",") if p]
        dedup: dict[tuple[str, str], dict[str, Any]] = {}
        key_arm = "arm" if args.merge_kind == "offline396" else "method"
        for p in paths:
            for r in _load_jsonl(p):
                dedup[(r[key_arm], r["case_id"])] = r
        rows = list(dedup.values())
        arm_rank = {a: i for i, a in enumerate(ARMS)}
        if args.merge_kind == "offline396":
            ds_rank = {d: i for i, d in enumerate(DATASETS)}
            rows.sort(key=lambda r: (arm_rank[r["arm"]], ds_rank[r["dataset"]], r["case_id"]))
            cols = OFFLINE_COLS
        else:
            reg_rank = {k: i for i, k in enumerate(MAR_REGIMES)}
            rows.sort(key=lambda r: (r["scan_id"], reg_rank[r["regime"]], arm_rank[r["method"]]))
            cols = OOD_COLS
        out_path = Path(args.out_csv_gz)
        digest = _write_csv_gz(out_path, cols, rows)
        print(f"MERGED {args.merge_kind}: {len(rows)} rows -> {out_path.name} sha256={digest}", flush=True)
        return

    utc_start = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    t_start = time.perf_counter()
    ckpt_path = Path(args.checkpoint_jsonl) if args.checkpoint_jsonl else None
    existing = _load_jsonl(ckpt_path) if ckpt_path is not None else []
    needed_arms = (
        ("stack_gp_pnp_drunet", "stack_gp_pnp_drunet_sigmagp")
        if args.arms_group == "stack"
        else (("gp_mlfit_pnp_drunet",) if args.arms_group == "control" else ARMS)
    )

    if args.mode == "offline396":
        cases = build_all_offline_cases(args.data_dir)
        done_pairs = {(r["arm"], r["case_id"]) for r in existing}
        idxs = [
            i for i in sorted(range(len(cases)), key=lambda i: (1 if cases[i]["mask_kind"] == "cutoff" else 0, i))
            if not all((a, cases[i]["id"]) in done_pairs for a in needed_arms)
        ]
        print(
            f"[offline396:{args.arms_group}] start_utc={utc_start} pending={len(idxs)}/396 "
            f"existing_rows={len(existing)} workers={args.workers} device={args.device} "
            f"deadline_unix={int(args.deadline_unix)}",
            flush=True,
        )
        new_rows, stopped = _run_sliding_pool(
            [(i, args.arms_group) for i in idxs],
            _run_offline_case, _init_offline_worker, (args.data_dir, args.device),
            args.workers, ckpt_path, args.deadline_unix, 18, f"off:{args.arms_group}", t_start,
        )
        all_rows = existing + new_rows
        if args.out_csv_gz:
            dedup = {(r["arm"], r["case_id"]): r for r in all_rows}
            rows_sorted = list(dedup.values())
            arm_rank = {a: i for i, a in enumerate(ARMS)}
            ds_rank = {d: i for i, d in enumerate(DATASETS)}
            rows_sorted.sort(key=lambda r: (arm_rank[r["arm"]], ds_rank[r["dataset"]], r["case_id"]))
            digest = _write_csv_gz(Path(args.out_csv_gz), OFFLINE_COLS, rows_sorted)
            out_msg = f"-> {Path(args.out_csv_gz).name} sha256={digest}"
        else:
            out_msg = "(jsonl only)"
        utc_end = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        wall = time.perf_counter() - t_start
        print(
            f"DONE offline396:{args.arms_group}: rows={len(all_rows)} stopped_early={stopped} "
            f"wall={wall:.1f}s (start={utc_start}, end={utc_end}) {out_msg}",
            flush=True,
        )
        return

    if args.mode == "ood34mar":
        if not args.npz:
            raise ValueError("--npz is required for ood34mar")
        split = json.loads(Path(args.split_json).read_text(encoding="utf-8"))
        z = np.load(args.npz)
        tasks_all: list[dict[str, Any]] = []
        n_hashes = 0
        for entry in split["scans"]:
            sid = entry["scan_id"]
            truth = np.asarray(z[f"{sid}__truth"], dtype=np.float64)
            if _arr_sha(truth) != entry["truth_sha256"]:
                raise RuntimeError(f"Truth SHA mismatch for {sid}")
            n_hashes += 1
            for kind in ALL_OOD_REGIMES:
                mk = np.asarray(z[f"{sid}__{kind}"], dtype=bool)
                if _arr_sha(mk) != entry["masks"][kind]["sha256"]:
                    raise RuntimeError(f"Mask SHA mismatch for {sid}:{kind}")
                n_hashes += 1
                if kind in MAR_REGIMES:
                    tasks_all.append({"scan_id": sid, "group": entry["group"], "regime": kind})
        z.close()
        if n_hashes != 170 or len(tasks_all) != 102:
            raise RuntimeError(f"Unexpected OOD counts: hashes={n_hashes}, mar_tasks={len(tasks_all)}")

        done_pairs = {(r["method"], r["case_id"]) for r in existing}
        tasks_all.sort(key=lambda t: (
            0 if (t["group"] == "stm_z" and t["regime"] != "cutoff_22") else (1 if t["regime"] != "cutoff_22" else 2),
            t["scan_id"], t["regime"],
        ))
        pending = [
            t for t in tasks_all
            if not all((a, f"{t['scan_id']}:{t['regime']}") in done_pairs for a in needed_arms)
        ]
        print(
            f"[ood34mar:{args.arms_group}] start_utc={utc_start} verified_hashes={n_hashes} "
            f"pending={len(pending)}/102 existing_rows={len(existing)} workers={args.workers} "
            f"device={args.device} deadline_unix={int(args.deadline_unix)}",
            flush=True,
        )
        new_rows, stopped = _run_sliding_pool(
            [(t, args.arms_group) for t in pending],
            _run_ood_case, _init_ood_worker, (args.npz, args.device),
            args.workers, ckpt_path, args.deadline_unix, 6, f"ood:{args.arms_group}", t_start,
        )
        all_rows = existing + new_rows
        if args.out_csv_gz:
            dedup = {(r["method"], r["case_id"]): r for r in all_rows}
            rows_sorted = list(dedup.values())
            arm_rank = {a: i for i, a in enumerate(ARMS)}
            reg_rank = {k: i for i, k in enumerate(MAR_REGIMES)}
            rows_sorted.sort(key=lambda r: (r["scan_id"], reg_rank[r["regime"]], arm_rank[r["method"]]))
            digest = _write_csv_gz(Path(args.out_csv_gz), OOD_COLS, rows_sorted)
            out_msg = f"-> {Path(args.out_csv_gz).name} sha256={digest}"
        else:
            out_msg = "(jsonl only)"
        utc_end = datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        wall = time.perf_counter() - t_start
        print(
            f"DONE ood34mar:{args.arms_group}: rows={len(all_rows)} stopped_early={stopped} "
            f"wall={wall:.1f}s (start={utc_start}, end={utc_end}) {out_msg}",
            flush=True,
        )


if __name__ == "__main__":
    main()
