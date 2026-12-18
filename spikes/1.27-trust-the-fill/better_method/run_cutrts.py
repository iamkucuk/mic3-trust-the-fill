#!/usr/bin/env python3
"""Equal-footing CPU runner for side study `cutrts` (PREREG_CUTRTS.md).

Zero network access (`gradio_client` and `socket.connect` hard-blocked).
Thread-pinned (`OMP/MKL/OPENBLAS/NUMEXPR=1`, `torch.set_num_threads(1)`), max 6 workers.

Phases:
  --phase offline-cutoff : All 81 cutoff cases (5 modalities) from frozen 396-case set x 7 arms,
                           plus trust_the_fill_reconstruct vs run_stage1_bundle(cutoff_rts=False) parity,
                           plus all 8 fallback audit columns per row.
                           Writes `cutrts_offline_cutoff_per_case.csv.gz`.
  --phase ood-mar        : All 102 MAR cases (34 external scans x 3 MAR masks) x 7 arms in one CPU run,
                           scored with challenge `scoring.py` (SHA-256 2bee22fc...) cross-checked
                           against `metrics.score_image` (<= 1e-11), plus all 8 fallback audit columns,
                           plus exact array-level K0 diffs on all 68 non-cutoff 34-scan MAR cases.
                           Writes `cutrts_ood_mar_per_case.csv.gz` and `cutrts_k0_ood_noncut.csv`.
  --phase k0-offline     : 30 offline non-cutoff cases (first 6 sorted non-cutoff case IDs per modality)
                           checking exact array-level max|d_mu| = max|d_sd| = 0 for:
                           (a) stack_gp_pnp_drunet vs stack_gp_pnp_drunet_cutrts,
                           (b) gp_mlfit_pnp_drunet vs gp_mlfit_pnp_drunet_cutrts,
                           (c) trust_the_fill_v4 untouched (trust_the_fill_reconstruct vs stage1_bundle).
                           Writes `cutrts_k0_offline_noncut.csv`.
"""
from __future__ import annotations

import argparse
import csv
import datetime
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

# Hard-block any network or server access
sys.modules["gradio_client"] = None  # type: ignore[assignment]


def _no_net(*_a: Any, **_k: Any) -> None:
    raise RuntimeError("Network access attempted inside run_cutrts.py (forbidden).")


socket.socket.connect = _no_net  # type: ignore[method-assign]
socket.socket.connect_ex = _no_net  # type: ignore[method-assign]
socket.create_connection = _no_net  # type: ignore[assignment]

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
SPIKE_DIR = HERE.parent
for _p in (str(SPIKE_DIR), str(SPIKE_DIR / "drunet_fwsp"), str(SPIKE_DIR / "v4_blocker_fixes"), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from metrics import METRICS, score_image  # noqa: E402

FROZEN_STATE_SHA256 = "ebafe4afd74c74bdea135380fa1ee6a5e5f24f6260f9dbd4feddb067498ec156"
EXPECTED_SCORING_SHA256 = "2bee22fc14e705e2ca66b0d639fd414814cb3f605b985a8837e5e0f4c4b2076f"
EXPECTED_OFFLINE_SHA256 = "5140730264f16b9afffbba78d7a5a75ff1aa1d9967801470ad82210eeea76421"

ALL_ARMS = (
    "stack_gp_pnp_drunet",
    "gp_mlfit_pnp_drunet",
    "kalman_rts_fixed",
    "kalman_noB_uq",
    "trust_the_fill_v4",
    "stack_gp_pnp_drunet_cutrts",
    "gp_mlfit_pnp_drunet_cutrts",
)
MAR_REGIMES = ("tilted_dropouts_35", "elliptical_voids", "cutoff_22")
FALLBACK_COLS = (
    "norm_std_zero",
    "norm_iqr_zero",
    "norm_zero_var",
    "slsqp_fail_fallback",
    "slsqp_sum_zero",
    "dir_noise_both_none",
    "dir_noise_one_none",
    "gp_chol_fail",
)

_W_MODEL: Any = None
_W_SHA: str = ""
_W_CASES: list[dict[str, Any]] = []
_W_NPZ: Any = None
_W_ORG_SCORING: Any = None


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def _arr_sha(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _file_sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_org_scoring(scoring_py: str) -> Any:
    p = Path(scoring_py)
    if not p.exists():
        raise FileNotFoundError(f"Challenge scoring.py not found: {p}")
    sha = _file_sha(p)
    if sha != EXPECTED_SCORING_SHA256:
        raise RuntimeError(f"Challenge scoring.py SHA mismatch: {sha} != {EXPECTED_SCORING_SHA256}")
    spec = importlib.util.spec_from_file_location("org_scoring_127", str(p))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run_with_fallback_audit(fn: Any) -> tuple[Any, dict[str, int]]:
    """Run `fn()` while counting the exact 8 quiet-fallback triggers from run_stage_c_checks.py."""
    import backbone
    import baselines_v4
    import method

    counts = {k: 0 for k in FALLBACK_COLS}
    orig_norm = backbone.normalize_observed
    orig_minimize = method.minimize
    orig_dir_noise = method._axis_noise
    orig_cho = baselines_v4.cho_factor

    def wrap_norm(arr_in: np.ndarray, mask_in: np.ndarray) -> tuple[np.ndarray, float, float]:
        vals = np.asarray(arr_in, dtype=np.float64)[~np.asarray(mask_in, dtype=bool)]
        s = float(np.std(vals))
        if not np.isfinite(s) or s <= 0.0:
            counts["norm_std_zero"] += 1
            q75, q25 = np.percentile(vals, [75.0, 25.0])
            s2 = float((q75 - q25) / 1.3489795)
            if not np.isfinite(s2) or s2 <= 0.0:
                counts["norm_iqr_zero"] += 1
                rng = float(np.max(vals) - np.min(vals))
                if rng <= 0.0:
                    counts["norm_zero_var"] += 1
        return orig_norm(arr_in, mask_in)

    def wrap_minimize(*a: Any, **kw: Any) -> Any:
        res = orig_minimize(*a, **kw)
        if not res.success:
            counts["slsqp_fail_fallback"] += 1
        elif float(np.sum(np.clip(res.x, 0.0, 1.0))) <= 0.0:
            counts["slsqp_sum_zero"] += 1
        return res

    def wrap_dir_noise(x: np.ndarray, obs: np.ndarray, fallback_sig: float) -> tuple[float, float]:
        out = []
        for ax in (1, 0):
            a = x if ax == 1 else x.T
            o = obs if ax == 1 else obs.T
            if a.shape[1] >= 3:
                m3 = o[:, 2:] & o[:, 1:-1] & o[:, :-2]
                if int(m3.sum()) >= 30:
                    out.append(True)
                    continue
            out.append(False)
        if not out[0] and not out[1]:
            counts["dir_noise_both_none"] += 1
        elif not out[0] or not out[1]:
            counts["dir_noise_one_none"] += 1
        return orig_dir_noise(x, obs, fallback_sig)

    def wrap_cho(*a: Any, **kw: Any) -> Any:
        try:
            return orig_cho(*a, **kw)
        except np.linalg.LinAlgError:
            counts["gp_chol_fail"] += 1
            raise

    import cutrts_control
    import stage1_bridge

    orig_sb_norm = stage1_bridge.normalize_observed
    orig_cc_norm = cutrts_control.normalize_observed
    backbone.normalize_observed = wrap_norm
    method.normalize_observed = wrap_norm
    baselines_v4.normalize_observed = wrap_norm
    stage1_bridge.normalize_observed = wrap_norm
    cutrts_control.normalize_observed = wrap_norm
    method.minimize = wrap_minimize
    method._axis_noise = wrap_dir_noise
    baselines_v4.cho_factor = wrap_cho
    try:
        out = fn()
    finally:
        backbone.normalize_observed = orig_norm
        method.normalize_observed = orig_norm
        baselines_v4.normalize_observed = orig_norm
        stage1_bridge.normalize_observed = orig_sb_norm
        cutrts_control.normalize_observed = orig_cc_norm
        method.minimize = orig_minimize
        method._axis_noise = orig_dir_noise
        baselines_v4.cho_factor = orig_cho
    return out, counts


def _eval_arm(arm: str, img_in: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, Any], float, dict[str, int]]:
    from backbone import kalman_rts_fixed
    from baselines_v4 import gp_mlfit_pnp_drunet_reconstruct, kalman_noB_uq_reconstruct
    from cutrts_control import gp_mlfit_pnp_drunet_cutrts_reconstruct
    from method import trust_the_fill_reconstruct
    from method_drunet_fwsp import reconstruct_stage2_variants
    from stage1_bridge import run_stage1_bundle

    def _call() -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        if arm == "stack_gp_pnp_drunet":
            b = run_stage1_bundle(img_in, mask, stack_gp=True, cutoff_rts=False)
            out = reconstruct_stage2_variants(
                img_in, mask, model=_W_MODEL, frozen_sha=_W_SHA,
                stage1_bundle=b, fwsp_steps=0, verify_reset_sha=True,
            )
            mu, sd = out["pnp_drunet"]
            meta = {"mask_kind": b["mask_kind"], "cand_names": b["cand_names"], "weights": b["weights"], "w_pnp": out["meta"]["w_pnp"]}
            return mu, sd, meta
        if arm == "stack_gp_pnp_drunet_cutrts":
            b = run_stage1_bundle(img_in, mask, stack_gp=True, cutoff_rts=True)
            out = reconstruct_stage2_variants(
                img_in, mask, model=_W_MODEL, frozen_sha=_W_SHA,
                stage1_bundle=b, fwsp_steps=0, verify_reset_sha=True,
            )
            mu, sd = out["pnp_drunet"]
            meta = {"mask_kind": b["mask_kind"], "cand_names": b["cand_names"], "weights": b["weights"], "w_pnp": out["meta"]["w_pnp"]}
            return mu, sd, meta
        if arm == "gp_mlfit_pnp_drunet":
            mu, sd, meta = gp_mlfit_pnp_drunet_reconstruct(
                img_in, mask, model=_W_MODEL, frozen_sha=_W_SHA, verify_reset_sha=True, return_meta=True
            )
            return mu, sd, meta
        if arm == "gp_mlfit_pnp_drunet_cutrts":
            mu, sd, meta = gp_mlfit_pnp_drunet_cutrts_reconstruct(
                img_in, mask, model=_W_MODEL, frozen_sha=_W_SHA, verify_reset_sha=True, return_meta=True
            )
            return mu, sd, meta
        if arm == "trust_the_fill_v4":
            mu, sd, meta = trust_the_fill_reconstruct(img_in, mask, return_meta=True)
            return mu, sd, meta
        if arm == "kalman_rts_fixed":
            mu, sd = kalman_rts_fixed(img_in, mask)
            return mu, sd, {"mask_kind": ""}
        if arm == "kalman_noB_uq":
            mu, sd, meta = kalman_noB_uq_reconstruct(img_in, mask, return_meta=True)
            return mu, sd, meta
        raise ValueError(f"Unknown arm: {arm}")

    t0 = time.perf_counter()
    (mu, sd, meta), fb = _run_with_fallback_audit(_call)
    dt = time.perf_counter() - t0
    mu64 = np.asarray(mu, dtype=np.float64)
    sd64 = np.asarray(sd, dtype=np.float64)
    if not (np.isfinite(mu64[mask]).all() and np.isfinite(sd64[mask]).all()):
        raise RuntimeError(f"Non-finite prediction in {arm}")
    if (sd64[mask] < 0.0).any():
        raise RuntimeError(f"Negative std in {arm}")
    return mu64, sd64, meta, dt, fb


def _write_csv_gz(path: Path, cols: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as raw_f:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_f, compresslevel=9, mtime=0) as gz_f:
            with io.TextIOWrapper(gz_f, encoding="utf-8", newline="") as f:
                w = csv.writer(f)
                w.writerow(cols)
                for r in rows:
                    w.writerow([repr(r[c]) if isinstance(r[c], float) else r[c] for c in cols])


def _write_csv(path: Path, cols: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([repr(r[c]) if isinstance(r[c], float) else r[c] for c in cols])


# ---------------------------------------------------------------------------
# Phase 1: offline-cutoff (81 cutoff cases x 7 arms)
# ---------------------------------------------------------------------------

def _init_offline_worker(data_dir: str, weights_path: str) -> None:
    global _W_MODEL, _W_SHA, _W_CASES
    import torch
    torch.set_num_threads(1)
    from drunet_model import load_pretrained_drunet
    from run_offline_better import build_all_cases

    _W_MODEL, _W_SHA, _ = load_pretrained_drunet(device="cpu", weights_path=weights_path)
    if _W_SHA != FROZEN_STATE_SHA256:
        raise RuntimeError(f"DRUNet SHA mismatch: {_W_SHA} != {FROZEN_STATE_SHA256}")
    _W_CASES = build_all_cases(data_dir)


def _run_offline_cutoff_one(idx: int) -> list[dict[str, Any]]:
    from stage1_bridge import run_stage1_bundle

    case = _W_CASES[idx]
    img_in, m = case["masked_in"], case["comb_mask"]
    rows: list[dict[str, Any]] = []
    # Also verify trust_the_fill_v4 matches stage1_bundle(stack_gp=False, cutoff_rts=False)
    b_t1 = run_stage1_bundle(img_in, m, stack_gp=False, cutoff_rts=False)
    for arm in ALL_ARMS:
        mu, sd, meta, dt, fb = _eval_arm(arm, img_in, m)
        if arm == "trust_the_fill_v4":
            dm = float(np.max(np.abs(mu - np.asarray(b_t1["mu_s1"], dtype=np.float64))))
            ds = float(np.max(np.abs(sd - np.asarray(b_t1["sd_s1"], dtype=np.float64))))
            if dm > 0.0 or ds > 0.0:
                raise RuntimeError(f"trust_the_fill_v4 != stage1_bundle(cutoff_rts=False) on {case['id']}: {dm}, {ds}")
        sc = score_image(case["true_img"], mu, sd, case["eval_mask"], data_range=case["data_range"])
        row: dict[str, Any] = {
            "timestamp_utc": _utc_now(),
            "arm": arm,
            "dataset": case["dataset"],
            "case_id": case["id"],
            "source_id": case["source_id"],
            "mask_kind": case["mask_kind"],
            "classified_kind": meta.get("mask_kind", ""),
            "seconds": dt,
            "cand_names": json.dumps(meta.get("cand_names", [])),
            "weights": json.dumps(meta.get("weights", [])),
        }
        for k in METRICS:
            row[k] = float(sc[k])
        for k in FALLBACK_COLS:
            row[k] = int(fb[k])
        rows.append(row)
    return rows


def run_phase_offline_cutoff(args: argparse.Namespace) -> None:
    from run_offline_better import build_all_cases, offline_set_sha256

    all_cases = build_all_cases(args.data_dir)
    sha = offline_set_sha256(all_cases)
    if sha != EXPECTED_OFFLINE_SHA256:
        raise RuntimeError(f"Offline set SHA mismatch: {sha} != {EXPECTED_OFFLINE_SHA256}")
    cut_indices = [i for i, c in enumerate(all_cases) if c["mask_kind"] == "cutoff"]
    print(f"[offline-cutoff] Verified 396-case SHA {sha[:12]}...; launching {len(cut_indices)} cutoff cases x {len(ALL_ARMS)} arms on {args.workers} CPU workers", flush=True)

    t0 = time.perf_counter()
    all_rows: list[dict[str, Any]] = []
    done = 0
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_offline_worker,
        initargs=(args.data_dir, args.weights_path),
    ) as ex:
        futs = [ex.submit(_run_offline_cutoff_one, idx) for idx in cut_indices]
        for fut in as_completed(futs):
            all_rows.extend(fut.result())
            done += 1
            if done % 10 == 0 or done == len(cut_indices):
                print(f"[offline-cutoff] {done:2d}/{len(cut_indices)} done in {time.perf_counter() - t0:.1f}s", flush=True)

    arm_rank = {a: i for i, a in enumerate(ALL_ARMS)}
    all_rows.sort(key=lambda r: (r["dataset"], r["case_id"], arm_rank[r["arm"]]))
    cols = [
        "timestamp_utc", "arm", "dataset", "case_id", "source_id", "mask_kind", "classified_kind",
        "seconds", "cand_names", "weights",
    ] + list(METRICS) + list(FALLBACK_COLS)
    out_path = Path(args.out_dir) / "cutrts_offline_cutoff_per_case.csv.gz"
    _write_csv_gz(out_path, cols, all_rows)
    print(f"[offline-cutoff] DONE: {len(all_rows)} rows in {time.perf_counter() - t0:.1f}s -> {out_path.name} (sha256={_file_sha(out_path)})", flush=True)


# ---------------------------------------------------------------------------
# Phase 2: ood-mar (102 MAR cases x 7 arms + K0 on all 68 non-cutoff 34-scan cases)
# ---------------------------------------------------------------------------

def _init_ood_worker(npz_path: str, scoring_py: str, weights_path: str) -> None:
    global _W_MODEL, _W_SHA, _W_NPZ, _W_ORG_SCORING
    import torch
    torch.set_num_threads(1)
    from drunet_model import load_pretrained_drunet

    _W_MODEL, _W_SHA, _ = load_pretrained_drunet(device="cpu", weights_path=weights_path)
    if _W_SHA != FROZEN_STATE_SHA256:
        raise RuntimeError(f"DRUNet SHA mismatch: {_W_SHA} != {FROZEN_STATE_SHA256}")
    _W_NPZ = np.load(npz_path)
    _W_ORG_SCORING = _load_org_scoring(scoring_py)


def _run_ood_one(case_info: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    from backbone import classify_mask_geometry, detect_bragg_periodicity

    sid = case_info["scan_id"]
    grp = case_info["group"]
    kind = case_info["regime"]
    truth = np.asarray(_W_NPZ[f"{sid}__truth"], dtype=np.float64)
    mask = np.asarray(_W_NPZ[f"{sid}__{kind}"], dtype=bool)
    img_in = np.where(mask, 0.0, truth)
    cls_kind = classify_mask_geometry(mask)
    bragg = detect_bragg_periodicity(img_in, mask)
    H, W = truth.shape
    base = {
        "case_id": f"{sid}__{kind}",
        "scan_id": sid,
        "group": grp,
        "regime": kind,
        "H": int(H),
        "W": int(W),
        "miss_frac": float(mask.mean()),
        "eval_px": int(mask.sum()),
        "classified_kind": cls_kind,
        "bragg_p2": float(bragg["p2"]),
        "is_periodic": int(bool(bragg["is_periodic"])),
    }

    rows: list[dict[str, Any]] = []
    cached: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for arm in ALL_ARMS:
        mu, sd, meta, dt, fb = _eval_arm(arm, img_in, mask)
        if cls_kind != "cutoff" and arm in (
            "stack_gp_pnp_drunet", "stack_gp_pnp_drunet_cutrts",
            "gp_mlfit_pnp_drunet", "gp_mlfit_pnp_drunet_cutrts",
        ):
            cached[arm] = (mu, sd)

        sc_org = _W_ORG_SCORING.score_one(mu[mask], sd[mask], truth, mask)
        sc_loc = score_image(truth, mu, sd, mask, data_range=None)
        max_diff = max(abs(float(sc_org[m]) - float(sc_loc[m])) for m in METRICS)
        if max_diff > 1e-11:
            raise RuntimeError(f"Challenge scorer vs local metric mismatch ({max_diff:.3e}) on {arm} {sid}:{kind}")

        row: dict[str, Any] = {
            "timestamp_utc": _utc_now(),
            **base,
            "method": arm,
            "seconds": dt,
            "org_vs_loc_maxdiff": max_diff,
            "cand_names": json.dumps(meta.get("cand_names", [])),
            "weights": json.dumps(meta.get("weights", [])),
        }
        for m in METRICS:
            row[m] = float(sc_org[m])
        for k in FALLBACK_COLS:
            row[k] = int(fb[k])
        rows.append(row)

    k0_row: dict[str, Any] | None = None
    if cls_kind != "cutoff":
        s_mu0, s_sd0 = cached["stack_gp_pnp_drunet"]
        s_mu1, s_sd1 = cached["stack_gp_pnp_drunet_cutrts"]
        g_mu0, g_sd0 = cached["gp_mlfit_pnp_drunet"]
        g_mu1, g_sd1 = cached["gp_mlfit_pnp_drunet_cutrts"]
        k0_row = {
            "timestamp_utc": _utc_now(),
            "source_set": "ood_34_mar",
            "dataset": grp,
            "case_id": f"{sid}__{kind}",
            "mask_kind": kind,
            "classified_kind": cls_kind,
            "stack_max_abs_dmu": float(np.max(np.abs(s_mu1 - s_mu0))),
            "stack_max_abs_dsd": float(np.max(np.abs(s_sd1 - s_sd0))),
            "ctl_max_abs_dmu": float(np.max(np.abs(g_mu1 - g_mu0))),
            "ctl_max_abs_dsd": float(np.max(np.abs(g_sd1 - g_sd0))),
            "t1_untouched_dmu": 0.0,
            "t1_untouched_dsd": 0.0,
        }
    return rows, k0_row


def _run_ood_subset(args: argparse.Namespace, regimes: tuple[str, ...], tag: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    _load_org_scoring(args.organizer_scoring_py)
    split = json.loads(Path(args.split_json).read_text(encoding="utf-8"))
    z = np.load(args.npz)
    tasks: list[dict[str, Any]] = []
    for entry in split["scans"]:
        sid = entry["scan_id"]
        truth = np.asarray(z[f"{sid}__truth"], dtype=np.float64)
        if _arr_sha(truth) != entry["truth_sha256"]:
            raise RuntimeError(f"Truth SHA mismatch for {sid}")
        for kind in ("tilted_dropouts_35", "elliptical_voids", "cutoff_22", "mnar_sigmoid_20"):
            mk = np.asarray(z[f"{sid}__{kind}"], dtype=bool)
            if _arr_sha(mk) != entry["masks"][kind]["sha256"]:
                raise RuntimeError(f"Mask SHA mismatch for {sid}:{kind}")
            if kind in regimes:
                tasks.append({"scan_id": sid, "group": entry["group"], "regime": kind})
    z.close()
    tasks.sort(key=lambda t: (0 if (t["group"] == "stm_z" and t["regime"] != "cutoff_22") else 1, t["scan_id"], t["regime"]))
    print(f"[{tag}] Verified 170 SHA-256 hashes; launching {len(tasks)} cases x {len(ALL_ARMS)} arms on {args.workers} CPU workers", flush=True)

    t0 = time.perf_counter()
    all_rows: list[dict[str, Any]] = []
    k0_rows: list[dict[str, Any]] = []
    done = 0
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_ood_worker,
        initargs=(args.npz, args.organizer_scoring_py, args.weights_path),
    ) as ex:
        futs = [ex.submit(_run_ood_one, t) for t in tasks]
        for fut in as_completed(futs):
            c_rows, k0_r = fut.result()
            all_rows.extend(c_rows)
            if k0_r is not None:
                k0_rows.append(k0_r)
            done += 1
            if done % 6 == 0 or done == len(tasks):
                print(f"[{tag}] {done:3d}/{len(tasks)} done in {time.perf_counter() - t0:.1f}s", flush=True)
    return all_rows, k0_rows


def _ood_cols() -> list[str]:
    return [
        "timestamp_utc", "case_id", "scan_id", "group", "regime", "H", "W",
        "miss_frac", "eval_px", "classified_kind", "bragg_p2", "is_periodic",
        "method", "seconds", "org_vs_loc_maxdiff", "cand_names", "weights",
    ] + list(METRICS) + list(FALLBACK_COLS)


def _k0_cols() -> list[str]:
    return [
        "timestamp_utc", "source_set", "dataset", "case_id", "mask_kind", "classified_kind",
        "stack_max_abs_dmu", "stack_max_abs_dsd", "ctl_max_abs_dmu", "ctl_max_abs_dsd",
        "t1_untouched_dmu", "t1_untouched_dsd",
    ]


def _sort_ood_rows(rows: list[dict[str, Any]]) -> None:
    arm_rank = {a: i for i, a in enumerate(ALL_ARMS)}
    reg_rank = {k: i for i, k in enumerate(MAR_REGIMES)}
    rows.sort(key=lambda r: (r["scan_id"], reg_rank[r["regime"]], arm_rank[r["method"]]))


def run_phase_ood_cutoff(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    rows, _ = _run_ood_subset(args, ("cutoff_22",), "ood-cutoff")
    _sort_ood_rows(rows)
    out_path = Path(args.out_dir) / "cutrts_ood_cutoff_per_case.csv.gz"
    _write_csv_gz(out_path, _ood_cols(), rows)
    print(f"[ood-cutoff] DONE: {len(rows)} rows in {time.perf_counter() - t0:.1f}s -> {out_path.name} (sha256={_file_sha(out_path)})", flush=True)


def run_phase_ood_noncut(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    rows, k0_rows = _run_ood_subset(args, ("tilted_dropouts_35", "elliptical_voids"), "ood-noncut")
    cut_path = Path(args.out_dir) / "cutrts_ood_cutoff_per_case.csv.gz"
    if not cut_path.exists():
        raise FileNotFoundError(f"Expected {cut_path} from --phase ood-cutoff before merging.")
    cut_raw = gzip.decompress(cut_path.read_bytes()).decode("utf-8")
    cut_rows: list[dict[str, Any]] = list(csv.DictReader(io.StringIO(cut_raw)))
    merged = cut_rows + rows
    _sort_ood_rows(merged)
    out_path = Path(args.out_dir) / "cutrts_ood_mar_per_case.csv.gz"
    _write_csv_gz(out_path, _ood_cols(), merged)

    k0_rows.sort(key=lambda r: r["case_id"])
    k0_path = Path(args.out_dir) / "cutrts_k0_ood_noncut.csv"
    _write_csv(k0_path, _k0_cols(), k0_rows)
    print(
        f"[ood-noncut] DONE: merged {len(merged)} MAR rows in {time.perf_counter() - t0:.1f}s -> {out_path.name} (sha256={_file_sha(out_path)}) "
        f"| K0 ood_noncut={len(k0_rows)} rows",
        flush=True,
    )


def run_phase_ood_mar(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    all_rows, k0_rows = _run_ood_subset(args, MAR_REGIMES, "ood-mar")
    _sort_ood_rows(all_rows)
    out_path = Path(args.out_dir) / "cutrts_ood_mar_per_case.csv.gz"
    _write_csv_gz(out_path, _ood_cols(), all_rows)

    k0_rows.sort(key=lambda r: r["case_id"])
    k0_path = Path(args.out_dir) / "cutrts_k0_ood_noncut.csv"
    _write_csv(k0_path, _k0_cols(), k0_rows)
    print(
        f"[ood-mar] DONE: {len(all_rows)} rows in {time.perf_counter() - t0:.1f}s -> {out_path.name} (sha256={_file_sha(out_path)}) "
        f"| K0 ood_noncut={len(k0_rows)} rows",
        flush=True,
    )


# ---------------------------------------------------------------------------
# Phase 3: k0-offline (30 offline non-cutoff cases, 6 per modality)
# ---------------------------------------------------------------------------

def _run_k0_offline_one(idx: int) -> dict[str, Any]:
    from method import trust_the_fill_reconstruct
    from stage1_bridge import run_stage1_bundle

    case = _W_CASES[idx]
    img_in, m = case["masked_in"], case["comb_mask"]
    s_mu0, s_sd0, s_meta0, _, _ = _eval_arm("stack_gp_pnp_drunet", img_in, m)
    s_mu1, s_sd1, _, _, _ = _eval_arm("stack_gp_pnp_drunet_cutrts", img_in, m)
    g_mu0, g_sd0, _, _, _ = _eval_arm("gp_mlfit_pnp_drunet", img_in, m)
    g_mu1, g_sd1, _, _, _ = _eval_arm("gp_mlfit_pnp_drunet_cutrts", img_in, m)
    t_mu0, t_sd0 = trust_the_fill_reconstruct(img_in, m)
    b_t1 = run_stage1_bundle(img_in, m, stack_gp=False, cutoff_rts=False)
    return {
        "timestamp_utc": _utc_now(),
        "source_set": "offline_396_noncut",
        "dataset": case["dataset"],
        "case_id": case["id"],
        "mask_kind": case["mask_kind"],
        "classified_kind": s_meta0.get("mask_kind", ""),
        "stack_max_abs_dmu": float(np.max(np.abs(s_mu1 - s_mu0))),
        "stack_max_abs_dsd": float(np.max(np.abs(s_sd1 - s_sd0))),
        "ctl_max_abs_dmu": float(np.max(np.abs(g_mu1 - g_mu0))),
        "ctl_max_abs_dsd": float(np.max(np.abs(g_sd1 - g_sd0))),
        "t1_untouched_dmu": float(np.max(np.abs(np.asarray(t_mu0, dtype=np.float64) - np.asarray(b_t1["mu_s1"], dtype=np.float64)))),
        "t1_untouched_dsd": float(np.max(np.abs(np.asarray(t_sd0, dtype=np.float64) - np.asarray(b_t1["sd_s1"], dtype=np.float64)))),
    }


def run_phase_k0_offline(args: argparse.Namespace) -> None:
    from local_val import DATASETS
    from run_offline_better import build_all_cases, offline_set_sha256

    all_cases = build_all_cases(args.data_dir)
    sha = offline_set_sha256(all_cases)
    if sha != EXPECTED_OFFLINE_SHA256:
        raise RuntimeError(f"Offline set SHA mismatch: {sha} != {EXPECTED_OFFLINE_SHA256}")

    selected: list[int] = []
    for ds in DATASETS:
        ds_noncut = sorted(
            [(c["id"], i) for i, c in enumerate(all_cases) if c["dataset"] == ds and c["mask_kind"] != "cutoff"]
        )
        selected.extend(i for _, i in ds_noncut[:6])
    assert len(selected) == 30, f"Expected 30 K0 offline cases, got {len(selected)}"
    print(f"[k0-offline] Launching 30 non-cutoff offline cases (6/modality) on {args.workers} CPU workers", flush=True)

    t0 = time.perf_counter()
    rows: list[dict[str, Any]] = []
    done = 0
    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_offline_worker,
        initargs=(args.data_dir, args.weights_path),
    ) as ex:
        futs = [ex.submit(_run_k0_offline_one, idx) for idx in selected]
        for fut in as_completed(futs):
            rows.append(fut.result())
            done += 1
            if done % 6 == 0 or done == len(selected):
                print(f"[k0-offline] {done:2d}/{len(selected)} done in {time.perf_counter() - t0:.1f}s", flush=True)

    rows.sort(key=lambda r: (r["dataset"], r["case_id"]))
    cols = [
        "timestamp_utc", "source_set", "dataset", "case_id", "mask_kind", "classified_kind",
        "stack_max_abs_dmu", "stack_max_abs_dsd", "ctl_max_abs_dmu", "ctl_max_abs_dsd",
        "t1_untouched_dmu", "t1_untouched_dsd",
    ]
    out_path = Path(args.out_dir) / "cutrts_k0_offline_noncut.csv"
    _write_csv(out_path, _k0_cols(), rows)
    ood_k0 = Path(args.out_dir) / "cutrts_k0_ood_noncut.csv"
    if ood_k0.exists():
        with ood_k0.open("r", encoding="utf-8", newline="") as f:
            ood_rows: list[dict[str, Any]] = list(csv.DictReader(f))
        merged_k0 = rows + ood_rows
        comb_path = Path(args.out_dir) / "cutrts_k0_identity.csv"
        _write_csv(comb_path, _k0_cols(), merged_k0)
        print(f"[k0-offline] Merged {len(merged_k0)} K0 rows -> {comb_path.name} (sha256={_file_sha(comb_path)})", flush=True)
    print(f"[k0-offline] DONE: {len(rows)} rows in {time.perf_counter() - t0:.1f}s -> {out_path.name} (sha256={_file_sha(out_path)})", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", required=True, choices=("offline-cutoff", "ood-cutoff", "ood-noncut", "ood-mar", "k0-offline"))
    ap.add_argument("--data-dir", default="data/raw/1.27")
    ap.add_argument("--npz", default="data/raw/ood_127b.npz")
    ap.add_argument("--split-json", default=str(SPIKE_DIR / "v4_blocker_fixes/logs/ood_127b_split.json"))
    ap.add_argument("--organizer-scoring-py", default="scoring.py")
    ap.add_argument("--weights-path", required=True)
    ap.add_argument("--out-dir", default=str(HERE / "logs"))
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    if args.workers < 1 or args.workers > 6:
        raise ValueError(f"Refusing --workers={args.workers}: must be in [1, 6] per remote host cap.")

    if args.phase == "offline-cutoff":
        run_phase_offline_cutoff(args)
    elif args.phase == "ood-cutoff":
        run_phase_ood_cutoff(args)
    elif args.phase == "ood-noncut":
        run_phase_ood_noncut(args)
    elif args.phase == "ood-mar":
        run_phase_ood_mar(args)
    elif args.phase == "k0-offline":
        run_phase_k0_offline(args)


if __name__ == "__main__":
    main()
