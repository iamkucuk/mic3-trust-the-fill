#!/usr/bin/env python3
"""Offline 396-case evaluation for side-127-next (`dpir_hqs8` vs frozen anchor; 0 server calls).

Evaluates two arms on the frozen 396-case offline set (`local_val.build_val_cases`):
  1. `anchor_stack_gp_pnp_drunet` (`hqs_mode="anchor"`, exact reproduction check vs committed anchor)
  2. `stack_gp_pnp_drunet_dpir_hqs8` (`hqs_mode="dpir_hqs8"`, DPIR-faithful 8-step log-spaced
     noise-aware soft HQS with periodic D4 PGSE)

Writes raw per-case CSV.GZ (full `repr` precision) and run metadata JSON (zero hostnames or user paths).
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import os
import socket
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

sys.modules["gradio_client"] = None  # type: ignore[assignment]


def _no_network(*_a: Any, **_k: Any) -> None:
    raise RuntimeError("Network access attempted inside run_next_dpir_hqs.py (forbidden).")


socket.socket.connect = _no_network  # type: ignore[method-assign]
socket.socket.connect_ex = _no_network  # type: ignore[method-assign]
socket.create_connection = _no_network  # type: ignore[assignment]

import numpy as np  # noqa: E402
from scipy.ndimage import distance_transform_edt  # noqa: E402

HERE = Path(__file__).resolve().parent
BETTER_DIR = HERE.parent
SPIKE_DIR = BETTER_DIR.parent
for _p in (str(SPIKE_DIR), str(SPIKE_DIR / "drunet_fwsp"), str(SPIKE_DIR / "v4_blocker_fixes"), str(BETTER_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from local_val import DATASETS, build_val_cases  # noqa: E402
from metrics import METRICS, score_image  # noqa: E402

EXPECTED_OFFLINE_SHA256 = "5140730264f16b9afffbba78d7a5a75ff1aa1d9967801470ad82210eeea76421"
ARMS = ("anchor_stack_gp_pnp_drunet", "stack_gp_pnp_drunet_dpir_hqs8")
COLS = [
    "arm", "dataset", "case_id", "source_id", "mask_kind", "classified_kind",
    "seconds", "s1_seconds", "s2_seconds",
] + list(METRICS) + [
    "n_edge", "n_interior", "cov90_edge", "cov90_interior", "meta_json",
]

_CASES: list[dict[str, Any]] = []
_MODEL: Any = None
_SHA: str = ""


def build_all_cases(data_dir: str) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    for ds in DATASETS:
        cases.extend(build_val_cases(ds, data_dir=data_dir))
    if len(cases) != 396:
        raise RuntimeError(f"Expected 396 offline cases, got {len(cases)}")
    return cases


def offline_set_sha256(cases: list[dict[str, Any]]) -> str:
    h = hashlib.sha256()
    for c in cases:
        h.update(c["id"].encode("utf-8"))
        h.update(np.packbits(c["comb_mask"]).tobytes())
        h.update(np.packbits(c["eval_mask"]).tobytes())
        h.update(np.ascontiguousarray(c["true_img"], dtype=np.float64).tobytes())
        h.update(repr(float(c["data_range"])).encode("utf-8"))
    return h.hexdigest()


def run_unit_tests(weights_path: str | None = None) -> None:
    """Fail-loud unit tests for D4 PGSE inverse, invalid args, non-square shape, and mask poison."""
    import torch
    from drunet_model import DRUNetGray, state_dict_sha256
    from method_drunet_fwsp import _augment_tensor4, _run_pnp_hqs_core, reconstruct_stage2_variants

    # 1. Exact D4 inverse identity on square (24, 24) and non-square (20, 28)
    for shape in ((1, 1, 24, 24), (1, 1, 20, 28)):
        rng = np.random.default_rng(12345)
        t = torch.from_numpy(rng.standard_normal(shape).astype(np.float32))
        seen_hashes = set()
        for mode in range(8):
            inv_mode = 8 - mode if mode in (3, 5) else mode
            aug = _augment_tensor4(t, mode)
            rec = _augment_tensor4(aug, inv_mode)
            if not torch.equal(t, rec):
                raise AssertionError(f"D4 inverse failed for shape={shape}, mode={mode}, inv={inv_mode}")
            seen_hashes.add(aug.numpy().tobytes())
        if len(seen_hashes) != 8:
            raise AssertionError(f"Expected 8 distinct D4 views for shape={shape}, got {len(seen_hashes)}")

    # 2. Invalid mode / invalid hqs_mode / invalid sig_obs_01 must fail loud
    dummy = torch.zeros((1, 1, 16, 16), dtype=torch.float32)
    try:
        _augment_tensor4(dummy, 8)
        raise AssertionError("Expected ValueError for mode=8")
    except ValueError:
        pass

    tiny_model = DRUNetGray(nc=(8, 16, 32, 64), nb=1)
    tiny_model.eval()
    tiny_sha = state_dict_sha256(tiny_model)
    y01 = np.linspace(0.0, 1.0, 32 * 40, dtype=np.float64).reshape(32, 40)
    mask = np.zeros((32, 40), dtype=bool)
    mask[10:20, 12:24] = True
    u01 = np.where(mask, 0.05, 0.0)

    for bad_mode in ("invalid", "hqs16", ""):
        try:
            _run_pnp_hqs_core(tiny_model, torch.device("cpu"), y01, y01, u01, mask, hqs_mode=bad_mode)
            raise AssertionError(f"Expected ValueError for bad hqs_mode={bad_mode!r}")
        except ValueError:
            pass

    for bad_sig in (-0.01, float("nan"), float("inf")):
        try:
            _run_pnp_hqs_core(
                tiny_model, torch.device("cpu"), y01, y01, u01, mask,
                hqs_mode="dpir_hqs8", sig_obs_01=bad_sig,
            )
            raise AssertionError(f"Expected ValueError for bad sig_obs_01={bad_sig!r}")
        except ValueError:
            pass

    # 3. Non-square forward pass & exact observed consistency in dpir_hqs8
    out_ns = _run_pnp_hqs_core(
        tiny_model, torch.device("cpu"), y01, y01, u01, mask,
        hqs_mode="dpir_hqs8", sig_obs_01=0.03,
    )
    if out_ns["out_01"].shape != (32, 40):
        raise AssertionError(f"Unexpected non-square output shape: {out_ns['out_01'].shape}")
    if not np.isfinite(out_ns["out_01"]).all():
        raise AssertionError("Non-finite values in non-square dpir_hqs8 output")
    if float(np.max(np.abs(out_ns["out_01"][~mask] - y01[~mask]))) != 0.0:
        raise AssertionError("Observed pixels modified in dpir_hqs8")

    # 4. Mask-poison invariance (NaN, 0.0, +1e6 on masked pixels -> 0.0 max diff)
    rng = np.random.default_rng(77)
    yy, xx = np.meshgrid(np.linspace(0, 1, 64), np.linspace(0, 1, 64), indexing="ij")
    clean = np.sin(6.0 * yy) * np.cos(5.0 * xx) + 0.03 * rng.standard_normal((64, 64))
    m64 = np.zeros((64, 64), dtype=bool)
    m64[20:32, 24:36] = True
    img0 = clean.copy()
    img0[m64] = 0.0
    img_nan = clean.copy()
    img_nan[m64] = np.nan
    img_big = clean.copy()
    img_big[m64] = 1e6

    r0 = reconstruct_stage2_variants(img0, m64, tiny_model, tiny_sha, fwsp_steps=0, hqs_mode="dpir_hqs8")["pnp_drunet"]
    for label, poisoned in (("NaN", img_nan), ("+1e6", img_big)):
        rp = reconstruct_stage2_variants(
            poisoned, m64, tiny_model, tiny_sha, fwsp_steps=0, hqs_mode="dpir_hqs8",
        )["pnp_drunet"]
        d_mu = float(np.max(np.abs(r0[0] - rp[0])))
        d_sd = float(np.max(np.abs(r0[1] - rp[1])))
        if d_mu != 0.0 or d_sd != 0.0:
            raise AssertionError(f"Mask poison ({label}) leaked: d_mu={d_mu}, d_sd={d_sd}")

    # 5. Invalid hqs_mode fails loud in reconstruct_stage2_variants
    try:
        reconstruct_stage2_variants(img0, m64, tiny_model, tiny_sha, fwsp_steps=0, hqs_mode="bogus")
        raise AssertionError("Expected ValueError for bogus hqs_mode in reconstruct_stage2_variants")
    except ValueError:
        pass

    print("UNIT TESTS PASS: D4 8-mode exact inverse (square & non-square), fail-loud validation, non-square dpir_hqs8, mask-poison 0.0 diff.")


def _init_worker(data_dir: str, device: str, weights_path: str | None) -> None:
    global _CASES, _MODEL, _SHA
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    import torch

    torch.set_num_threads(1)
    from drunet_model import load_pretrained_drunet

    _CASES = build_all_cases(data_dir)
    _MODEL, _SHA, _ = load_pretrained_drunet(weights_path=weights_path, device=device)


def _edge_interior(case: dict[str, Any], mu: np.ndarray, sd: np.ndarray) -> dict[str, Any]:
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


def _make_row(
    arm: str, case: dict[str, Any], mu: np.ndarray, sd: np.ndarray,
    s1_sec: float, s2_sec: float, meta: dict[str, Any],
) -> dict[str, Any]:
    mu = np.asarray(mu, dtype=np.float64)
    sd = np.asarray(sd, dtype=np.float64)
    if not (np.isfinite(mu).all() and np.isfinite(sd).all() and (sd >= 0).all()):
        raise RuntimeError(f"Non-finite or negative output for {arm} on {case['id']}")
    sc = score_image(case["true_img"], mu, sd, case["eval_mask"], data_range=case["data_range"])
    return {
        "arm": arm,
        "dataset": case["dataset"],
        "case_id": case["id"],
        "source_id": case["source_id"],
        "mask_kind": case["mask_kind"],
        "classified_kind": meta.get("mask_kind", ""),
        "seconds": s1_sec + s2_sec,
        "s1_seconds": s1_sec,
        "s2_seconds": s2_sec,
        **sc,
        **_edge_interior(case, mu, sd),
        "meta_json": json.dumps(meta, sort_keys=True, default=float),
    }


def _run_case(idx: int) -> list[dict[str, Any]]:
    from method_drunet_fwsp import reconstruct_stage2_variants
    from stage1_bridge import run_stage1_bundle

    case = _CASES[idx]
    img, m = case["masked_in"], case["comb_mask"]

    t0 = time.perf_counter()
    bundle = run_stage1_bundle(img, m, stack_gp=True)
    s1_sec = time.perf_counter() - t0

    rows: list[dict[str, Any]] = []
    for arm, hqs_mode in (
        ("anchor_stack_gp_pnp_drunet", "anchor"),
        ("stack_gp_pnp_drunet_dpir_hqs8", "dpir_hqs8"),
    ):
        t1 = time.perf_counter()
        out = reconstruct_stage2_variants(
            img, m, _MODEL, _SHA,
            stage1_bundle=bundle,
            fwsp_steps=0,
            verify_reset_sha=True,
            use_gp_unc_feats=False,
            hqs_mode=hqs_mode,
        )
        s2_sec = time.perf_counter() - t1
        mu, sd = out["pnp_drunet"]
        meta = {
            "mask_kind": bundle["mask_kind"],
            "use_cal": int(bundle["use_cal"]),
            "w_pnp": float(out["meta"]["w_pnp"]),
            "reset_ok": int(out["meta"]["reset_ok"]),
            "used_fallback_cal": int(out["meta"]["used_fallback_cal"]),
            "hqs_mode": hqs_mode,
        }
        rows.append(_make_row(arm, case, mu, sd, s1_sec, s2_sec, meta))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="1.27 side-127-next DPIR-HQS8 offline 396-case runner.")
    ap.add_argument("--unit-test", action="store_true")
    ap.add_argument("--data-dir", default="data/raw/1.27")
    ap.add_argument("--weights-path", default=None)
    ap.add_argument("--out-dir", default=str(HERE / "logs"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--case-indices", default="", help="Comma list of case indices (smoke test only).")
    args = ap.parse_args()

    if args.unit_test:
        run_unit_tests(args.weights_path)
        return

    if args.workers < 1 or args.workers > 6:
        raise ValueError(f"--workers must be in [1, 6], got {args.workers}")

    cases = build_all_cases(args.data_dir)
    set_hash = offline_set_sha256(cases)
    if set_hash != EXPECTED_OFFLINE_SHA256:
        raise RuntimeError(f"Offline set SHA mismatch: {set_hash} != {EXPECTED_OFFLINE_SHA256}")
    n_sources = len({c["source_id"] for c in cases})
    print(f"offline_set: {len(cases)} cases, {n_sources} sources, sha256={set_hash}", flush=True)

    idxs = [int(i) for i in args.case_indices.split(",") if i] if args.case_indices else list(range(len(cases)))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / ("smoke_dpir_hqs8_per_case.csv.gz" if args.case_indices else "offline_396_dpir_hqs8_per_case.csv.gz")

    t_start = time.perf_counter()
    all_rows: list[dict[str, Any]] = []
    if args.workers == 1:
        _init_worker(args.data_dir, args.device, args.weights_path)
        for done, idx in enumerate(idxs, 1):
            all_rows.extend(_run_case(idx))
            if done % 20 == 0 or done == len(idxs):
                print(f"progress: {done}/{len(idxs)} cases ({time.perf_counter() - t_start:.1f}s)", flush=True)
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_worker,
            initargs=(args.data_dir, args.device, args.weights_path),
        ) as ex:
            for done, res in enumerate(ex.map(_run_case, idxs), 1):
                all_rows.extend(res)
                if done % 20 == 0 or done == len(idxs):
                    print(f"progress: {done}/{len(idxs)} cases ({time.perf_counter() - t_start:.1f}s)", flush=True)

    all_rows.sort(key=lambda r: (r["arm"], r["case_id"]))
    with gzip.open(csv_path, "wt", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for r in all_rows:
            out_r = {k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()}
            w.writerow(out_r)

    wall = time.perf_counter() - t_start
    csv_sha = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    print(f"wrote {len(all_rows)} rows to {csv_path.name} (sha256={csv_sha}) in {wall:.1f}s", flush=True)

    if not args.case_indices:
        import torch

        rec = {
            "study": "side-127-next-dpir-hqs8",
            "evidence_level": "development",
            "server_calls": 0,
            "ood_34_calls": 0,
            "offline_set_sha256": set_hash,
            "n_cases": len(idxs),
            "n_rows": len(all_rows),
            "arms": list(ARMS),
            "device": args.device,
            "workers": args.workers,
            "wall_seconds": round(wall, 3),
            "csv_name": csv_path.name,
            "csv_sha256": csv_sha,
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
            "cuda_device": torch.cuda.get_device_name(0) if args.device == "cuda" and torch.cuda.is_available() else "cpu",
        }
        rec_path = out_dir / "run_record_dpir_hqs8.json"
        rec_path.write_text(json.dumps(rec, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"wrote {rec_path.name}", flush=True)


if __name__ == "__main__":
    main()
