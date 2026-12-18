#!/usr/bin/env python3
"""
Single locked blind HF Space evaluation for Challenge 1.27 v4 blocker fixes (20 calls total).

Evaluates 4 methods x 5 modalities = 20 calls (1 attempt each, `maps_per_group=0`, zero post-blind tuning):
  1. `trust_the_fill_v4`     (shipped modality-honest Tier-1 v4)
  2. `pnp_drunet_v4`         (shipped Tier-2 calling Tier-1 v4 + frozen DRUNet)
  3. `biharmonic_pnp_drunet` (standalone pretrained neural baseline: biharmonic + frozen DRUNet, 0 Tier-1)
  4. `gp_matern_2d`          (standalone 2D anisotropic Matern-3/2 GP / Kriging + pure-noB UQ)

Safeguards:
  1. Refuses to run if `logs/server_query_log_v4.json` or any `logs/server_<ds>_<method>.json` already exists.
  2. Verifies all 3 prior committed server ledgers are SHA-256 unchanged before AND after.
  3. Runs ALL 122-image inference and `scoring_client.pack_predictions` validation for ALL 4 methods
     BEFORE making a single HF Space scoring call.
  4. Records every call (1 attempt, verbatim response, `maps_per_group=0`) in `logs/server_query_log_v4.json`.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
SPIKE_DIR = HERE.parent
for _p in (str(SPIKE_DIR), str(SPIKE_DIR / "drunet_fwsp"), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import scoring_client as ch  # noqa: E402
from baselines_v4 import (  # noqa: E402
    biharmonic_pnp_drunet_eqcut_reconstruct,
    biharmonic_pnp_drunet_reconstruct,
    gp_matern_2d_mlfit_reconstruct,
    gp_matern_2d_reconstruct,
)
from drunet_model import load_pretrained_drunet, state_dict_sha256  # noqa: E402
from method import trust_the_fill_reconstruct  # noqa: E402
from method_drunet_fwsp import reconstruct_stage2_variants  # noqa: E402
from stage1_bridge import run_stage1_bundle  # noqa: E402

DATASETS = ("afm_height", "pfm_amplitude", "topography", "kpfm", "stem")
METRICS = ("psnr", "ssim", "nrmse", "nmae", "pearson", "crps", "calib_error", "coverage_90", "unc_err_corr")
METHODS = ("trust_the_fill_v4", "pnp_drunet_v4", "biharmonic_pnp_drunet", "gp_matern_2d")
FROZEN_STATE_SHA256 = "ebafe4afd74c74bdea135380fa1ee6a5e5f24f6260f9dbd4feddb067498ec156"

PRIOR_LEDGERS = {
    "logs/server_query_log.json": "18cce5beb689956ade77ce5ffbb4badb1c8f371cc8ce6118e4047f310997725c",
    "drunet_fwsp/logs/server_query_log_pnp.json": "ea4985f6bb2822d0a3e2476f82404a6da82ac01e524e7a7a6e42e50c7ee94a24",
    "fairness_equal_uq/logs/server_query_log_equal_uq.json": "29f07a39b7024539f9db935ab5aa455befcae0e08bec79709f55a5cb55e7e5bb",
}

LOGS = HERE / "logs"
LEDGER = LOGS / "server_query_log_v4.json"


def _utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_prior_ledgers() -> None:
    for rel, expected in PRIOR_LEDGERS.items():
        p = SPIKE_DIR / rel
        if not p.exists():
            raise RuntimeError(f"Missing prior ledger: {rel}")
        got = _sha256_file(p)
        if got != expected:
            raise RuntimeError(f"Prior ledger changed ({rel}): {got} != {expected}")


def _payload_sha256(payload: dict[str, np.ndarray]) -> str:
    h = hashlib.sha256()
    for k in sorted(payload):
        h.update(k.encode("utf-8"))
        h.update(np.ascontiguousarray(payload[k], dtype=np.float32).tobytes())
    return h.hexdigest()


def _git_head() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(HERE), "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def _infer_all(data_dir: str, device: str) -> dict[tuple[str, str], dict[str, Any]]:
    model, frozen_sha, _ = load_pretrained_drunet(device=device)
    if frozen_sha != FROZEN_STATE_SHA256:
        raise RuntimeError(f"Loaded DRUNet SHA {frozen_sha} != {FROZEN_STATE_SHA256}")

    out: dict[tuple[str, str], dict[str, Any]] = {}
    for ds in DATASETS:
        data, manifest = ch.load_data(ds, data_dir=data_dir)
        kinds: dict[str, int] = {}
        for sid in data:
            kinds[manifest[sid]["mask_kind"]] = kinds.get(manifest[sid]["mask_kind"], 0) + 1
        sids = sorted(data.keys())

        preds_by_m: dict[str, dict[str, dict[str, np.ndarray]]] = {m: {} for m in METHODS}
        t_by_m: dict[str, float] = {m: 0.0 for m in METHODS}
        sha_checks = {m: 0 for m in METHODS}

        for sid in sids:
            img = data[sid]["masked"]
            m = data[sid]["mask"].astype(bool)

            # 1. trust_the_fill_v4 (time ONLY trust_the_fill_reconstruct; build bundle separately for Tier 2)
            t0 = time.perf_counter()
            mu_t1, sd_t1 = trust_the_fill_reconstruct(img, m)
            t_by_m["trust_the_fill_v4"] += time.perf_counter() - t0
            b = run_stage1_bundle(img, m)
            # Verify bit parity between stage1_bridge and trust_the_fill_reconstruct
            if float(np.max(np.abs(mu_t1.astype(np.float64) - b["mu_s1"].astype(np.float64)))) > 0.0:
                raise RuntimeError(f"{ds}/{sid}: stage1_bridge mu drift vs method.py")
            if float(np.max(np.abs(sd_t1.astype(np.float64) - b["sd_s1"].astype(np.float64)))) > 0.0:
                raise RuntimeError(f"{ds}/{sid}: stage1_bridge sd drift vs method.py")
            preds_by_m["trust_the_fill_v4"][sid] = {
                "mean": np.asarray(mu_t1, dtype=np.float64),
                "std": np.asarray(sd_t1, dtype=np.float64),
            }

            # 2. pnp_drunet_v4
            t0 = time.perf_counter()
            if state_dict_sha256(model) != frozen_sha:
                raise RuntimeError(f"{ds}/{sid}: pre-pnp weight SHA mismatch")
            s2 = reconstruct_stage2_variants(img, m, model, frozen_sha, stage1_bundle=b, fwsp_steps=0, verify_reset_sha=True)
            if state_dict_sha256(model) != frozen_sha:
                raise RuntimeError(f"{ds}/{sid}: post-pnp weight SHA mismatch")
            sha_checks["pnp_drunet_v4"] += 2
            mu_pnp, sd_pnp = s2["pnp_drunet"]
            t_by_m["pnp_drunet_v4"] += time.perf_counter() - t0
            preds_by_m["pnp_drunet_v4"][sid] = {
                "mean": np.asarray(mu_pnp, dtype=np.float64),
                "std": np.asarray(sd_pnp, dtype=np.float64),
            }

            # 3. biharmonic_pnp_drunet
            t0 = time.perf_counter()
            if state_dict_sha256(model) != frozen_sha:
                raise RuntimeError(f"{ds}/{sid}: pre-bih-pnp weight SHA mismatch")
            mu_bp, sd_bp = biharmonic_pnp_drunet_reconstruct(img, m, model, frozen_sha, verify_reset_sha=True)
            if state_dict_sha256(model) != frozen_sha:
                raise RuntimeError(f"{ds}/{sid}: post-bih-pnp weight SHA mismatch")
            sha_checks["biharmonic_pnp_drunet"] += 2
            t_by_m["biharmonic_pnp_drunet"] += time.perf_counter() - t0
            preds_by_m["biharmonic_pnp_drunet"][sid] = {
                "mean": np.asarray(mu_bp, dtype=np.float64),
                "std": np.asarray(sd_bp, dtype=np.float64),
            }

            # 4. gp_matern_2d
            t0 = time.perf_counter()
            mu_gp, sd_gp = gp_matern_2d_reconstruct(img, m)
            t_by_m["gp_matern_2d"] += time.perf_counter() - t0
            preds_by_m["gp_matern_2d"][sid] = {
                "mean": np.asarray(mu_gp, dtype=np.float64),
                "std": np.asarray(sd_gp, dtype=np.float64),
            }

        for m_name in METHODS:
            payload = ch.pack_predictions(preds_by_m[m_name], data)
            out[(m_name, ds)] = {
                "preds": preds_by_m[m_name],
                "n_images": len(data),
                "mask_kind_counts": dict(sorted(kinds.items())),
                "infer_seconds": round(t_by_m[m_name], 3),
                "payload_sha256": _payload_sha256(payload),
                "frozen_state_dict_sha256": frozen_sha if "drunet" in m_name else None,
                "weight_sha_checks_passed": sha_checks[m_name],
            }
        print(
            f"[infer] {ds} ({len(data)} imgs): "
            + ", ".join(f"{m}={t_by_m[m]:.1f}s" for m in METHODS),
            flush=True,
        )
    return out


def run_blind(data_dir: str, device: str) -> None:
    LOGS.mkdir(parents=True, exist_ok=True)
    targets = [LOGS / f"server_{ds}_{m}.json" for m in METHODS for ds in DATASETS] + [LEDGER]
    existing = [p.name for p in targets if p.exists()]
    if existing:
        raise SystemExit(f"Refusing to run: blind pass already recorded ({existing[:5]}...).")
    _check_prior_ledgers()

    commit_sha = _git_head()
    print(f"=== Locked Blind Pass v4 (commit={commit_sha[:12]}, device={device}, 20 calls, 1 attempt each) ===", flush=True)
    inferred = _infer_all(data_dir, device=device)

    ledger: list[dict[str, Any]] = []
    for m_name in METHODS:
        for ds in DATASETS:
            inf = inferred[(m_name, ds)]
            ts = _utc()
            t1 = time.perf_counter()
            try:
                result = ch.check(inf["preds"], ds, data_dir=data_dir, verbose=False, show_maps=False, maps_per_group=0)
            except Exception as exc:
                ledger.append({
                    "query_index": len(ledger) + 1,
                    "timestamp_utc": ts,
                    "dataset": ds,
                    "method": m_name,
                    "status": "failed",
                    "attempts": 1,
                    "error": str(exc),
                })
                LEDGER.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
                raise
            server_s = round(time.perf_counter() - t1, 3)
            if result.get("maps"):
                raise RuntimeError(f"{m_name}/{ds}: server returned maps although maps_per_group=0")
            record = {
                "dataset": ds,
                "method": m_name,
                "method_commit": commit_sha,
                "timestamp_utc": ts,
                "scoring_space": ch.SCORING_SPACE,
                "maps_per_group": 0,
                "attempts": 1,
                "n_images": inf["n_images"],
                "mask_kind_counts": inf["mask_kind_counts"],
                "frozen_state_dict_sha256": inf["frozen_state_dict_sha256"],
                "weight_sha_checks_passed": inf["weight_sha_checks_passed"],
                "infer_seconds": inf["infer_seconds"],
                "server_seconds": server_s,
                "payload_sha256": inf["payload_sha256"],
                "server_response": result,
            }
            out_file = LOGS / f"server_{ds}_{m_name}.json"
            out_file.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            ov = result["overall"]
            ledger.append({
                "query_index": len(ledger) + 1,
                "timestamp_utc": ts,
                "dataset": ds,
                "method": m_name,
                "status": "ok",
                "attempts": 1,
                "n_images": ov["n"],
                **{k: ov[k] for k in METRICS},
                "log_file": out_file.name,
                "log_sha256": _sha256_file(out_file),
            })
            LEDGER.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
            print(
                f"[server {len(ledger):2d}/20] {m_name:<22} {ds:<13}: "
                f"PSNR={ov['psnr']:5.2f} CRPS={ov['crps']:.4f} CalEr={ov['calib_error']:.4f} "
                f"Cov90={ov['coverage_90']:.4f} u_r={ov['unc_err_corr']:.4f}",
                flush=True,
            )

    _check_prior_ledgers()
    print(f"Blind pass complete: {len(ledger)} calls logged in {LEDGER.name}", flush=True)


def run_blind_gp_fixed(data_dir: str) -> None:
    """Single locked 5-call blind pass ONLY for bug-fixed external baseline `gp_matern_2d` (v4.1).

    Preserves rows 1..20 of `server_query_log_v4.json` and all 20 original v4 server JSONs intact,
    writes `logs/server_<ds>_gp_matern_2d_fixed.json`, and appends rows 21..25 (total 25 calls).
    """
    _check_prior_ledgers()
    if not LEDGER.exists():
        raise SystemExit("Expected existing 20-row server_query_log_v4.json before running --only-gp-fixed.")
    ledger = json.loads(LEDGER.read_text(encoding="utf-8"))
    if len(ledger) != 20:
        raise SystemExit(f"Refusing to run --only-gp-fixed: ledger has {len(ledger)} rows (expected 20).")
    targets = [LOGS / f"server_{ds}_gp_matern_2d_fixed.json" for ds in DATASETS]
    existing = [p.name for p in targets if p.exists()]
    if existing:
        raise SystemExit(f"Refusing to run: bug-fixed GP blind pass already recorded ({existing}).")

    commit_sha = _git_head()
    print(f"=== Locked Blind Pass v4.1 (gp_matern_2d ONLY, commit={commit_sha[:12]}, 5 calls, 1 attempt each) ===", flush=True)

    # All 122-image inference and pack_predictions validation BEFORE any server call
    inferred: dict[str, dict[str, Any]] = {}
    for ds in DATASETS:
        data, manifest = ch.load_data(ds, data_dir=data_dir)
        kinds: dict[str, int] = {}
        for sid in data:
            kinds[manifest[sid]["mask_kind"]] = kinds.get(manifest[sid]["mask_kind"], 0) + 1
        preds: dict[str, dict[str, np.ndarray]] = {}
        t0 = time.perf_counter()
        for sid in sorted(data.keys()):
            mu_gp, sd_gp = gp_matern_2d_reconstruct(data[sid]["masked"], data[sid]["mask"].astype(bool))
            preds[sid] = {"mean": np.asarray(mu_gp, dtype=np.float64), "std": np.asarray(sd_gp, dtype=np.float64)}
        dt = time.perf_counter() - t0
        payload = ch.pack_predictions(preds, data)
        inferred[ds] = {
            "preds": preds,
            "n_images": len(data),
            "mask_kind_counts": dict(sorted(kinds.items())),
            "infer_seconds": round(dt, 3),
            "payload_sha256": _payload_sha256(payload),
        }
        print(f"[infer] gp_matern_2d_fixed {ds} ({len(data)} imgs): {dt:.1f}s", flush=True)

    for ds in DATASETS:
        inf = inferred[ds]
        ts = _utc()
        t1 = time.perf_counter()
        try:
            result = ch.check(inf["preds"], ds, data_dir=data_dir, verbose=False, show_maps=False, maps_per_group=0)
        except Exception as exc:
            ledger.append({
                "query_index": len(ledger) + 1,
                "timestamp_utc": ts,
                "dataset": ds,
                "method": "gp_matern_2d",
                "variant": "v4.1_bugfixed",
                "status": "failed",
                "attempts": 1,
                "error": str(exc),
            })
            LEDGER.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
            raise
        server_s = round(time.perf_counter() - t1, 3)
        if result.get("maps"):
            raise RuntimeError(f"gp_matern_2d_fixed/{ds}: server returned maps although maps_per_group=0")
        record = {
            "dataset": ds,
            "method": "gp_matern_2d",
            "variant": "v4.1_bugfixed",
            "method_commit": commit_sha,
            "timestamp_utc": ts,
            "scoring_space": ch.SCORING_SPACE,
            "maps_per_group": 0,
            "attempts": 1,
            "n_images": inf["n_images"],
            "mask_kind_counts": inf["mask_kind_counts"],
            "frozen_state_dict_sha256": None,
            "weight_sha_checks_passed": 0,
            "infer_seconds": inf["infer_seconds"],
            "server_seconds": server_s,
            "payload_sha256": inf["payload_sha256"],
            "server_response": result,
        }
        out_file = LOGS / f"server_{ds}_gp_matern_2d_fixed.json"
        out_file.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        ov = result["overall"]
        ledger.append({
            "query_index": len(ledger) + 1,
            "timestamp_utc": ts,
            "dataset": ds,
            "method": "gp_matern_2d",
            "variant": "v4.1_bugfixed",
            "status": "ok",
            "attempts": 1,
            "n_images": ov["n"],
            **{k: ov[k] for k in METRICS},
            "log_file": out_file.name,
            "log_sha256": _sha256_file(out_file),
        })
        LEDGER.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
        print(
            f"[server {len(ledger):2d}/25] gp_matern_2d (v4.1)    {ds:<13}: "
            f"PSNR={ov['psnr']:5.2f} CRPS={ov['crps']:.4f} CalEr={ov['calib_error']:.4f} "
            f"Cov90={ov['coverage_90']:.4f} u_r={ov['unc_err_corr']:.4f}",
            flush=True,
        )

    _check_prior_ledgers()
    print(f"Blind v4.1 GP pass complete: {len(ledger)} total calls in {LEDGER.name}", flush=True)


def _mlfit_worker(args: tuple[str, np.ndarray, np.ndarray]) -> tuple[str, np.ndarray, np.ndarray, float]:
    sid, img, m = args
    t0 = time.perf_counter()
    mu, sd = gp_matern_2d_mlfit_reconstruct(img, m)
    return sid, np.asarray(mu, dtype=np.float64), np.asarray(sd, dtype=np.float64), time.perf_counter() - t0


def run_blind_v42(data_dir: str, device: str, workers: int = 8) -> None:
    """Single locked 10-call blind pass for v4.2 upgraded external baselines ONLY:
      - `gp_matern_2d_mlfit` (5 calls, marginal-likelihood Matern-3/2 GP; closes F-2)
      - `biharmonic_pnp_drunet_eqcut` (5 calls, same frozen DRUNet + mlfit GP on cutoff; closes E-1)

    Zero calls for our own frozen methods (`trust_the_fill_v4`, `pnp_drunet_v4`).
    Preserves rows 1..25 of `server_query_log_v4.json` and all 3 prior ledgers byte-unchanged;
    appends rows 26..35 (total 35 calls in v4 ledger; 85 logged across 4 ledgers).
    """
    _check_prior_ledgers()
    if not LEDGER.exists():
        raise SystemExit("Expected existing 25-row server_query_log_v4.json before running --v42-blind.")
    ledger = json.loads(LEDGER.read_text(encoding="utf-8"))
    if len(ledger) != 25:
        raise SystemExit(f"Refusing to run --v42-blind: ledger has {len(ledger)} rows (expected 25).")
    v42_methods = ("gp_matern_2d_mlfit", "biharmonic_pnp_drunet_eqcut")
    targets = [LOGS / f"server_{ds}_{m}.json" for m in v42_methods for ds in DATASETS]
    existing = [p.name for p in targets if p.exists()]
    if existing:
        raise SystemExit(f"Refusing to run: v4.2 blind pass already recorded ({existing[:5]}).")

    commit_sha = _git_head()
    print(
        f"=== Locked Blind Pass v4.2 (gp_matern_2d_mlfit + biharmonic_pnp_drunet_eqcut ONLY, "
        f"commit={commit_sha[:12]}, device={device}, workers={workers}, 10 calls, 1 attempt each) ===",
        flush=True,
    )

    model, frozen_sha, _ = load_pretrained_drunet(device=device)
    if frozen_sha != FROZEN_STATE_SHA256:
        raise RuntimeError(f"Loaded DRUNet SHA {frozen_sha} != {FROZEN_STATE_SHA256}")

    # Run ALL 122-image inference and pack_predictions validation BEFORE any server call
    inferred: dict[tuple[str, str], dict[str, Any]] = {}
    for ds in DATASETS:
        data, manifest = ch.load_data(ds, data_dir=data_dir)
        kinds: dict[str, int] = {}
        for sid in data:
            kinds[manifest[sid]["mask_kind"]] = kinds.get(manifest[sid]["mask_kind"], 0) + 1
        sids = sorted(data.keys())

        # 1. gp_matern_2d_mlfit (parallel CPU across images; deterministic per image)
        t_wall0 = time.perf_counter()
        tasks = [(sid, data[sid]["masked"], data[sid]["mask"].astype(bool)) for sid in sids]
        preds_ml: dict[str, dict[str, np.ndarray]] = {}
        cpu_sum_ml = 0.0
        if workers > 1:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for sid, mu, sd, dt_i in ex.map(_mlfit_worker, tasks):
                    preds_ml[sid] = {"mean": mu, "std": sd}
                    cpu_sum_ml += dt_i
        else:
            for t in tasks:
                sid, mu, sd, dt_i = _mlfit_worker(t)
                preds_ml[sid] = {"mean": mu, "std": sd}
                cpu_sum_ml += dt_i
        wall_ml = time.perf_counter() - t_wall0
        payload_ml = ch.pack_predictions(preds_ml, data)
        inferred[("gp_matern_2d_mlfit", ds)] = {
            "preds": preds_ml,
            "n_images": len(data),
            "mask_kind_counts": dict(sorted(kinds.items())),
            "infer_seconds": round(wall_ml, 3),
            "infer_cpu_seconds_sum": round(cpu_sum_ml, 3),
            "payload_sha256": _payload_sha256(payload_ml),
            "frozen_state_dict_sha256": None,
            "weight_sha_checks_passed": 0,
            "variant": "v4.2_mlfit",
        }

        # 2. biharmonic_pnp_drunet_eqcut (GPU/MPS for non-cutoff + mlfit GP on cutoff)
        preds_eq: dict[str, dict[str, np.ndarray]] = {}
        t_eq0 = time.perf_counter()
        sha_checks = 0
        for sid in sids:
            img = data[sid]["masked"]
            m = data[sid]["mask"].astype(bool)
            if state_dict_sha256(model) != frozen_sha:
                raise RuntimeError(f"{ds}/{sid}: pre-eqcut weight SHA mismatch")
            mu_e, sd_e = biharmonic_pnp_drunet_eqcut_reconstruct(img, m, model, frozen_sha, verify_reset_sha=True)
            if state_dict_sha256(model) != frozen_sha:
                raise RuntimeError(f"{ds}/{sid}: post-eqcut weight SHA mismatch")
            sha_checks += 2
            preds_eq[sid] = {"mean": np.asarray(mu_e, dtype=np.float64), "std": np.asarray(sd_e, dtype=np.float64)}
        wall_eq = time.perf_counter() - t_eq0
        payload_eq = ch.pack_predictions(preds_eq, data)
        inferred[("biharmonic_pnp_drunet_eqcut", ds)] = {
            "preds": preds_eq,
            "n_images": len(data),
            "mask_kind_counts": dict(sorted(kinds.items())),
            "infer_seconds": round(wall_eq, 3),
            "infer_cpu_seconds_sum": round(wall_eq, 3),
            "payload_sha256": _payload_sha256(payload_eq),
            "frozen_state_dict_sha256": frozen_sha,
            "weight_sha_checks_passed": sha_checks,
            "variant": "v4.2_eqcut",
        }
        print(
            f"[infer v4.2] {ds} ({len(data)} imgs): "
            f"gp_mlfit={wall_ml:.1f}s (cpu_sum={cpu_sum_ml:.1f}s), eqcut={wall_eq:.1f}s",
            flush=True,
        )

    for m_name in v42_methods:
        for ds in DATASETS:
            inf = inferred[(m_name, ds)]
            ts = _utc()
            t1 = time.perf_counter()
            try:
                result = ch.check(inf["preds"], ds, data_dir=data_dir, verbose=False, show_maps=False, maps_per_group=0)
            except Exception as exc:
                ledger.append({
                    "query_index": len(ledger) + 1,
                    "timestamp_utc": ts,
                    "dataset": ds,
                    "method": m_name,
                    "variant": inf["variant"],
                    "status": "failed",
                    "attempts": 1,
                    "error": str(exc),
                })
                LEDGER.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
                raise
            server_s = round(time.perf_counter() - t1, 3)
            if result.get("maps"):
                raise RuntimeError(f"{m_name}/{ds}: server returned maps although maps_per_group=0")
            record = {
                "dataset": ds,
                "method": m_name,
                "variant": inf["variant"],
                "method_commit": commit_sha,
                "timestamp_utc": ts,
                "scoring_space": ch.SCORING_SPACE,
                "maps_per_group": 0,
                "attempts": 1,
                "n_images": inf["n_images"],
                "mask_kind_counts": inf["mask_kind_counts"],
                "frozen_state_dict_sha256": inf["frozen_state_dict_sha256"],
                "weight_sha_checks_passed": inf["weight_sha_checks_passed"],
                "infer_seconds": inf["infer_seconds"],
                "infer_cpu_seconds_sum": inf["infer_cpu_seconds_sum"],
                "server_seconds": server_s,
                "payload_sha256": inf["payload_sha256"],
                "server_response": result,
            }
            out_file = LOGS / f"server_{ds}_{m_name}.json"
            out_file.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            ov = result["overall"]
            ledger.append({
                "query_index": len(ledger) + 1,
                "timestamp_utc": ts,
                "dataset": ds,
                "method": m_name,
                "variant": inf["variant"],
                "status": "ok",
                "attempts": 1,
                "n_images": ov["n"],
                **{k: ov[k] for k in METRICS},
                "log_file": out_file.name,
                "log_sha256": _sha256_file(out_file),
            })
            LEDGER.write_text(json.dumps(ledger, indent=2) + "\n", encoding="utf-8")
            print(
                f"[server {len(ledger):2d}/35] {m_name:<27} {ds:<13}: "
                f"PSNR={ov['psnr']:5.2f} CRPS={ov['crps']:.4f} CalEr={ov['calib_error']:.4f} "
                f"Cov90={ov['coverage_90']:.4f} u_r={ov['unc_err_corr']:.4f}",
                flush=True,
            )

    _check_prior_ledgers()
    print(f"Blind v4.2 pass complete: {len(ledger)} total calls in {LEDGER.name}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Single locked blind HF Space evaluation for v4/v4.1/v4.2.")
    ap.add_argument("--data-dir", default="data/raw/1.27")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--only-gp-fixed", action="store_true", help="Run 5-call locked pass ONLY for bug-fixed gp_matern_2d (v4.1).")
    ap.add_argument("--v42-blind", action="store_true", help="Run 10-call locked pass ONLY for gp_matern_2d_mlfit + biharmonic_pnp_drunet_eqcut (v4.2).")
    args = ap.parse_args()
    if args.only_gp_fixed:
        run_blind_gp_fixed(args.data_dir)
        return
    if args.device == "auto":
        dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    else:
        dev = args.device
    if args.v42_blind:
        run_blind_v42(args.data_dir, device=dev, workers=args.workers)
        return
    run_blind(args.data_dir, device=dev)


if __name__ == "__main__":
    main()
