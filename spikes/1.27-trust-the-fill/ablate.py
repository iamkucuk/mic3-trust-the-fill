#!/usr/bin/env python3
"""
Reproducible local validation & STEM lock-in ablation runner for Spike 1.27.

Generates `logs/local_val_summary.json` strictly from local observed pixels
(zero server calls, zero hidden-truth access):
  1. `routing_122_images`: Bragg periodicity detector & mask-geometry classifier
     audit across all 122 real Challenge 1.27 masked inputs.
  2. `stem_lockin_local_ablation`: Apples-to-apples 57-case zero-leakage local
     self-masked STEM ablation at current HEAD (`no_lockin` vs `with_lockin`).
  3. `synthetic_offline_parity`: Deterministic synthetic CPU parity references
     (`si_1e10_random_lines`, `crystal_cutoff_lockin`, `crystal_cutoff_biharmonic`).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import method as method_mod
import scoring_client as ch
from backbone import biharmonic_baseline, classify_mask_geometry, detect_bragg_periodicity
from local_val import DATASETS, evaluate_method_local
from metrics import score_image


def _make_synthetic_parity_inputs() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic synthetic parity cases (matches replay.py --with-parity)."""
    H, W = 128, 128
    yy, xx = np.meshgrid(np.linspace(0.0, 1.0, H), np.linspace(0.0, 1.0, W), indexing="ij")
    terrain = 1e-10 * (
        2.0 * np.sin(2.0 * np.pi * yy) * np.cos(2.0 * np.pi * xx)
        + 1.5 * np.exp(-((yy - 0.4) ** 2 + (xx - 0.6) ** 2) / 0.05)
    )
    rng = np.random.default_rng(12345)
    k1 = 2.0 * np.pi * (12.3 * yy + 6.7 * xx)
    k2 = 2.0 * np.pi * (12.3 * yy - 6.7 * xx)
    k3 = 2.0 * np.pi * (0.0 * yy + 13.4 * xx)
    lattice = 15000.0 + 1800.0 * (np.cos(k1) + np.cos(k2) + np.cos(k3)) + rng.normal(0.0, 220.0, size=(H, W))

    m_rand = np.zeros((H, W), dtype=bool)
    m_rand[[0, 20, 60, 100], :] = True
    m_rand[:, [0, 30, 80]] = True

    m_cut = np.zeros((H, W), dtype=bool)
    m_cut[90:, :] = True
    return terrain, m_rand, lattice, m_cut


def audit_routing(data_dir: str) -> dict:
    routing: dict = {}
    for ds in DATASETS:
        data, manifest = ch.load_data(ds, data_dir=data_dir)
        p2_vals = []
        n_periodic = 0
        mask_exact = 0
        for sid in sorted(data):
            img = data[sid]["masked"]
            mask = data[sid]["mask"].astype(bool)
            br = detect_bragg_periodicity(img, mask)
            p2_vals.append(float(br["p2"]))
            if br["is_periodic"]:
                n_periodic += 1
            if classify_mask_geometry(mask) == manifest[sid]["mask_kind"]:
                mask_exact += 1
        routing[ds] = {
            "bragg_p2_max": round(float(np.max(p2_vals)), 2),
            "bragg_p2_median": round(float(np.median(p2_vals)), 2),
            "bragg_p2_min": round(float(np.min(p2_vals)), 2),
            "mask_classifier_exact": mask_exact,
            "n_images": len(data),
            "n_periodic_detected": n_periodic,
        }
    return routing


def run_stem_ablation(data_dir: str) -> dict:
    # 1. With lock-in (default HEAD behavior)
    res_with = evaluate_method_local(
        method_mod.trust_the_fill_reconstruct,
        datasets=["stem"],
        data_dir=data_dir,
    )["by_dataset"]["stem"]

    # 2. Without lock-in (same HEAD code, force detect_bragg_periodicity -> False)
    orig_detect = method_mod.detect_bragg_periodicity

    def _no_bragg(img: np.ndarray, mask: np.ndarray) -> dict:
        out = orig_detect(img, mask)
        out["is_periodic"] = False
        return out

    method_mod.detect_bragg_periodicity = _no_bragg
    try:
        res_no = evaluate_method_local(
            method_mod.trust_the_fill_reconstruct,
            datasets=["stem"],
            data_dir=data_dir,
        )["by_dataset"]["stem"]
    finally:
        method_mod.detect_bragg_periodicity = orig_detect

    return {
        "no_lockin": res_no,
        "with_lockin": res_with,
    }


def run_synthetic_parity() -> dict:
    terrain, m_rand, lattice, m_cut = _make_synthetic_parity_inputs()

    mu_t, sd_t = method_mod.trust_the_fill_reconstruct(np.where(m_rand, np.nan, terrain), m_rand)
    sc_t = score_image(terrain, mu_t, sd_t, m_rand)

    mu_l, sd_l, meta_l = method_mod.trust_the_fill_reconstruct(
        np.where(m_cut, np.nan, lattice), m_cut, return_meta=True
    )
    sc_l = score_image(lattice, mu_l, sd_l, m_cut)

    mu_lb, sd_lb = biharmonic_baseline(np.where(m_cut, np.nan, lattice), m_cut)
    sc_lb = score_image(lattice, mu_lb, sd_lb, m_cut)

    def _round_dict(d: dict) -> dict:
        return {k: round(float(v), 6) for k, v in d.items()}

    return {
        "crystal_cutoff_biharmonic": _round_dict(sc_lb),
        "crystal_cutoff_is_periodic": bool(meta_l["is_periodic"]),
        "crystal_cutoff_lockin": _round_dict(sc_l),
        "si_1e10_random_lines": _round_dict(sc_t),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Regenerate logs/local_val_summary.json at HEAD.")
    ap.add_argument("--data-dir", default="data/raw/1.27")
    ap.add_argument("--out", default=str(HERE / "logs" / "local_val_summary.json"))
    args = ap.parse_args()

    t0 = time.perf_counter()
    print("[1/3] Auditing Bragg & mask routing on 122 real inputs...")
    routing = audit_routing(args.data_dir)
    print(f"      done in {time.perf_counter() - t0:.1f} s")

    t1 = time.perf_counter()
    print("[2/3] Running apples-to-apples 57-case STEM lock-in ablation at HEAD...")
    ablation = run_stem_ablation(args.data_dir)
    no_ov = ablation["no_lockin"]["overall"]
    yes_ov = ablation["with_lockin"]["overall"]
    print(
        f"      no_lockin:   PSNR={no_ov['psnr']:.4f} SSIM={no_ov['ssim']:.4f} CRPS={no_ov['crps']:.4f}\n"
        f"      with_lockin: PSNR={yes_ov['psnr']:.4f} SSIM={yes_ov['ssim']:.4f} CRPS={yes_ov['crps']:.4f}\n"
        f"      delta:       PSNR={yes_ov['psnr'] - no_ov['psnr']:+.4f} "
        f"SSIM={yes_ov['ssim'] - no_ov['ssim']:+.4f} "
        f"CRPS={(yes_ov['crps'] - no_ov['crps']) / no_ov['crps'] * 100.0:+.2f}% "
        f"({time.perf_counter() - t1:.1f} s)"
    )

    t2 = time.perf_counter()
    print("[3/3] Computing synthetic offline parity references...")
    parity = run_synthetic_parity()
    print(f"      done in {time.perf_counter() - t2:.1f} s")

    summary = {
        "routing_122_images": routing,
        "stem_lockin_local_ablation": ablation,
        "synthetic_offline_parity": parity,
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} in {time.perf_counter() - t0:.1f} s total.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
