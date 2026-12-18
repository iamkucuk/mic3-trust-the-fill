#!/usr/bin/env python3
"""
Zero-leakage local self-masked validation harness for Challenge 1.27.

Constructs synthetic validation masks strictly inside the observed pixels (`~orig_mask`)
of the downloaded Challenge 1.27 datasets so all algorithmic choices, thresholds,
lock-in demodulation parameters, and uncertainty calibration are developed and
validated locally without touching the hidden-truth scoring server.
"""
from __future__ import annotations

import hashlib
from typing import Callable

import numpy as np

from metrics import METRICS, aggregate_scores, score_image
import scoring_client as ch

DATASETS = ["afm_height", "pfm_amplitude", "topography", "kpfm", "stem"]
MASK_KINDS = ["blobs", "cutoff", "dropped_pixels", "lakes", "random_lines", "scan_lines"]


def _seed_for(tag: str) -> int:
    return int(hashlib.sha256(tag.encode("utf-8")).hexdigest()[:8], 16)


def make_synthetic_mask(shape: tuple[int, int], kind: str, seed: int) -> np.ndarray:
    """Generate a synthetic mask mimicking the exact geometry of Challenge 1.27 mask kinds."""
    H, W = shape
    rng = np.random.default_rng(seed)
    m = np.zeros((H, W), dtype=bool)

    if kind == "scan_lines":
        miss_rows = rng.choice(H, size=H // 2, replace=False)
        m[miss_rows, :] = True
        return m

    if kind == "dropped_pixels":
        return rng.random((H, W)) < 0.30

    if kind == "cutoff":
        cut = int(round(0.301 * H))  # 77 rows for H=256
        m[H - cut :, :] = True
        return m

    if kind == "blobs":
        n_blobs = int(rng.integers(18, 28))
        yy, xx = np.ogrid[:H, :W]
        for _ in range(n_blobs):
            cy = float(rng.uniform(4, H - 4))
            cx = float(rng.uniform(4, W - 4))
            rad = float(rng.uniform(2.5, 5.2))
            m |= (yy - cy) ** 2 + (xx - cx) ** 2 <= rad * rad
        return m

    if kind == "lakes":
        n_lakes = int(rng.integers(3, 6))
        yy, xx = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")
        for _ in range(n_lakes):
            cy = float(rng.uniform(16, H - 16))
            cx = float(rng.uniform(16, W - 16))
            a = float(rng.uniform(9.0, 20.0))
            b = float(rng.uniform(6.0, 14.0))
            th = float(rng.uniform(0.0, np.pi))
            dy = yy - cy
            dx = xx - cx
            yr = dy * np.cos(th) + dx * np.sin(th)
            xr = -dy * np.sin(th) + dx * np.cos(th)
            m |= (yr / a) ** 2 + (xr / b) ** 2 <= 1.0
        return m

    if kind == "random_lines":
        # Horizontal + vertical + diagonal thin streaks matching real 1.27 random_lines (~7.5%)
        n_h = int(rng.integers(6, 10))
        n_v = int(rng.integers(5, 9))
        m[rng.choice(H, size=n_h, replace=False), :] = True
        m[:, rng.choice(W, size=n_v, replace=False)] = True
        n_diag = int(rng.integers(5, 9))
        for _ in range(n_diag):
            y0, x0 = float(rng.uniform(0, H)), float(rng.uniform(0, W))
            ang = float(rng.uniform(0, np.pi))
            length = float(rng.uniform(60, 200))
            ts = np.linspace(-0.5 * length, 0.5 * length, int(length * 2))
            ys = np.round(y0 + ts * np.sin(ang)).astype(int)
            xs = np.round(x0 + ts * np.cos(ang)).astype(int)
            ok = (ys >= 0) & (ys < H) & (xs >= 0) & (xs < W)
            m[ys[ok], xs[ok]] = True
        return m

    raise ValueError(f"Unknown synthetic mask kind: {kind}")


def build_val_cases(
    dataset: str,
    data_dir: str = "data/raw/1.27",
    max_per_kind: int | None = None,
) -> list[dict]:
    """Build zero-leakage self-masked validation cases strictly from observed pixels.

    Uses every image in `dataset` with <= 10% originally missing pixels (blobs, lakes,
    random_lines) as a source canvas, and applies synthetic masks of all 6 kinds.
    Also includes `cutoff` images for cutoff self-validation by masking rows [120:179]
    inside their fully observed [0:179] top region (critical for moire STEM like stem_0005).
    """
    data, manifest = ch.load_data(dataset, data_dir=data_dir)
    clean_sources = sorted(
        sid for sid, d in data.items() if float(d["mask"].mean()) <= 0.10
    )
    cutoff_sources = sorted(
        sid for sid, m in manifest.items() if m["mask_kind"] == "cutoff"
    )

    cases: list[dict] = []
    for kind in MASK_KINDS:
        selected = clean_sources[:max_per_kind] if max_per_kind else clean_sources
        for sid in selected:
            orig_img = data[sid]["masked"]
            orig_mask = data[sid]["mask"].astype(bool)
            syn = make_synthetic_mask(orig_img.shape, kind, _seed_for(f"{dataset}:{sid}:{kind}"))
            eval_mask = syn & (~orig_mask)
            if int(eval_mask.sum()) < 50:
                continue
            comb_mask = orig_mask | eval_mask
            masked_in = np.where(comb_mask, np.nan, orig_img)
            obs_orig = ~orig_mask
            dr = float(np.max(orig_img[obs_orig]) - np.min(orig_img[obs_orig]))
            cases.append({
                "id": f"{sid}__{kind}",
                "source_id": sid,
                "dataset": dataset,
                "mask_kind": kind,
                "true_img": orig_img,
                "masked_in": masked_in,
                "comb_mask": comb_mask,
                "eval_mask": eval_mask,
                "data_range": dr,
            })

    # Add true-cutoff sub-region self-masking (rows 125..179 of 0..179 observed top)
    # so cutoff-only samples (e.g., stem_0005 moire lattice) are also validated locally!
    for sid in cutoff_sources:
        orig_img = data[sid]["masked"]
        orig_mask = data[sid]["mask"].astype(bool)
        row_obs = (~orig_mask).mean(axis=1) > 0.99
        last_obs = int(np.flatnonzero(row_obs)[-1])
        # Hold out bottom 30% of the observed top section
        cut_len = int(round(0.30 * (last_obs + 1)))
        start_r = last_obs + 1 - cut_len
        eval_mask = np.zeros_like(orig_mask)
        eval_mask[start_r : last_obs + 1, :] = ~orig_mask[start_r : last_obs + 1, :]
        comb_mask = orig_mask | eval_mask
        masked_in = np.where(comb_mask, np.nan, orig_img)
        obs_orig = ~orig_mask
        dr = float(np.max(orig_img[obs_orig]) - np.min(orig_img[obs_orig]))
        cases.append({
            "id": f"{sid}__cutoff_sub",
            "source_id": sid,
            "dataset": dataset,
            "mask_kind": "cutoff",
            "true_img": orig_img,
            "masked_in": masked_in,
            "comb_mask": comb_mask,
            "eval_mask": eval_mask,
            "data_range": dr,
        })

    return cases


def evaluate_method_local(
    reconstruct_fn: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    datasets: list[str] | None = None,
    data_dir: str = "data/raw/1.27",
    max_per_kind: int | None = None,
) -> dict:
    """Run `reconstruct_fn(masked_in, comb_mask) -> (mean, std)` across local Val cases."""
    ds_list = datasets or DATASETS
    results = {}
    for ds in ds_list:
        cases = build_val_cases(ds, data_dir=data_dir, max_per_kind=max_per_kind)
        per_img = []
        for c in cases:
            mu, sd = reconstruct_fn(c["masked_in"], c["comb_mask"])
            sc = score_image(c["true_img"], mu, sd, c["eval_mask"], data_range=c["data_range"])
            per_img.append((c["mask_kind"], sc))
        results[ds] = aggregate_scores(per_img)

    # Macro average across evaluated datasets
    macro = {
        m: float(np.mean([results[ds]["overall"][m] for ds in ds_list]))
        for m in METRICS
    }
    return {"by_dataset": results, "macro": macro}


def print_local_summary(name: str, eval_res: dict) -> None:
    print(f"\n=== LOCAL SELF-MASKED VAL: {name} ===")
    hdr = f"{'dataset':<15} {'PSNR':>7} {'SSIM':>7} {'NRMSE':>7} {'CRPS':>7} {'CalErr':>7} {'Cov90':>7} {'Unc_r':>7}"
    print(hdr)
    print("-" * len(hdr))
    for ds, r in eval_res["by_dataset"].items():
        o = r["overall"]
        print(
            f"{ds:<15} {o['psnr']:7.2f} {o['ssim']:7.4f} {o['nrmse']:7.4f} "
            f"{o['crps']:7.4f} {o['calib_error']:7.4f} {o['coverage_90']:7.4f} {o['unc_err_corr']:7.4f}"
        )
    m = eval_res["macro"]
    print("-" * len(hdr))
    print(
        f"{'MACRO':<15} {m['psnr']:7.2f} {m['ssim']:7.4f} {m['nrmse']:7.4f} "
        f"{m['crps']:7.4f} {m['calib_error']:7.4f} {m['coverage_90']:7.4f} {m['unc_err_corr']:7.4f}"
    )


def _biharmonic_cal_local(img: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scale-invariant biharmonic mean + self-calibrated EDT std on observed holdout `cal`."""
    from scipy.ndimage import distance_transform_edt
    from backbone import biharmonic_norm_core, classify_mask_geometry, denormalize, normalize_observed
    from method import _build_mask_matched_holdout, _deterministic_seed

    m = np.asarray(mask, dtype=bool)
    x_n, center, scale = normalize_observed(img, m)
    rec_n = biharmonic_norm_core(x_n, m, clip_obs=True)
    edt_full = distance_transform_edt(m)
    kind = classify_mask_geometry(m)
    cal = _build_mask_matched_holdout(m, kind, _deterministic_seed(m, x_n))
    if int(cal.sum()) >= 40:
        comb = m | cal
        rec_cal = biharmonic_norm_core(x_n, comb, clip_obs=True)
        err = np.abs(x_n[cal] - rec_cal[cal])
        u = np.maximum(distance_transform_edt(comb)[cal], 1e-6)
        s = float(np.sqrt(np.mean(err * err)) / (np.sqrt(np.mean(u * u)) + 1e-12))
    else:
        s = 0.2
    std_n = s * edt_full
    std_n[~m] = 0.0
    return denormalize(rec_n, std_n, center, scale)


_WORKER_V2_FN = None


def _init_v2_worker(spike_dir: str, v2_src: str) -> None:
    import os
    import sys
    import types

    global _WORKER_V2_FN
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    if spike_dir not in sys.path:
        sys.path.insert(0, spike_dir)
    mod = types.ModuleType("_trust_the_fill_v2")
    exec(compile(v2_src, "<method_v2>", "exec"), mod.__dict__)
    _WORKER_V2_FN = mod.trust_the_fill_reconstruct


def _eval_v2_vs_v3_case(case: dict) -> dict:
    from backbone import kalman_rts_guarded_baseline
    from method import trust_the_fill_reconstruct

    img = case["masked_in"]
    m = case["comb_mask"]
    true_img = case["true_img"]
    em = case["eval_mask"]
    dr = case["data_range"]

    sc_bc = score_image(true_img, *_biharmonic_cal_local(img, m), em, data_range=dr)
    sc_kg = score_image(true_img, *kalman_rts_guarded_baseline(img, m), em, data_range=dr)
    sc_v2 = score_image(true_img, *_WORKER_V2_FN(img, m), em, data_range=dr)
    sc_v3 = score_image(true_img, *trust_the_fill_reconstruct(img, m), em, data_range=dr)
    return {
        "dataset": case["dataset"],
        "mask_kind": case["mask_kind"],
        "scores": {
            "biharmonic_cal": sc_bc,
            "kalman_rts_guarded": sc_kg,
            "trust_the_fill_v2": sc_v2,
            "trust_the_fill_v3": sc_v3,
        },
    }


def _round_agg(agg: dict) -> dict:
    def _rd(d: dict) -> dict:
        return {k: (int(v) if k == "n" else round(float(v), 6)) for k, v in d.items()}

    return {
        "overall": _rd(agg["overall"]),
        "by_group": {g: _rd(v) for g, v in sorted(agg["by_group"].items())},
    }


def run_v2_vs_v3_offline(
    data_dir: str,
    out_path: str,
    v2_ref: str = "46559c7",
    workers: int = 8,
) -> dict:
    """Reproducibly run the 396-case offline self-masked V2-vs-V3 comparison (0 server calls)."""
    import json
    import subprocess
    import time
    from concurrent.futures import ProcessPoolExecutor
    from pathlib import Path

    here = Path(__file__).resolve().parent
    repo_root = here.parent.parent
    v2_src = subprocess.check_output(
        ["git", "-C", str(repo_root), "show", f"{v2_ref}:spikes/1.27-trust-the-fill/method.py"],
        text=True,
    )

    t0 = time.perf_counter()
    all_cases: list[dict] = []
    case_counts: dict[str, int] = {}
    for ds in DATASETS:
        ds_cases = build_val_cases(ds, data_dir=data_dir)
        case_counts[ds] = len(ds_cases)
        all_cases.extend(ds_cases)

    print(
        f"Running offline V2 ({v2_ref}) vs V3 (HEAD) comparison across {len(all_cases)} "
        f"self-masked local_val cases on {workers} workers (0 server calls)...",
        flush=True,
    )
    with ProcessPoolExecutor(
        max_workers=workers,
        initializer=_init_v2_worker,
        initargs=(str(here), v2_src),
    ) as ex:
        outs = list(ex.map(_eval_v2_vs_v3_case, all_cases, chunksize=4))

    method_names = ("biharmonic_cal", "kalman_rts_guarded", "trust_the_fill_v2", "trust_the_fill_v3")
    methods_out: dict = {}
    for m_name in method_names:
        by_ds = {}
        for ds in DATASETS:
            per_img = [(o["mask_kind"], o["scores"][m_name]) for o in outs if o["dataset"] == ds]
            by_ds[ds] = _round_agg(aggregate_scores(per_img))
        macro = {
            k: round(float(np.mean([by_ds[ds]["overall"][k] for ds in DATASETS])), 6)
            for k in METRICS
        }
        methods_out[m_name] = {"by_dataset": by_ds, "macro": macro}

    v2_m = methods_out["trust_the_fill_v2"]["macro"]
    v3_m = methods_out["trust_the_fill_v3"]["macro"]
    v3_ur_wins = sum(
        1
        for ds in DATASETS
        if methods_out["trust_the_fill_v3"]["by_dataset"][ds]["overall"]["unc_err_corr"]
        > max(
            methods_out["biharmonic_cal"]["by_dataset"][ds]["overall"]["unc_err_corr"],
            methods_out["kalman_rts_guarded"]["by_dataset"][ds]["overall"]["unc_err_corr"],
        )
    )
    summary = {
        "case_counts_by_dataset": case_counts,
        "command": "python3 spikes/1.27-trust-the-fill/local_val.py --v2-vs-v3",
        "methods": methods_out,
        "n_cases_total": len(all_cases),
        "v2_git_ref": v2_ref,
        "v2_to_v3_summary": {
            "delta_calib_error": round(v3_m["calib_error"] - v2_m["calib_error"], 6),
            "delta_coverage_90": round(v3_m["coverage_90"] - v2_m["coverage_90"], 6),
            "delta_crps": round(v3_m["crps"] - v2_m["crps"], 6),
            "delta_psnr": round(v3_m["psnr"] - v2_m["psnr"], 6),
            "delta_ssim": round(v3_m["ssim"] - v2_m["ssim"], 6),
            "delta_unc_err_corr": round(v3_m["unc_err_corr"] - v2_m["unc_err_corr"], 6),
            "v3_modality_ur_wins_vs_baselines": int(v3_ur_wins),
        },
    }

    out_p = Path(out_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"Wrote {out_p} in {time.perf_counter() - t0:.1f} s "
        f"(V2 u_r={v2_m['unc_err_corr']:.4f} -> V3 u_r={v3_m['unc_err_corr']:.4f}, "
        f"wins={v3_ur_wins}/5, CRPS {v2_m['crps']:.4f} -> {v3_m['crps']:.4f}, "
        f"PSNR {v2_m['psnr']:.2f} -> {v3_m['psnr']:.2f})."
    )
    return summary


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description="Challenge 1.27 offline self-masked validation harness.")
    ap.add_argument("--v2-vs-v3", action="store_true", help="Run 396-case V2-vs-V3 offline comparison.")
    ap.add_argument("--v2-ref", default="46559c7", help="Git ref for V2 method.py.")
    ap.add_argument("--data-dir", default="data/raw/1.27")
    ap.add_argument("--out", default=str(here / "logs" / "local_val_v2_vs_v3.json"))
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.v2_vs_v3:
        run_v2_vs_v3_offline(args.data_dir, args.out, v2_ref=args.v2_ref, workers=args.workers)
    else:
        ap.print_help()
