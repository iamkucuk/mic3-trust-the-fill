#!/usr/bin/env python3
"""
v4.3 per-image export of the exact 122-image `== bound` clip audit (closing Claude F4). Zero server calls.

Re-runs the same per-image counting logic as `run_v4_2_audit._clip_and_nlf_audit_122` (same imports, same
thresholds, same `--device auto` rule) but records one row per image, then asserts that the per-image sums
equal the committed per-dataset and total counts in `logs/integrity_v4.json` before writing
`logs/clip_audit_122_per_image.csv`. It never writes `integrity_v4.json`. Method code is unchanged.

    python3 spikes/1.27-trust-the-fill/v4_blocker_fixes/run_v4_3_clip_rows.py --data-dir <dir with {ds}.npz>
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import run_v4_2_audit as a  # noqa: E402  (installs the network block and the sys.path entries)

np = a.np
torch = a.torch

FIELDS = (
    "dataset",
    "source_id",
    "mask_kind",
    "total_missing_px",
    "bih_skimage_internal_clip_px",
    "bih_strict_oob_px",
    "kalman_at_bound_px",
    "tier1_final_at_bound_px",
    "tier2_pnp_01_at_bound_px",
    "tier2_tta_01_at_bound_px",
    "tier2_final_at_bound_px",
)
COUNT_FIELDS = FIELDS[3:]


def per_image_rows(data_dir: str, device: str) -> list[dict[str, object]]:
    model, frozen_sha, _ = a.load_pretrained_drunet(device=device)
    if frozen_sha != a.FROZEN_STATE_SHA256:
        raise RuntimeError(f"Loaded DRUNet SHA {frozen_sha} != {a.FROZEN_STATE_SHA256}")
    dev = next(model.parameters()).device
    rows: list[dict[str, object]] = []
    for ds in a.DATASETS:
        data, _ = a._load_raw_dataset(ds, data_dir)
        for sid in sorted(data.keys()):
            img = data[sid]["masked"].astype(np.float64)
            m = data[sid]["mask"].astype(bool)
            obs = ~m
            x_n, _, _ = a.normalize_observed(img, m)
            obs_lo_n = float(np.min(x_n[obs]))
            obs_hi_n = float(np.max(x_n[obs]))
            obs_lo_raw = float(np.min(img[obs]))
            obs_hi_raw = float(np.max(img[obs]))
            kind = a.classify_mask_geometry(m)
            r = {k: 0 for k in COUNT_FIELDS}
            r["total_missing_px"] = int(m.sum())

            if kind != "cutoff":
                rng_n = obs_hi_n - obs_lo_n
                if rng_n > 1e-12:
                    z_in = np.zeros_like(x_n, dtype=np.float64)
                    z_in[obs] = (x_n[obs] - obs_lo_n) / rng_n
                    rec_z = a.inpaint_biharmonic(z_in, m)
                    r["bih_skimage_internal_clip_px"] = int(np.count_nonzero((rec_z[m] <= 0.0) | (rec_z[m] >= 1.0)))
                    bih_raw = obs_lo_n + rec_z * rng_n
                    r["bih_strict_oob_px"] = int(np.count_nonzero((bih_raw[m] < obs_lo_n) | (bih_raw[m] > obs_hi_n)))
                kal_out, _ = a.kalman_rts_fixed_norm(x_n, m)
                r["kalman_at_bound_px"] = int(np.count_nonzero((kal_out[m] <= obs_lo_n) | (kal_out[m] >= obs_hi_n)))

            b = a.run_stage1_bundle(img, m)
            mu_t1 = b["mu_s1"].astype(np.float64)
            obs_lo_f32 = float(np.float32(obs_lo_raw))
            obs_hi_f32 = float(np.float32(obs_hi_raw))
            r["tier1_final_at_bound_px"] = int(
                np.count_nonzero((mu_t1[m] <= max(obs_lo_raw, obs_lo_f32)) | (mu_t1[m] >= min(obs_hi_raw, obs_hi_f32)))
            )

            if kind != "cutoff":
                img_clean = np.zeros_like(img, dtype=np.float64)
                img_clean[obs] = img[obs]
                y01_f, lo_f, rng_f = a._scale_01_obs(img_clean, obs)
                mu0_01 = np.clip((b["mu_s1"].astype(np.float64) - lo_f) / rng_f, 0.0, 1.0)
                u0_01 = b["sd_s1"].astype(np.float64) / rng_f
                pnp_f = a._run_pnp_hqs_core(model, dev, y01_f, mu0_01, u0_01, m, n_iter=3, alpha=1.0, decay=0.65, use_tta=True)
                r["tier2_pnp_01_at_bound_px"] = int(np.count_nonzero((pnp_f["pnp_01"][m] <= 0.0) | (pnp_f["pnp_01"][m] >= 1.0)))
                r["tier2_tta_01_at_bound_px"] = int(np.count_nonzero((pnp_f["out_01"][m] <= 0.0) | (pnp_f["out_01"][m] >= 1.0)))
            s2 = a.reconstruct_stage2_variants(img, m, model, frozen_sha, stage1_bundle=b, fwsp_steps=0, verify_reset_sha=True)
            mu_t2 = s2["pnp_drunet"][0].astype(np.float64)
            r["tier2_final_at_bound_px"] = int(
                np.count_nonzero((mu_t2[m] <= max(obs_lo_raw, obs_lo_f32)) | (mu_t2[m] >= min(obs_hi_raw, obs_hi_f32)))
            )
            rows.append({"dataset": ds, "source_id": sid, "mask_kind": kind, **r})
            print(f"  {ds}/{sid} ({kind}): " + " ".join(f"{k}={r[k]}" for k in COUNT_FIELDS[1:]), flush=True)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()
    dev = ("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")) if args.device == "auto" else args.device
    t0 = time.perf_counter()
    print(f"=== v4.3 per-image clip rows (device={dev}) ===", flush=True)
    rows = per_image_rows(args.data_dir, dev)

    committed = json.loads((a.LOGS / "integrity_v4.json").read_text(encoding="utf-8"))["clipped_pixels_122_exact"]
    mismatches = []
    if len(rows) != committed["n_images"]:
        mismatches.append(f"n_images {len(rows)} != {committed['n_images']}")
    for k in COUNT_FIELDS:
        tot = sum(int(r[k]) for r in rows)
        if tot != committed[k]:
            mismatches.append(f"total {k}: per-image sum {tot} != committed {committed[k]}")
        for ds in a.DATASETS:
            s = sum(int(r[k]) for r in rows if r["dataset"] == ds)
            if s != committed["by_dataset"][ds][k]:
                mismatches.append(f"{ds} {k}: per-image sum {s} != committed {committed['by_dataset'][ds][k]}")
    if mismatches:
        print("FAILED: per-image rows do not reproduce committed integrity_v4.json totals; CSV NOT written:")
        for mm in mismatches:
            print("  " + mm)
        return 1

    out = a.LOGS / "clip_audit_122_per_image.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"[ok] {len(rows)} per-image rows reproduce every committed per-dataset and total clip count; wrote {out.name} "
          f"({time.perf_counter() - t0:.1f}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
