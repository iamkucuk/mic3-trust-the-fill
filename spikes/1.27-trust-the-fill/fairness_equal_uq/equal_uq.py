#!/usr/bin/env python3
"""
Equal-footing control (fairness audit fix #3): two committed baseline fills
(`biharmonic`, `kalman_rts_fixed_norm` with p00=25.0) fed through the UNCHANGED
Tier-1 spatial uncertainty head of `../method.py`.

What is shared with Tier 1, bit for bit (read-only imports, nothing re-implemented):
  - the observed-pixel holdout `cal` from `method._build_mask_matched_holdout`
    (same mask-kind classifier, same deterministic seed);
  - the uncertainty basis fields `feats_cal` / `feats_full` from
    `method._compute_unc_features`, exactly as Tier 1 computes them
    (obtained through the read-only `../drunet_fwsp/stage1_bridge.run_stage1_bundle`);
  - the ridge-NNLS weights + 2-fold out-of-fold `(s, c0)` calibration
    `method._fit_unc_weights_and_scale` (method.py:566-664), called unchanged;
  - the std assembly `s * max(u + c0 * mean(u[mask]), 1e-12)`, std = 0 on observed
    pixels (method.py:746-750, 773).

What differs from Tier 1 (the only change):
  - the mean is the baseline's own fill, bit-identical to the committed baseline
    function (`backbone.biharmonic_baseline` / `eval_server.kalman_rts_fixed_cal_baseline`);
  - the residuals the head is fitted to are `|x - baseline_fill(x, mask | cal)|` on `cal`
    instead of Tier 1's ensemble residuals.

If the holdout is too small (`cal.sum() < 40`), Tier 1 has no residuals to fit and uses a
fixed fallback std (method.py:751-769); the wrapper then returns that same Tier-1 std.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Callable

import numpy as np

HERE = Path(__file__).resolve().parent
SPIKE_DIR = HERE.parent
for _p in (str(SPIKE_DIR), str(SPIKE_DIR / "drunet_fwsp")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from backbone import biharmonic_norm_core, denormalize, kalman_rts_fixed_norm  # noqa: E402
from method import _fit_unc_weights_and_scale  # noqa: E402
from stage1_bridge import run_stage1_bundle  # noqa: E402


def _fill_biharmonic(x_n: np.ndarray, m: np.ndarray) -> np.ndarray:
    # Same call as backbone.biharmonic_baseline and local_val._biharmonic_cal_local.
    return biharmonic_norm_core(x_n, m, clip_obs=True)


def _fill_kalman_rts_fixed(x_n: np.ndarray, m: np.ndarray) -> np.ndarray:
    # Same call as eval_server.kalman_rts_fixed_cal_baseline (p00 = 25.0).
    return kalman_rts_fixed_norm(x_n, m)[0]


FILLS: dict[str, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
    "biharmonic_spatial_uq": _fill_biharmonic,
    "kalman_rts_fixed_spatial_uq": _fill_kalman_rts_fixed,
}


def head_std_n(bundle: dict[str, Any], mu_cal_n: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Tier-1 spatial uncertainty head, unchanged, fitted to the residuals of `mu_cal_n` on `cal`.

    Returns the std in normalized units (0 on observed pixels) and the fitted head parameters.
    Feeding Tier 1's own `bundle["mu_cal_n"]` reproduces Tier 1's std exactly (checked offline).
    """
    m = np.asarray(mask, dtype=bool)
    if not bundle["use_cal"]:
        std = np.array(bundle["std_full_n"], dtype=np.float64, copy=True)
        std[~m] = 0.0
        return std, {"use_cal": False, "clip_changed_px": 0}

    x_n = bundle["x_n"]
    comb = bundle["comb"]
    mu_cal = np.array(mu_cal_n, dtype=np.float64, copy=True)
    before = mu_cal[comb].copy()
    mu_cal[comb] = np.clip(mu_cal[comb], bundle["obs_lo"], bundle["obs_hi"])  # method.py:731
    clip_changed = int(np.count_nonzero(mu_cal[comb] != before))
    abs_err_cal = np.abs(x_n - mu_cal)  # method.py:732

    keys, w_u, s_cal, c0 = _fit_unc_weights_and_scale(
        bundle["feats_cal"], abs_err_cal, bundle["cal"], bundle["obs_range_n"], bundle["mask_kind"]
    )
    feats_full = bundle["feats_full"]
    u_full = np.zeros_like(x_n, dtype=np.float64)
    for idx_k, k_name in enumerate(keys):
        u_full += w_u[idx_k] * feats_full[k_name]
    u_floor = float(np.mean(u_full[m])) + 1e-12
    std = s_cal * np.maximum(u_full + c0 * u_floor, 1e-12)
    std[~m] = 0.0
    return std, {
        "use_cal": True,
        "clip_changed_px": clip_changed,
        "s_cal": float(s_cal),
        "c0": float(c0),
        "w_u": {k: float(w) for k, w in zip(keys, w_u)},
    }


def equal_uq_from_bundle(
    bundle: dict[str, Any], mask: np.ndarray, method: str
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Return `(mean_float32, std_float32, meta)` in native units for one equal-footing baseline."""
    m = np.asarray(mask, dtype=bool)
    fill = FILLS[method]
    x_n = bundle["x_n"]
    if not m.any():
        mu, sd = denormalize(x_n, np.zeros_like(x_n), bundle["center"], bundle["scale"])
        return mu, sd, {"use_cal": False, "clip_changed_px": 0}
    mu_full_n = fill(x_n, m)
    mu_cal_n = fill(x_n, bundle["comb"]) if bundle["use_cal"] else mu_full_n
    std_n, meta = head_std_n(bundle, mu_cal_n, m)
    mu, sd = denormalize(mu_full_n, std_n, bundle["center"], bundle["scale"])
    return mu, sd, meta


def equal_uq_reconstruct(img: np.ndarray, mask: np.ndarray, method: str) -> tuple[np.ndarray, np.ndarray]:
    """Single-method convenience entry point (runs the Tier-1 bundle once)."""
    m = np.asarray(mask, dtype=bool)
    bundle = run_stage1_bundle(img, m)
    mu, sd, _ = equal_uq_from_bundle(bundle, m, method)
    return mu, sd


def tier1_invariance_maxdiff(bundle: dict[str, Any], mask: np.ndarray) -> float:
    """Max |diff| between Tier 1's std and this head refitted to Tier 1's own holdout residuals.

    0.0 means the head used here is the unchanged Tier-1 head (only its residual target differs
    for the baselines).
    """
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return 0.0
    std_n, _ = head_std_n(bundle, bundle["mu_cal_n"], m)
    _, sd = denormalize(bundle["mu_full_n"], std_n, bundle["center"], bundle["scale"])
    return float(np.max(np.abs(sd.astype(np.float64) - np.asarray(bundle["sd_s1"], dtype=np.float64))))
