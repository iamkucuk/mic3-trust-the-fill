#!/usr/bin/env python3
"""Optional equal-footing control arm with cutoff choice between GP-mlfit and Kalman-RTS.

Lives in `better_method/` so `v4_blocker_fixes/baselines_v4.py` remains byte-identical
and `replay_v4.py`'s SHA-256 manifest is untouched.

On non-cutoff masks (`kind != "cutoff"`): delegates directly to
`gp_mlfit_pnp_drunet_reconstruct` (byte-identical to the frozen control).
On cutoff masks (`kind == "cutoff"`): runs the same cutoff holdout `cal` as
`stack_gp_pnp_drunet_cutrts`, blends `gp_matern32_2d_norm(fit_ml=True)` and
`kalman_rts_fixed_norm` by SLSQP on the simplex (`prior_w=[0.90, 0.10]`,
`rel_ridge=0.06`), and calibrates sigma with `fit_and_predict_pure_nob_std`
(`ana_own=gp_sd`, plus 2-member ensemble spread `epist` with `extra_prior=0.10`).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import gaussian_filter

HERE = Path(__file__).resolve().parent
SPIKE_DIR = HERE.parent
for _p in (str(SPIKE_DIR), str(SPIKE_DIR / "drunet_fwsp"), str(SPIKE_DIR / "v4_blocker_fixes")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from backbone import (  # noqa: E402
    classify_mask_geometry,
    denormalize,
    kalman_rts_fixed_norm,
    normalize_observed,
)
from baselines_v4 import (  # noqa: E402
    compute_pure_nob_features,
    fit_and_predict_pure_nob_std,
    gp_matern32_2d_norm,
    gp_mlfit_pnp_drunet_reconstruct,
)
from drunet_model import state_dict_sha256  # noqa: E402
from method import (  # noqa: E402
    _build_mask_matched_holdout,
    _deterministic_seed,
    _fit_simplex_weights,
)


def gp_mlfit_pnp_drunet_cutrts_reconstruct(
    img: np.ndarray,
    mask: np.ndarray,
    model: Any,
    frozen_sha: str,
    verify_reset_sha: bool = True,
    return_meta: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Equal-footing control (`gp_mlfit_pnp_drunet`) plus cutoff holdout choice with Kalman-RTS."""
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        return gp_mlfit_pnp_drunet_reconstruct(
            img, mask, model=model, frozen_sha=frozen_sha,
            verify_reset_sha=verify_reset_sha, return_meta=return_meta,
        )

    kind = classify_mask_geometry(m)
    if kind != "cutoff":
        return gp_mlfit_pnp_drunet_reconstruct(
            img, mask, model=model, frozen_sha=frozen_sha,
            verify_reset_sha=verify_reset_sha, return_meta=return_meta,
        )

    obs = ~m
    x_n, center, scale = normalize_observed(img, m)
    sha_before = state_dict_sha256(model) if verify_reset_sha else frozen_sha
    if sha_before != frozen_sha:
        raise RuntimeError(f"Pre-image weight SHA mismatch: {sha_before} != {frozen_sha}")

    seed = _deterministic_seed(m, x_n)
    cal = _build_mask_matched_holdout(m, kind, seed)
    if int(cal.sum()) < 40:
        raise RuntimeError(f"gp_mlfit_pnp_drunet_cutrts requires cutoff holdout >= 40 px; got {int(cal.sum())}")

    obs_lo = float(np.min(x_n[obs]))
    obs_hi = float(np.max(x_n[obs]))
    obs_range_n = max(obs_hi - obs_lo, 1e-6)
    comb = m | cal

    gp_full, gp_sd_full = gp_matern32_2d_norm(
        x_n, m, mask_kind=kind, obs_lo=obs_lo, obs_hi=obs_hi, fit_ml=True
    )
    rts_full, _ = kalman_rts_fixed_norm(x_n, m)

    gp_cal, gp_sd_cal = gp_matern32_2d_norm(
        x_n, comb, mask_kind=kind, obs_lo=obs_lo, obs_hi=obs_hi, fit_ml=True
    )
    rts_cal, _ = kalman_rts_fixed_norm(x_n, comb)

    prior_w = np.array([0.90, 0.10], dtype=np.float64)
    w_ens = _fit_simplex_weights(
        [gp_cal[cal], rts_cal[cal]],
        x_n[cal],
        prior_w=prior_w,
        rel_ridge=0.06,
    )

    mu_cal_n = w_ens[0] * gp_cal + w_ens[1] * rts_cal
    mu_cal_n[comb] = np.clip(mu_cal_n[comb], obs_lo, obs_hi)
    abs_err_cal = np.abs(x_n - mu_cal_n)

    mu_full_n = w_ens[0] * gp_full + w_ens[1] * rts_full
    mu_full_n[m] = np.clip(mu_full_n[m], obs_lo, obs_hi)
    mu_full_n[obs] = x_n[obs]

    feats_cal = compute_pure_nob_features(x_n, mu_cal_n, comb, kind, ana_own=gp_sd_cal)
    feats_full = compute_pure_nob_features(x_n, mu_full_n, m, kind, ana_own=gp_sd_full)
    feats_cal["epist"] = gaussian_filter(np.std(np.stack([gp_cal, rts_cal], axis=0), axis=0), sigma=1.2)
    feats_full["epist"] = gaussian_filter(np.std(np.stack([gp_full, rts_full], axis=0), axis=0), sigma=1.2)

    std_full_n = fit_and_predict_pure_nob_std(
        feats_cal,
        feats_full,
        abs_err_cal,
        cal,
        m,
        obs_range_n,
        kind,
        has_ana_own=True,
        extra_keys=("epist",),
        extra_prior=0.10,
    )
    std_full_n[obs] = 0.0
    mu_raw, sd_raw = denormalize(mu_full_n, std_full_n, center, scale)

    sha_after = state_dict_sha256(model) if verify_reset_sha else frozen_sha
    if sha_after != frozen_sha:
        raise RuntimeError(f"Post-image weight SHA mismatch: {sha_after} != {frozen_sha}")

    meta = {
        "mask_kind": kind,
        "use_cal": True,
        "cal_px": int(cal.sum()),
        "w_pnp": 0.0,
        "reset_ok": True,
        "cand_names": ["gp_mlfit", "rts_cut"],
        "weights": [float(w) for w in w_ens],
    }
    return (mu_raw, sd_raw, meta) if return_meta else (mu_raw, sd_raw)
