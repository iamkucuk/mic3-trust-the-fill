#!/usr/bin/env python3
"""
Read-only bridge to Stage-1 (`spikes/1.27-trust-the-fill/method.py`, commit 7eb3504).

Never modifies `method.py`, `backbone.py`, or `stem_lockin.py`. Computes the exact
Stage-1 `(mu_s1, sd_s1)` AND exposes Stage-1's internal mask-matched holdout `cal`,
its holdout prediction `mu_cal` and calibrated `sd_cal`, and its physics uncertainty
basis features (`feats_cal`, `feats_full`) in a single pass without redundant sparse
LU solves.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

SPIKE_DIR = Path(__file__).resolve().parent.parent
if str(SPIKE_DIR) not in sys.path:
    sys.path.insert(0, str(SPIKE_DIR))

from backbone import classify_mask_geometry, denormalize, detect_bragg_periodicity, normalize_observed
from method import (
    _CUTOFF_FEAT_KEYS,
    _CUTOFF_PRIOR,
    _NONCUT_FEAT_KEYS,
    _NONCUT_PRIOR,
    _build_mask_matched_holdout,
    _compute_unc_features,
    _cutoff_prior_for_names,
    _deterministic_seed,
    _fit_simplex_weights,
    _fit_unc_weights_and_scale,
    _run_physics_candidates,
)


GP_STACK_FEAT_KEYS = ("gp_sd", "gp_gap")
GP_STACK_FEAT_PRIOR = 0.06


def _insert_gp_mlfit_candidate(
    out: dict[str, Any], x_n: np.ndarray, m: np.ndarray, kind: str, obs_lo: float, obs_hi: float
) -> None:
    """Better-method candidate 1: add the unchanged `gp_matern_2d_mlfit` mean as blend member 4.

    Inserted after `rts_fixed` and before any lock-in member, so position-dependent code
    (`d_bih_spde` reads members 0/1, lock-in weight is read as the last weight) is unchanged.
    """
    v4_dir = str(SPIKE_DIR / "v4_blocker_fixes")
    if v4_dir not in sys.path:
        sys.path.insert(0, v4_dir)
    from baselines_v4 import gp_matern32_2d_norm

    if out["names"][:3] != ["biharmonic", "spde", "rts_fixed"]:
        raise RuntimeError(f"Unexpected Tier-1 member order: {out['names']}")
    gp_mu, gp_sd = gp_matern32_2d_norm(x_n, m, mask_kind=kind, obs_lo=obs_lo, obs_hi=obs_hi, fit_ml=True)
    out["cands"].insert(3, gp_mu)
    out["names"].insert(3, "gp_mlfit")
    out["gp_mu"] = gp_mu
    out["gp_sd"] = gp_sd


def run_stage1_bundle(
    img: np.ndarray,
    mask: np.ndarray,
    stack_gp: bool = False,
    cutoff_rts: bool = False,
) -> dict[str, Any]:
    """Run exact 7eb3504 Stage-1 and return both outputs and internal holdout artifacts.

    The returned `mu_s1` and `sd_s1` are bit-for-bit identical to
    `method.trust_the_fill_reconstruct(img, mask)` while avoiding a second Stage-1
    invocation when Stage-2 evaluates on the internal observed holdout `cal`.

    `stack_gp=True` (better-method candidate 1, non-cutoff masks only) adds the ML-fit GP mean
    as a blend member and its posterior std and |GP - blend| as 2 extra uncertainty features.
    Default `False` is the shipped Tier 1 v4.
    """
    m = np.asarray(mask, dtype=bool)
    obs = ~m
    x_n, center, scale = normalize_observed(img, m)
    if not m.any():
        mu, sd = denormalize(x_n, np.zeros_like(x_n), center, scale)
        return {
            "mu_s1": mu,
            "sd_s1": sd,
            "x_n": x_n,
            "center": center,
            "scale": scale,
            "mask_kind": "none",
            "is_periodic": False,
            "use_cal": False,
            "cal": np.zeros_like(m, dtype=bool),
            "comb": m.copy(),
            "mu_full_n": x_n.copy(),
            "std_full_n": np.zeros_like(x_n),
            "mu_cal_n": x_n.copy(),
            "std_cal_n": np.zeros_like(x_n),
            "obs_lo": float(np.min(x_n)),
            "obs_hi": float(np.max(x_n)),
            "obs_range_n": max(float(np.max(x_n) - np.min(x_n)), 1e-6),
            "feats_cal": None,
            "feats_full": None,
        }

    kind = classify_mask_geometry(m)
    bragg = detect_bragg_periodicity(img, m)
    is_periodic = bool(bragg["is_periodic"])
    seed = _deterministic_seed(m, x_n)

    obs_lo = float(np.min(x_n[obs]))
    obs_hi = float(np.max(x_n[obs]))
    obs_range_n = max(obs_hi - obs_lo, 1e-6)
    do_stack = stack_gp and kind != "cutoff"

    full_out = _run_physics_candidates(x_n, m, kind, use_lockin=is_periodic, cutoff_rts=cutoff_rts)
    if do_stack:
        _insert_gp_mlfit_candidate(full_out, x_n, m, kind, obs_lo, obs_hi)
    K = len(full_out["cands"])

    cal = _build_mask_matched_holdout(m, kind, seed)
    use_cal = int(cal.sum()) >= 40
    if do_stack and not use_cal:
        raise RuntimeError(f"stack_gp needs a holdout of >= 40 px; got {int(cal.sum())}")

    comb = m | cal
    feats_cal = None
    if use_cal:
        cal_out = _run_physics_candidates(x_n, comb, kind, use_lockin=is_periodic, cutoff_rts=cutoff_rts)
        if do_stack:
            _insert_gp_mlfit_candidate(cal_out, x_n, comb, kind, obs_lo, obs_hi)

        if kind == "cutoff":
            prior_w = _cutoff_prior_for_names(full_out["names"])
            rel_ridge = 0.06
        else:
            prior_w = None
            rel_ridge = 0.015

        if len(cal_out["cands"]) == K:
            w_ens = _fit_simplex_weights(
                [c[cal] for c in cal_out["cands"]],
                x_n[cal],
                prior_w=prior_w,
                rel_ridge=rel_ridge,
            )
            mu_cal = sum(w * c for w, c in zip(w_ens, cal_out["cands"]))
            mu_full = sum(w * c for w, c in zip(w_ens, full_out["cands"]))
        else:
            n_common = min(len(cal_out["cands"]), K)
            w_sub = _fit_simplex_weights(
                [c[cal] for c in cal_out["cands"][:n_common]],
                x_n[cal],
                rel_ridge=rel_ridge,
            )
            w_ens = np.zeros(K, dtype=np.float64)
            w_ens[:n_common] = w_sub
            mu_cal = sum(w * c for w, c in zip(w_sub, cal_out["cands"][:n_common]))
            mu_full = sum(w * c for w, c in zip(w_ens, full_out["cands"]))

        mu_cal[comb] = np.clip(mu_cal[comb], obs_lo, obs_hi)
        abs_err_cal = np.abs(x_n - mu_cal)

        w_li = float(w_ens[-1]) if (is_periodic and "lockin" in full_out["names"][-1]) else 0.0
        cal_lat_v = (w_li ** 2) * cal_out["lat_var"]
        full_lat_v = (w_li ** 2) * full_out["lat_var"]

        feats_cal = _compute_unc_features(
            x_n, mu_cal, cal_out["cands"], cal_out["base_std"], cal_lat_v, comb, kind
        )
        feats_full = _compute_unc_features(
            x_n, mu_full, full_out["cands"], full_out["base_std"], full_lat_v, m, kind
        )
        extra_keys: tuple[str, ...] = ()
        if do_stack:
            feats_cal["gp_sd"] = cal_out["gp_sd"]
            feats_cal["gp_gap"] = np.abs(cal_out["gp_mu"] - mu_cal)
            feats_full["gp_sd"] = full_out["gp_sd"]
            feats_full["gp_gap"] = np.abs(full_out["gp_mu"] - mu_full)
            extra_keys = GP_STACK_FEAT_KEYS

        keys, w_u, s_cal, c0 = _fit_unc_weights_and_scale(
            feats_cal, abs_err_cal, cal, obs_range_n, kind,
            extra_keys=extra_keys, extra_prior=GP_STACK_FEAT_PRIOR,
        )
        u_full = np.zeros_like(mu_full, dtype=np.float64)
        u_cal_field = np.zeros_like(mu_cal, dtype=np.float64)
        for idx_k, k_name in enumerate(keys):
            u_full += w_u[idx_k] * feats_full[k_name]
            u_cal_field += w_u[idx_k] * feats_cal[k_name]
        u_floor = float(np.mean(u_full[m])) + 1e-12
        std_full = s_cal * np.maximum(u_full + c0 * u_floor, 1e-12)
        u_cal_floor = float(np.mean(u_cal_field[comb])) + 1e-12
        std_cal = s_cal * np.maximum(u_cal_field + c0 * u_cal_floor, 1e-12)
        std_cal[~comb] = 0.0
    else:
        w_ens = np.ones(K, dtype=np.float64) / K
        mu_full = sum(w * c for w, c in zip(w_ens, full_out["cands"]))
        feats_full = _compute_unc_features(
            x_n, mu_full, full_out["cands"], full_out["base_std"], full_out["lat_var"], m, kind
        )
        if kind == "cutoff":
            std_full = feats_full["ana"]
        else:
            u_f = (
                0.28 * feats_full["ana"] / (float(np.sqrt(np.mean(feats_full["ana"][m] ** 2))) + 1e-8)
                + 0.32 * feats_full["epist"] / (float(np.sqrt(np.mean(feats_full["epist"][m] ** 2))) + 1e-8)
                + 0.15 * feats_full["d_bih_spde"] / (float(np.sqrt(np.mean(feats_full["d_bih_spde"][m] ** 2))) + 1e-8)
                + 0.15 * feats_full["g1_s2_T"] / (float(np.sqrt(np.mean(feats_full["g1_s2_T"][m] ** 2))) + 1e-8)
                + 0.10 * feats_full["sqrt_V"] / (float(np.sqrt(np.mean(feats_full["sqrt_V"][m] ** 2))) + 1e-8)
            )
            ana_rms = float(np.sqrt(np.mean(feats_full["ana"][m] ** 2))) + 1e-8
            u_f = u_f + 0.35 * float(np.mean(u_f[m]))
            std_full = 1.30 * u_f * (ana_rms / (float(np.sqrt(np.mean(u_f[m] ** 2))) + 1e-8))
        mu_cal = mu_full.copy()
        std_cal = std_full.copy()

    mu_full[m] = np.clip(mu_full[m], obs_lo, obs_hi)
    mu_full[obs] = x_n[obs]
    std_full[obs] = 0.0
    mu_cal[~comb] = x_n[~comb]

    mu_raw, sd_raw = denormalize(mu_full, std_full, center, scale)
    mu_cal_raw, sd_cal_raw = denormalize(mu_cal, std_cal, center, scale)

    return {
        "mu_s1": mu_raw,
        "sd_s1": sd_raw,
        "mu_cal_s1": mu_cal_raw,
        "sd_cal_s1": sd_cal_raw,
        "x_n": x_n,
        "center": center,
        "scale": scale,
        "mask_kind": kind,
        "is_periodic": is_periodic,
        "seed": seed,
        "use_cal": use_cal,
        "cal": cal,
        "comb": comb,
        "mu_full_n": mu_full,
        "std_full_n": std_full,
        "mu_cal_n": mu_cal,
        "std_cal_n": std_cal,
        "obs_lo": obs_lo,
        "obs_hi": obs_hi,
        "obs_range_n": obs_range_n,
        "feats_cal": feats_cal,
        "feats_full": feats_full,
        "weights": [float(w) for w in w_ens],
        "cand_names": list(full_out["names"]),
    }


def recalibrate_uncertainty_with_disagreement(
    bundle: dict[str, Any],
    mu_s2_full: np.ndarray,
    mu_s2_cal: np.ndarray,
    mask: np.ndarray,
    include_disagreement: bool = True,
) -> np.ndarray:
    """Re-fit Stage-1 spatial uncertainty using Stage-2 residuals + optional `|mu_s2 - mu_s1|` basis.

    Uses the exact same ridge-NNLS + 2-fold spatial cross-fit calibration as Stage-1,
    strictly on observed holdout `cal`, so Cov90/CalErr stay calibrated when mean changes.
    """
    from scipy.ndimage import gaussian_filter
    from method import _fit_nnls_linear_weights, _CALIB_LEVELS
    from metrics import gaussian_crps

    m = np.asarray(mask, dtype=bool)
    if not m.any() or not bundle["use_cal"] or bundle["feats_cal"] is None:
        return bundle["sd_s1"].copy()

    center = bundle["center"]
    scale = bundle["scale"]
    x_n = bundle["x_n"]
    cal = bundle["cal"]
    kind = bundle["mask_kind"]
    obs_range_n = bundle["obs_range_n"]

    mu2_full_n = (np.asarray(mu_s2_full, dtype=np.float64) - center) / scale
    mu2_cal_n = (np.asarray(mu_s2_cal, dtype=np.float64) - center) / scale

    abs_err_cal = np.abs(x_n - mu2_cal_n)

    feats_cal = dict(bundle["feats_cal"])
    feats_full = dict(bundle["feats_full"])

    if kind == "cutoff":
        base_keys = list(_CUTOFF_FEAT_KEYS)
        base_prior = list(_CUTOFF_PRIOR)
        ridge_frac = 0.22
        c0_grid = (0.0, 0.12, 0.25)
    else:
        base_keys = list(_NONCUT_FEAT_KEYS)
        base_prior = list(_NONCUT_PRIOR)
        ridge_frac = 0.18
        c0_grid = (0.15, 0.28, 0.42, 0.60, 0.85)

    if include_disagreement:
        d_cal = gaussian_filter(np.abs(mu2_cal_n - bundle["mu_cal_n"]), sigma=0.8)
        d_full = gaussian_filter(np.abs(mu2_full_n - bundle["mu_full_n"]), sigma=0.8)
        # Only include if non-degenerate on both cal and mask
        if float(np.std(d_cal[cal])) > 1e-8 and float(np.std(d_full[m])) > 1e-8:
            feats_cal["d_drunet"] = d_cal
            feats_full["d_drunet"] = d_full
            base_keys.append("d_drunet")
            base_prior.append(0.10)

    keys = tuple(base_keys)
    prior = np.asarray(base_prior, dtype=np.float64)
    prior = prior / float(np.sum(prior))

    ys, xs = np.nonzero(cal)
    F = np.column_stack([feats_cal[k][ys, xs] for k in keys])
    e = abs_err_cal[ys, xs]

    w_raw = _fit_nnls_linear_weights(F, e, prior, ridge_frac=ridge_frac, prior_pull=0.75)

    if e.size >= 100:
        span_y = int(ys.max() - ys.min())
        span_x = int(xs.max() - xs.min())
        coord = ys if span_y >= span_x else xs
        med = float(np.median(coord))
        f1 = coord <= med
        if int(f1.sum()) < 30 or int((~f1).sum()) < 30:
            f1 = (np.arange(e.size) % 2) == 0
        f2 = ~f1
        w1 = _fit_nnls_linear_weights(F[f1], e[f1], prior, ridge_frac=ridge_frac, prior_pull=0.75)
        w2 = _fit_nnls_linear_weights(F[f2], e[f2], prior, ridge_frac=ridge_frac, prior_pull=0.75)
        u_cal = np.empty(e.size, dtype=np.float64)
        u_cal[f2] = F[f2] @ w1
        u_cal[f1] = F[f1] @ w2
        u_in = F @ w_raw
        u_cal *= (float(np.mean(u_in)) + 1e-12) / (float(np.mean(u_cal)) + 1e-12)
    else:
        u_cal = F @ w_raw

    if e.size > 8000:
        step = e.size // 6000
        e_sub = e[::step]
        u_sub = u_cal[::step]
        ana_sub = feats_cal["ana"][ys, xs][::step]
    else:
        e_sub = e
        u_sub = u_cal
        ana_sub = feats_cal["ana"][ys, xs]

    u_mean = float(np.mean(u_sub)) + 1e-12
    ana_rms = float(np.sqrt(np.mean(ana_sub * ana_sub))) + 1e-12
    zeros = np.zeros_like(e_sub)
    dr = max(obs_range_n, 1e-6)

    best_obj = 1e18
    best_s = 1.0
    best_c0 = c0_grid[0]
    for c0 in c0_grid:
        u_eff = u_sub + c0 * u_mean
        u_eff_rms = float(np.sqrt(np.mean(u_eff * u_eff))) + 1e-12
        s_anchor = float(np.sqrt(np.mean(e_sub * e_sub))) / u_eff_rms
        s_lo = 0.78 if kind == "cutoff" else 0.45
        s_grid = s_anchor * np.geomspace(s_lo, 2.4, 31)
        if kind == "cutoff":
            s_floor = 0.88 * (ana_rms / u_eff_rms)
            s_grid = np.maximum(s_grid, s_floor)

        for s in s_grid:
            sd = s * u_eff
            crps_val = float(np.mean(gaussian_crps(e_sub, zeros, sd))) / dr
            gaps = []
            cov90 = 0.0
            for nom, zq in _CALIB_LEVELS:
                cov = float(np.mean(e_sub <= zq * sd))
                gaps.append(abs(cov - nom))
                if nom == 0.90:
                    cov90 = cov
            cal_err = float(np.mean(gaps))
            obj = crps_val + 0.20 * cal_err + 0.10 * abs(cov90 - 0.90)
            if obj < best_obj:
                best_obj = obj
                best_s = float(s)
                best_c0 = float(c0)

    u_full = np.zeros_like(mu2_full_n, dtype=np.float64)
    for idx_k, k_name in enumerate(keys):
        u_full += w_raw[idx_k] * feats_full[k_name]
    u_floor = float(np.mean(u_full[m])) + 1e-12
    std_full_n = best_s * np.maximum(u_full + best_c0 * u_floor, 1e-12)
    std_full_n[~m] = 0.0
    _, sd_raw = denormalize(mu2_full_n, std_full_n, center, scale)
    return sd_raw
