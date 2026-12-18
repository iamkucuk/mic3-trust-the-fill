#!/usr/bin/env python3
"""
Standalone external baselines and pure-noB equal-footing controls for Challenge 1.27 (v4).

Strictly zero Tier-1 borrowing: none of the methods here invoke `method.trust_the_fill_reconstruct`,
`stage1_bridge.run_stage1_bundle`, or any Tier-1 candidate fill (`epist`, `d_bih_spde`, Tier-1 `mu`,
or Tier-1 `ana`). Every method is scale-invariant, deterministic, fails loud on non-finite observed
pixels via `backbone.normalize_observed`, and never reads masked pixel values (`0.0` diff under
`0.0` / `NaN` / `1e9` masked poisoning).

Methods implemented:
  1. `biharmonic_noB_uq`      : Scale-invariant biharmonic fill + pure-noB v4 spatial UQ head.
  2. `kalman_noB_uq`          : Scale-invariant Kalman-RTS (p00=25) fill + own RTS std + pure-noB v4 UQ head.
  3. `gp_matern_2d`           : External 2D anisotropic Matern-3/2 Gaussian Process (Kriging)
                                with analytic GP posterior std + equal pure-noB v4 UQ head.
  4. `biharmonic_pnp_drunet`  : Standalone pretrained neural baseline (biharmonic init + same frozen
                                32M `deepinv/drunet_gray.pth` 3-iter PnP-HQS + 4-view TTA + holdout
                                blend + pure-noB Stage-2 UQ head; zero Tier-1 solver).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.ndimage import distance_transform_edt, gaussian_filter, gaussian_filter1d
from scipy.optimize import minimize

HERE = Path(__file__).resolve().parent
SPIKE_DIR = HERE.parent
for _p in (str(SPIKE_DIR), str(SPIKE_DIR / "drunet_fwsp")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from backbone import (  # noqa: E402
    biharmonic_norm_core,
    classify_mask_geometry,
    denormalize,
    estimate_obs_noise_and_corr,
    kalman_rts_fixed_norm,
    normalize_observed,
)
from method import (  # noqa: E402
    _CALIB_LEVELS,
    _build_mask_matched_holdout,
    _deterministic_seed,
    _fit_nnls_linear_weights,
    _norm_conv,
    _obs_grad_1st,
    _solve_gmrf_variances,
    compute_v4_directional_and_nlf_features,
)
from metrics import gaussian_crps  # noqa: E402


# ---------------------------------------------------------------------------
# Pure-noB v4 observable uncertainty features (ZERO Tier-1 borrowing)
# ---------------------------------------------------------------------------

_NOB_NONCUT_KEYS = ("g1_s2_T", "sqrt_V", "sqrt_T", "nlf", "hp_s6", "dirn", "drm", "lapmu")
_NOB_NONCUT_PRIOR = (0.20, 0.16, 0.12, 0.06, 0.06, 0.08, 0.08, 0.08)

_NOB_CUTOFF_KEYS = ("sat_Ly", "near_rough", "nlf", "dirn", "drm", "lapmu")
_NOB_CUTOFF_PRIOR = (0.45, 0.18, 0.06, 0.06, 0.06, 0.06)


def compute_pure_nob_features(
    x_n: np.ndarray,
    rec_mu: np.ndarray,
    mask: np.ndarray,
    mask_kind: str,
    ana_own: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute strictly observable + own-fill v4 uncertainty features (zero Tier-1 features)."""
    m = np.asarray(mask, dtype=bool)
    obs = ~m
    H, W = x_n.shape
    edt = distance_transform_edt(m)
    stats = estimate_obs_noise_and_corr(x_n, m)
    L = float(np.sqrt(stats["Ly"] * stats["Lx"]))
    Ly = float(stats["Ly"])
    kappa = 1.0 / max(L, 1.5)

    g1, g1_ok = _obs_grad_1st(x_n, obs)
    g1_s2 = _norm_conv(g1, g1_ok, sigma=2.0)
    g1_s5 = _norm_conv(g1, g1_ok, sigma=5.0)

    if mask_kind == "cutoff":
        sat_Ly = np.sqrt(np.maximum(1.0 - np.exp(-2.0 * edt / max(Ly, 1.5)), 1e-8))
        obs_rows = np.flatnonzero(obs.mean(axis=1) > 0.5)
        if obs_rows.size >= 4:
            last_obs = int(obs_rows[-1])
            first_obs = int(obs_rows[0])
            is_bottom = (H - 1 - last_obs) >= first_obs
            b_slice = obs_rows[-16:] if is_bottom else obs_rows[:16]
            col_g1 = np.mean(g1_s5[b_slice], axis=0)
            col_g1_s = gaussian_filter1d(col_g1, sigma=max(4.0, 0.4 * stats["Lx"]), mode="nearest")
            col_g1_norm = np.clip(col_g1_s / (float(np.mean(col_g1_s)) + 1e-6), 0.35, 2.5)
            near_rough = sat_Ly * col_g1_norm[None, :]
        else:
            near_rough = sat_Ly
        v4_f = compute_v4_directional_and_nlf_features(
            x_n, m, rec_mu, fallback_sig=stats["sig_n"], sat_Ly=sat_Ly
        )
        feats: dict[str, np.ndarray] = {
            "sat_Ly": sat_Ly,
            "near_rough": near_rough,
            "nlf": v4_f["nlf"],
            "dirn": v4_f["dirn"],
            "drm": v4_f["drm"],
            "lapmu": v4_f["lapmu"],
        }
        if ana_own is not None:
            feats["ana_own"] = np.maximum(np.asarray(ana_own, dtype=np.float64), 1e-12)
        return feats

    T_scr, V_g1 = _solve_gmrf_variances(m, kappa=kappa, q_field=g1_s5 ** 2)
    sqrt_T = np.sqrt(T_scr)
    sqrt_V = np.sqrt(V_g1)

    w_obs = obs.astype(np.float64)
    loc_bg = _norm_conv(x_n, w_obs, sigma=4.0, min_conf=0.05)
    hp_abs = np.where(obs, np.abs(x_n - loc_bg), 0.0)
    hp_s6 = _norm_conv(hp_abs, w_obs, sigma=6.0, min_conf=0.08)

    v4_f = compute_v4_directional_and_nlf_features(
        x_n, m, rec_mu, fallback_sig=stats["sig_n"], sat_Ly=None
    )
    feats = {
        "g1_s2_T": g1_s2 * sqrt_T,
        "sqrt_V": sqrt_V,
        "sqrt_T": sqrt_T,
        "nlf": v4_f["nlf"],
        "hp_s6": hp_s6,
        "dirn": v4_f["dirn"],
        "drm": v4_f["drm"],
        "lapmu": v4_f["lapmu"],
    }
    if ana_own is not None:
        feats["ana_own"] = np.maximum(np.asarray(ana_own, dtype=np.float64), 1e-12)
    return feats


def fit_and_predict_pure_nob_std(
    feats_cal: dict[str, np.ndarray],
    feats_full: dict[str, np.ndarray],
    abs_err_cal: np.ndarray,
    cal_mask: np.ndarray,
    full_mask: np.ndarray,
    obs_range_n: float,
    mask_kind: str,
    has_ana_own: bool,
    extra_keys: tuple[str, ...] = (),
    extra_prior: float = 0.06,
    use_s2_iw_power: bool = False,
    cal_comb: np.ndarray | None = None,
) -> np.ndarray:
    """Fit ridge-NNLS + 2-fold OOF `(s, c0)` strictly on `cal` using pure-noB features."""
    if mask_kind == "cutoff":
        b_keys = list(_NOB_CUTOFF_KEYS)
        b_prior = list(_NOB_CUTOFF_PRIOR)
        if has_ana_own:
            b_keys.insert(1, "ana_own")
            b_prior.insert(1, 0.25)
        ridge_frac = 0.22
        prior_pull = 0.75
        c0_grid = (0.0, 0.12, 0.25)
        power = 1.0
    else:
        b_keys = list(_NOB_NONCUT_KEYS)
        b_prior = list(_NOB_NONCUT_PRIOR)
        if has_ana_own:
            b_keys.insert(0, "ana_own")
            b_prior.insert(0, 0.24)
        ridge_frac = 0.14 if use_s2_iw_power else 0.18
        prior_pull = 0.55 if use_s2_iw_power else 0.75
        c0_grid = (0.15, 0.28, 0.42, 0.60, 0.85)
        power = 1.25 if use_s2_iw_power else 1.0

    for ek in extra_keys:
        ec = feats_cal[ek]
        ef = feats_full[ek]
        if float(np.std(ec[cal_mask])) > 1e-8 and float(np.std(ef[full_mask])) > 1e-8:
            b_keys.append(ek)
            b_prior.append(extra_prior)

    keys = tuple(b_keys)
    prior = np.asarray(b_prior, dtype=np.float64)
    prior = prior / float(np.sum(prior))

    ys, xs = np.nonzero(cal_mask)
    F_cal = np.column_stack([feats_cal[k][ys, xs] for k in keys])
    e = abs_err_cal[ys, xs]

    if use_s2_iw_power and cal_comb is not None:
        from method_drunet_fwsp import _fit_nnls_linear_weights_iw, _gap_depth_importance_weights

        sw = _gap_depth_importance_weights(cal_mask, cal_comb, full_mask, clip=5.0)
        w_raw = _fit_nnls_linear_weights_iw(F_cal, e, prior, ridge_frac, prior_pull, sw)
    else:
        sw = None
        w_raw = _fit_nnls_linear_weights(F_cal, e, prior, ridge_frac=ridge_frac, prior_pull=prior_pull)

    if e.size >= 100:
        span_y = int(ys.max() - ys.min())
        span_x = int(xs.max() - xs.min())
        coord = ys if span_y >= span_x else xs
        f1 = coord <= float(np.median(coord))
        if int(f1.sum()) < 30 or int((~f1).sum()) < 30:
            f1 = (np.arange(e.size) % 2) == 0
        f2 = ~f1
        if sw is not None:
            from method_drunet_fwsp import _fit_nnls_linear_weights_iw

            w1 = _fit_nnls_linear_weights_iw(F_cal[f1], e[f1], prior, ridge_frac, prior_pull, sw[f1])
            w2 = _fit_nnls_linear_weights_iw(F_cal[f2], e[f2], prior, ridge_frac, prior_pull, sw[f2])
            u_cal = np.empty(e.size, dtype=np.float64)
            u_cal[f2] = F_cal[f2] @ w1
            u_cal[f1] = F_cal[f1] @ w2
            u_in = F_cal @ w_raw
            u_cal *= (float(np.average(u_in, weights=sw)) + 1e-12) / (float(np.average(u_cal, weights=sw)) + 1e-12)
        else:
            w1 = _fit_nnls_linear_weights(F_cal[f1], e[f1], prior, ridge_frac=ridge_frac, prior_pull=prior_pull)
            w2 = _fit_nnls_linear_weights(F_cal[f2], e[f2], prior, ridge_frac=ridge_frac, prior_pull=prior_pull)
            u_cal = np.empty(e.size, dtype=np.float64)
            u_cal[f2] = F_cal[f2] @ w1
            u_cal[f1] = F_cal[f1] @ w2
            u_in = F_cal @ w_raw
            u_cal *= (float(np.mean(u_in)) + 1e-12) / (float(np.mean(u_cal)) + 1e-12)
    else:
        u_cal = F_cal @ w_raw

    if power != 1.0:
        u_cal = np.maximum(u_cal, 1e-12) ** power

    floor_key = "ana_own" if has_ana_own else ("sat_Ly" if mask_kind == "cutoff" else "sqrt_T")
    if e.size > 8000:
        step = e.size // 6000
        e_sub = e[::step]
        u_sub = u_cal[::step]
        ana_sub = feats_cal[floor_key][ys, xs][::step]
    else:
        e_sub = e
        u_sub = u_cal
        ana_sub = feats_cal[floor_key][ys, xs]

    u_mean = float(np.mean(u_sub)) + 1e-12
    ana_rms = float(np.sqrt(np.mean(ana_sub * ana_sub))) + 1e-12
    zeros = np.zeros_like(e_sub)
    dr = max(obs_range_n, 1e-6)

    best_obj, best_s, best_c0 = 1e18, 1.0, c0_grid[0]
    for c0 in c0_grid:
        u_eff = u_sub + c0 * u_mean
        u_eff_rms = float(np.sqrt(np.mean(u_eff * u_eff))) + 1e-12
        s_anchor = float(np.sqrt(np.mean(e_sub * e_sub))) / u_eff_rms
        s_lo = 0.78 if mask_kind == "cutoff" else 0.45
        s_grid = s_anchor * np.geomspace(s_lo, 2.4, 31)
        if mask_kind == "cutoff":
            s_grid = np.maximum(s_grid, 0.88 * (ana_rms / u_eff_rms))
        for s in s_grid:
            sd = s * u_eff
            crps_val = float(np.mean(gaussian_crps(e_sub, zeros, sd))) / dr
            gaps, cov90 = [], 0.0
            for nom, zq in _CALIB_LEVELS:
                cov = float(np.mean(e_sub <= zq * sd))
                gaps.append(abs(cov - nom))
                if nom == 0.90:
                    cov90 = cov
            obj = crps_val + 0.20 * float(np.mean(gaps)) + 0.10 * abs(cov90 - 0.90)
            if obj < best_obj:
                best_obj, best_s, best_c0 = obj, float(s), float(c0)

    u_full = np.zeros_like(feats_full[keys[0]], dtype=np.float64)
    for idx_k, k_name in enumerate(keys):
        u_full += w_raw[idx_k] * feats_full[k_name]
    if power != 1.0:
        u_full = np.maximum(u_full, 1e-12) ** power
    u_floor = float(np.mean(u_full[full_mask])) + 1e-12
    std_full_n = best_s * np.maximum(u_full + best_c0 * u_floor, 1e-12)
    std_full_n[~full_mask] = 0.0
    return std_full_n


# ---------------------------------------------------------------------------
# 1 & 2. Pure-noB Equal-Footing Baselines (Biharmonic & Kalman-RTS p00=25)
# ---------------------------------------------------------------------------

def _standalone_fill_with_nob_uq(
    img: np.ndarray,
    mask: np.ndarray,
    fill_kind: str,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    m = np.asarray(mask, dtype=bool)
    obs = ~m
    x_n, center, scale = normalize_observed(img, m)
    if not m.any():
        mu, sd = denormalize(x_n, np.zeros_like(x_n), center, scale)
        return mu, sd, {"mask_kind": "none", "use_cal": False}

    kind = classify_mask_geometry(m)
    seed = _deterministic_seed(m, x_n)
    cal = _build_mask_matched_holdout(m, kind, seed)
    use_cal = int(cal.sum()) >= 40
    obs_lo = float(np.min(x_n[obs]))
    obs_hi = float(np.max(x_n[obs]))
    obs_range_n = max(obs_hi - obs_lo, 1e-6)

    def _run_fill(m_cur: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        if fill_kind == "biharmonic":
            return biharmonic_norm_core(x_n, m_cur, clip_obs=True), None
        if fill_kind == "kalman":
            mu_k, sd_k = kalman_rts_fixed_norm(x_n, m_cur)
            return mu_k, sd_k
        if fill_kind == "gp_matern_2d":
            return gp_matern32_2d_norm(x_n, m_cur, mask_kind=kind, obs_lo=obs_lo, obs_hi=obs_hi, fit_ml=False)
        if fill_kind == "gp_matern_2d_mlfit":
            return gp_matern32_2d_norm(x_n, m_cur, mask_kind=kind, obs_lo=obs_lo, obs_hi=obs_hi, fit_ml=True)
        raise ValueError(f"Unknown fill_kind: {fill_kind}")

    mu_full_n, ana_full = _run_fill(m)
    if use_cal:
        comb = m | cal
        mu_cal_n, ana_cal = _run_fill(comb)
        mu_cal_c = mu_cal_n.copy()
        mu_cal_c[comb] = np.clip(mu_cal_c[comb], obs_lo, obs_hi)
        abs_err_cal = np.abs(x_n - mu_cal_c)
        feats_cal = compute_pure_nob_features(x_n, mu_cal_c, comb, kind, ana_own=ana_cal)
        feats_full = compute_pure_nob_features(x_n, mu_full_n, m, kind, ana_own=ana_full)
        std_full_n = fit_and_predict_pure_nob_std(
            feats_cal, feats_full, abs_err_cal, cal, m, obs_range_n, kind,
            has_ana_own=(ana_full is not None),
        )
    else:
        if ana_full is not None:
            std_full_n = np.maximum(ana_full, 1e-6)
        else:
            std_full_n = np.maximum(distance_transform_edt(m), 0.5) * 0.25
        std_full_n[obs] = 0.0

    mu_full_n[obs] = x_n[obs]
    std_full_n[obs] = 0.0
    mu_raw, sd_raw = denormalize(mu_full_n, std_full_n, center, scale)
    return mu_raw, sd_raw, {"mask_kind": kind, "use_cal": use_cal, "cal_px": int(cal.sum())}


def biharmonic_noB_uq_reconstruct(
    img: np.ndarray, mask: np.ndarray, return_meta: bool = False
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    mu, sd, meta = _standalone_fill_with_nob_uq(img, mask, "biharmonic")
    return (mu, sd, meta) if return_meta else (mu, sd)


def kalman_noB_uq_reconstruct(
    img: np.ndarray, mask: np.ndarray, return_meta: bool = False
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    mu, sd, meta = _standalone_fill_with_nob_uq(img, mask, "kalman")
    return (mu, sd, meta) if return_meta else (mu, sd)


# ---------------------------------------------------------------------------
# 3. External Baseline 2: 2D Anisotropic Matern-3/2 Gaussian Process (Kriging)
# ---------------------------------------------------------------------------

def _select_obs_uniform_by_dist(d_obs: np.ndarray, max_n: int, frac_near: float = 0.75) -> np.ndarray:
    """Select up to `max_n` observed indices prioritizing smaller `d_obs`, breaking exact
    distance ties uniformly via deterministic `np.linspace` instead of row-major truncation."""
    n = len(d_obs)
    if n <= max_n:
        return np.arange(n, dtype=int)
    n_near = int(round(frac_near * max_n))
    uniq_d = np.unique(d_obs)
    near_parts: list[np.ndarray] = []
    rem = n_near
    for dv in uniq_d:
        if rem <= 0:
            break
        idxs = np.flatnonzero(d_obs == dv)
        if len(idxs) <= rem:
            near_parts.append(idxs)
            rem -= len(idxs)
        else:
            near_parts.append(idxs[np.linspace(0, len(idxs) - 1, rem, dtype=int)])
            rem = 0
    near_idx = np.concatenate(near_parts) if near_parts else np.array([], dtype=int)
    used = np.zeros(n, dtype=bool)
    used[near_idx] = True
    far_pool = np.flatnonzero(~used)
    n_far = max_n - len(near_idx)
    if n_far > 0 and len(far_pool) > 0:
        far_idx = far_pool[np.linspace(0, len(far_pool) - 1, min(n_far, len(far_pool)), dtype=int)]
        return np.concatenate([near_idx, far_idx])
    return near_idx


def _fit_matern32_ml_params(
    x_n: np.ndarray,
    obs: np.ndarray,
    obs_mean: float,
    var_tot: float,
    ly_init: float,
    lx_init: float,
    sign_init: float,
) -> tuple[float, float, float]:
    """Fit anisotropic Matern-3/2 kernel hyperparameters (Ly, Lx, sig_n) by marginal likelihood.

    Specification (pre-registered v4.2, closing F-2):
      - Up to 10 random 20x20 windows containing >= 100 observed pixels (max 300 pts/window),
        drawn deterministically with `np.random.default_rng(12345)`; requires >= 3 valid windows.
      - Sum of Gaussian negative log marginal likelihoods of mean-subtracted observed pixels
        under Matern-3/2 (`sig_f2 = max(var - sig_n^2, 0.15*var)`, `noise_var = max(sig_n^2, 1e-6*var)`,
        diagonal jitter `1e-6 * sig_f2`).
      - L-BFGS-B on log(Ly, Lx, sig_n), bounds Ly,Lx in [2, 64], sig_n in [1e-4, 0.95],
        maxiter=40, 2 starts: rule-of-thumb and (6.0, 6.0, 0.1); lower NLL wins.
    """
    H, W = x_n.shape
    win = 20
    if H < win or W < win:
        raise ValueError(f"gp_matern_2d_mlfit: image shape {(H, W)} smaller than {win}x{win}")

    # Exact integral image count of observed pixels in every window (20x20 standard; 32x32 only if >75% missing)
    oi = obs.astype(np.int32)
    cs = np.zeros((H + 1, W + 1), dtype=np.int32)
    cs[1:, 1:] = np.cumsum(np.cumsum(oi, axis=0), axis=1)
    vr = np.array([], dtype=int)
    vc = np.array([], dtype=int)
    for w_try in (20, 32):
        if H < w_try or W < w_try:
            continue
        counts = cs[w_try:, w_try:] - cs[:-w_try, w_try:] - cs[w_try:, :-w_try] + cs[:-w_try, :-w_try]
        vr, vc = np.nonzero(counts >= 100)
        if len(vr) >= 3:
            win = w_try
            break
    if len(vr) < 3:
        raise ValueError(
            f"gp_matern_2d_mlfit: only {len(vr)} windows with >=100 observed px (need >=3)"
        )

    rng = np.random.default_rng(12345)
    n_win = min(10, len(vr))
    chosen = rng.choice(len(vr), size=n_win, replace=False)

    windows: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for wi in chosen:
        r0, c0 = int(vr[wi]), int(vc[wi])
        wy, wx = np.nonzero(obs[r0 : r0 + win, c0 : c0 + win])
        if len(wy) > 300:
            sub = rng.choice(len(wy), size=300, replace=False)
            wy, wx = wy[sub], wx[sub]
        cy = wy.astype(np.float64)
        cx = wx.astype(np.float64)
        dy2 = (cy[:, None] - cy[None, :]) ** 2
        dx2 = (cx[:, None] - cx[None, :]) ** 2
        y_vec = (x_n[r0 + wy, c0 + wx] - obs_mean).astype(np.float64)
        windows.append((dy2, dx2, y_vec))

    sqrt3 = np.sqrt(3.0)
    log2pi = np.log(2.0 * np.pi)

    def _nll(theta: np.ndarray) -> float:
        ly = float(np.exp(theta[0]))
        lx = float(np.exp(theta[1]))
        sn = float(np.exp(theta[2]))
        sf2 = max(var_tot - sn * sn, 0.15 * var_tot)
        nv = max(sn * sn, 1e-6 * var_tot)
        diag_add = nv + 1e-6 * sf2
        inv_ly2 = 1.0 / (ly * ly)
        inv_lx2 = 1.0 / (lx * lx)
        tot = 0.0
        for dy2, dx2, yv in windows:
            r = np.sqrt(dy2 * inv_ly2 + dx2 * inv_lx2)
            s3r = sqrt3 * r
            K = sf2 * (1.0 + s3r) * np.exp(-s3r)
            K[np.diag_indices_from(K)] += diag_add
            try:
                cf = cho_factor(K, lower=True, check_finite=False)
            except np.linalg.LinAlgError:
                return 1e12
            alpha = cho_solve(cf, yv, check_finite=False)
            logdet = 2.0 * float(np.sum(np.log(np.diag(cf[0]))))
            tot += 0.5 * (float(yv @ alpha) + logdet + len(yv) * log2pi)
        return tot

    bounds = [
        (float(np.log(2.0)), float(np.log(64.0))),
        (float(np.log(2.0)), float(np.log(64.0))),
        (float(np.log(1e-4)), float(np.log(0.95))),
    ]
    starts = [
        np.log([np.clip(ly_init, 2.0, 64.0), np.clip(lx_init, 2.0, 64.0), np.clip(sign_init, 1e-4, 0.95)]),
        np.log([6.0, 6.0, 0.1]),
    ]
    best_x = starts[0]
    best_val = float("inf")
    for x0 in starts:
        res = minimize(_nll, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": 40})
        val = float(res.fun)
        if np.isfinite(val) and val < best_val:
            best_val = val
            best_x = res.x
    return (
        float(np.clip(np.exp(best_x[0]), 2.0, 64.0)),
        float(np.clip(np.exp(best_x[1]), 2.0, 64.0)),
        float(np.clip(np.exp(best_x[2]), 1e-4, 0.95)),
    )


def gp_matern32_2d_norm(
    x_n: np.ndarray,
    mask: np.ndarray,
    mask_kind: str | None = None,
    obs_lo: float | None = None,
    obs_hi: float | None = None,
    max_obs_tile: int = 320,
    fit_ml: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact local/global 2D anisotropic Matern-3/2 GP (Kriging) with analytic posterior std."""
    m = np.asarray(mask, dtype=bool)
    obs = ~m
    H, W = x_n.shape
    if not m.any():
        return x_n.copy(), np.zeros((H, W), dtype=np.float64)

    st = estimate_obs_noise_and_corr(x_n, m)
    obs_mean = st["obs_mean"]
    sig_n = float(np.clip(st["sig_n"], 1e-4, 0.95))
    var_tot = max(float(np.var(x_n[obs])), 1e-4)
    Ly = float(np.clip(st["Ly"], 2.0, 64.0))
    Lx = float(np.clip(st["Lx"], 2.0, 64.0))
    if fit_ml:
        Ly, Lx, sig_n = _fit_matern32_ml_params(x_n, obs, obs_mean, var_tot, Ly, Lx, sig_n)
    sig_f2 = max(var_tot - sig_n ** 2, 0.15 * var_tot)
    noise_var = max(sig_n ** 2, 1e-6 * var_tot)

    kind = mask_kind if mask_kind is not None else classify_mask_geometry(m)
    mu_out = x_n.copy()
    sd_out = np.zeros((H, W), dtype=np.float64)

    def _matern32(coords_a: np.ndarray, coords_b: np.ndarray) -> np.ndarray:
        dy = (coords_a[:, 0:1] - coords_b[None, :, 0]) / Ly
        dx = (coords_a[:, 1:2] - coords_b[None, :, 1]) / Lx
        r = np.sqrt(dy * dy + dx * dx)
        s3r = np.sqrt(3.0) * r
        return sig_f2 * (1.0 + s3r) * np.exp(-s3r)

    def _solve_block(
        obs_y: np.ndarray, obs_x: np.ndarray, qry_y: np.ndarray, qry_x: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        co = np.column_stack([obs_y, obs_x]).astype(np.float64)
        cq = np.column_stack([qry_y, qry_x]).astype(np.float64)
        Koo = _matern32(co, co)
        Koo[np.diag_indices_from(Koo)] += noise_var + 1e-6 * sig_f2
        c_fac = cho_factor(Koo, lower=True, check_finite=False)
        yo = x_n[obs_y, obs_x] - obs_mean
        alpha = cho_solve(c_fac, yo, check_finite=False)
        Kqo = _matern32(cq, co)
        mu_q = obs_mean + Kqo @ alpha
        V = cho_solve(c_fac, Kqo.T, check_finite=False)
        var_q = np.maximum(sig_f2 + noise_var - np.sum(Kqo * V.T, axis=1), noise_var)
        return mu_q, np.sqrt(var_q)

    if kind == "cutoff":
        obs_rows = np.flatnonzero(obs.mean(axis=1) > 0.5)
        if obs_rows.size == 0:
            mu_out[m] = obs_mean
            sd_out[m] = np.sqrt(var_tot)
            return mu_out, sd_out
        last_obs, first_obs = int(obs_rows[-1]), int(obs_rows[0])
        is_bottom = (H - 1 - last_obs) >= first_obs
        band = obs_rows[-24:] if is_bottom else obs_rows[:24]
        band_m = np.zeros((H, W), dtype=bool)
        band_m[band, :] = obs[band, :]
        by, bx = np.nonzero(band_m)
        n_band = min(len(by), 448)
        idx_b = np.linspace(0, len(by) - 1, n_band, dtype=int)
        oy_b, ox_b = by[idx_b], bx[idx_b]
        ay, ax = np.nonzero(obs & (~band_m))
        if len(ay) > 0:
            idx_a = np.linspace(0, len(ay) - 1, min(len(ay), 128), dtype=int)
            oy = np.concatenate([oy_b, ay[idx_a]])
            ox = np.concatenate([ox_b, ax[idx_a]])
        else:
            oy, ox = oy_b, ox_b
        qy, qx = np.nonzero(m)
        for s0 in range(0, len(qy), 4096):
            s1 = min(s0 + 4096, len(qy))
            mq, sq = _solve_block(oy, ox, qy[s0:s1], qx[s0:s1])
            mu_out[qy[s0:s1], qx[s0:s1]] = mq
            sd_out[qy[s0:s1], qx[s0:s1]] = sq
    else:
        tile = 16
        pad = 12
        for r0 in range(0, H, tile):
            r1 = min(r0 + tile, H)
            for c0 in range(0, W, tile):
                c1 = min(c0 + tile, W)
                tm = m[r0:r1, c0:c1]
                if not tm.any():
                    continue
                qy_l, qx_l = np.nonzero(tm)
                qy, qx = qy_l + r0, qx_l + c0
                oy = np.array([], dtype=int)
                ox = np.array([], dtype=int)
                for p_cur in (pad, 28, 60, max(H, W)):
                    wr0, wr1 = max(0, r0 - p_cur), min(H, r1 + p_cur)
                    wc0, wc1 = max(0, c0 - p_cur), min(W, c1 + p_cur)
                    wobs = obs[wr0:wr1, wc0:wc1]
                    if int(wobs.sum()) >= 40 or p_cur == max(H, W):
                        wy, wx = np.nonzero(wobs)
                        oy, ox = wy + wr0, wx + wc0
                        break
                if len(oy) == 0:
                    mu_out[qy, qx] = obs_mean
                    sd_out[qy, qx] = np.sqrt(var_tot)
                    continue
                if len(oy) > max_obs_tile:
                    tm_win = np.zeros((wr1 - wr0, wc1 - wc0), dtype=bool)
                    tm_win[r0 - wr0 : r1 - wr0, c0 - wc0 : c1 - wc0] = tm
                    d_obs = distance_transform_edt(~tm_win)[oy - wr0, ox - wc0]
                    sel = _select_obs_uniform_by_dist(d_obs, max_obs_tile, frac_near=0.75)
                    oy, ox = oy[sel], ox[sel]
                mq, sq = _solve_block(oy, ox, qy, qx)
                mu_out[qy, qx] = mq
                sd_out[qy, qx] = sq

    if obs_lo is not None and obs_hi is not None:
        mu_out[m] = np.clip(mu_out[m], obs_lo, obs_hi)
    mu_out[obs] = x_n[obs]
    sd_out[obs] = 0.0
    return mu_out, sd_out


def gp_matern_2d_reconstruct(
    img: np.ndarray, mask: np.ndarray, return_meta: bool = False
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    mu, sd, meta = _standalone_fill_with_nob_uq(img, mask, "gp_matern_2d")
    return (mu, sd, meta) if return_meta else (mu, sd)


def gp_matern_2d_mlfit_reconstruct(
    img: np.ndarray, mask: np.ndarray, return_meta: bool = False
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    mu, sd, meta = _standalone_fill_with_nob_uq(img, mask, "gp_matern_2d_mlfit")
    return (mu, sd, meta) if return_meta else (mu, sd)


def constant_floor_reconstruct(
    img: np.ndarray, mask: np.ndarray, return_meta: bool = False
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Trivial zero-skill challenge floor: observed median fill + observed std uncertainty."""
    m = np.asarray(mask, dtype=bool)
    obs = ~m
    x_n, center, scale = normalize_observed(img, m)
    mu_n = x_n.copy()
    sd_n = np.zeros_like(x_n, dtype=np.float64)
    if m.any():
        mu_n[m] = float(np.median(x_n[obs]))
        obs_sd = float(np.std(x_n[obs]))
        obs_dr = float(np.max(x_n[obs]) - np.min(x_n[obs]))
        sd_n[m] = max(obs_sd, 1e-6 * max(obs_dr, 1e-6))
    mu, sd = denormalize(mu_n, sd_n, center, scale)
    meta = {"mask_kind": classify_mask_geometry(m) if m.any() else "none", "use_cal": False}
    return (mu, sd, meta) if return_meta else (mu, sd)


# ---------------------------------------------------------------------------
# 4. External Baseline 1: Standalone Biharmonic + Frozen PnP-DRUNet (ZERO Tier 1)
# ---------------------------------------------------------------------------

def biharmonic_pnp_drunet_reconstruct(
    img: np.ndarray,
    mask: np.ndarray,
    model: Any,
    frozen_sha: str,
    pnp_iters: int = 3,
    pnp_alpha: float = 1.0,
    pnp_decay: float = 0.65,
    verify_reset_sha: bool = True,
    return_meta: bool = False,
    cutoff_fallback: str = "biharmonic",
    init_fill: str = "biharmonic",
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Standalone frozen PnP-DRUNet initialized strictly from Biharmonic (ZERO Tier-1 solver).

    Mirrors Tier 2's exact PnP-HQS schedule, 4-view dihedral TTA, holdout convex blend,
    cutoff bypass (returning its own Biharmonic base fill + pure-noB UQ head), and Stage-2
    UQ recalibration using strictly observable + own DRUNet residual features.

    `init_fill="gp_matern_2d_mlfit"` (better-method control `gp_mlfit_pnp_drunet`) swaps only the
    starting fill: the ML-fit GP mean and its analytic posterior std replace the biharmonic mean
    and the holdout-scaled EDT std. Every later step is unchanged.
    """
    from drunet_model import state_dict_sha256
    from method_drunet_fwsp import (
        _compute_s2_unc_features,
        _fit_convex_blend,
        _run_pnp_hqs_core,
        _scale_01_obs,
        _split_cal_2fold,
    )

    m = np.asarray(mask, dtype=bool)
    obs = ~m
    # Fail loud on non-finite observed pixels & strictly zero-touch masked pixels
    x_n, center, scale = normalize_observed(img, m)
    img_clean = np.zeros_like(x_n, dtype=np.float64)
    img_clean[obs] = np.asarray(img, dtype=np.float64)[obs]

    sha_before = state_dict_sha256(model) if verify_reset_sha else frozen_sha
    if sha_before != frozen_sha:
        raise RuntimeError(f"Pre-image weight SHA mismatch: {sha_before} != {frozen_sha}")

    if not m.any():
        mu, sd = denormalize(x_n, np.zeros_like(x_n), center, scale)
        meta = {"mask_kind": "none", "w_pnp": 0.0, "use_cal": False, "reset_ok": True}
        return (mu, sd, meta) if return_meta else (mu, sd)

    kind = classify_mask_geometry(m)
    seed = _deterministic_seed(m, x_n)
    cal = _build_mask_matched_holdout(m, kind, seed)
    use_cal = int(cal.sum()) >= 40
    obs_lo = float(np.min(x_n[obs]))
    obs_hi = float(np.max(x_n[obs]))
    obs_range_n = max(obs_hi - obs_lo, 1e-6)

    # On cutoff, mirror Tier 2's bypass rule: return external non-Tier-1 fallback
    if kind == "cutoff":
        if cutoff_fallback == "gp_matern_2d_mlfit":
            mu_b, sd_b, meta_b = _standalone_fill_with_nob_uq(img, m, "gp_matern_2d_mlfit")
        elif cutoff_fallback == "biharmonic":
            mu_b, sd_b, meta_b = _standalone_fill_with_nob_uq(img, m, "biharmonic")
        else:
            raise ValueError(f"Unknown cutoff_fallback: {cutoff_fallback}")
        sha_after = state_dict_sha256(model) if verify_reset_sha else frozen_sha
        if sha_after != frozen_sha:
            raise RuntimeError(f"Post-image weight SHA mismatch: {sha_after} != {frozen_sha}")
        meta = {**meta_b, "w_pnp": 0.0, "reset_ok": True, "cutoff_fallback": cutoff_fallback}
        return (mu_b, sd_b, meta) if return_meta else (mu_b, sd_b)

    dev = next(model.parameters()).device
    comb = m | cal if use_cal else m
    if init_fill == "biharmonic":
        mu_bih_full_n = biharmonic_norm_core(x_n, m, clip_obs=True)
        mu_bih_cal_n = biharmonic_norm_core(x_n, comb, clip_obs=True) if use_cal else mu_bih_full_n.copy()

        # Estimate biharmonic init uncertainty strictly from holdout-calibrated EDT (ZERO Tier 1)
        edt_f = distance_transform_edt(m)
        edt_c = distance_transform_edt(comb)
        if use_cal:
            err_bih_c = np.abs(x_n[cal] - mu_bih_cal_n[cal])
            s_edt = float(np.sqrt(np.mean(err_bih_c ** 2))) / (float(np.sqrt(np.mean(edt_c[cal] ** 2))) + 1e-8)
        else:
            s_edt = 0.25
        u_bih_f_n = np.where(m, np.maximum(s_edt * edt_f, 1e-4), 0.0)
        u_bih_c_n = np.where(comb, np.maximum(s_edt * edt_c, 1e-4), 0.0)
    elif init_fill == "gp_matern_2d_mlfit":
        mu_bih_full_n, gp_sd_f = gp_matern32_2d_norm(x_n, m, mask_kind=kind, obs_lo=obs_lo, obs_hi=obs_hi, fit_ml=True)
        if use_cal:
            mu_bih_cal_n, gp_sd_c = gp_matern32_2d_norm(x_n, comb, mask_kind=kind, obs_lo=obs_lo, obs_hi=obs_hi, fit_ml=True)
        else:
            mu_bih_cal_n, gp_sd_c = mu_bih_full_n.copy(), gp_sd_f.copy()
        u_bih_f_n = np.where(m, np.maximum(gp_sd_f, 1e-4), 0.0)
        u_bih_c_n = np.where(comb, np.maximum(gp_sd_c, 1e-4), 0.0)
    else:
        raise ValueError(f"Unknown init_fill: {init_fill}")

    mu_bih_f_raw, u_bih_f_raw = denormalize(mu_bih_full_n, u_bih_f_n, center, scale)
    mu_bih_c_raw, u_bih_c_raw = denormalize(mu_bih_cal_n, u_bih_c_n, center, scale)

    # Full-mask frozen PnP-DRUNet pass
    y01_f, lo_f, rng_f = _scale_01_obs(img_clean, obs)
    mu0_f_01 = np.clip((mu_bih_f_raw.astype(np.float64) - lo_f) / rng_f, 0.0, 1.0)
    u0_f_01 = u_bih_f_raw.astype(np.float64) / rng_f
    pnp_f = _run_pnp_hqs_core(
        model, dev, y01_f, mu0_f_01, u0_f_01, m,
        n_iter=pnp_iters, alpha=pnp_alpha, decay=pnp_decay, use_tta=True,
    )
    mu_pnp_raw_f = lo_f + pnp_f["out_01"] * rng_f
    mu_pnp_raw_f[obs] = img_clean[obs]

    if use_cal:
        y01_c, lo_c, rng_c = _scale_01_obs(img_clean, ~comb)
        mu0_c_01 = np.clip((mu_bih_c_raw.astype(np.float64) - lo_c) / rng_c, 0.0, 1.0)
        u0_c_01 = u_bih_c_raw.astype(np.float64) / rng_c
        pnp_c = _run_pnp_hqs_core(
            model, dev, y01_c, mu0_c_01, u0_c_01, comb,
            n_iter=pnp_iters, alpha=pnp_alpha, decay=pnp_decay, use_tta=True,
        )
        mu_pnp_raw_c = lo_c + pnp_c["out_01"] * rng_c
        mu_pnp_raw_c[~comb] = img_clean[~comb]

        y_cal = img_clean[cal]
        a_cal = mu_bih_c_raw[cal].astype(np.float64)
        p_cal = mu_pnp_raw_c[cal].astype(np.float64)
        w_pnp = _fit_convex_blend(y_cal, a_cal, p_cal)
        mu_pnp = ((1.0 - w_pnp) * mu_bih_f_raw.astype(np.float64) + w_pnp * mu_pnp_raw_f).astype(np.float32)
        mu_pnp[obs] = img_clean[obs].astype(np.float32)

        ys, xs, f1, f2, _, _ = _split_cal_2fold(cal)
        mu_pnp_cal_oof = mu_bih_c_raw.astype(np.float64).copy()
        for tr, te in ((f1, f2), (f2, f1)):
            wt = _fit_convex_blend(y_cal[tr], a_cal[tr], p_cal[tr])
            mu_pnp_cal_oof[ys[te], xs[te]] = (1.0 - wt) * a_cal[te] + wt * p_cal[te]

        mu_pnp_f_n = (mu_pnp.astype(np.float64) - center) / scale
        mu_pnp_c_n = (mu_pnp_cal_oof - center) / scale
        abs_err_cal = np.abs(x_n - mu_pnp_c_n)

        ana_f = gp_sd_f if init_fill == "gp_matern_2d_mlfit" else None
        ana_c = gp_sd_c if init_fill == "gp_matern_2d_mlfit" else None
        has_ana = init_fill == "gp_matern_2d_mlfit"
        feats_full = compute_pure_nob_features(x_n, mu_pnp_f_n, m, kind, ana_own=ana_f)
        feats_cal = compute_pure_nob_features(x_n, mu_pnp_c_n, comb, kind, ana_own=ana_c)

        s2_f = _compute_s2_unc_features(
            img_clean, m, mu_bih_f_raw.astype(np.float64), mu_pnp_raw_f, mu_pnp.astype(np.float64),
            lo_f + pnp_f["z_raw_01"] * rng_f, pnp_f["tta_std_01"] * rng_f, scale,
        )
        s2_c = _compute_s2_unc_features(
            img_clean, comb, mu_bih_c_raw.astype(np.float64), mu_pnp_raw_c, mu_pnp_cal_oof,
            lo_c + pnp_c["z_raw_01"] * rng_c, pnp_c["tta_std_01"] * rng_c, scale,
        )
        s2_extra = (
            "r_obs_s2", "r_obs_edt", "dis_s1", "obs_std_3", "r_box_3", "lap_s2_sm",
            "dir_rough_min", "drm_edt", "drm_edt8",
        )
        for ek in s2_extra:
            feats_full[ek] = s2_f[ek]
            feats_cal[ek] = s2_c[ek]

        std_full_n = fit_and_predict_pure_nob_std(
            feats_cal, feats_full, abs_err_cal, cal, m, obs_range_n, kind,
            has_ana_own=has_ana, extra_keys=s2_extra, extra_prior=0.06,
            use_s2_iw_power=True, cal_comb=comb,
        )
        _, sd_raw = denormalize(mu_pnp_f_n, std_full_n, center, scale)
    else:
        w_pnp = 1.0
        mu_pnp = mu_pnp_raw_f.astype(np.float32)
        sd_raw = u_bih_f_raw.astype(np.float32)

    sha_after = state_dict_sha256(model) if verify_reset_sha else frozen_sha
    if sha_after != frozen_sha:
        raise RuntimeError(f"Post-image weight SHA mismatch: {sha_after} != {frozen_sha}")

    meta = {"mask_kind": kind, "w_pnp": float(w_pnp), "use_cal": use_cal, "cal_px": int(cal.sum()), "reset_ok": True}
    return (mu_pnp, sd_raw, meta) if return_meta else (mu_pnp, sd_raw)


def gp_mlfit_pnp_drunet_reconstruct(
    img: np.ndarray,
    mask: np.ndarray,
    model: Any,
    frozen_sha: str,
    verify_reset_sha: bool = True,
    return_meta: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Control `gp_mlfit_pnp_drunet` (Gemini audit E-6): same frozen PnP-DRUNet steps started from
    the ML-fit GP mean and analytic GP std; `gp_matern_2d_mlfit` on cutoff; zero Tier-1 code."""
    return biharmonic_pnp_drunet_reconstruct(
        img, mask, model, frozen_sha,
        verify_reset_sha=verify_reset_sha, return_meta=return_meta,
        cutoff_fallback="gp_matern_2d_mlfit", init_fill="gp_matern_2d_mlfit",
    )


def biharmonic_pnp_drunet_eqcut_reconstruct(
    img: np.ndarray,
    mask: np.ndarray,
    model: Any,
    frozen_sha: str,
    pnp_iters: int = 3,
    pnp_alpha: float = 1.0,
    pnp_decay: float = 0.65,
    verify_reset_sha: bool = True,
    return_meta: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Standalone frozen PnP-DRUNet with non-strawman external cutoff (`gp_matern_2d_mlfit`, 0 Tier-1)."""
    return biharmonic_pnp_drunet_reconstruct(
        img, mask, model, frozen_sha,
        pnp_iters=pnp_iters, pnp_alpha=pnp_alpha, pnp_decay=pnp_decay,
        verify_reset_sha=verify_reset_sha, return_meta=return_meta,
        cutoff_fallback="gp_matern_2d_mlfit",
    )
