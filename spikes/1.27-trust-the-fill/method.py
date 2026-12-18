#!/usr/bin/env python3
"""
Unified Physics-Informed Multi-Modal Inpainting & Self-Supervised Calibrated
Uncertainty Engine (V4 — Modality-Honest Physics) for Challenge 1.27 ("Trust the Fill").

Single zero-leakage, modality-agnostic interface:
    mean, std = trust_the_fill_reconstruct(masked_img, mask)

Key physics & statistical design:
  1. Exact scale-invariant affine normalization strictly on observed pixels.
  2. Deterministic mask-geometry classification (6 families) from `mask` alone.
  3. Contrast-normalized 2D Bragg periodicity detection (`p2 > 35.0`) -> routes
     crystalline HAADF-STEM lattices through GPA-style 2D Lock-In
     demodulation + residual reconstruction.
  4. Per-image self-supervised observed-pixel holdout (`cal` strictly inside
     `~mask` matching input mask geometry) with MSE-relative ridge simplex
     blending across complementary physics priors (`biharmonic` C2 spline,
     noise-regularized 2D Whittle-Matern SPDE, fixed 2D Kalman-RTS, multi-scale
     Whittle-Matern cutoff continuation, and Lock-In periodic lattice).
  5. Physics-grounded heteroscedastic spatial uncertainty field combining:
     - 2D screened-Poisson exit time `(-Delta + kappa^2) T = 1` on `mask`,
     - strictly observed-pixel local gradient & high-pass texture energy,
     - point-wise inter-predictor disagreement across physics candidates,
     - empirical observed-triple Noise-Level Function `nlf` (`v(t) = a + b*t + c*t^2`,
       `a, b, c >= 0`, collapsing automatically to homoscedastic noise on flat-variance SPM
       while modeling intensity-dependent noise on STEM/PFM),
     - directional SPM scan-axis noise (`dirn`), directional bridged roughness (`drm`),
       and smoothed Laplacian curvature (`lapmu`),
     - heuristic Whittle-Matern / Kalman-RTS / GPA phase-drift std,
     combined via ridge-regularized NNLS and calibrated strictly out-of-fold on
     `cal` with an affine scale+floor `s * (u + c0 * mean(u))` that preserves
     exact Pearson `unc_err_corr` invariance while optimizing CRPS, CalErr & Cov90.
"""
from __future__ import annotations

import hashlib
import math
from typing import Any

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter, gaussian_filter1d, laplace
from scipy.optimize import minimize, nnls
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu

from backbone import (
    biharmonic_norm_core,
    classify_mask_geometry,
    denormalize,
    detect_bragg_periodicity,
    estimate_obs_noise_and_corr,
    kalman_rts_fixed_norm,
    normalize_observed,
    screened_harmonic_spde_norm,
    whittle_matern_cutoff_norm,
)
from metrics import gaussian_crps
from stem_lockin import lockin_periodic_component_norm


_CALIB_LEVELS = (
    (0.50, 0.6744897501960817),
    (0.80, 1.2815515655446004),
    (0.90, 1.6448536269514722),
    (0.95, 1.9599639845400540),
)


def _deterministic_seed(mask: np.ndarray, x_n: np.ndarray) -> int:
    h = hashlib.sha256()
    h.update(mask.tobytes())
    h.update(np.round(x_n[::16, ::16], 3).tobytes())
    return int(h.hexdigest()[:8], 16)


def _norm_conv(val: np.ndarray, w: np.ndarray, sigma: float, min_conf: float = 0.10) -> np.ndarray:
    """Normalized Gaussian convolution strictly over valid pixels `w > 0`,
    blending smoothly to the global observed mean only deep inside unobserved gaps."""
    num = gaussian_filter(val * w, sigma=sigma)
    den = gaussian_filter(w, sigma=sigma)
    valid = w > 0.5
    glob = float(np.mean(val[valid])) if valid.any() else 0.0
    out = np.where(den > 1e-4, num / np.maximum(den, 1e-8), glob)
    conf = np.clip(den / min_conf, 0.0, 1.0)
    return conf * out + (1.0 - conf) * glob


def _solve_gmrf_variances(
    mask: np.ndarray,
    kappa: float,
    q_field: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Single sparse LU factorization on missing pixels solving both:

        (-Delta + kappa^2) T = 1         (geometric 2D exit time)
        (-Delta + kappa^2) V = q_field   (heteroscedastic diffusion variance)

    with Dirichlet 0 boundary on `~mask`. `sqrt(T)` captures exact 2D gap geometry
    (isolated pixels vs clusters, line intersections, narrow necks, lake interiors),
    while `sqrt(V)` integrates observed boundary roughness into hole interiors.
    """
    m = np.asarray(mask, dtype=bool)
    if not m.any():
        z = np.zeros_like(m, dtype=np.float64)
        return z, z
    H, W = m.shape
    ys, xs = np.nonzero(m)
    N = ys.size
    m_idx = np.full((H, W), -1, dtype=np.int32)
    m_idx[ys, xs] = np.arange(N, dtype=np.int32)

    rows_l, cols_l, vals_l = [], [], []
    diag = np.full(N, kappa * kappa, dtype=np.float64)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        ny = ys + dy
        nx = xs + dx
        inb = (ny >= 0) & (ny < H) & (nx >= 0) & (nx < W)
        u_i = np.flatnonzero(inb)
        diag[u_i] += 1.0
        nb_id = m_idx[ny[inb], nx[inb]]
        both = nb_id >= 0
        if both.any():
            rows_l.append(u_i[both])
            cols_l.append(nb_id[both])
            vals_l.append(-np.ones(int(both.sum()), dtype=np.float64))

    if rows_l:
        A = (
            coo_matrix(
                (np.concatenate(vals_l), (np.concatenate(rows_l), np.concatenate(cols_l))),
                shape=(N, N),
            )
            + diags(diag)
        ).tocsc()
    else:
        A = diags(diag, format="csc")

    lu = splu(A)
    sol_T = lu.solve(np.ones(N, dtype=np.float64))
    sol_V = lu.solve(q_field[ys, xs].astype(np.float64))
    T = np.zeros((H, W), dtype=np.float64)
    V = np.zeros((H, W), dtype=np.float64)
    T[ys, xs] = np.maximum(sol_T, 0.0)
    V[ys, xs] = np.maximum(sol_V, 0.0)
    return T, V


def _obs_grad_1st(x_n: np.ndarray, obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute local 1st-order finite-difference magnitude strictly on observed pixel pairs."""
    H, W = x_n.shape
    g_e = np.zeros((H, W), dtype=np.float64)
    g_w = np.zeros((H, W), dtype=np.float64)

    if W >= 2:
        mx = obs[:, 1:] & obs[:, :-1]
        dx1 = np.abs(x_n[:, 1:] - x_n[:, :-1])
        g_e[:, :-1] += np.where(mx, dx1, 0.0)
        g_w[:, :-1] += mx
        g_e[:, 1:] += np.where(mx, dx1, 0.0)
        g_w[:, 1:] += mx
    if H >= 2:
        my = obs[1:, :] & obs[:-1, :]
        dy1 = np.abs(x_n[1:, :] - x_n[:-1, :])
        g_e[:-1, :] += np.where(my, dy1, 0.0)
        g_w[:-1, :] += my
        g_e[1:, :] += np.where(my, dy1, 0.0)
        g_w[1:, :] += my

    g1 = np.where(g_w > 0, g_e / np.maximum(g_w, 1.0), 0.0)
    return g1, (g_w > 0).astype(np.float64)


def _build_mask_matched_holdout(mask: np.ndarray, mask_kind: str, seed: int) -> np.ndarray:
    """Create a deterministic self-supervised holdout mask `cal` strictly inside `~mask`
    matching the geometric gap structure of `mask_kind`."""
    obs = ~mask
    H, W = mask.shape
    rng = np.random.default_rng(seed)
    cal = np.zeros((H, W), dtype=bool)

    if mask_kind == "cutoff":
        row_obs = np.flatnonzero(obs.mean(axis=1) > 0.5)
        if row_obs.size < 24:
            return cal
        last_obs = int(row_obs[-1])
        first_obs = int(row_obs[0])
        is_bottom = (H - 1 - last_obs) >= first_obs
        n_hold = max(20, min(48, int(round(0.28 * row_obs.size))))
        hold_rows = row_obs[-n_hold:] if is_bottom else row_obs[:n_hold]
        cal[hold_rows, :] = obs[hold_rows, :]
        return cal

    if mask_kind == "scan_lines":
        obs_rows = np.flatnonzero(obs.mean(axis=1) > 0.5)
        if obs_rows.size < 10:
            return cal
        interior = obs_rows[1:-1]
        n_hold = max(4, min(32, int(round(0.22 * interior.size))))
        chosen = rng.choice(interior, size=n_hold, replace=False)
        cal[chosen, :] = obs[chosen, :]
        return cal

    if mask_kind == "dropped_pixels":
        return obs & (rng.random((H, W)) < 0.14)

    if mask_kind == "random_lines":
        row_ok = np.flatnonzero(obs.mean(axis=1) > 0.7)
        col_ok = np.flatnonzero(obs.mean(axis=0) > 0.7)
        if row_ok.size >= 4:
            cal[rng.choice(row_ok, size=min(4, row_ok.size), replace=False), :] = True
        if col_ok.size >= 4:
            cal[:, rng.choice(col_ok, size=min(4, col_ok.size), replace=False)] = True
        for _ in range(4):
            y0, x0 = float(rng.uniform(0, H)), float(rng.uniform(0, W))
            ang = float(rng.uniform(0, np.pi))
            length = float(rng.uniform(70, 180))
            ts = np.linspace(-0.5 * length, 0.5 * length, int(length * 2))
            ys = np.round(y0 + ts * np.sin(ang)).astype(int)
            xs = np.round(x0 + ts * np.cos(ang)).astype(int)
            ok = (ys >= 0) & (ys < H) & (xs >= 0) & (xs < W)
            cal[ys[ok], xs[ok]] = True
        return cal & obs

    if mask_kind == "blobs":
        yy, xx = np.ogrid[:H, :W]
        dist_obs = distance_transform_edt(obs)
        cand_y, cand_x = np.nonzero(dist_obs >= 5.0)
        if cand_y.size < 20:
            cand_y, cand_x = np.nonzero(obs)
        n_b = min(14, max(4, cand_y.size // 400))
        if cand_y.size > 0:
            picks = rng.choice(cand_y.size, size=n_b, replace=False)
            for idx in picks:
                cy, cx = float(cand_y[idx]), float(cand_x[idx])
                rad = float(rng.uniform(3.0, 4.8))
                cal |= ((yy - cy) ** 2 + (xx - cx) ** 2 <= rad * rad) & obs
        return cal

    # lakes: match the actual lake radius scale of `mask`!
    max_edt_m = float(distance_transform_edt(mask).max()) if mask.any() else 12.0
    rad_target = float(np.clip(max_edt_m * 0.85, 8.0, 18.0))
    yy, xx = np.meshgrid(np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij")
    dist_obs = distance_transform_edt(obs)
    cand_y, cand_x = np.nonzero(dist_obs >= max(10.0, rad_target))
    if cand_y.size < 10:
        cand_y, cand_x = np.nonzero(dist_obs >= 6.0)
    if cand_y.size > 0:
        centers: list[tuple[float, float]] = []
        order = rng.permutation(cand_y.size)
        for idx in order[:600]:
            cy, cx = float(cand_y[idx]), float(cand_x[idx])
            if all(np.hypot(cy - py, cx - px) >= 2.0 * rad_target for py, px in centers):
                centers.append((cy, cx))
                a = float(rng.uniform(0.85 * rad_target, 1.20 * rad_target))
                b = float(rng.uniform(0.60 * rad_target, 0.90 * rad_target))
                th = float(rng.uniform(0.0, np.pi))
                dy = yy - cy
                dx = xx - cx
                yr = dy * np.cos(th) + dx * np.sin(th)
                xr = -dy * np.sin(th) + dx * np.cos(th)
                cal |= ((yr / a) ** 2 + (xr / b) ** 2 <= 1.0) & obs
                if len(centers) >= 5:
                    break
    return cal


def _fit_simplex_weights(
    preds: list[np.ndarray],
    target: np.ndarray,
    prior_w: np.ndarray | None = None,
    rel_ridge: float = 0.02,
) -> np.ndarray:
    """Solve min_{w >= 0, sum(w)=1} mean((sum w_i pred_i - target)^2) + (rel_ridge*best_mse)*||w - prior||^2.

    Using MSE-relative ridge ensures high-PSNR smooth AFM/topography images (MSE ~ 1e-4)
    are never pulled away from the optimal C2 biharmonic spline!
    """
    K = len(preds)
    if K == 1:
        return np.array([1.0], dtype=np.float64)
    P = np.column_stack([p.ravel() for p in preds])
    y = target.ravel()
    mses = np.mean((P - y[:, None]) ** 2, axis=0)
    best_mse = max(float(np.min(mses)), 1e-12)
    ridge = rel_ridge * best_mse
    w0 = np.ones(K, dtype=np.float64) / K if prior_w is None else np.asarray(prior_w, dtype=np.float64)
    # Initialize at the single best candidate for fast exact convergence
    w_init = np.zeros(K, dtype=np.float64)
    w_init[int(np.argmin(mses))] = 1.0

    def loss(w: np.ndarray) -> float:
        r = P @ w - y
        val = float(np.mean(r * r))
        if ridge > 0.0:
            d = w - w0
            val += ridge * float(np.dot(d, d))
        return val

    res = minimize(
        loss,
        w_init,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * K,
        constraints=[{"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0)}],
        options={"ftol": 1e-10, "maxiter": 80},
    )
    w = np.clip(res.x if res.success else w_init, 0.0, 1.0)
    s = float(np.sum(w))
    return w / s if s > 0 else w_init


def _whittle_cutoff_variant(x_n: np.ndarray, mask: np.ndarray, ly_mult: float) -> tuple[np.ndarray, np.ndarray]:
    """Parameterized Whittle-Matern cutoff continuation scaling effective Ly by `ly_mult`."""
    m = np.asarray(mask, dtype=bool)
    obs = ~m
    H, W = x_n.shape
    stats = estimate_obs_noise_and_corr(x_n, m)
    obs_mean = stats["obs_mean"]
    Ly = max(stats["Ly"] * ly_mult, 1.2)
    Lx = stats["Lx"]
    sig_n = stats["sig_n"]

    obs_rows = np.flatnonzero(obs.mean(axis=1) > 0.5)
    if obs_rows.size == 0:
        return np.full((H, W), obs_mean), np.ones((H, W))

    last_obs = int(obs_rows[-1])
    first_obs = int(obs_rows[0])
    is_bottom = (H - 1 - last_obs) >= first_obs

    n_avg = max(1, min(5, int(round(1.0 + 3.0 * sig_n))))
    b_rows = obs_rows[-n_avg:] if is_bottom else obs_rows[:n_avg]
    dists_b = (last_obs - b_rows).astype(np.float64) if is_bottom else (b_rows - first_obs).astype(np.float64)
    decay_b = np.exp(-dists_b / max(0.8, 0.25 * stats["Ly"]))
    decay_b /= decay_b.sum()

    b_prof = np.zeros(W, dtype=np.float64)
    for w_r, r_idx in zip(decay_b, b_rows):
        row_v = x_n[r_idx].copy()
        if m[r_idx].any():
            xs_h = np.arange(W, dtype=np.float64)
            o_r = obs[r_idx]
            row_v[m[r_idx]] = np.interp(xs_h[m[r_idx]], xs_h[o_r], row_v[o_r]) if o_r.any() else obs_mean
        b_prof += w_r * (row_v - obs_mean)

    b_pad = np.concatenate([b_prof, b_prof[::-1]])
    B_hat = np.fft.rfft(b_pad)
    kx = 2.0 * np.pi * np.fft.rfftfreq(2 * W)

    kappa = 1.0 / Ly
    beta = float(np.clip(Lx / max(Ly, 1.5), 0.35, 2.5))
    power_b = np.abs(B_hat) ** 2
    noise_pow = (sig_n ** 2) * (2 * W) / max(n_avg, 1)
    wiener = np.clip(1.0 - noise_pow / (power_b + 1e-12), 0.05, 1.0)
    B_filt = B_hat * wiener

    obs_block = np.where(m[obs_rows], 0.0, x_n[obs_rows] - obs_mean)
    psd_x = np.mean(np.abs(np.fft.rfft(np.concatenate([obs_block, obs_block[:, ::-1]], axis=1), axis=1)) ** 2, axis=0)
    psd_x = np.maximum(psd_x - (sig_n ** 2) * (2 * W), 0.0)
    psd_tot = float(psd_x.sum()) + 1e-12
    obs_var = max(float(np.var(x_n[obs])), 1e-6)
    alpha_k = np.sqrt(kappa * kappa + (beta * kx) ** 2)

    rec = x_n.copy()
    std = np.zeros((H, W), dtype=np.float64)
    miss_rows = np.flatnonzero(m.any(axis=1))
    for r in miss_rows:
        dy = float(abs(r - last_obs)) if is_bottom else float(abs(first_obs - r))
        atten = np.exp(-dy * alpha_k)
        prof_r = np.fft.irfft(B_filt * atten, n=2 * W)[:W] + obs_mean
        exp_frac = float(np.clip(np.sum(psd_x * (atten ** 2)) / psd_tot, 0.0, 0.995))
        base_var = obs_var * (1.0 - exp_frac) + (sig_n ** 2) * exp_frac
        mr = m[r]
        rec[r, mr] = prof_r[mr]
        std[r, mr] = np.sqrt(max(base_var, 1e-6))

    rec[obs] = x_n[obs]
    std[obs] = 0.0
    return rec, std


def _cutoff_prior_for_names(names: list[str]) -> np.ndarray:
    """Cutoff simplex prior keyed by candidate name (never by length `K`)."""
    key = tuple(names)
    if key == ("wm_fast", "wm_nom", "wm_slow"):
        return np.array([0.15, 0.70, 0.15], dtype=np.float64)
    if key == ("wm_fast", "wm_nom", "wm_slow", "lockin_wm"):
        return np.array([0.08, 0.25, 0.07, 0.60], dtype=np.float64)
    if key == ("wm_fast", "wm_nom", "wm_slow", "rts_cut"):
        return np.array([0.135, 0.630, 0.135, 0.10], dtype=np.float64)
    if key == ("wm_fast", "wm_nom", "wm_slow", "rts_cut", "lockin_wm"):
        return np.array([0.060, 0.1875, 0.0525, 0.10, 0.60], dtype=np.float64)
    raise ValueError(f"Unexpected cutoff candidate names: {names}")


def _run_physics_candidates(
    x_n: np.ndarray,
    mask: np.ndarray,
    mask_kind: str,
    use_lockin: bool,
    cutoff_rts: bool = False,
) -> dict[str, Any]:
    """Run complementary physics reconstructors on `(x_n, mask)` in normalized units."""
    obs = ~mask

    if mask_kind == "cutoff":
        mu_fast, _ = _whittle_cutoff_variant(x_n, mask, ly_mult=0.60)
        mu_nom, std_nom = whittle_matern_cutoff_norm(x_n, mask)
        mu_slow, _ = _whittle_cutoff_variant(x_n, mask, ly_mult=1.65)
        cands = [mu_fast, mu_nom, mu_slow]
        names = ["wm_fast", "wm_nom", "wm_slow"]
        base_std = std_nom
        lat_var = np.zeros_like(x_n)

        if cutoff_rts:
            mu_rts, _ = kalman_rts_fixed_norm(x_n, mask)
            cands.append(mu_rts)
            names.append("rts_cut")

        if use_lockin:
            li = lockin_periodic_component_norm(x_n, mask, mask_kind="cutoff")
            if li["peaks"] and li["r2_obs"] > 0.03:
                L = li["lattice"]
                res_obs = np.where(obs, x_n - L, 0.0)
                r_nom, r_std = whittle_matern_cutoff_norm(res_obs, mask)
                mu_li = L + r_nom
                mu_li[obs] = x_n[obs]
                cands.append(mu_li)
                names.append("lockin_wm")
                lat_var = li["lattice_var"]
                base_std = np.sqrt(np.maximum(r_std ** 2 + lat_var, 1e-12))

        return {
            "cands": cands,
            "names": names,
            "base_std": base_std,
            "lat_var": lat_var,
        }

    mu_bih = biharmonic_norm_core(x_n, mask, clip_obs=True)
    mu_spde = screened_harmonic_spde_norm(x_n, mask)
    mu_rts, std_rts = kalman_rts_fixed_norm(x_n, mask)
    cands = [mu_bih, mu_spde, mu_rts]
    names = ["biharmonic", "spde", "rts_fixed"]
    base_std = std_rts
    lat_var = np.zeros_like(x_n)

    if use_lockin:
        li = lockin_periodic_component_norm(x_n, mask, mask_kind=mask_kind)
        if li["peaks"] and li["r2_obs"] > 0.03:
            L = li["lattice"]
            res_obs = np.where(obs, x_n - L, 0.0)
            r_spde = screened_harmonic_spde_norm(res_obs, mask)
            mu_li = L + r_spde
            mu_li[obs] = x_n[obs]
            cands.append(mu_li)
            names.append("lockin_spde")
            lat_var = li["lattice_var"]

    return {
        "cands": cands,
        "names": names,
        "base_std": base_std,
        "lat_var": lat_var,
    }


_NONCUT_FEAT_KEYS = (
    "ana", "epist", "d_bih_spde", "g1_s2_T", "sqrt_V", "sqrt_T",
    "nlf", "hp_s6", "dirn", "drm", "lapmu",
)
_NONCUT_PRIOR = np.array(
    [0.22, 0.22, 0.12, 0.18, 0.14, 0.04, 0.04, 0.04, 0.05, 0.05, 0.05],
    dtype=np.float64,
)

_CUTOFF_FEAT_KEYS = ("sat_Ly", "ana", "near_rough", "epist", "nlf", "dirn", "drm", "lapmu")
_CUTOFF_PRIOR = np.array([0.45, 0.25, 0.15, 0.10, 0.05, 0.05, 0.05, 0.05], dtype=np.float64)


def _axis_noise(x: np.ndarray, obs: np.ndarray, fallback_sig: float) -> tuple[float, float]:
    """Robust 2nd-difference noise std along rows (fast axis) and down columns (slow axis)."""
    out: list[float | None] = []
    for ax in (1, 0):
        a = x if ax == 1 else x.T
        o = obs if ax == 1 else obs.T
        if a.shape[1] >= 3:
            m3 = o[:, 2:] & o[:, 1:-1] & o[:, :-2]
            if int(m3.sum()) >= 30:
                d = (a[:, 2:] - 2.0 * a[:, 1:-1] + a[:, :-2])[m3]
                out.append(1.4826 * float(np.median(np.abs(d))) / math.sqrt(6.0))
                continue
        out.append(None)
    s_fast, s_slow = out
    if s_fast is None and s_slow is None:
        return float(fallback_sig), float(fallback_sig)
    if s_fast is None:
        s_fast = s_slow
    if s_slow is None:
        s_slow = s_fast
    return float(s_fast), float(s_slow)


def _bridge_flags(obs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    H, W = obs.shape
    bx = np.zeros((H, W), dtype=bool)
    by = np.zeros((H, W), dtype=bool)
    for k in (1, 2, 3):
        if W > 2 * k:
            bx[:, k : W - k] |= obs[:, : W - 2 * k] & obs[:, 2 * k :]
        if H > 2 * k:
            by[k : H - k, :] |= obs[: H - 2 * k, :] & obs[2 * k :, :]
    return bx, by


def _sel_dir(ax: np.ndarray, ay: np.ndarray, bx: np.ndarray, by: np.ndarray) -> np.ndarray:
    return np.where(
        bx & by, np.minimum(ax, ay), np.where(by, ay, np.where(bx, ax, np.maximum(ax, ay)))
    )


def fit_nlf(x: np.ndarray, obs: np.ndarray) -> dict[str, float]:
    """Observed-triple empirical Noise-Level Function v(t) = a + b*t + c*t^2 (a, b, c >= 0).

    Automatically collapses to constant homoscedastic noise (b = c = 0) on flat-variance SPM
    modalities while capturing intensity-dependent variance on STEM and PFM amplitude.
    """
    xmin = float(np.min(x[obs])) if obs.any() else 0.0
    if x.shape[1] < 3:
        return {"a": 1.0, "b": 0.0, "c": 0.0, "xmin": xmin}
    m3 = obs[:, 2:] & obs[:, 1:-1] & obs[:, :-2]
    n_tr = int(m3.sum())
    if n_tr < 3000:
        return {"a": 1.0, "b": 0.0, "c": 0.0, "xmin": xmin}
    n = ((x[:, :-2] - 2.0 * x[:, 1:-1] + x[:, 2:]) / math.sqrt(6.0))[m3]
    t = ((x[:, :-2] + x[:, 1:-1] + x[:, 2:]) / 3.0)[m3] - xmin
    order = np.argsort(t, kind="stable")
    tb, vb = [], []
    for idx in np.array_split(order, 12):
        tb.append(float(np.mean(t[idx])))
        vb.append((1.4826 * float(np.median(np.abs(n[idx])))) ** 2)
    tb_a = np.array(tb, dtype=np.float64)
    A = np.column_stack([np.ones_like(tb_a), tb_a, tb_a * tb_a])
    coef, _ = nnls(A, np.array(vb, dtype=np.float64))
    a, b, c = (float(v) for v in coef)
    if a + b + c <= 0.0:
        a, b, c = 1.0, 0.0, 0.0
    return {"a": a, "b": b, "c": c, "xmin": xmin}


def nlf_sigma(p: dict[str, float], vals: np.ndarray) -> np.ndarray:
    t = np.maximum(vals - p["xmin"], 0.0)
    return np.sqrt(np.maximum(p["a"] + p["b"] * t + p["c"] * t * t, 1e-12))


def compute_v4_directional_and_nlf_features(
    x_n: np.ndarray,
    mask: np.ndarray,
    rec_mu: np.ndarray,
    fallback_sig: float = 0.05,
    sat_Ly: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """Compute modality-honest NLF + directional SPM scan-axis noise & roughness features."""
    m = np.asarray(mask, dtype=bool)
    obs = ~m
    H, W = x_n.shape
    s_fast, s_slow = _axis_noise(x_n, obs, fallback_sig=fallback_sig)
    bx, by = _bridge_flags(obs)
    dirn = _sel_dir(np.full((H, W), s_fast), np.full((H, W), s_slow), bx, by)

    vx = np.zeros((H, W), dtype=np.float64)
    wx = np.zeros((H, W), dtype=np.float64)
    if W >= 2:
        px = obs[:, 1:] & obs[:, :-1]
        vx[:, :-1] = np.where(px, np.abs(x_n[:, 1:] - x_n[:, :-1]), 0.0)
        wx[:, :-1] = px
    vy = np.zeros((H, W), dtype=np.float64)
    wy = np.zeros((H, W), dtype=np.float64)
    if H >= 2:
        py = obs[1:, :] & obs[:-1, :]
        vy[:-1, :] = np.where(py, np.abs(x_n[1:, :] - x_n[:-1, :]), 0.0)
        wy[:-1, :] = py
    R_x = _norm_conv(vx, wx, sigma=4.0, min_conf=0.05)
    R_y = _norm_conv(vy, wy, sigma=4.0, min_conf=0.05)
    d = distance_transform_edt(m)
    drm = _sel_dir(R_x, R_y, bx, by) * np.sqrt(np.maximum(d, 0.5))

    lapmu = gaussian_filter(np.abs(laplace(np.asarray(rec_mu, dtype=np.float64))), sigma=1.0)

    nlf_p = fit_nlf(x_n, obs)
    nlf = nlf_sigma(nlf_p, np.asarray(rec_mu, dtype=np.float64))
    if sat_Ly is not None:
        nlf = nlf * sat_Ly
    return {"dirn": dirn, "drm": drm, "lapmu": lapmu, "nlf": nlf}


def _compute_unc_features(
    x_n: np.ndarray,
    rec_mu: np.ndarray,
    cands: list[np.ndarray],
    base_std: np.ndarray,
    lat_var: np.ndarray,
    mask: np.ndarray,
    mask_kind: str,
) -> dict[str, np.ndarray]:
    """Compute strictly observable, modality-honest physics uncertainty basis fields."""
    m = np.asarray(mask, dtype=bool)
    obs = ~m
    H, W = x_n.shape
    edt = distance_transform_edt(m)
    stats = estimate_obs_noise_and_corr(x_n, m)
    L = float(np.sqrt(stats["Ly"] * stats["Lx"]))
    Ly = float(stats["Ly"])
    kappa = 1.0 / max(L, 1.5)

    ana = np.sqrt(np.maximum(base_std ** 2 + lat_var, 1e-12))

    # Observed-pixel 1st-order local gradient magnitude propagated smoothly into gaps
    g1, g1_ok = _obs_grad_1st(x_n, obs)
    g1_s2 = _norm_conv(g1, g1_ok, sigma=2.0)
    g1_s5 = _norm_conv(g1, g1_ok, sigma=5.0)

    if mask_kind == "cutoff":
        # Pure 1D vertical saturation curve (avoids noisy distant column variance on isotropic textures)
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

        stack = np.stack(cands, axis=0)
        epist_cut = gaussian_filter(np.std(stack, axis=0), sigma=1.2)
        v4_f = compute_v4_directional_and_nlf_features(
            x_n, m, rec_mu, fallback_sig=stats["sig_n"], sat_Ly=sat_Ly
        )
        return {
            "sat_Ly": sat_Ly,
            "ana": ana,
            "near_rough": near_rough,
            "epist": epist_cut,
            "nlf": v4_f["nlf"],
            "dirn": v4_f["dirn"],
            "drm": v4_f["drm"],
            "lapmu": v4_f["lapmu"],
        }

    # Non-cutoff: single sparse LU solve for both geometric exit time T and
    # heteroscedastic diffusion variance V_g1 ((-Delta + kappa^2) V = g1_s5^2)
    T_scr, V_g1 = _solve_gmrf_variances(m, kappa=kappa, q_field=g1_s5 ** 2)
    sqrt_T = np.sqrt(T_scr)
    sqrt_V = np.sqrt(V_g1)

    # Inter-predictor disagreement across complementary physics solvers
    stack = np.stack(cands, axis=0)
    epist = gaussian_filter(np.std(stack, axis=0), sigma=0.8)
    d_bih_spde = gaussian_filter(np.abs(cands[0] - cands[1]), sigma=0.6) if len(cands) >= 2 else epist

    # Local observed high-pass texture energy (distinguishes amorphous/rough vs flat/crystalline patches)
    w_obs = obs.astype(np.float64)
    loc_bg = _norm_conv(x_n, w_obs, sigma=4.0, min_conf=0.05)
    hp_abs = np.where(obs, np.abs(x_n - loc_bg), 0.0)
    hp_s6 = _norm_conv(hp_abs, w_obs, sigma=6.0, min_conf=0.08)

    v4_f = compute_v4_directional_and_nlf_features(
        x_n, m, rec_mu, fallback_sig=stats["sig_n"], sat_Ly=None
    )

    return {
        "ana": ana,
        "epist": epist,
        "d_bih_spde": d_bih_spde,
        "g1_s2_T": g1_s2 * sqrt_T,
        "sqrt_V": sqrt_V,
        "sqrt_T": sqrt_T,
        "nlf": v4_f["nlf"],
        "hp_s6": hp_s6,
        "dirn": v4_f["dirn"],
        "drm": v4_f["drm"],
        "lapmu": v4_f["lapmu"],
    }


def _fit_nnls_linear_weights(
    F: np.ndarray,
    e: np.ndarray,
    prior: np.ndarray,
    ridge_frac: float,
    prior_pull: float = 0.75,
) -> np.ndarray:
    """Fit nonnegative ridge-regularized linear weights predicting `|err|` on `cal`.

    Centering both features and `|err|` directly maximizes Pearson correlation with `|err|`,
    while the constant offset is calibrated separately via the correlation-invariant affine
    floor `c0` in `_fit_unc_weights_and_scale`.
    """
    n, p = F.shape
    col_rms = np.sqrt(np.mean(F * F, axis=0)) + 1e-8
    Fn = F / col_rms[None, :]
    e_rms = float(np.sqrt(np.mean(e * e))) + 1e-8
    en = e / e_rms

    Fn_c = Fn - np.mean(Fn, axis=0, keepdims=True)
    en_c = en - float(np.mean(en))

    lam = np.sqrt(ridge_frac * n)
    A = np.vstack([Fn_c, lam * np.eye(p)])
    b = np.concatenate([en_c, lam * prior_pull * prior])
    c_opt, _ = nnls(A, b)
    if float(np.sum(c_opt)) < 1e-4:
        c_opt = prior.copy()
    return c_opt / col_rms


def _fit_unc_weights_and_scale(
    feats_cal: dict[str, np.ndarray],
    abs_err_cal: np.ndarray,
    cal_mask: np.ndarray,
    obs_range_n: float,
    mask_kind: str,
    extra_keys: tuple[str, ...] = (),
    extra_prior: float = 0.06,
) -> tuple[tuple[str, ...], np.ndarray, float, float]:
    """Fit ridge-NNLS spatial weights + 2-fold out-of-fold calibrated `(s_cal, c0)` on `cal`.

    Returns `(keys, w_raw, best_s, best_c0)` defining:
        std = best_s * (u + best_c0 * mean(u))
    where `u = sum_k w_raw[k] * feat_k`. Because `(best_s, best_c0)` is a strictly
    positive affine map, Pearson `unc_err_corr` is invariant to scale/floor calibration.
    `extra_keys` (default none, i.e. the shipped v4 head) appends features with prior `extra_prior`.
    """
    if mask_kind == "cutoff":
        keys = _CUTOFF_FEAT_KEYS
        prior = _CUTOFF_PRIOR
        ridge_frac = 0.22
        c0_grid = (0.0, 0.12, 0.25)
    else:
        keys = _NONCUT_FEAT_KEYS
        prior = _NONCUT_PRIOR
        ridge_frac = 0.18
        c0_grid = (0.15, 0.28, 0.42, 0.60, 0.85)
    if extra_keys:
        keys = tuple(keys) + tuple(extra_keys)
        prior = np.concatenate([prior, np.full(len(extra_keys), extra_prior, dtype=np.float64)])

    ys, xs = np.nonzero(cal_mask)
    F = np.column_stack([feats_cal[k][ys, xs] for k in keys])
    e = abs_err_cal[ys, xs]

    w_raw = _fit_nnls_linear_weights(F, e, prior, ridge_frac=ridge_frac, prior_pull=0.75)

    # 2-fold spatial cross-fitting on `cal` prevents in-sample optimism when calibrating (s, c0)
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
        s_lo = 0.78 if mask_kind == "cutoff" else 0.45
        s_grid = s_anchor * np.geomspace(s_lo, 2.4, 31)
        if mask_kind == "cutoff":
            # On cutoff, anchor the calibration floor in heuristic spectral variance units
            # (`>= 0.88 * ana_rms`) to safeguard against finite-holdout under-coverage.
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

    return keys, w_raw, best_s, best_c0


def trust_the_fill_reconstruct(
    img: np.ndarray,
    mask: np.ndarray,
    return_meta: bool = False,
    cutoff_rts: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Unified Challenge 1.27 solver returning `(mean_float32, std_float32)` in native units."""
    m = np.asarray(mask, dtype=bool)
    obs = ~m
    x_n, center, scale = normalize_observed(img, m)
    if not m.any():
        mu, sd = denormalize(x_n, np.zeros_like(x_n), center, scale)
        return (mu, sd, {"mask_kind": "none", "is_periodic": False}) if return_meta else (mu, sd)

    kind = classify_mask_geometry(m)
    bragg = detect_bragg_periodicity(img, m)
    is_periodic = bool(bragg["is_periodic"])
    seed = _deterministic_seed(m, x_n)

    full_out = _run_physics_candidates(x_n, m, kind, use_lockin=is_periodic, cutoff_rts=cutoff_rts)
    K = len(full_out["cands"])

    cal = _build_mask_matched_holdout(m, kind, seed)
    use_cal = int(cal.sum()) >= 40

    obs_lo = float(np.min(x_n[obs]))
    obs_hi = float(np.max(x_n[obs]))
    obs_range_n = max(obs_hi - obs_lo, 1e-6)

    if use_cal:
        comb = m | cal
        cal_out = _run_physics_candidates(x_n, comb, kind, use_lockin=is_periodic, cutoff_rts=cutoff_rts)

        # Mild physics prior on cutoff favoring analytical nominal Whittle-Matern (or Lock-In)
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

        keys, w_u, s_cal, c0 = _fit_unc_weights_and_scale(feats_cal, abs_err_cal, cal, obs_range_n, kind)
        u_full = np.zeros_like(mu_full, dtype=np.float64)
        for idx_k, k_name in enumerate(keys):
            u_full += w_u[idx_k] * feats_full[k_name]
        u_floor = float(np.mean(u_full[m])) + 1e-12
        std_full = s_cal * np.maximum(u_full + c0 * u_floor, 1e-12)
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

    mu_full[m] = np.clip(mu_full[m], obs_lo, obs_hi)
    mu_full[obs] = x_n[obs]
    std_full[obs] = 0.0

    mu_raw, sd_raw = denormalize(mu_full, std_full, center, scale)
    if return_meta:
        meta = {
            "mask_kind": kind,
            "is_periodic": is_periodic,
            "bragg_p2": bragg["p2"],
            "cand_names": full_out["names"],
            "weights": [float(w) for w in w_ens],
        }
        return mu_raw, sd_raw, meta
    return mu_raw, sd_raw
