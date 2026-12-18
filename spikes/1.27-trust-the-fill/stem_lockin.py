#!/usr/bin/env python3
"""
Physics-Grounded 2D GPA-Style Lock-In Demodulation (inspired by Hytch et al. 1998)
for Periodic Atomic-Resolution HAADF-STEM Inpainting.

Optimized & variance-guarded version:
  1. Strict Bragg reflection discovery (`min_ratio = 22.0`) + observed-pixel
     significance pruning so noise/sidelobe peaks are never fit on contaminated
     graphene images (e.g. bright amorphous hydrocarbon patches).
  2. Continuous sub-pixel wavevector refinement `(ky_j, kx_j)` on observed
     pixels + aliasing disambiguation on strictly uniform scan grids.
  3. Fast multi-scale complex envelope continuation (`4x` downsampled screened
     harmonic solve for wide `lakes` -> ~30x speedup) with empirical phase-
     coherence damping `exp(-dy / L_coh)` on extrapolated gaps (`cutoff`) and
     random-phase-diffusion epistemic variance.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import (
    distance_transform_edt,
    gaussian_filter,
    maximum_filter,
    median_filter,
    zoom,
)
from scipy.optimize import minimize

from backbone import (
    classify_mask_geometry,
    screened_harmonic_spde_norm,
)


def _find_bragg_peaks_2d(
    hp: np.ndarray,
    obs: np.ndarray,
    mask_kind: str,
    max_peaks: int = 10,
    min_ratio: float = 22.0,
) -> list[tuple[float, float, float]]:
    """Locate initial Bragg peaks (ky, kx, snr_ratio) in cycles per image (upper half-plane)."""
    H, W = hp.shape
    w_obs = obs.astype(np.float64)
    loc_var = gaussian_filter((hp * hp) * w_obs, sigma=12.0) / (gaussian_filter(w_obs, sigma=12.0) + 1e-12)
    g_sd = float(np.std(hp[obs])) + 1e-12
    hp_n = np.where(obs, hp / (np.sqrt(np.maximum(loc_var, 0.0)) + 0.15 * g_sd), 0.0)

    win = np.outer(np.hanning(H), np.hanning(W)) * w_obs
    w_sum = float(win.sum()) + 1e-12
    xw = (hp_n - float((hp_n * win).sum()) / w_sum) * win

    # 2x zero-padded FFT for 0.5-cycle initial peak localization
    Hp, Wp = H * 2, W * 2
    P = np.abs(np.fft.fftshift(np.fft.fft2(xw, s=(Hp, Wp)))) ** 2
    cy, cx = Hp // 2, Wp // 2
    yy, xx = np.ogrid[:Hp, :Wp]
    ky_grid = (yy - cy) * 0.5
    kx_grid = (xx - cx) * 0.5
    rr = np.hypot(ky_grid, kx_grid)

    if mask_kind in ("scan_lines", "cutoff"):
        valid = (rr >= 7.0) & (rr <= 105.0) & (np.abs(kx_grid) >= 2.5)
    elif mask_kind == "random_lines":
        valid = (rr >= 7.0) & (rr <= 105.0) & (np.abs(kx_grid) >= 2.5) & (np.abs(ky_grid) >= 2.5)
    else:
        valid = (rr >= 7.0) & (rr <= 105.0)

    uhp = (ky_grid < 0.0) | ((ky_grid == 0.0) & (kx_grid > 0.0))
    bg = median_filter(P, size=19) + 1e-12
    ratio = P / bg
    is_lm = (ratio == maximum_filter(ratio, size=11)) & valid & uhp
    ys, xs = np.nonzero(is_lm)
    if ys.size == 0:
        return []

    scores = ratio[ys, xs]
    order = np.argsort(scores)[::-1]
    selected: list[tuple[float, float, float]] = []
    for idx in order:
        sc = float(scores[idx])
        if sc < min_ratio:
            break
        ky = float(ky_grid[ys[idx], 0])
        kx = float(kx_grid[0, xs[idx]])
        if any(np.hypot(ky - sy, kx - sx) < 3.0 for sy, sx, _ in selected):
            continue
        selected.append((ky, kx, sc))
        if len(selected) >= max_peaks:
            break

    # Check hexagonal/lattice sum & difference partner (e.g. k3 = k1 - k2 on ky~0)
    if len(selected) >= 2 and len(selected) < max_peaks:
        k1 = (selected[0][0], selected[0][1])
        k2 = (selected[1][0], selected[1][1])
        for cy_c, cx_c in [(k1[0] - k2[0], k1[1] - k2[1]), (k1[0] + k2[0], k1[1] + k2[1])]:
            if cy_c > 0 or (cy_c == 0 and cx_c < 0):
                cy_c, cx_c = -cy_c, -cx_c
            r_c = np.hypot(cy_c, cx_c)
            if not (7.0 <= r_c <= 105.0):
                continue
            if any(np.hypot(cy_c - sy, cx_c - sx) < 3.0 for sy, sx, _ in selected):
                continue
            iy = int(round(cy + cy_c * 2.0))
            ix = int(round(cx + cx_c * 2.0))
            if 2 <= iy < Hp - 2 and 2 <= ix < Wp - 2:
                loc_r = float(np.max(ratio[iy - 2 : iy + 3, ix - 2 : ix + 3]))
                if loc_r >= min_ratio * 0.85:
                    selected.append((cy_c, cx_c, loc_r))

    # Aliasing disambiguation for strictly uniform periodic row subsampling
    row_obs = obs.mean(axis=1) > 0.8
    obs_rows = np.flatnonzero(row_obs)
    if mask_kind == "scan_lines" and obs_rows.size >= 8:
        gaps = np.diff(obs_rows)
        if np.std(gaps) < 0.05 and gaps[0] >= 2:
            stride = int(gaps[0])
            f_alias = H / float(stride)
            ref_r = float(np.median([np.hypot(ky, kx) for ky, kx, _ in selected[:3]]))
            resolved = []
            for ky, kx, sc in selected:
                best_ky = ky
                best_d = abs(np.hypot(ky, kx) - ref_r)
                for m_f in (-1, 1):
                    ky_try = ky + m_f * f_alias
                    if abs(ky_try) <= H * 0.45:
                        d_try = abs(np.hypot(ky_try, kx) - ref_r)
                        if d_try < best_d:
                            best_d = d_try
                            best_ky = ky_try
                if best_ky > 0 or (best_ky == 0 and kx < 0):
                    best_ky, kx = -best_ky, -kx
                resolved.append((best_ky, kx, sc))
            selected = resolved

    return selected


def _refine_wavevector(
    hp_vals: np.ndarray,
    y_norm: np.ndarray,
    x_norm: np.ndarray,
    w_vals: np.ndarray,
    ky0: float,
    kx0: float,
    search_radius: float = 0.85,
) -> tuple[float, float]:
    """Sub-pixel refinement of (ky, kx) maximizing masked windowed projection energy."""
    n_pts = hp_vals.size
    if n_pts > 12000:
        step = n_pts // 10000
        hv, yv, xv, wv = hp_vals[::step], y_norm[::step], x_norm[::step], w_vals[::step]
    else:
        hv, yv, xv, wv = hp_vals, y_norm, x_norm, w_vals

    wh = wv * hv
    two_pi = 2.0 * np.pi

    def neg_power(k_vec: np.ndarray) -> float:
        ky, kx = float(k_vec[0]), float(k_vec[1])
        if abs(ky - ky0) > search_radius or abs(kx - kx0) > search_radius:
            return 1e9
        ph = two_pi * (ky * yv + kx * xv)
        c = float(np.dot(wh, np.cos(ph)))
        s = float(np.dot(wh, np.sin(ph)))
        return -(c * c + s * s)

    best_k = np.array([ky0, kx0], dtype=np.float64)
    best_val = neg_power(best_k)
    for dy in (-0.45, -0.22, 0.0, 0.22, 0.45):
        for dx in (-0.45, -0.22, 0.0, 0.22, 0.45):
            cand = np.array([ky0 + dy, kx0 + dx], dtype=np.float64)
            v = neg_power(cand)
            if v < best_val:
                best_val = v
                best_k = cand

    res = minimize(
        neg_power,
        best_k,
        method="Nelder-Mead",
        options={"xatol": 0.005, "fatol": 1e-4, "maxiter": 40},
    )
    if res.fun < best_val:
        return float(res.x[0]), float(res.x[1])
    return float(best_k[0]), float(best_k[1])


def _fast_coarse_harmonic_fill(field: np.ndarray, mask: np.ndarray, kappa: float) -> np.ndarray:
    """Fast 4x-downsampled screened harmonic continuation for smooth complex envelopes (~1 ms)."""
    H, W = field.shape
    ds = 4
    Hc, Wc = H // ds, W // ds
    m_c = mask.reshape(Hc, ds, Wc, ds).all(axis=(1, 3))
    obs_f = (~mask).astype(np.float64)
    w_c = obs_f.reshape(Hc, ds, Wc, ds).sum(axis=(1, 3))
    f_c = (field * obs_f).reshape(Hc, ds, Wc, ds).sum(axis=(1, 3)) / np.maximum(w_c, 1e-12)
    if not m_c.any():
        return field
    sol_c = screened_harmonic_spde_norm(f_c, m_c, kappa=kappa * ds, obs_weight=25.0)
    up = zoom(sol_c, (H / Hc, W / Wc), order=1)
    # Smoothly blend with original field on observed pixels
    return np.where(mask, up, field)


def _continue_complex_envelope(
    env_obs: np.ndarray,
    obs: np.ndarray,
    mask: np.ndarray,
    mask_kind: str,
    sigma_env: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Smoothly estimate & extrapolate complex lock-in envelope A_j(y, x)."""
    H, W = env_obs.shape
    w_obs = obs.astype(np.float64)

    den = gaussian_filter(w_obs, sigma=sigma_env)
    re_s = gaussian_filter(env_obs.real * w_obs, sigma=sigma_env) / np.maximum(den, 1e-12)
    im_s = gaussian_filter(env_obs.imag * w_obs, sigma=sigma_env) / np.maximum(den, 1e-12)
    A_loc = re_s + 1j * im_s

    A_glob = complex(np.mean(env_obs[obs])) if obs.any() else 0.0j
    amp_sq_obs = float(np.mean(np.abs(A_loc[obs]) ** 2)) if obs.any() else 0.0

    # Empirical spatial coherence length L_coh along vertical axis
    obs_rows = np.flatnonzero(obs.mean(axis=1) > 0.5)
    L_coh = 80.0
    if obs_rows.size >= 30 and amp_sq_obs > 1e-10:
        ratios = []
        for lag in (12, 24, 36):
            if lag < obs_rows.size - 4:
                r0 = obs_rows[:-lag]
                r1 = obs_rows[lag:]
                good = (r1 - r0) == lag
                if int(good.sum()) >= 10:
                    a0 = A_loc[r0[good]]
                    a1 = A_loc[r1[good]]
                    denom = max(float(np.sqrt(np.mean(np.abs(a0) ** 2) * np.mean(np.abs(a1) ** 2))), 1e-12)
                    coh = float(np.real(np.mean(a0 * np.conj(a1))) / denom)
                    if 0.05 < coh < 0.998:
                        ratios.append(-lag / np.log(coh))
        if ratios:
            L_coh = float(np.clip(np.median(ratios), 12.0, 400.0))

    dist = distance_transform_edt(mask)

    if mask_kind == "cutoff":
        good_r = np.flatnonzero(obs.mean(axis=1) > 0.5)
        last_obs = int(good_r[-1])
        first_obs = int(good_r[0])
        is_bottom = (H - 1 - last_obs) >= first_obs
        b_row = last_obs if is_bottom else first_obs

        b_slice = A_loc[max(0, b_row - 4) : b_row + 1] if is_bottom else A_loc[b_row : min(H, b_row + 5)]
        b_env = np.mean(b_slice, axis=0)

        A_out = A_loc.copy()
        var_out = np.zeros((H, W), dtype=np.float64)
        miss_rows = np.flatnonzero(mask.any(axis=1))
        for r in miss_rows:
            dy = float(abs(r - b_row))
            coh = float(np.exp(-dy / L_coh))
            lat_sig = max(0.0, 0.22 * dy)
            if lat_sig > 0.5:
                b_cur = gaussian_filter(b_env.real, sigma=lat_sig, mode="nearest") + 1j * gaussian_filter(
                    b_env.imag, sigma=lat_sig, mode="nearest"
                )
            else:
                b_cur = b_env
            mr = mask[r]
            A_out[r, mr] = coh * b_cur[mr]
            var_out[r, mr] = 2.0 * (np.abs(b_cur[mr]) ** 2) * max(1.0 - coh * coh, 0.0)
        return A_out, var_out

    if mask_kind == "lakes":
        kappa = 1.0 / max(L_coh, 20.0)
        re_fill = _fast_coarse_harmonic_fill(A_loc.real, mask, kappa=kappa)
        im_fill = _fast_coarse_harmonic_fill(A_loc.imag, mask, kappa=kappa)
        A_out = re_fill + 1j * im_fill
    else:
        w_loc = np.clip(den / 0.15, 0.0, 1.0)
        A_out = w_loc * A_loc + (1.0 - w_loc) * A_glob

    coh_map = np.exp(-dist / L_coh)
    var_out = np.where(mask, 2.0 * (np.abs(A_out) ** 2) * np.maximum(1.0 - coh_map * coh_map, 0.0), 0.0)
    return A_out, var_out


def lockin_periodic_component_norm(
    x_n: np.ndarray,
    mask: np.ndarray,
    mask_kind: str | None = None,
    max_peaks: int = 10,
    min_ratio: float = 22.0,
    sigma_bg: float = 10.0,
    sigma_env: float = 14.0,
) -> dict:
    """Decompose a normalized periodic STEM image into `L_periodic + residual`."""
    m = np.asarray(mask, dtype=bool)
    obs = ~m
    H, W = x_n.shape
    kind = mask_kind or classify_mask_geometry(m)

    w_obs = obs.astype(np.float64)
    bg_obs = gaussian_filter(x_n * w_obs, sigma=sigma_bg) / (gaussian_filter(w_obs, sigma=sigma_bg) + 1e-12)
    hp = np.where(obs, x_n - bg_obs, 0.0)

    raw_peaks = _find_bragg_peaks_2d(hp, obs, mask_kind=kind, max_peaks=max_peaks, min_ratio=min_ratio)
    if not raw_peaks:
        return {
            "lattice": np.zeros((H, W), dtype=np.float64),
            "lattice_var": np.zeros((H, W), dtype=np.float64),
            "peaks": [],
            "r2_obs": 0.0,
        }

    yy, xx = np.meshgrid(np.arange(H, dtype=np.float64) / H, np.arange(W, dtype=np.float64) / W, indexing="ij")
    win2d = np.outer(np.hanning(H), np.hanning(W))
    hp_vals = hp[obs]
    lo, hi = np.percentile(hp_vals, [2.0, 98.0])
    hp_clip = np.clip(hp_vals, lo, hi)
    y_o = yy[obs]
    x_o = xx[obs]
    w_o = win2d[obs]

    refined_peaks: list[tuple[float, float, float]] = []
    for ky0, kx0, sc in raw_peaks:
        ky, kx = _refine_wavevector(hp_clip, y_o, x_o, w_o, ky0, kx0)
        if any(np.hypot(ky - sy, kx - sx) < 2.0 for sy, sx, _ in refined_peaks):
            continue
        refined_peaks.append((ky, kx, sc))

    K = len(refined_peaks)
    if K == 0:
        return {
            "lattice": np.zeros((H, W), dtype=np.float64),
            "lattice_var": np.zeros((H, W), dtype=np.float64),
            "peaks": [],
            "r2_obs": 0.0,
        }

    two_pi = 2.0 * np.pi
    bases_o = np.empty((int(obs.sum()), 2 * K), dtype=np.float64)
    carriers = []
    for j, (ky, kx, _) in enumerate(refined_peaks):
        phase_full = two_pi * (ky * yy + kx * xx)
        c_full = np.cos(phase_full)
        s_full = np.sin(phase_full)
        carriers.append((c_full, s_full))
        bases_o[:, 2 * j] = 2.0 * c_full[obs]
        bases_o[:, 2 * j + 1] = -2.0 * s_full[obs]

    gram = bases_o.T @ bases_o + 1e-4 * np.eye(2 * K)
    rhs = bases_o.T @ hp_vals
    coef_glob = np.linalg.solve(gram, rhs)

    # Prune insignificant global peaks (prevent overfitting noise on weak/contaminated STEM)
    hp_var = float(np.var(hp_vals)) + 1e-12
    keep_idx = []
    for j in range(K):
        amp_sq = 2.0 * (coef_glob[2 * j] ** 2 + coef_glob[2 * j + 1] ** 2)
        # Keep peak if it explains >= 0.4% of high-pass variance OR has very high FFT SNR (>60)
        if amp_sq / hp_var >= 0.004 or refined_peaks[j][2] >= 60.0:
            keep_idx.append(j)
    if not keep_idx:
        return {
            "lattice": np.zeros((H, W), dtype=np.float64),
            "lattice_var": np.zeros((H, W), dtype=np.float64),
            "peaks": [],
            "r2_obs": 0.0,
        }

    refined_peaks = [refined_peaks[j] for j in keep_idx]
    carriers = [carriers[j] for j in keep_idx]
    K = len(refined_peaks)
    A_envs = [
        np.full((H, W), coef_glob[2 * j] + 1j * coef_glob[2 * j + 1], dtype=np.complex128)
        for j in keep_idx
    ]
    L_cur = np.zeros((H, W), dtype=np.float64)
    for j in range(K):
        c_f, s_f = carriers[j]
        L_cur += 2.0 * (A_envs[j].real * c_f - A_envs[j].imag * s_f)

    # Single fast Gauss-Seidel spatially-varying envelope refinement pass
    lat_var = np.zeros((H, W), dtype=np.float64)
    for j in range(K):
        c_f, s_f = carriers[j]
        contrib_j = 2.0 * (A_envs[j].real * c_f - A_envs[j].imag * s_f)
        res_wo_j = np.where(obs, hp - (L_cur - contrib_j), 0.0)
        demod_j = res_wo_j * (c_f - 1j * s_f)
        sig_j = sigma_env if j < 4 else sigma_env * 1.4
        A_new, v_j = _continue_complex_envelope(demod_j, obs, m, kind, sigma_env=sig_j)
        new_contrib = 2.0 * (A_new.real * c_f - A_new.imag * s_f)
        L_cur = L_cur - contrib_j + new_contrib
        A_envs[j] = A_new
        lat_var += v_j

    var_res = float(np.var(hp_vals - L_cur[obs]))
    r2_obs = float(np.clip(1.0 - var_res / hp_var, 0.0, 1.0))

    return {
        "lattice": L_cur,
        "lattice_var": lat_var,
        "peaks": refined_peaks,
        "r2_obs": r2_obs,
    }
