#!/usr/bin/env python3
"""
Isolated Stage-2 Neural + Analytic FWSP Refiner for Challenge 1.27 ("Trust the Fill").

Strictly isolated inside `spikes/1.27-trust-the-fill/drunet_fwsp/`. Reuses the frozen
7eb3504 Stage-1 physics fill and uncertainty engine via `stage1_bridge.py` without
modifying any 7eb3504 file.

Implements two zero-leakage, per-image-reset Stage-2 variants starting from identical
frozen `deepinv/drunet_gray.pth` weights (BSD-3-Clause) on every image:
  1. `pnp_drunet`: 3-iteration Plug-and-Play HQS / Residual DRUNet with noise level
     `sigma_k` estimated strictly from Stage-1 calibrated uncertainty `u_hat`, exact
     observed-pixel data-fidelity projection, 4-view dihedral TTA on the final pass,
     and a per-image internal observed-holdout convex blend with exact do-no-harm gate.
  2. `drunet_fwsp`: Builds on `pnp_drunet` with 1-3 closed-form zero-DC null-space-
     protected analytic FWSP readout updates on `m_tail.weight` (AlphaEdit/FWSP-style
     preservation covariance `K_0` from clean observed pixels `~comb` + explicit DC
     null protection, fitted ONLY on internal observed holdout `cal` with strict 2-fold
     spatial CV do-no-harm gating), unconditionally resetting `m_tail.weight` back to
     frozen weights and asserting identical full-model SHA-256 before and after every
     image.

Also supports Stage-2 spatial uncertainty recalibration incorporating DRUNet/Stage-1
disagreement, observed-pixel DRUNet residual propagation (`r_obs_s2`, `r_obs_edt`),
direction-aware observed roughness across each gap (`dir_rough_min`, `drm_edt`,
`drm_edt8`), gap-depth importance weighting of the holdout `cal` pixels, and a
power-1.25 uncertainty field.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import distance_transform_edt, gaussian_filter, laplace, uniform_filter
from scipy.optimize import nnls

SPIKE_DIR = Path(__file__).resolve().parent.parent
if str(SPIKE_DIR) not in sys.path:
    sys.path.insert(0, str(SPIKE_DIR))

from backbone import denormalize, estimate_obs_noise_and_corr, normalize_observed
from method import (
    _CALIB_LEVELS,
    _CUTOFF_FEAT_KEYS,
    _CUTOFF_PRIOR,
    _NONCUT_FEAT_KEYS,
    _NONCUT_PRIOR,
    _norm_conv,
)
from metrics import gaussian_crps

from drunet_model import DRUNetGray, state_dict_sha256
from stage1_bridge import run_stage1_bundle


def _sanitize_masked_input(img: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Zero out missing pixels immediately so NaN/+1e6 values can never leak anywhere."""
    m = np.asarray(mask, dtype=bool)
    arr = np.asarray(img, dtype=np.float64)
    out = np.zeros_like(arr, dtype=np.float64)
    out[~m] = arr[~m]
    return out


def _scale_01_obs(img_clean: np.ndarray, obs_mask: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Per-image affine scaling to [0, 1] computed strictly on `obs_mask == True`."""
    vals = img_clean[obs_mask].astype(np.float64)
    if vals.size == 0:
        return np.zeros_like(img_clean, dtype=np.float32), 0.0, 1.0
    lo = float(np.min(vals))
    hi = float(np.max(vals))
    rng = max(hi - lo, 1e-30)
    y01 = np.zeros_like(img_clean, dtype=np.float32)
    y01[obs_mask] = ((vals - lo) / rng).astype(np.float32)
    return y01, lo, rng


def _build_fallback_holdout(mask: np.ndarray, seed: int) -> np.ndarray:
    """Strictly observed internal holdout inside `~mask` when Stage-1's `cal` had < 40 pixels."""
    obs = ~mask
    H, W = mask.shape
    rng = np.random.default_rng(seed ^ 0x5A5A5A5A)
    cal = np.zeros((H, W), dtype=bool)
    obs_rows = np.flatnonzero(obs.mean(axis=1) > 0.35)
    if obs_rows.size >= 10:
        interior = obs_rows[1:-1]
        n_hold = max(4, min(24, int(round(0.18 * interior.size))))
        chosen = rng.choice(interior, size=n_hold, replace=False)
        cal[chosen, :] = obs[chosen, :]
        if int(cal.sum()) >= 40:
            return cal
    return obs & (rng.random((H, W)) < 0.12)


def _split_cal_2fold(cal: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic spatial 2-fold split strictly inside `cal`."""
    ys, xs = np.nonzero(cal)
    if ys.size < 40:
        f1 = np.ones(ys.size, dtype=bool)
        f2 = f1.copy()
        return ys, xs, f1, f2, cal.copy(), cal.copy()
    span_y = int(ys.max() - ys.min())
    span_x = int(xs.max() - xs.min())
    coord = ys if span_y >= span_x else xs
    f1 = coord <= float(np.median(coord))
    if int(f1.sum()) < 20 or int((~f1).sum()) < 20:
        f1 = (np.arange(ys.size) % 2) == 0
    f2 = ~f1
    cal_f1 = np.zeros_like(cal, dtype=bool)
    cal_f2 = np.zeros_like(cal, dtype=bool)
    cal_f1[ys[f1], xs[f1]] = True
    cal_f2[ys[f2], xs[f2]] = True
    return ys, xs, f1, f2, cal_f1, cal_f2


_VALID_HQS_MODES = ("anchor", "dpir_hqs8")


def _augment_tensor4(x: torch.Tensor, mode: int) -> torch.Tensor:
    """Exact D4 dihedral transform matching `cszn/DPIR/utils/utils_image.py:335-351`."""
    if mode == 0:
        return x
    if mode == 1:
        return x.rot90(1, [2, 3]).flip([2])
    if mode == 2:
        return x.flip([2])
    if mode == 3:
        return x.rot90(3, [2, 3])
    if mode == 4:
        return x.rot90(2, [2, 3]).flip([2])
    if mode == 5:
        return x.rot90(1, [2, 3])
    if mode == 6:
        return x.rot90(2, [2, 3])
    if mode == 7:
        return x.rot90(3, [2, 3]).flip([2])
    raise ValueError(f"Unsupported D4 augment mode: {mode}")


def _run_pnp_hqs_core(
    model: DRUNetGray,
    dev: torch.device,
    y01_in: np.ndarray,
    mu_s1_01: np.ndarray,
    u_s1_01: np.ndarray,
    mask: np.ndarray,
    n_iter: int = 3,
    alpha: float = 1.0,
    decay: float = 0.65,
    sigma_floor: float = 0.002,
    sigma_max: float = 0.25,
    use_tta: bool = True,
    hqs_mode: str = "anchor",
    sig_obs_01: float = 0.0,
) -> dict[str, Any]:
    """Run K-iteration Plug-and-Play HQS with frozen DRUNet + optional 4-view dihedral TTA.

    `hqs_mode="anchor"` runs the frozen 3-step hard-projection anchor bit-for-bit.
    `hqs_mode="dpir_hqs8"` runs DPIR-faithful 8-step log-spaced HQS with noise-aware soft
    data fidelity (`rho_k = 0.23 * sig_obs_01^2 / sigma_k^2`) and periodic D4 PGSE (`k % 8`).
    """
    if hqs_mode not in _VALID_HQS_MODES:
        raise ValueError(f"Unsupported hqs_mode: {hqs_mode!r}; expected one of {_VALID_HQS_MODES}")
    if not np.isfinite(sig_obs_01) or sig_obs_01 < 0.0:
        raise ValueError(f"sig_obs_01 must be finite and >= 0, got {sig_obs_01!r}")

    obs = ~mask
    x = mu_s1_01.copy().astype(np.float32)
    x[obs] = y01_in[obs]
    x_t = torch.from_numpy(x[None, None]).to(dev)
    y_t = torch.from_numpy(y01_in[None, None]).to(dev)
    obs_t = torch.from_numpy(obs[None, None]).to(dev)
    u_rms = float(np.sqrt(np.mean(u_s1_01[mask] ** 2))) if mask.any() else 0.01

    last_feat = None
    last_raw = None
    if hqs_mode == "anchor":
        with torch.no_grad():
            for k in range(n_iter):
                s_val = float(np.clip(alpha * (decay ** k) * u_rms, sigma_floor, sigma_max))
                z_t, feat_t = model.forward_with_features(x_t, s_val)
                last_raw = z_t
                last_feat = feat_t
                x_t = torch.where(obs_t, y_t, z_t)
        s_last = float(np.clip(alpha * (decay ** (n_iter - 1)) * u_rms, sigma_floor, sigma_max))
    else:
        n_hqs = 8
        y_t_f = y_t.to(dtype=torch.float32)
        s_obs = float(np.clip(sig_obs_01, 0.0, sigma_max))
        sigma_1 = float(np.clip(1.25 * u_rms, max(sigma_floor, s_obs), sigma_max))
        sigma_2 = float(np.clip(max(0.35 * u_rms, s_obs), sigma_floor, sigma_1))
        sigmas = np.geomspace(sigma_1, sigma_2, n_hqs)
        rhos = 0.23 * (s_obs ** 2) / (sigmas ** 2)
        with torch.no_grad():
            for k in range(n_hqs):
                if k > 0:
                    rho_k = float(rhos[k])
                    x_t = torch.where(obs_t, (y_t_f + rho_k * x_t) / (1.0 + rho_k), x_t)
                x_in = torch.clamp(x_t, 0.0, 1.0)
                mode = k % 8
                inv_mode = 8 - mode if mode in (3, 5) else mode
                x_aug = _augment_tensor4(x_in, mode)
                z_aug, feat_aug = model.forward_with_features(x_aug, float(sigmas[k]))
                z_t = _augment_tensor4(z_aug, inv_mode)
                last_raw = z_t
                if k == n_hqs - 1:
                    last_feat = _augment_tensor4(feat_aug, inv_mode)
                x_t = z_t
            x_t = torch.where(obs_t, y_t_f, x_t)
        s_last = float(sigmas[-1])

    pnp_01 = np.clip(x_t[0, 0].cpu().numpy().astype(np.float64), 0.0, 1.0)
    z_raw_01 = last_raw[0, 0].cpu().numpy().astype(np.float64)

    if use_tta:
        x0 = pnp_01.astype(np.float32)
        if x0.shape[0] == x0.shape[1]:
            batch = torch.from_numpy(
                np.stack([x0, x0[:, ::-1].copy(), x0[::-1, :].copy(), x0.T.copy()], axis=0)[:, None, :, :]
            ).to(dev)
            with torch.no_grad():
                zb = model(batch, s_last)[:, 0].cpu().numpy().astype(np.float64)
            stack = np.stack([zb[0], zb[1][:, ::-1], zb[2][::-1, :], zb[3].T], axis=0)
        else:
            batch3 = torch.from_numpy(
                np.stack([x0, x0[:, ::-1].copy(), x0[::-1, :].copy()], axis=0)[:, None, :, :]
            ).to(dev)
            batch_t = torch.from_numpy(x0.T.copy()[None, None, :, :]).to(dev)
            with torch.no_grad():
                zb3 = model(batch3, s_last)[:, 0].cpu().numpy().astype(np.float64)
                zbt = model(batch_t, s_last)[0, 0].cpu().numpy().astype(np.float64)
            stack = np.stack([zb3[0], zb3[1][:, ::-1], zb3[2][::-1, :], zbt.T], axis=0)
        tta_std_01 = np.std(stack, axis=0)
        out_01 = np.clip(np.mean(stack, axis=0), 0.0, 1.0)
        out_01[obs] = y01_in[obs]
    else:
        tta_std_01 = np.zeros_like(pnp_01)
        out_01 = pnp_01

    return {
        "out_01": out_01,
        "pnp_01": pnp_01,
        "z_raw_01": z_raw_01,
        "tta_std_01": tta_std_01,
        "feat_cpu": last_feat.detach().cpu(),
    }


def _fit_fwsp_zero_dc_delta(
    feat_cpu: torch.Tensor,
    z_raw_01: np.ndarray,
    y_target_01: np.ndarray,
    fit_mask: np.ndarray,
    obs_keep: np.ndarray,
    w0_tail_cpu: torch.Tensor,
    gamma: float = 10.0,
    lam: float = 0.15,
    max_rel_norm: float = 0.12,
) -> torch.Tensor:
    """Closed-form zero-DC null-space-protected analytic FWSP readout edit `Δw` for `m_tail`."""
    fit_idx = np.flatnonzero(fit_mask.ravel())
    keep_idx = np.flatnonzero(obs_keep.ravel())
    if fit_idx.size < 20 or keep_idx.size < 20:
        return torch.zeros_like(w0_tail_cpu)
    if keep_idx.size > 4096:
        keep_idx = keep_idx[:: (keep_idx.size // 4096)]

    # Exact 3x3 unfolded penultimate patches (576 = 64 * 3 * 3) matching bias-free m_tail
    F_mat = F.unfold(feat_cpu, kernel_size=3, padding=1)[0].to(torch.float64).numpy()
    d = F_mat.shape[0]
    Phi_fit = F_mat[:, fit_idx]
    Phi_keep = F_mat[:, keep_idx]
    r_fit = y_target_01.ravel()[fit_idx].astype(np.float64) - z_raw_01.ravel()[fit_idx].astype(np.float64)

    # Center fit features & residuals so Δw edits local structure/edges without shifting DC offset
    mu_fit = np.mean(Phi_fit, axis=1, keepdims=True)
    Phi_fit_c = Phi_fit - mu_fit
    r_fit_c = r_fit - float(np.mean(r_fit))

    N_fit = max(fit_idx.size, 1)
    N_keep = max(keep_idx.size, 1)
    C_fit = (Phi_fit_c @ Phi_fit_c.T) / N_fit
    g_fit = (Phi_fit_c @ r_fit_c) / N_fit

    # AlphaEdit / FWSP preservation covariance K_0 on observed background + explicit DC null protection
    K_0 = (Phi_keep @ Phi_keep.T) / N_keep
    mu_keep = np.mean(Phi_keep, axis=1, keepdims=True)
    K_dc = mu_keep @ mu_keep.T

    tr_scale = float(np.trace(C_fit)) / d + 1e-12
    A = C_fit + gamma * K_0 + (100.0 * gamma) * K_dc + (lam * tr_scale) * np.eye(d)
    dw_vec = np.linalg.solve(A, g_fit)

    dw_w = torch.from_numpy(dw_vec.reshape(1, 64, 3, 3).astype(np.float32))
    w0_norm = float(torch.linalg.norm(w0_tail_cpu))
    dw_norm = float(torch.linalg.norm(dw_w))
    if dw_norm > max_rel_norm * w0_norm and dw_norm > 1e-12:
        dw_w = dw_w * (max_rel_norm * w0_norm / dw_norm)
    return dw_w


def _fit_convex_blend(y_cal: np.ndarray, a_s1: np.ndarray, b_s2: np.ndarray) -> float:
    """Fit convex blend `w in [0, 1]` on `cal` with strict do-no-harm MSE gate."""
    d = b_s2 - a_s1
    denom = float(np.dot(d, d))
    if denom <= 1e-24:
        return 0.0
    w = float(np.clip(np.dot(y_cal - a_s1, d) / denom, 0.0, 1.0))
    mse_s1 = float(np.mean((y_cal - a_s1) ** 2))
    mse_bl = float(np.mean((y_cal - ((1.0 - w) * a_s1 + w * b_s2)) ** 2))
    return w if mse_bl < mse_s1 else 0.0


_DIRS = ((0, 1), (1, 0), (1, 1), (1, -1))
_GAP_DEPTH_BINS = (1.01, 1.5, 2.01, 3.01, 5.01, 8.01)


def _shift_view(a: np.ndarray, dy: int, dx: int, fill: Any) -> np.ndarray:
    """Return `out` with `out[p] = a[p + (dy, dx)]` and `fill` where `p + (dy, dx)` is off-canvas."""
    H, W = a.shape
    out = np.full_like(a, fill)
    ys0, ys1 = max(dy, 0), H + min(dy, 0)
    xs0, xs1 = max(dx, 0), W + min(dx, 0)
    out[ys0 - dy:ys1 - dy, xs0 - dx:xs1 - dx] = a[ys0:ys1, xs0:xs1]
    return out


def _dir_roughness_min(
    img_clean: np.ndarray, mask: np.ndarray, scale: float, sigma: float, kmax: int = 3
) -> np.ndarray:
    """Smallest local observed roughness among the directions a gap pixel can be bridged along.

    For each of 4 directions `d`, the roughness map is the smoothed mean `|y(q + d) - y(q)|`
    over pairs of observed pixels. A pixel can be bridged along `d` when an observed pixel
    lies on both sides of it within `kmax` steps. Thin horizontal lines can only be bridged
    vertically, so they inherit the vertical (row-to-row) roughness. Uses only `~mask` pixels.
    """
    m = np.asarray(mask, dtype=bool)
    obs = ~m
    x = np.where(obs, img_clean / scale, 0.0)
    rough, avail = [], []
    for dy, dx in _DIRS:
        pair = obs & _shift_view(obs, dy, dx, False)
        dif = np.where(pair, np.abs(_shift_view(x, dy, dx, 0.0) - x), 0.0)
        rough.append(_norm_conv(dif, pair.astype(np.float64), sigma=sigma, min_conf=0.05))
        av = np.zeros_like(m)
        for k in range(1, kmax + 1):
            av |= _shift_view(obs, k * dy, k * dx, False) & _shift_view(obs, -k * dy, -k * dx, False)
        avail.append(av)
    rough_s = np.stack(rough)
    avail_s = np.stack(avail)
    any_av = avail_s.any(axis=0)
    return np.where(any_av, np.where(avail_s, rough_s, np.inf).min(axis=0), rough_s.max(axis=0))


def _gap_depth_importance_weights(
    cal: np.ndarray, comb: np.ndarray, mask: np.ndarray, clip: float = 5.0
) -> np.ndarray:
    """Per-`cal`-pixel weights matching the holdout's gap-depth histogram to the real mask's.

    Gap depth is the distance to the nearest observed pixel (binned). Stage-1 picks the
    holdout geometry from its mask classifier; when the mask mixes kinds (e.g. thin lines
    plus blobs) the holdout can be blob-shaped while most masked pixels lie in thin gaps.
    Uses only mask geometry (no pixel values). Returns weights with mean 1 in `cal` order.
    """
    d_cal = np.digitize(distance_transform_edt(comb), _GAP_DEPTH_BINS)[cal]
    d_tgt = np.digitize(distance_transform_edt(mask), _GAP_DEPTH_BINS)[mask]
    bins = np.union1d(np.unique(d_cal), np.unique(d_tgt))
    p_cal = np.array([np.mean(d_cal == v) for v in bins])
    p_tgt = np.array([np.mean(d_tgt == v) for v in bins])
    ratio = np.where(p_cal > 0, p_tgt / np.maximum(p_cal, 1e-12), 0.0)
    w = ratio[np.searchsorted(bins, d_cal)]
    if float(np.sum(w)) <= 0.0:
        # No gap-depth bin shared by holdout and mask: weighting is undefined, use uniform.
        return np.ones(d_cal.size, dtype=np.float64)
    w = np.minimum(w, clip * float(np.mean(w)))
    return w / float(np.mean(w))


def _fit_nnls_linear_weights_iw(
    F: np.ndarray,
    e: np.ndarray,
    prior: np.ndarray,
    ridge_frac: float,
    prior_pull: float,
    sw: np.ndarray,
) -> np.ndarray:
    """Sample-weighted version of Stage-1 `_fit_nnls_linear_weights` (identical when `sw == 1`)."""
    n, p = F.shape
    sw = sw / float(np.mean(sw))
    col_rms = np.sqrt(np.average(F * F, axis=0, weights=sw)) + 1e-8
    Fn = F / col_rms[None, :]
    e_rms = float(np.sqrt(np.average(e * e, weights=sw))) + 1e-8
    en = e / e_rms
    Fn_c = Fn - np.average(Fn, axis=0, weights=sw)[None, :]
    en_c = en - float(np.average(en, weights=sw))
    s = np.sqrt(sw)
    lam = np.sqrt(ridge_frac * n)
    A = np.vstack([Fn_c * s[:, None], lam * np.eye(p)])
    b = np.concatenate([en_c * s, lam * prior_pull * prior])
    c_opt, _ = nnls(A, b)
    if float(np.sum(c_opt)) < 1e-4:
        c_opt = prior.copy()
    return c_opt / col_rms


def _compute_s2_unc_features(
    img_clean: np.ndarray,
    mask: np.ndarray,
    mu_s1: np.ndarray,
    mu_s2_cand: np.ndarray,
    mu_s2_final: np.ndarray,
    z_raw_native: np.ndarray,
    tta_std_native: np.ndarray,
    scale: float,
) -> dict[str, np.ndarray]:
    """Strictly zero-leakage Stage-2 uncertainty features normalized by Stage-1 `scale`.

    Combines:
      - `r_obs_s2`, `r_obs_edt`: observed-pixel DRUNet residual `|y_obs - z_raw|` propagated into gaps,
      - `dis_s1`: smoothed DRUNet-vs-Stage-1 epistemic disagreement `|mu_s2 - mu_s1|`,
      - `obs_std_3`, `r_box_3`: sharp 3x3 local observed std and DRUNet residual (unblurred for 1-px masks),
      - `lap_s2_sm`: smoothed 2nd-order Laplacian curvature magnitude of the Stage-2 reconstruction,
      - `dir_rough_min`, `drm_edt`, `drm_edt8`: smallest observed roughness among the directions
        each gap pixel can be bridged along (smoothing sigma 4 / 8 px), times sqrt(gap depth).
    """
    m = np.asarray(mask, dtype=bool)
    obs = ~m
    w_obs = obs.astype(np.float64)

    r_obs = np.where(obs, np.abs(img_clean - z_raw_native) / scale, 0.0)
    r_obs_s2 = _norm_conv(r_obs, w_obs, sigma=2.0, min_conf=0.05)
    edt = distance_transform_edt(m)
    r_obs_edt = r_obs_s2 * np.sqrt(np.maximum(edt, 0.5))

    dis = np.abs(mu_s2_cand - mu_s1) / scale
    dis_s1 = gaussian_filter(dis, sigma=1.0)
    tta_s1 = gaussian_filter(tta_std_native / scale, sigma=1.0)

    # Sharp 3x3 local observed pixel std & DRUNet residual (zero masked-pixel access)
    x_obs = np.where(obs, img_clean / scale, 0.0)
    cnt3 = uniform_filter(w_obs, size=3, mode="nearest") * 9.0
    s1_3 = uniform_filter(x_obs, size=3, mode="nearest") * 9.0
    s2_3 = uniform_filter(x_obs * x_obs, size=3, mode="nearest") * 9.0
    ok3 = cnt3 >= 2.0
    mean3 = np.where(ok3, s1_3 / np.maximum(cnt3, 1.0), 0.0)
    var3 = np.where(ok3, np.maximum(s2_3 / np.maximum(cnt3, 1.0) - mean3 * mean3, 0.0), 0.0)
    std3 = np.sqrt(var3)
    obs_std_3 = np.where(ok3, std3, _norm_conv(std3, ok3.astype(np.float64), sigma=2.5, min_conf=0.05))

    rs1_3 = uniform_filter(r_obs, size=3, mode="nearest") * 9.0
    r_mean3 = np.where(cnt3 >= 1.0, rs1_3 / np.maximum(cnt3, 1.0), 0.0)
    r_box_3 = np.where(cnt3 >= 1.0, r_mean3, _norm_conv(r_obs, w_obs, sigma=2.5, min_conf=0.05))

    lap_s2_sm = gaussian_filter(np.abs(laplace(mu_s2_final.astype(np.float64) / scale)), sigma=1.0)

    # Direction-aware observed roughness across each gap, alone and times sqrt(gap depth)
    sqrt_depth = np.sqrt(np.maximum(edt, 0.5))
    dir_rough_min = _dir_roughness_min(img_clean, m, scale, sigma=4.0)
    drm_edt = dir_rough_min * sqrt_depth
    drm_edt8 = _dir_roughness_min(img_clean, m, scale, sigma=8.0) * sqrt_depth

    return {
        "r_obs_s2": r_obs_s2,
        "r_obs_edt": r_obs_edt,
        "dis_s1": dis_s1,
        "tta_s1": tta_s1,
        "obs_std_3": obs_std_3,
        "r_box_3": r_box_3,
        "lap_s2_sm": lap_s2_sm,
        "dir_rough_min": dir_rough_min,
        "drm_edt": drm_edt,
        "drm_edt8": drm_edt8,
    }


def _recalibrate_stage2_uncertainty(
    bundle: dict[str, Any],
    cal: np.ndarray,
    feats_cal_base: dict[str, np.ndarray] | None,
    mu_s2_full: np.ndarray,
    mu_s2_cal_oof: np.ndarray,
    s2_feats_full: dict[str, np.ndarray],
    s2_feats_cal: dict[str, np.ndarray],
    mask: np.ndarray,
    cal_comb: np.ndarray,
    extra_keys: tuple[str, ...] = (
        "r_obs_s2", "r_obs_edt", "dis_s1", "obs_std_3", "r_box_3", "lap_s2_sm",
        "dir_rough_min", "drm_edt", "drm_edt8",
    ),
    extra_prior: float = 0.06,
    iw_clip: float = 5.0,
    power: float = 1.25,
    use_gp_unc_feats: bool = False,
) -> np.ndarray:
    """Re-fit Stage-1 spatial uncertainty with Stage-2 OOF errors + neural disagreement/residual features.

    The NNLS feature weights are fitted with gap-depth importance weights on `cal`
    (`cal_comb` is the mask under which `cal` was predicted), and the fitted field is
    raised to `power` before the `(s, c0)` scale/floor calibration. The `(s, c0)` grid
    objective itself stays unweighted.
    """
    m = np.asarray(mask, dtype=bool)
    if not m.any() or feats_cal_base is None or int(cal.sum()) < 40:
        return bundle["sd_s1"].copy()

    center = bundle["center"]
    scale = bundle["scale"]
    x_n = bundle["x_n"]
    kind = bundle["mask_kind"]
    obs_range_n = bundle["obs_range_n"]

    mu2_f_n = (mu_s2_full.astype(np.float64) - center) / scale
    mu2_c_n = (mu_s2_cal_oof.astype(np.float64) - center) / scale
    abs_err_cal = np.abs(x_n - mu2_c_n)

    fc = dict(feats_cal_base)
    ff = dict(bundle["feats_full"])
    if kind == "cutoff":
        b_keys = list(_CUTOFF_FEAT_KEYS)
        b_prior = list(_CUTOFF_PRIOR)
        ridge_frac = 0.22
        prior_pull = 0.75
        c0_grid = (0.0, 0.12, 0.25)
    else:
        b_keys = list(_NONCUT_FEAT_KEYS)
        b_prior = list(_NONCUT_PRIOR)
        ridge_frac = 0.14
        prior_pull = 0.55
        c0_grid = (0.15, 0.28, 0.42, 0.60, 0.85)
        if use_gp_unc_feats and "gp_sd" in fc and "gp_sd" in ff:
            for gk in ("gp_sd", "gp_gap"):
                if gk in fc and gk in ff and float(np.std(fc[gk][cal])) > 1e-8 and float(np.std(ff[gk][m])) > 1e-8:
                    b_keys.append(gk)
                    b_prior.append(extra_prior)

    for ek in extra_keys:
        ec = s2_feats_cal[ek]
        ef = s2_feats_full[ek]
        if float(np.std(ec[cal])) > 1e-8 and float(np.std(ef[m])) > 1e-8:
            fc[ek] = ec
            ff[ek] = ef
            b_keys.append(ek)
            b_prior.append(extra_prior)

    keys = tuple(b_keys)
    prior = np.asarray(b_prior, dtype=np.float64)
    prior = prior / float(np.sum(prior))

    ys, xs = np.nonzero(cal)
    F_cal = np.column_stack([fc[k][ys, xs] for k in keys])
    e = abs_err_cal[ys, xs]
    sw = _gap_depth_importance_weights(cal, cal_comb, m, clip=iw_clip)
    w_raw = _fit_nnls_linear_weights_iw(F_cal, e, prior, ridge_frac, prior_pull, sw)

    if e.size >= 100:
        coord = ys if (ys.max() - ys.min()) >= (xs.max() - xs.min()) else xs
        f1 = coord <= float(np.median(coord))
        if int(f1.sum()) < 30 or int((~f1).sum()) < 30:
            f1 = (np.arange(e.size) % 2) == 0
        f2 = ~f1
        w1 = _fit_nnls_linear_weights_iw(F_cal[f1], e[f1], prior, ridge_frac, prior_pull, sw[f1])
        w2 = _fit_nnls_linear_weights_iw(F_cal[f2], e[f2], prior, ridge_frac, prior_pull, sw[f2])
        u_cal = np.empty(e.size, dtype=np.float64)
        u_cal[f2] = F_cal[f2] @ w1
        u_cal[f1] = F_cal[f1] @ w2
        u_in = F_cal @ w_raw
        u_cal *= (float(np.average(u_in, weights=sw)) + 1e-12) / (float(np.average(u_cal, weights=sw)) + 1e-12)
    else:
        u_cal = F_cal @ w_raw
    u_cal = np.maximum(u_cal, 1e-12) ** power

    if e.size > 8000:
        step = e.size // 6000
        e_sub = e[::step]
        u_sub = u_cal[::step]
        ana_sub = fc["ana"][ys, xs][::step]
    else:
        e_sub = e
        u_sub = u_cal
        ana_sub = fc["ana"][ys, xs]

    u_mean = float(np.mean(u_sub)) + 1e-12
    ana_rms = float(np.sqrt(np.mean(ana_sub * ana_sub))) + 1e-12
    zeros = np.zeros_like(e_sub)
    dr = max(obs_range_n, 1e-6)

    best_obj, best_s, best_c0 = 1e18, 1.0, c0_grid[0]
    for c0 in c0_grid:
        u_eff = u_sub + c0 * u_mean
        u_eff_rms = float(np.sqrt(np.mean(u_eff * u_eff))) + 1e-12
        s_anchor = float(np.sqrt(np.mean(e_sub * e_sub))) / u_eff_rms
        s_lo = 0.78 if kind == "cutoff" else 0.45
        s_grid = s_anchor * np.geomspace(s_lo, 2.4, 31)
        if kind == "cutoff":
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

    u_full = np.zeros_like(mu2_f_n, dtype=np.float64)
    for idx_k, k_name in enumerate(keys):
        u_full += w_raw[idx_k] * ff[k_name]
    u_full = np.maximum(u_full, 1e-12) ** power
    u_floor = float(np.mean(u_full[m])) + 1e-12
    std_full_n = best_s * np.maximum(u_full + best_c0 * u_floor, 1e-12)
    std_full_n[~m] = 0.0
    _, sd_raw = denormalize(mu2_f_n, std_full_n, center, scale)
    return sd_raw


def reconstruct_stage2_variants(
    img: np.ndarray,
    mask: np.ndarray,
    model: DRUNetGray,
    frozen_sha: str,
    stage1_bundle: dict[str, Any] | None = None,
    pnp_iters: int = 3,
    pnp_alpha: float = 1.0,
    pnp_decay: float = 0.65,
    fwsp_steps: int = 2,
    fwsp_gamma: float = 10.0,
    fwsp_lam: float = 0.15,
    fwsp_gate_factor: float = 0.995,
    verify_reset_sha: bool = True,
    use_gp_unc_feats: bool = False,
    also_eval_sigmagp: bool = False,
    hqs_mode: str = "dpir_hqs8",
) -> dict[str, Any]:
    """Run Stage-1 + both frozen PnP-DRUNet (`pnp_drunet`) and per-image FWSP (`drunet_fwsp`).

    Guarantees:
      - Zero masked-pixel leakage: missing pixels in `img` are sanitized to 0.0 before use.
      - Strict per-image weight reset: verifies exact full-model SHA-256 == `frozen_sha`
        BEFORE and AFTER every image (with unconditional `try...finally` weight restore).
    """
    if hqs_mode not in _VALID_HQS_MODES:
        raise ValueError(f"Unsupported hqs_mode: {hqs_mode!r}; expected one of {_VALID_HQS_MODES}")
    m = np.asarray(mask, dtype=bool)
    obs = ~m
    img_clean = _sanitize_masked_input(img, m)
    dev = next(model.parameters()).device
    w0_tail = model.m_tail.weight.detach().clone()
    w0_tail_cpu = w0_tail.cpu()

    sha_before = state_dict_sha256(model) if verify_reset_sha else frozen_sha
    if sha_before != frozen_sha:
        raise RuntimeError(f"Pre-image weight SHA mismatch: {sha_before} != {frozen_sha}")

    b = stage1_bundle if stage1_bundle is not None else run_stage1_bundle(img_clean, m)
    if not m.any() or b["mask_kind"] == "cutoff":
        # On one-sided 77-row `cutoff` extrapolation, local CNN denoising has no far boundary
        # (and Stage-1 Whittle-Matern + Lock-In already governs extrapolation cleanly).
        mu0 = b["mu_s1"].astype(np.float32)
        sd0 = b["sd_s1"].astype(np.float32)
        out_cut: dict[str, Any] = {
            "stage1": (mu0, sd0),
            "pnp_drunet_s1unc": (mu0, sd0),
            "pnp_drunet": (mu0, sd0),
            "drunet_fwsp_s1unc": (mu0, sd0),
            "drunet_fwsp": (mu0, sd0),
            "meta": {
                "sha_before": sha_before,
                "sha_after": sha_before,
                "reset_ok": True,
                "w_pnp": 0.0,
                "w_fwsp": 0.0,
                "fwsp_edited": False,
                "fwsp_steps_accepted": 0,
                "used_fallback_cal": False,
            },
        }
        if also_eval_sigmagp:
            out_cut["pnp_drunet_sigmagp"] = (mu0, sd0)
        return out_cut

    try:
        # Holdout strictly inside `~m` (reuses Stage-1's `cal` when >= 40 px; fallback for dense scan_lines)
        if b["use_cal"]:
            cal = b["cal"]
            comb = b["comb"]
            mu_cal_s1 = b["mu_cal_s1"]
            sd_cal_s1 = b["sd_cal_s1"]
            feats_cal_base = b["feats_cal"]
        else:
            cal = _build_fallback_holdout(m, b["seed"])
            comb = m | cal
            b_fb = run_stage1_bundle(img_clean, comb)
            mu_cal_s1 = b_fb["mu_s1"]
            sd_cal_s1 = b_fb["sd_s1"]
            feats_cal_base = b_fb["feats_full"]

        # Full-mask frozen PnP-DRUNet pass
        y01_f, lo_f, rng_f = _scale_01_obs(img_clean, obs)
        mu1_f_01 = np.clip((b["mu_s1"] - lo_f) / rng_f, 0.0, 1.0)
        u1_f_01 = b["sd_s1"] / rng_f
        if hqs_mode == "dpir_hqs8":
            sig_n_f = estimate_obs_noise_and_corr(b["x_n"], m)["sig_n"]
            sig_obs_01_f = float(np.clip(sig_n_f * b["scale"] / rng_f, 0.0, 0.25))
        else:
            sig_obs_01_f = 0.0
        pnp_f = _run_pnp_hqs_core(
            model, dev, y01_f, mu1_f_01, u1_f_01, m,
            n_iter=pnp_iters, alpha=pnp_alpha, decay=pnp_decay, use_tta=True,
            hqs_mode=hqs_mode, sig_obs_01=sig_obs_01_f,
        )
        mu_pnp_raw_f = lo_f + pnp_f["out_01"] * rng_f
        mu_pnp_raw_f[obs] = img_clean[obs]

        # Holdout-mask frozen PnP-DRUNet pass (strictly inside observed pixels)
        y01_c, lo_c, rng_c = _scale_01_obs(img_clean, ~comb)
        mu1_c_01 = np.clip((mu_cal_s1 - lo_c) / rng_c, 0.0, 1.0)
        u1_c_01 = sd_cal_s1 / rng_c
        if hqs_mode == "dpir_hqs8":
            x_n_c, _, scale_c = normalize_observed(img_clean, comb)
            sig_n_c = estimate_obs_noise_and_corr(x_n_c, comb)["sig_n"]
            sig_obs_01_c = float(np.clip(sig_n_c * scale_c / rng_c, 0.0, 0.25))
        else:
            sig_obs_01_c = 0.0
        pnp_c = _run_pnp_hqs_core(
            model, dev, y01_c, mu1_c_01, u1_c_01, comb,
            n_iter=pnp_iters, alpha=pnp_alpha, decay=pnp_decay, use_tta=True,
            hqs_mode=hqs_mode, sig_obs_01=sig_obs_01_c,
        )
        mu_pnp_raw_c = lo_c + pnp_c["out_01"] * rng_c
        mu_pnp_raw_c[~comb] = img_clean[~comb]

        # Variant 1 (`pnp_drunet`): holdout convex blend with exact do-no-harm gate
        y_cal = img_clean[cal]
        a_cal = mu_cal_s1[cal].astype(np.float64)
        p_cal = mu_pnp_raw_c[cal].astype(np.float64)
        w_pnp = _fit_convex_blend(y_cal, a_cal, p_cal)
        mu_pnp = ((1.0 - w_pnp) * b["mu_s1"] + w_pnp * mu_pnp_raw_f).astype(np.float32)
        mu_pnp[obs] = img_clean[obs].astype(np.float32)

        # Out-of-fold cal prediction for honest Stage-2 uncertainty calibration
        ys, xs, f1, f2, cal_f1, cal_f2 = _split_cal_2fold(cal)
        mu_pnp_cal_oof = mu_cal_s1.astype(np.float64).copy()
        for tr, te in ((f1, f2), (f2, f1)):
            wt = _fit_convex_blend(y_cal[tr], a_cal[tr], p_cal[tr])
            mu_pnp_cal_oof[ys[te], xs[te]] = (1.0 - wt) * a_cal[te] + wt * p_cal[te]

        s2_f_pnp = _compute_s2_unc_features(
            img_clean, m, b["mu_s1"], mu_pnp_raw_f, mu_pnp,
            lo_f + pnp_f["z_raw_01"] * rng_f, pnp_f["tta_std_01"] * rng_f, b["scale"],
        )
        s2_c_pnp = _compute_s2_unc_features(
            img_clean, comb, mu_cal_s1, mu_pnp_raw_c, mu_pnp_cal_oof,
            lo_c + pnp_c["z_raw_01"] * rng_c, pnp_c["tta_std_01"] * rng_c, b["scale"],
        )
        sd_pnp_recal = _recalibrate_stage2_uncertainty(
            b, cal, feats_cal_base, mu_pnp, mu_pnp_cal_oof, s2_f_pnp, s2_c_pnp, m, comb,
            use_gp_unc_feats=use_gp_unc_feats,
        )
        sd_pnp_sigmagp = (
            _recalibrate_stage2_uncertainty(
                b, cal, feats_cal_base, mu_pnp, mu_pnp_cal_oof, s2_f_pnp, s2_c_pnp, m, comb,
                use_gp_unc_feats=True,
            )
            if also_eval_sigmagp
            else None
        )

        # Variant 2 (`drunet_fwsp`): 1..fwsp_steps closed-form zero-DC null-space-protected
        # analytic readout updates on `m_tail.weight` with strict 2-fold spatial CV gate!
        y_cal_t01 = np.zeros_like(img_clean, dtype=np.float64)
        y_cal_t01[cal] = (img_clean[cal] - lo_c) / rng_c
        obs_keep = ~comb

        cur_out_c = pnp_c["out_01"].copy()
        cur_z_c = pnp_c["z_raw_01"].copy()
        cur_out_f = pnp_f["out_01"].copy()
        cur_z_f = pnp_f["z_raw_01"].copy()
        cur_feat_c = pnp_c["feat_cpu"]
        cur_feat_f = pnp_f["feat_cpu"]
        best_w_tail = w0_tail.clone()
        steps_accepted = 0
        oof_fwsp_c_01 = cur_out_c.copy()

        for _step in range(fwsp_steps):
            both_ok = True
            step_oof_c = cur_out_c.copy()
            for fit_m, val_m in ((cal_f1, cal_f2), (cal_f2, cal_f1)):
                dw_fold = _fit_fwsp_zero_dc_delta(
                    cur_feat_c, cur_z_c, y_cal_t01, fit_m, obs_keep, w0_tail_cpu,
                    gamma=fwsp_gamma, lam=fwsp_lam, max_rel_norm=0.12,
                )
                with torch.no_grad():
                    model.m_tail.weight.copy_(best_w_tail + dw_fold.to(dev))
                    z_ed_c = model.m_tail(cur_feat_c.to(dev))[0, 0].cpu().numpy().astype(np.float64)
                pred_val = np.clip(cur_out_c + (z_ed_c - cur_z_c), 0.0, 1.0)
                mse_base = float(np.mean((y_cal_t01[val_m] - cur_out_c[val_m]) ** 2))
                mse_ed = float(np.mean((y_cal_t01[val_m] - pred_val[val_m]) ** 2))
                if mse_ed >= mse_base * fwsp_gate_factor:
                    both_ok = False
                    break
                step_oof_c[val_m] = pred_val[val_m]

            if not both_ok:
                with torch.no_grad():
                    model.m_tail.weight.copy_(best_w_tail)
                break

            # Both spatial folds strictly improved out-of-sample -> apply full-cal analytic FWSP update!
            dw_full = _fit_fwsp_zero_dc_delta(
                cur_feat_c, cur_z_c, y_cal_t01, cal, obs_keep, w0_tail_cpu,
                gamma=fwsp_gamma, lam=fwsp_lam, max_rel_norm=0.12,
            )
            cand_w_tail = best_w_tail + dw_full.to(dev)
            with torch.no_grad():
                model.m_tail.weight.copy_(cand_w_tail)
                z_full_c_ed = model.m_tail(cur_feat_c.to(dev))[0, 0].cpu().numpy().astype(np.float64)
                z_full_f_ed = model.m_tail(cur_feat_f.to(dev))[0, 0].cpu().numpy().astype(np.float64)

            best_w_tail = cand_w_tail.clone()
            cur_out_c = np.clip(cur_out_c + (z_full_c_ed - cur_z_c), 0.0, 1.0)
            cur_out_c[~comb] = y01_c[~comb]
            cur_z_c = z_full_c_ed
            cur_out_f = np.clip(cur_out_f + (z_full_f_ed - cur_z_f), 0.0, 1.0)
            cur_out_f[obs] = y01_f[obs]
            cur_z_f = z_full_f_ed
            oof_fwsp_c_01 = step_oof_c
            steps_accepted += 1

        if steps_accepted > 0:
            mu_fwsp_raw_f = lo_f + cur_out_f * rng_f
            mu_fwsp_raw_f[obs] = img_clean[obs]
            mu_fwsp_raw_c = lo_c + oof_fwsp_c_01 * rng_c
            mu_fwsp_raw_c[~comb] = img_clean[~comb]
            pf_cal = mu_fwsp_raw_c[cal].astype(np.float64)
            w_fwsp = _fit_convex_blend(y_cal, a_cal, pf_cal)
            mu_fwsp = ((1.0 - w_fwsp) * b["mu_s1"] + w_fwsp * mu_fwsp_raw_f).astype(np.float32)
            mu_fwsp[obs] = img_clean[obs].astype(np.float32)

            mu_fwsp_cal_oof = mu_cal_s1.astype(np.float64).copy()
            for tr, te in ((f1, f2), (f2, f1)):
                wt = _fit_convex_blend(y_cal[tr], a_cal[tr], pf_cal[tr])
                mu_fwsp_cal_oof[ys[te], xs[te]] = (1.0 - wt) * a_cal[te] + wt * pf_cal[te]

            s2_f_fw = _compute_s2_unc_features(
                img_clean, m, b["mu_s1"], mu_fwsp_raw_f, mu_fwsp,
                lo_f + cur_z_f * rng_f, pnp_f["tta_std_01"] * rng_f, b["scale"],
            )
            s2_c_fw = _compute_s2_unc_features(
                img_clean, comb, mu_cal_s1, mu_fwsp_raw_c, mu_fwsp_cal_oof,
                lo_c + cur_z_c * rng_c, pnp_c["tta_std_01"] * rng_c, b["scale"],
            )
            sd_fwsp_recal = _recalibrate_stage2_uncertainty(
                b, cal, feats_cal_base, mu_fwsp, mu_fwsp_cal_oof, s2_f_fw, s2_c_fw, m, comb,
                use_gp_unc_feats=use_gp_unc_feats,
            )
        else:
            w_fwsp = w_pnp
            mu_fwsp = mu_pnp.copy()
            sd_fwsp_recal = sd_pnp_recal.copy()
    finally:
        # Unconditional exact reset of readout weights back to frozen checkpoint!
        with torch.no_grad():
            model.m_tail.weight.copy_(w0_tail)

    sha_after = state_dict_sha256(model) if verify_reset_sha else frozen_sha
    reset_ok = (sha_before == frozen_sha) and (sha_after == frozen_sha)
    if not reset_ok:
        raise RuntimeError(f"Post-image weight SHA mismatch: {sha_after} != {frozen_sha}")

    res_out: dict[str, Any] = {
        "stage1": (b["mu_s1"].astype(np.float32), b["sd_s1"].astype(np.float32)),
        "pnp_drunet_s1unc": (mu_pnp, b["sd_s1"].astype(np.float32)),
        "pnp_drunet": (mu_pnp, sd_pnp_recal.astype(np.float32)),
        "drunet_fwsp_s1unc": (mu_fwsp, b["sd_s1"].astype(np.float32)),
        "drunet_fwsp": (mu_fwsp, sd_fwsp_recal.astype(np.float32)),
        "meta": {
            "sha_before": sha_before,
            "sha_after": sha_after,
            "reset_ok": reset_ok,
            "w_pnp": float(w_pnp),
            "w_fwsp": float(w_fwsp),
            "fwsp_edited": bool(steps_accepted > 0),
            "fwsp_steps_accepted": int(steps_accepted),
            "used_fallback_cal": bool(not b["use_cal"]),
        },
    }
    if also_eval_sigmagp and sd_pnp_sigmagp is not None:
        res_out["pnp_drunet_sigmagp"] = (mu_pnp, sd_pnp_sigmagp.astype(np.float32))
    return res_out
