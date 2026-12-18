#!/usr/bin/env python3
"""
Exact local computation of Challenge 1.27 ("Trust the Fill") scoring metrics
on held-out observed pixels (strictly zero hidden-truth leakage).

Metrics match the official scoring server specification:
  Accuracy    : nrmse, nmae, psnr (dB)
  Structure   : ssim (missing pixels), pearson
  Uncertainty : crps (Gaussian CRPS / data_range), calib_error (50/80/90/95%),
                coverage_90 (|err| <= 1.645 * std), unc_err_corr (Pearson r)
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy.special import erf
from skimage.metrics import structural_similarity

METRICS = [
    "nrmse",
    "nmae",
    "psnr",
    "ssim",
    "pearson",
    "crps",
    "calib_error",
    "coverage_90",
    "unc_err_corr",
]

# Two-sided standard Normal quantiles for 50%, 80%, 90%, 95% nominal coverage
_CALIB_LEVELS = (
    (0.50, 0.6744897501960817),
    (0.80, 1.2815515655446004),
    (0.90, 1.6448536269514722),
    (0.95, 1.9599639845400540),
)
_INV_SQRT2 = 1.0 / math.sqrt(2.0)
_INV_SQRT2PI = 1.0 / math.sqrt(2.0 * math.pi)
_INV_SQRTPI = 1.0 / math.sqrt(math.pi)
PSNR_CAP = 100.0
_STD_FLOOR = 1e-6


def gaussian_crps(y: np.ndarray, mu: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Exact closed-form Gaussian CRPS per pixel."""
    y = np.asarray(y, dtype=np.float64)
    mu = np.asarray(mu, dtype=np.float64)
    sd = np.asarray(std, dtype=np.float64)
    err = np.abs(y - mu)
    pos = sd > 1e-30
    out = err.copy()
    if np.any(pos):
        z = (y[pos] - mu[pos]) / sd[pos]
        phi = np.exp(-0.5 * z * z) * _INV_SQRT2PI
        Phi = 0.5 * (1.0 + erf(z * _INV_SQRT2))
        out[pos] = sd[pos] * (z * (2.0 * Phi - 1.0) + 2.0 * phi - _INV_SQRTPI)
    return out


def score_image(
    true_img: np.ndarray,
    pred_mean: np.ndarray,
    pred_std: np.ndarray,
    eval_mask: np.ndarray,
    data_range: float | None = None,
) -> dict[str, float]:
    """Compute all 9 Challenge 1.27 metrics on `eval_mask == True` pixels."""
    m = np.asarray(eval_mask, dtype=bool)
    if not m.any():
        raise ValueError("eval_mask has zero True pixels")

    y_full = np.asarray(true_img, dtype=np.float64)
    mu_full = np.asarray(pred_mean, dtype=np.float64)
    sd_full = np.asarray(pred_std, dtype=np.float64)

    y = y_full[m]
    mu = mu_full[m]

    if data_range is None:
        finite = np.isfinite(y_full)
        dr = float(np.max(y_full[finite]) - np.min(y_full[finite]))
    else:
        dr = float(data_range)
    if dr <= 0.0:
        dr = 1.0

    sd = np.maximum(sd_full[m], _STD_FLOOR * dr)

    err = y - mu
    abs_err = np.abs(err)
    mse = float(np.mean(err * err))
    rmse = float(math.sqrt(mse))
    mae = float(np.mean(abs_err))
    nrmse = rmse / dr
    nmae = mae / dr
    psnr = PSNR_CAP if mse == 0.0 else min(PSNR_CAP, float(10.0 * math.log10((dr * dr) / mse)))

    # SSIM on full finite canvas (replace any NaN outside eval_mask with pred_mean)
    y_ssim = np.where(np.isfinite(y_full), y_full, mu_full)
    mu_ssim = np.where(np.isfinite(mu_full), mu_full, y_ssim)
    _, ssim_map = structural_similarity(y_ssim, mu_ssim, data_range=dr, full=True)
    ssim = float(np.mean(ssim_map[m]))

    # Pearson r
    if np.std(y) > 1e-30 * dr and np.std(mu) > 1e-30 * dr:
        pearson = float(np.corrcoef(y, mu)[0, 1])
    else:
        pearson = 0.0

    # Gaussian CRPS / data_range
    crps = float(np.mean(gaussian_crps(y, mu, sd))) / dr

    # Calibration error across 50/80/90/95% (matching upstream scoring.py exact quantiles
    # for calib_error and 1.645 specifically for coverage_90)
    cal_gaps = []
    for nominal, zq in _CALIB_LEVELS:
        cov = float(np.mean(abs_err <= zq * sd))
        cal_gaps.append(abs(cov - nominal))
    calib_error = float(np.mean(cal_gaps))
    cov90 = float(np.mean(abs_err <= 1.645 * sd))

    # Uncertainty-error Pearson correlation
    if np.std(sd) > 1e-30 * dr and np.std(abs_err) > 1e-30 * dr:
        unc_err_corr = float(np.corrcoef(sd, abs_err)[0, 1])
    else:
        unc_err_corr = 0.0

    return {
        "nrmse": nrmse,
        "nmae": nmae,
        "psnr": psnr,
        "ssim": ssim,
        "pearson": pearson,
        "crps": crps,
        "calib_error": calib_error,
        "coverage_90": cov90,
        "unc_err_corr": unc_err_corr,
    }


def aggregate_scores(per_image: list[tuple[str, dict[str, float]]]) -> dict[str, Any]:
    """Aggregate per-image scores equally by mask_kind, then equally across mask kinds."""
    groups: dict[str, list[dict[str, float]]] = {}
    for kind, sc in per_image:
        groups.setdefault(kind, []).append(sc)

    by_group: dict[str, dict[str, Any]] = {}
    for kind in sorted(groups):
        rows = groups[kind]
        by_group[kind] = {m: float(np.mean([r[m] for r in rows])) for m in METRICS}
        by_group[kind]["n"] = len(rows)

    overall: dict[str, Any] = {
        m: float(np.mean([by_group[k][m] for k in by_group])) for m in METRICS
    }
    overall["n"] = len(per_image)
    return {"overall": overall, "by_group": by_group}
