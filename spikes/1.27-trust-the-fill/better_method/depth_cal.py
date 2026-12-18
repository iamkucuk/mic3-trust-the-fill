#!/usr/bin/env python3
"""Better-method candidate 3: depth-matched holdout + depth-binned sigma scale (mean fill unchanged).

Blueprint: `research-127-better-method-opus.md`, Rank 3. Two arms share this head:
  - `tier1_depthcal`    : Tier 1 v4 mean (blend weights from the shipped holdout) + Tier-1 head
                          refitted on the depth-matched holdout + 2-bin depth sigma scale.
  - `gp_mlfit_depthcal` : GP-mlfit mean + pure-noB head refitted on the depth-matched holdout
                          + the same 2-bin depth sigma scale (equal-footing check).
Cutoff masks are returned unchanged by both arms (one-sided extrapolation keeps its own holdout).
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import distance_transform_edt, label

HERE = Path(__file__).resolve().parent
SPIKE_DIR = HERE.parent
for _p in (str(SPIKE_DIR), str(SPIKE_DIR / "drunet_fwsp"), str(SPIKE_DIR / "v4_blocker_fixes")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from backbone import classify_mask_geometry, denormalize, normalize_observed  # noqa: E402
from baselines_v4 import (  # noqa: E402
    compute_pure_nob_features,
    fit_and_predict_pure_nob_std,
    gp_matern32_2d_norm,
    gp_matern_2d_mlfit_reconstruct,
)
from method import (  # noqa: E402
    _CALIB_LEVELS,
    _compute_unc_features,
    _deterministic_seed,
    _fit_unc_weights_and_scale,
    _run_physics_candidates,
)
from metrics import gaussian_crps  # noqa: E402
from stage1_bridge import run_stage1_bundle  # noqa: E402

DEPTH_BINS = (1.01, 1.5, 2.01, 3.01, 5.01, 8.01)  # same gap-depth bins as Tier 2 importance weights
DEEP_PX = 2.0          # depth split for the sigma scale: <= 2 px vs > 2 px from an observed pixel
MIN_BIN_PX = 200       # fewer holdout pixels in a bin -> that bin keeps the global scale (logged)
MIN_HOLDOUT_PX = 40    # same minimum as Tier 1 `use_cal`
HOLDOUT_FRAC = 0.20    # holdout size cap: min(20 % of observed pixels, number of masked pixels)
R_GRID = np.exp(np.linspace(np.log(0.5), np.log(2.0), 41))  # contains 1.0 exactly (index 20)


def _d4_transforms(m: np.ndarray) -> list[np.ndarray]:
    """8 fixed transforms: the 8 dihedral (rotation/flip) images of `m`, each rolled by (H//3, W//3)."""
    H, W = m.shape
    outs = []
    for rot in range(4):
        for flip in (False, True):
            t = np.rot90(m, rot)
            if flip:
                t = t[:, ::-1]
            if t.shape != m.shape:
                continue
            outs.append(np.roll(t, (H // 3, W // 3), axis=(0, 1)))
    return outs


def _depth_hist(depth: np.ndarray) -> np.ndarray:
    d = np.digitize(depth, DEPTH_BINS)
    return np.bincount(d, minlength=len(DEPTH_BINS) + 1).astype(np.float64) / max(d.size, 1)


def build_depth_matched_holdout(mask: np.ndarray, seed: int) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Holdout copied from the image's own mask: transformed mask on observed pixels >1 px from it.

    For each of 8 transforms, connected components of `T(mask) & eligible` are added in a
    seeded random order up to the size cap; the transform whose holdout gap-depth histogram
    (depth under `mask | cal`) is closest in total variation to the real mask's wins.
    Returns `(None, info)` when no transform gives >= 40 px (caller logs the fallback).
    """
    m = np.asarray(mask, dtype=bool)
    obs = ~m
    eligible = obs & (distance_transform_edt(obs) > 1.0)
    p_tgt = _depth_hist(distance_transform_edt(m)[m])
    target_n = int(min(HOLDOUT_FRAC * int(obs.sum()), int(m.sum())))
    best: tuple[float, int, np.ndarray] | None = None
    for k, t in enumerate(_d4_transforms(m)):
        cand = t & eligible
        lab, n_comp = label(cand, structure=np.ones((3, 3), dtype=bool))
        if n_comp == 0:
            continue
        sizes = np.bincount(lab.ravel(), minlength=n_comp + 1)
        order = np.random.default_rng(seed + k).permutation(n_comp) + 1
        cum = np.cumsum(sizes[order])
        n_take = int(np.searchsorted(cum, target_n) + 1)
        keep = np.zeros(n_comp + 1, dtype=bool)
        keep[order[:n_take]] = True
        cal_k = keep[lab] & cand
        if int(cal_k.sum()) < MIN_HOLDOUT_PX:
            continue
        p_cal = _depth_hist(distance_transform_edt(m | cal_k)[cal_k])
        tv = 0.5 * float(np.sum(np.abs(p_cal - p_tgt)))
        if best is None or tv < best[0]:
            best = (tv, k, cal_k)
    if best is None:
        return None, {"dc_transform": -1, "dc_tv": float("nan"), "dc_px": 0}
    return best[2], {"dc_transform": best[1], "dc_tv": best[0], "dc_px": int(best[2].sum())}


def _crps_cal_objective(e: np.ndarray, sd: np.ndarray, obs_range_n: float) -> float:
    """Same objective as the shipped heads' (s, c0) grid: CRPS/range + 0.2 CalErr + 0.1 |Cov90 - 0.9|."""
    crps = float(np.mean(gaussian_crps(e, np.zeros_like(e), sd))) / max(obs_range_n, 1e-6)
    gaps, cov90 = [], 0.0
    for nom, zq in _CALIB_LEVELS:
        cov = float(np.mean(e <= zq * sd))
        gaps.append(abs(cov - nom))
        if nom == 0.90:
            cov90 = cov
    return crps + 0.20 * float(np.mean(gaps)) + 0.10 * abs(cov90 - 0.90)


def fit_depth_bin_scales(
    sd_cal: np.ndarray, abs_err: np.ndarray, cal: np.ndarray, comb: np.ndarray, obs_range_n: float
) -> dict[str, Any]:
    """Per-bin multiplier r_b (shallow <= 2 px, deep > 2 px) on the holdout, grid 0.5..2.0."""
    depth = distance_transform_edt(comb)[cal]
    e = abs_err[cal]
    sd = sd_cal[cal]
    out: dict[str, Any] = {}
    for name, sel in (("shallow", depth <= DEEP_PX), ("deep", depth > DEEP_PX)):
        n_b = int(sel.sum())
        out[f"n_{name}"] = n_b
        if n_b < MIN_BIN_PX:
            out[f"r_{name}"] = 1.0
            out[f"global_{name}"] = 1
            continue
        objs = [_crps_cal_objective(e[sel], r * sd[sel], obs_range_n) for r in R_GRID]
        out[f"r_{name}"] = float(R_GRID[int(np.argmin(objs))])
        out[f"global_{name}"] = 0
    return out


def apply_depth_bin_scales(std_full: np.ndarray, mask: np.ndarray, sc: dict[str, Any]) -> np.ndarray:
    depth = distance_transform_edt(mask)
    out = std_full.copy()
    out[mask & (depth <= DEEP_PX)] *= sc["r_shallow"]
    out[mask & (depth > DEEP_PX)] *= sc["r_deep"]
    return out


def tier1_depthcal_reconstruct(img: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    m = np.asarray(mask, dtype=bool)
    b = run_stage1_bundle(img, m)
    if b["mask_kind"] == "cutoff":
        return b["mu_s1"], b["sd_s1"], {"mask_kind": "cutoff", "dc_fallback": 0, "dc_applied": 0}
    if not b["use_cal"]:
        raise RuntimeError("tier1_depthcal: Tier 1 bundle has no holdout (use_cal=False)")
    x_n, kind = b["x_n"], b["mask_kind"]
    cal2, info = build_depth_matched_holdout(m, b["seed"])
    if cal2 is None:
        return b["mu_s1"], b["sd_s1"], {"mask_kind": kind, "dc_fallback": 1, "dc_applied": 0, **info}
    comb2 = m | cal2
    is_periodic = bool(b["is_periodic"])
    out2 = _run_physics_candidates(x_n, comb2, kind, use_lockin=is_periodic)
    w = np.asarray(b["weights"], dtype=np.float64)
    n_common = min(len(out2["cands"]), w.size)
    w2 = w[:n_common] / float(np.sum(w[:n_common]))
    mu2 = sum(wi * c for wi, c in zip(w2, out2["cands"][:n_common]))
    mu2[comb2] = np.clip(mu2[comb2], b["obs_lo"], b["obs_hi"])
    abs_err2 = np.abs(x_n - mu2)
    has_li = is_periodic and "lockin" in b["cand_names"][-1]
    w_li = float(w[-1]) if (has_li and n_common == w.size) else 0.0
    feats2 = _compute_unc_features(x_n, mu2, out2["cands"], out2["base_std"], (w_li ** 2) * out2["lat_var"], comb2, kind)
    keys, w_u, s_cal, c0 = _fit_unc_weights_and_scale(feats2, abs_err2, cal2, b["obs_range_n"], kind)
    u_full = sum(w_u[i] * b["feats_full"][k] for i, k in enumerate(keys))
    std_full = s_cal * np.maximum(u_full + c0 * (float(np.mean(u_full[m])) + 1e-12), 1e-12)
    u_cal = sum(w_u[i] * feats2[k] for i, k in enumerate(keys))
    sd_cal = s_cal * np.maximum(u_cal + c0 * (float(np.mean(u_cal[comb2])) + 1e-12), 1e-12)
    sc = fit_depth_bin_scales(sd_cal, abs_err2, cal2, comb2, b["obs_range_n"])
    std_full = apply_depth_bin_scales(std_full, m, sc)
    std_full[~m] = 0.0
    _, sd_raw = denormalize(b["mu_full_n"], std_full, b["center"], b["scale"])
    meta = {"mask_kind": kind, "dc_fallback": 0, "dc_applied": 1, "dc_members_cut": int(w.size - n_common), **info, **sc}
    return b["mu_s1"], sd_raw, meta


def gp_mlfit_depthcal_reconstruct(img: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    m = np.asarray(mask, dtype=bool)
    kind = classify_mask_geometry(m)
    if kind == "cutoff":
        mu_g, sd_g = gp_matern_2d_mlfit_reconstruct(img, m)
        return mu_g, sd_g, {"mask_kind": "cutoff", "dc_fallback": 0, "dc_applied": 0}
    obs = ~m
    x_n, center, scale = normalize_observed(img, m)
    seed = _deterministic_seed(m, x_n)
    cal2, info = build_depth_matched_holdout(m, seed)
    if cal2 is None:
        mu_g, sd_g = gp_matern_2d_mlfit_reconstruct(img, m)
        return mu_g, sd_g, {"mask_kind": kind, "dc_fallback": 1, "dc_applied": 0, **info}
    comb2 = m | cal2
    obs_lo, obs_hi = float(np.min(x_n[obs])), float(np.max(x_n[obs]))
    obs_range_n = max(obs_hi - obs_lo, 1e-6)
    mu_f, ana_f = gp_matern32_2d_norm(x_n, m, mask_kind=kind, obs_lo=obs_lo, obs_hi=obs_hi, fit_ml=True)
    mu_c, ana_c = gp_matern32_2d_norm(x_n, comb2, mask_kind=kind, obs_lo=obs_lo, obs_hi=obs_hi, fit_ml=True)
    mu_c[comb2] = np.clip(mu_c[comb2], obs_lo, obs_hi)
    abs_err2 = np.abs(x_n - mu_c)
    feats_c = compute_pure_nob_features(x_n, mu_c, comb2, kind, ana_own=ana_c)
    feats_f = compute_pure_nob_features(x_n, mu_f, m, kind, ana_own=ana_f)
    std_full = fit_and_predict_pure_nob_std(feats_c, feats_f, abs_err2, cal2, m, obs_range_n, kind, has_ana_own=True)
    sd_cal = fit_and_predict_pure_nob_std(feats_c, feats_c, abs_err2, cal2, comb2, obs_range_n, kind, has_ana_own=True)
    sc = fit_depth_bin_scales(sd_cal, abs_err2, cal2, comb2, obs_range_n)
    std_full = apply_depth_bin_scales(std_full, m, sc)
    std_full[obs] = 0.0
    mu_raw, sd_raw = denormalize(mu_f, std_full, center, scale)
    return mu_raw, sd_raw, {"mask_kind": kind, "dc_fallback": 0, "dc_applied": 1, **info, **sc}
