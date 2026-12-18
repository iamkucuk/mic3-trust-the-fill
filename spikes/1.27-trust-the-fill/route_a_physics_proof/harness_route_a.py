#!/usr/bin/env python3
"""
Route A offline physics and uncertainty proof harness for Challenge 1.27 (ZERO server calls).

Runs the frozen 396-case self-masked split (`../local_val.build_val_cases`, unchanged) twice:

  OLD harness   : the frozen pipeline exactly as committed. The mask kind is chosen by
                  `backbone.classify_mask_geometry` on the union (original gaps | synthetic
                  mask). Reproduces the committed equal-footing pass and its 80/396 cases that
                  fall back to the fixed, unfitted std (`use_cal == False`).
  FIXED harness : the same frozen code, but the mask kind seen by `stage1_bridge` is the
                  case's intended kind (the kind the synthetic mask was drawn from). No frozen
                  file is edited: only the name `classify_mask_geometry` inside the module
                  `stage1_bridge` is rebound in this process. A fallback on the fixed harness
                  stops the run (fail loud).

On the fixed harness every fill (Tier 1, biharmonic, Kalman-RTS p00=25) is given every head
variant through the UNCHANGED head code (`equal_uq.head_std_n` -> `method._fit_unc_weights_and_scale`).
Head variants only change the feature list and priors that `method._fit_unc_weights_and_scale`
reads from module globals at call time; the fitting code itself is the frozen code.

Writes raw per-sample CSV logs (full `repr` floats) to `logs/` and `logs/run_meta.json`.
Every headline number is recomputed from these CSVs by the stdlib-only `replay_route_a.py`.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import gzip
import io
import json
import math
import os
import platform
import socket
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

# ---------------------------------------------------------------------------
# Network guard: this harness must not reach the scoring server. Any socket connect or any
# import of the server client raises immediately.
# ---------------------------------------------------------------------------
sys.modules["gradio_client"] = None  # type: ignore[assignment]  # import -> ImportError


def _no_network(*_a: Any, **_k: Any) -> None:
    raise RuntimeError("Network access attempted inside the Route A harness (forbidden).")


socket.socket.connect = _no_network  # type: ignore[method-assign]
socket.socket.connect_ex = _no_network  # type: ignore[method-assign]
socket.create_connection = _no_network  # type: ignore[assignment]

import numpy as np  # noqa: E402
from scipy.ndimage import distance_transform_edt, gaussian_filter, laplace  # noqa: E402
from scipy.optimize import nnls  # noqa: E402

HERE = Path(__file__).resolve().parent
SPIKE_DIR = HERE.parent
for _p in (str(SPIKE_DIR), str(SPIKE_DIR / "drunet_fwsp"), str(SPIKE_DIR / "fairness_equal_uq")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from local_val import DATASETS, MASK_KINDS, build_val_cases  # noqa: E402
from metrics import METRICS, score_image  # noqa: E402

LOGS = HERE / "logs"
COMMITTED_PER_CASE = SPIKE_DIR / "fairness_equal_uq" / "logs" / "offline_396_equal_uq_per_case.csv.gz"

FILLS = ("t1", "bh", "kf")  # Tier 1 trust_the_fill, biharmonic, Kalman-RTS fixed (p00=25)
EQ_NAME = {"bh": "biharmonic_spatial_uq", "kf": "kalman_rts_fixed_spatial_uq"}
HEADS = ("cur", "noB", "noSqrtMu", "gateSqrtMu", "nlfForSqrtMu", "v4", "v4noB")
V4_NEW = ("dirn", "drm", "lapmu", "nlf")

NONCUT_KEYS = ("ana", "epist", "d_bih_spde", "g1_s2_T", "sqrt_V", "sqrt_T", "sqrt_mu", "hp_s6")
NONCUT_PRIOR = (0.22, 0.22, 0.12, 0.18, 0.14, 0.04, 0.04, 0.04)
CUT_KEYS = ("sat_Ly", "ana", "near_rough", "epist", "sqrt_mu")
CUT_PRIOR = (0.45, 0.25, 0.15, 0.10, 0.05)
BORROWED = ("epist", "d_bih_spde", "sqrt_mu")  # features built from Tier 1's candidate fills / mean


def head_spec(head: str, cutoff: bool, is_periodic: bool) -> tuple[tuple[str, ...], tuple[float, ...]]:
    """Feature keys and (un-renormalized) priors for one head variant (PREREG.md section 3)."""
    keys = list(CUT_KEYS if cutoff else NONCUT_KEYS)
    prior = list(CUT_PRIOR if cutoff else NONCUT_PRIOR)

    def drop(names: tuple[str, ...]) -> None:
        for n in names:
            if n in keys:
                i = keys.index(n)
                del keys[i]
                del prior[i]

    if head == "cur":
        pass
    elif head == "noB":
        drop(BORROWED)
    elif head == "noSqrtMu":
        drop(("sqrt_mu",))
    elif head == "gateSqrtMu":
        if not is_periodic:
            drop(("sqrt_mu",))
    elif head == "nlfForSqrtMu":
        keys[keys.index("sqrt_mu")] = "nlf_sqmu"
    elif head in ("v4", "v4noB"):
        keys += list(V4_NEW)
        prior += [0.05] * len(V4_NEW)
        if head == "v4noB":
            drop(BORROWED)
    else:
        raise ValueError(head)
    return tuple(keys), tuple(prior)


@contextlib.contextmanager
def patched_head(keys: tuple[str, ...], prior: tuple[float, ...], cutoff: bool):
    """Rebind the head's feature list/prior globals of the frozen `method` module for one call."""
    import method as _method

    name_k, name_p = ("_CUTOFF_FEAT_KEYS", "_CUTOFF_PRIOR") if cutoff else ("_NONCUT_FEAT_KEYS", "_NONCUT_PRIOR")
    old_k, old_p = getattr(_method, name_k), getattr(_method, name_p)
    setattr(_method, name_k, keys)
    setattr(_method, name_p, np.array(prior, dtype=np.float64))
    try:
        yield
    finally:
        setattr(_method, name_k, old_k)
        setattr(_method, name_p, old_p)


# ---------------------------------------------------------------------------
# Head V4 physics features (formulas from the 1.27 rethink blueprint, section 3.4)
# ---------------------------------------------------------------------------

def _axis_noise(x: np.ndarray, obs: np.ndarray) -> tuple[float, float]:
    """Robust 2nd-difference noise std along rows (fast axis) and down columns (slow axis)."""
    out = []
    for ax in (1, 0):
        a = x if ax == 1 else x.T
        o = obs if ax == 1 else obs.T
        m3 = o[:, 2:] & o[:, 1:-1] & o[:, :-2]
        if int(m3.sum()) >= 30:
            d = (a[:, 2:] - 2.0 * a[:, 1:-1] + a[:, :-2])[m3]
            out.append(1.4826 * float(np.median(np.abs(d))) / math.sqrt(6.0))
        else:
            out.append(None)
    s_fast, s_slow = out
    if s_fast is None and s_slow is None:
        raise RuntimeError("No observed triples on either axis")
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
            bx[:, k:W - k] |= obs[:, : W - 2 * k] & obs[:, 2 * k:]
        if H > 2 * k:
            by[k:H - k, :] |= obs[: H - 2 * k, :] & obs[2 * k:, :]
    return bx, by


def _sel(ax: np.ndarray, ay: np.ndarray, bx: np.ndarray, by: np.ndarray) -> np.ndarray:
    return np.where(
        bx & by, np.minimum(ax, ay), np.where(by, ay, np.where(bx, ax, np.maximum(ax, ay)))
    )


def fit_nlf(x: np.ndarray, obs: np.ndarray) -> dict[str, float]:
    """Noise-level function v(t) = a + b t + c t^2 (a, b, c >= 0) from observed horizontal triples.

    t = local 3-pixel mean minus the observed minimum; 12 equal-count bins; v_i = (1.4826 median|n|)^2
    with n = (x[c-1] - 2 x[c] + x[c+1]) / sqrt(6). Returns the coefficients, the triple count and
    the variance ratio of the brightest to the darkest bin.
    """
    xmin = float(np.min(x[obs]))
    m3 = obs[:, 2:] & obs[:, 1:-1] & obs[:, :-2]
    n_tr = int(m3.sum())
    if n_tr < 3000:
        return {"a": 1.0, "b": 0.0, "c": 0.0, "xmin": xmin, "n_triples": n_tr, "const": 1, "bright_dark": 1.0}
    n = ((x[:, :-2] - 2.0 * x[:, 1:-1] + x[:, 2:]) / math.sqrt(6.0))[m3]
    t = ((x[:, :-2] + x[:, 1:-1] + x[:, 2:]) / 3.0)[m3] - xmin
    order = np.argsort(t, kind="stable")
    tb, vb = [], []
    for idx in np.array_split(order, 12):
        tb.append(float(np.mean(t[idx])))
        vb.append((1.4826 * float(np.median(np.abs(n[idx])))) ** 2)
    tb_a = np.array(tb)
    A = np.column_stack([np.ones_like(tb_a), tb_a, tb_a * tb_a])
    coef, _ = nnls(A, np.array(vb))
    a, b, c = (float(v) for v in coef)
    const = int(b == 0.0 and c == 0.0)
    if a + b + c <= 0.0:
        a, b, c, const = 1.0, 0.0, 0.0, 1
    return {"a": a, "b": b, "c": c, "xmin": xmin, "n_triples": n_tr, "const": const,
            "bright_dark": float(vb[-1] / max(vb[0], 1e-300))}


def nlf_sigma(p: dict[str, float], vals: np.ndarray) -> np.ndarray:
    t = np.maximum(vals - p["xmin"], 0.0)
    return np.sqrt(np.maximum(p["a"] + p["b"] * t + p["c"] * t * t, 1e-12))


def v4_features(x_n: np.ndarray, mask: np.ndarray, mu: np.ndarray, sat_Ly: np.ndarray | None) -> dict[str, np.ndarray]:
    """dirn, drm, lapmu, nlf (and nlf_sqmu, the drop-in replacement for sqrt_mu) for one mask/fill."""
    from method import _norm_conv

    m = np.asarray(mask, dtype=bool)
    obs = ~m
    H, W = x_n.shape
    s_fast, s_slow = _axis_noise(x_n, obs)
    bx, by = _bridge_flags(obs)
    dirn = _sel(np.full((H, W), s_fast), np.full((H, W), s_slow), bx, by)

    vx = np.zeros((H, W))
    wx = np.zeros((H, W))
    px = obs[:, 1:] & obs[:, :-1]
    vx[:, :-1] = np.where(px, np.abs(x_n[:, 1:] - x_n[:, :-1]), 0.0)
    wx[:, :-1] = px
    vy = np.zeros((H, W))
    wy = np.zeros((H, W))
    py = obs[1:, :] & obs[:-1, :]
    vy[:-1, :] = np.where(py, np.abs(x_n[1:, :] - x_n[:-1, :]), 0.0)
    wy[:-1, :] = py
    R_x = _norm_conv(vx, wx, sigma=4.0, min_conf=0.05)
    R_y = _norm_conv(vy, wy, sigma=4.0, min_conf=0.05)
    d = distance_transform_edt(m)
    drm = _sel(R_x, R_y, bx, by) * np.sqrt(np.maximum(d, 0.5))

    lapmu = gaussian_filter(np.abs(laplace(np.asarray(mu, dtype=np.float64))), sigma=1.0)

    p = fit_nlf(x_n, obs)
    nlf = nlf_sigma(p, np.asarray(mu, dtype=np.float64))
    feats = {"dirn": dirn, "drm": drm, "lapmu": lapmu, "nlf": nlf}
    feats["nlf_sqmu"] = nlf * sat_Ly if sat_Ly is not None else nlf
    return feats


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------

def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.size < 3 or float(np.std(a)) <= 0.0 or float(np.std(b)) <= 0.0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


_G0_CACHE: dict[float, float] = {}


def _center_weight(sigma: float) -> float:
    if sigma not in _G0_CACHE:
        delta = np.zeros((41, 41))
        delta[20, 20] = 1.0
        _G0_CACHE[sigma] = float(gaussian_filter(delta, sigma=sigma)[20, 20])
    return _G0_CACHE[sigma]


def _excess_kurtosis(z: np.ndarray) -> float:
    z = np.asarray(z, dtype=np.float64)
    if z.size < 4:
        return 0.0
    m = float(np.mean(z))
    d = z - m
    v = float(np.mean(d * d))
    if v <= 1e-30:
        return 0.0
    return float(np.mean(d ** 4) / (v * v) - 3.0)


def _line_offset_noise(x: np.ndarray, obs: np.ndarray, axis: int) -> float:
    """Robust 2nd-difference estimate of line-to-line background offset noise (axis=0 rows, 1 cols).

    For each adjacent pair of lines with >= 20 shared observed pixels, takes the median of pixelwise
    adjacent-line differences d_i = median(line_{i+1} - line_i). Then over consecutive valid pairs
    (i, i+1), computes 1.4826 * median(|d_{i+1} - d_i|) / sqrt(6), which cancels linear drift.
    Returns NaN if fewer than 10 consecutive valid pairs exist (e.g. dense scan_lines).
    """
    a = x if axis == 0 else x.T
    o = obs if axis == 0 else obs.T
    N = a.shape[0]
    diffs: dict[int, float] = {}
    for i in range(N - 1):
        both = o[i] & o[i + 1]
        if int(both.sum()) >= 20:
            diffs[i] = float(np.median(a[i + 1, both] - a[i, both]))
    d2 = [diffs[i + 1] - diffs[i] for i in diffs if (i + 1) in diffs]
    if len(d2) < 10:
        return float("nan")
    return 1.4826 * float(np.median(np.abs(d2))) / math.sqrt(6.0)


def _bright_dark_8bin_ratio(x: np.ndarray, obs: np.ndarray) -> float:
    """Noise variance in the brightest eighth of observed horizontal triples divided by the darkest."""
    m3 = obs[:, 2:] & obs[:, 1:-1] & obs[:, :-2]
    if int(m3.sum()) < 400:
        return float("nan")
    n = ((x[:, :-2] - 2.0 * x[:, 1:-1] + x[:, 2:]) / math.sqrt(6.0))[m3]
    t = ((x[:, :-2] + x[:, 1:-1] + x[:, 2:]) / 3.0)[m3]
    order = np.argsort(t, kind="stable")
    bins = np.array_split(order, 8)
    v0 = (1.4826 * float(np.median(np.abs(n[bins[0]])))) ** 2
    v7 = (1.4826 * float(np.median(np.abs(n[bins[-1]])))) ** 2
    return float(v7 / max(v0, 1e-300))


def probe_raw_122(data_dir: str) -> list[list[Any]]:
    """Observed-pixel-only physics and routing probe across all 122 real masked inputs (0 ground truth)."""
    import scoring_client as ch
    from backbone import classify_mask_geometry, detect_bragg_periodicity, normalize_observed
    from method import _build_mask_matched_holdout, _deterministic_seed

    rows: list[list[Any]] = []
    for ds in DATASETS:
        data, manifest = ch.load_data(ds, data_dir=data_dir)
        for sid in sorted(data.keys()):
            img = np.asarray(data[sid]["masked"], dtype=np.float64)
            m = np.asarray(data[sid]["mask"], dtype=bool)
            obs = ~m
            x_n, _center, scale = normalize_observed(img, m)
            kind = classify_mask_geometry(m)
            bragg = detect_bragg_periodicity(img, m)
            seed = _deterministic_seed(m, x_n)
            cal = _build_mask_matched_holdout(m, kind, seed)
            cal_px = int(cal.sum())
            use_cal = int(cal_px >= 40)
            s_fast, s_slow = _axis_noise(x_n, obs)
            row_j = _line_offset_noise(x_n, obs, axis=0)
            col_j = _line_offset_noise(x_n, obs, axis=1)
            bd8 = _bright_dark_8bin_ratio(x_n, obs)
            nlf_p = fit_nlf(x_n, obs)
            rows.append([
                ds,
                sid,
                manifest[sid]["mask_kind"],
                kind,
                use_cal,
                cal_px,
                int(bool(bragg["is_periodic"])),
                _r(float(bragg["p2"])),
                _r(float(scale)),
                _r(s_fast),
                _r(s_slow),
                _r(row_j),
                _r(col_j),
                _r(bd8),
                _r(nlf_p["a"]),
                _r(nlf_p["b"]),
                _r(nlf_p["c"]),
                int(nlf_p["const"]),
                _r(nlf_p["bright_dark"]),
            ])
    return rows


def oracle_loo_ur(abs_err_full: np.ndarray, em: np.ndarray, sigma: float = 2.0) -> float:
    """Truth-based upper reference: leave-one-out Gaussian (sigma px) smoothing of |error| over
    the evaluated pixels, correlated with |error|. No data-only method is guaranteed to reach it."""
    w = em.astype(np.float64)
    e = np.where(em, abs_err_full, 0.0)
    g0 = _center_weight(sigma)
    num = gaussian_filter(e, sigma=sigma, mode="constant") - g0 * e
    den = gaussian_filter(w, sigma=sigma, mode="constant") - g0 * w
    glob = float(np.mean(e[em]))
    sm = np.where(den > 1e-6, num / np.maximum(den, 1e-12), glob)
    return _corr(sm[em], e[em])


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

def _max_abs(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return float("inf")
    return float(np.max(np.abs(a - b))) if a.size else 0.0


def _eq_outputs(bundle: dict[str, Any], m: np.ndarray) -> dict[str, dict[str, np.ndarray]]:
    """Baseline fills on the full mask and on the holdout union, exactly as `equal_uq` builds them."""
    from equal_uq import FILLS as EQ_FILLS

    out = {}
    for f in ("bh", "kf"):
        fill = EQ_FILLS[EQ_NAME[f]]
        mu_full_n = fill(bundle["x_n"], m)
        mu_cal_n = fill(bundle["x_n"], bundle["comb"]) if bundle["use_cal"] else mu_full_n
        out[f] = {"mu_full_n": mu_full_n, "mu_cal_n": mu_cal_n}
    return out


def run_old(case: dict[str, Any]) -> dict[str, Any]:
    """Frozen pipeline, classifier-chosen mask kind (the committed equal-footing pass)."""
    import stage1_bridge
    from backbone import classify_mask_geometry
    from equal_uq import equal_uq_from_bundle

    stage1_bridge.classify_mask_geometry = classify_mask_geometry  # frozen binding
    m = case["comb_mask"]
    b = stage1_bridge.run_stage1_bundle(case["masked_in"], m)
    outs = {"trust_the_fill": (b["mu_s1"], b["sd_s1"])}
    for f in ("bh", "kf"):
        mu, sd, _ = equal_uq_from_bundle(b, m, EQ_NAME[f])
        outs[EQ_NAME[f]] = (mu, sd)
    scores = {k: score_image(case["true_img"], mu, sd, case["eval_mask"], data_range=case["data_range"])
              for k, (mu, sd) in outs.items()}
    return {
        "classifier_kind": b["mask_kind"],
        "use_cal": int(bool(b["use_cal"])),
        "cal_px": int(b["cal"].sum()),
        "scores": scores,
    }


def run_fixed(case: dict[str, Any]) -> dict[str, Any]:
    import stage1_bridge
    from backbone import classify_mask_geometry, denormalize
    from equal_uq import equal_uq_from_bundle, head_std_n, tier1_invariance_maxdiff

    m = case["comb_mask"]
    em = case["eval_mask"]
    forced = case["mask_kind"]
    stage1_bridge.classify_mask_geometry = lambda _mask: forced  # the harness fix
    try:
        b = stage1_bridge.run_stage1_bundle(case["masked_in"], m)
    finally:
        stage1_bridge.classify_mask_geometry = classify_mask_geometry
    if b["mask_kind"] != forced:
        raise RuntimeError(f"{case['id']}: forced kind not applied")
    if not b["use_cal"]:
        raise RuntimeError(f"{case['id']}: FIXED harness fell back to the unfitted std (use_cal False)")

    cutoff = forced == "cutoff"
    x_n = b["x_n"]
    center, scale = b["center"], b["scale"]
    eq = _eq_outputs(b, m)
    fills = {
        "t1": {"mu_full_n": b["mu_full_n"], "mu_cal_n": b["mu_cal_n"]},
        "bh": eq["bh"],
        "kf": eq["kf"],
    }

    checks: dict[str, float] = {"t1_head_invariance": tier1_invariance_maxdiff(b, m)}
    scores: dict[tuple[str, str], dict[str, float]] = {}
    mus: dict[str, np.ndarray] = {}
    sds_cur: dict[str, np.ndarray] = {}
    t1_weights: list[tuple[str, float, float]] = []
    sqrt_mu_share_t1 = 0.0
    t1_feats_full: dict[str, np.ndarray] = {}
    sat_cal = b["feats_cal"]["sat_Ly"] if cutoff else None
    sat_full = b["feats_full"]["sat_Ly"] if cutoff else None
    for f in FILLS:
        mu_cal_cl = np.array(fills[f]["mu_cal_n"], dtype=np.float64, copy=True)
        comb = b["comb"]
        mu_cal_cl[comb] = np.clip(mu_cal_cl[comb], b["obs_lo"], b["obs_hi"])
        fc = dict(b["feats_cal"])
        ff = dict(b["feats_full"])
        fc.update(v4_features(x_n, comb, mu_cal_cl, sat_cal))
        ff.update(v4_features(x_n, m, fills[f]["mu_full_n"], sat_full))
        if f == "t1":
            t1_feats_full = ff
        bundle_aug = dict(b)
        bundle_aug["feats_cal"] = fc
        bundle_aug["feats_full"] = ff
        for h in HEADS:
            keys, prior = head_spec(h, cutoff, bool(b["is_periodic"]))
            with patched_head(keys, prior, cutoff):
                std_n, meta = head_std_n(bundle_aug, fills[f]["mu_cal_n"], m)
            mu, sd = denormalize(fills[f]["mu_full_n"], std_n, center, scale)
            if f == "t1":
                mu = b["mu_s1"]  # identical mean; Tier 1's own clipped/observed-restored output
            if h == "cur":
                mus[f] = mu
                sds_cur[f] = sd
                if f == "t1":
                    checks["t1_cur_vs_frozen_sd"] = _max_abs(sd, b["sd_s1"])
                    w_map = meta["w_u"]
                    u_em = np.zeros(int(em.sum()), dtype=np.float64)
                    for kn, wv in w_map.items():
                        u_em += wv * ff[kn][em]
                    u_mean_em = max(float(np.mean(u_em)), 1e-300)
                    for kn, wv in w_map.items():
                        sh = float(np.mean(wv * ff[kn][em])) / u_mean_em
                        t1_weights.append((kn, float(wv), sh))
                        if kn == "sqrt_mu":
                            sqrt_mu_share_t1 = sh
                else:
                    mu_ref, sd_ref, _ = equal_uq_from_bundle(b, m, EQ_NAME[f])
                    checks[f"{f}_cur_vs_equal_uq"] = max(_max_abs(mu, mu_ref), _max_abs(sd, sd_ref))
            if not (np.isfinite(mu).all() and np.isfinite(sd).all() and (sd >= 0).all()):
                raise RuntimeError(f"{case['id']}: non-finite or negative output ({f}/{h})")
            scores[(f, h)] = score_image(case["true_img"], mu, sd, em, data_range=case["data_range"])

    # --- diagnostics on the evaluated (hidden-truth) pixels, normalized units -------------
    y_raw = np.asarray(case["true_img"], dtype=np.float64)
    y_n = (y_raw - center) / scale
    err = {f: np.abs(y_n - (np.asarray(mus[f], dtype=np.float64) - center) / scale) for f in FILLS}
    d_bh = np.abs(mus["bh"].astype(np.float64) - mus["t1"].astype(np.float64))
    d_kf = np.abs(mus["kf"].astype(np.float64) - mus["t1"].astype(np.float64))
    obs = ~m
    nlf_p = fit_nlf(x_n, obs)
    sig_true = nlf_sigma(nlf_p, y_n[em])
    s_fast, s_slow = _axis_noise(x_n, obs)
    sd_t1_em = np.asarray(sds_cur["t1"], dtype=np.float64)[em]
    sd_bh_em = np.asarray(sds_cur["bh"], dtype=np.float64)[em]
    sd_kf_em = np.asarray(sds_cur["kf"], dtype=np.float64)[em]
    z_t1 = (y_raw[em] - np.asarray(mus["t1"], dtype=np.float64)[em]) / np.maximum(sd_t1_em, 1e-30)
    z_kf = (y_raw[em] - np.asarray(mus["kf"], dtype=np.float64)[em]) / np.maximum(sd_kf_em, 1e-30)
    diag = {
        "corr_dbetter_bh": _corr(d_bh[em], err["bh"][em]),
        "corr_dbetter_kf": _corr(d_kf[em], err["kf"][em]),
        "oracle_loo_t1": oracle_loo_ur(err["t1"], em),
        "oracle_loo_bh": oracle_loo_ur(err["bh"], em),
        "oracle_loo_kf": oracle_loo_ur(err["kf"], em),
        "mse_t1_n": float(np.mean(err["t1"][em] ** 2)),
        "s_fast_n": s_fast,
        "s_slow_n": s_slow,
        "nlf_a": nlf_p["a"],
        "nlf_b": nlf_p["b"],
        "nlf_c": nlf_p["c"],
        "nlf_const": nlf_p["const"],
        "nlf_n_triples": nlf_p["n_triples"],
        "nlf_bright_dark": nlf_p["bright_dark"],
        "nlf_cv_true": float(np.std(sig_true) / max(float(np.mean(sig_true)), 1e-300)),
        "nlf_var_true_n": float(np.mean(sig_true ** 2)),
        "ur_nlf_true_t1": _corr(sig_true, err["t1"][em]),
        "corr_sqrt_mu_t1": _corr(t1_feats_full["sqrt_mu"][em], err["t1"][em]),
        "corr_nlf_t1": _corr(t1_feats_full["nlf_sqmu"][em], err["t1"][em]),
        "sqrt_mu_share_t1": sqrt_mu_share_t1,
        "std_cv_t1_cur": float(np.std(sd_t1_em) / max(float(np.mean(sd_t1_em)), 1e-300)),
        "std_cv_bh_cur": float(np.std(sd_bh_em) / max(float(np.mean(sd_bh_em)), 1e-300)),
        "std_cv_kf_cur": float(np.std(sd_kf_em) / max(float(np.mean(sd_kf_em)), 1e-300)),
        "kurt_z_t1_cur": _excess_kurtosis(z_t1),
        "kurt_z_kf_cur": _excess_kurtosis(z_kf),
    }
    return {
        "is_periodic": int(bool(b["is_periodic"])),
        "cal_px": int(b["cal"].sum()),
        "n_eval": int(em.sum()),
        "checks": checks,
        "scores": scores,
        "diag": diag,
        "t1_weights": t1_weights,
    }


def worker(case: dict[str, Any]) -> dict[str, Any]:
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    t0 = time.perf_counter()
    old = run_old(case)
    fixed = run_fixed(case)
    return {
        "id": case["id"],
        "dataset": case["dataset"],
        "mask_kind": case["mask_kind"],
        "old": old,
        "fixed": fixed,
        "seconds": time.perf_counter() - t0,
    }


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def _r(v: float) -> str:
    return repr(float(v))


def write_csv(path: Path, header: list[str], rows: list[list[Any]]) -> None:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(header)
    w.writerows(rows)
    path.write_text(buf.getvalue(), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="Route A 396-case offline proof harness (0 server calls).")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--limit-per-kind", type=int, default=None, help="Smoke test only: first N cases per (dataset, kind).")
    ap.add_argument("--out-dir", default=str(LOGS))
    ap.add_argument("--code-sha", default="unknown", help="Git commit the code was exported from.")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    cases = []
    for ds in DATASETS:
        ds_cases = build_val_cases(ds, data_dir=args.data_dir)
        if args.limit_per_kind:
            seen: dict[str, int] = {}
            keep = []
            for c in ds_cases:
                seen[c["mask_kind"]] = seen.get(c["mask_kind"], 0) + 1
                if seen[c["mask_kind"]] <= args.limit_per_kind:
                    keep.append(c)
            ds_cases = keep
        cases.extend({k: c[k] for k in ("id", "dataset", "mask_kind", "true_img", "masked_in", "comb_mask",
                                        "eval_mask", "data_range")} for c in ds_cases)
    if args.limit_per_kind is None and len(cases) != 396:
        raise RuntimeError(f"Expected 396 cases, built {len(cases)}")

    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows = list(ex.map(worker, cases, chunksize=1))
    wall = time.perf_counter() - t0
    rows.sort(key=lambda r: (r["dataset"], r["id"]))

    write_csv(out / "cases.csv",
              ["id", "dataset", "mask_kind", "old_classifier_kind", "old_use_cal", "old_cal_px",
               "fixed_use_cal", "fixed_cal_px", "is_periodic", "n_eval", "seconds"],
              [[r["id"], r["dataset"], r["mask_kind"], r["old"]["classifier_kind"], r["old"]["use_cal"],
                r["old"]["cal_px"], 1, r["fixed"]["cal_px"], r["fixed"]["is_periodic"], r["fixed"]["n_eval"],
                f"{r['seconds']:.2f}"] for r in rows])
    write_csv(out / "scores_old.csv", ["id", "method", *METRICS],
              [[r["id"], meth, *[_r(sc[k]) for k in METRICS]]
               for r in rows for meth, sc in sorted(r["old"]["scores"].items())])
    write_csv(out / "scores_fixed.csv", ["id", "fill", "head", *METRICS],
              [[r["id"], f, h, *[_r(r["fixed"]["scores"][(f, h)][k]) for k in METRICS]]
               for r in rows for f in FILLS for h in HEADS])
    diag_keys = list(rows[0]["fixed"]["diag"].keys())
    write_csv(out / "diag_fixed.csv", ["id", *diag_keys],
              [[r["id"], *[_r(r["fixed"]["diag"][k]) for k in diag_keys]] for r in rows])
    check_keys = list(rows[0]["fixed"]["checks"].keys())
    write_csv(out / "checks_fixed.csv", ["id", *check_keys],
              [[r["id"], *[_r(r["fixed"]["checks"][k]) for k in check_keys]] for r in rows])
    write_csv(out / "weights_t1_cur.csv",
              ["id", "dataset", "mask_kind", "feature", "weight", "share_of_u"],
              [[r["id"], r["dataset"], r["mask_kind"], feat, _r(wt), _r(sh)]
               for r in rows for feat, wt, sh in r["fixed"]["t1_weights"]])

    n_raw_122 = 0
    if args.limit_per_kind is None:
        raw_rows = probe_raw_122(args.data_dir)
        n_raw_122 = len(raw_rows)
        if n_raw_122 != 122:
            raise RuntimeError(f"Expected 122 raw masked images, probed {n_raw_122}")
        write_csv(out / "raw_122_physics.csv",
                  ["dataset", "id", "manifest_mask_kind", "classifier_kind", "use_cal", "cal_px",
                   "is_periodic", "bragg_p2", "obs_std_raw", "s_fast_n", "s_slow_n",
                   "row_jump_n", "col_jump_n", "bright_dark_8bin_var_ratio",
                   "nlf_a", "nlf_b", "nlf_c", "nlf_const", "nlf_bright_dark"],
                  raw_rows)

    import numpy, scipy, skimage  # noqa: E401
    meta = {
        "schema": "route_a_127_v1",
        "code_commit": args.code_sha,
        "n_cases": len(rows),
        "n_raw_122": n_raw_122,
        "limit_per_kind": args.limit_per_kind,
        "server_calls": 0,
        "network_guard": "socket.connect/connect_ex/create_connection raise; gradio_client import blocked",
        "workers": args.workers,
        "threads_per_worker": 1,
        "wall_seconds": round(wall, 1),
        "host": "Linux workstation" if platform.system() == "Linux" else platform.system(),
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "skimage": skimage.__version__,
        "data_dir": "data/raw/1.27 (5 masked .npz + manifests)",
    }
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    worst = {k: max(r["fixed"]["checks"][k] for r in rows) for k in check_keys}
    print(json.dumps({"wall_seconds": meta["wall_seconds"], "n_cases": len(rows),
                      "old_fallbacks": sum(1 - r["old"]["use_cal"] for r in rows),
                      "fixed_fallbacks": 0, "worst_checks": worst}, indent=1))
    if any(v != 0.0 for v in worst.values()):
        raise SystemExit("INTEGRITY FAILED: a fixed-harness invariance check is not exactly 0.0 (see checks_fixed.csv)")


if __name__ == "__main__":
    main()
