#!/usr/bin/env python3
"""Analyse the better-method offline run against the bars frozen in `PREREG.md` (stdlib + numpy).

Reads only the raw per-case log `logs/offline_396_better_per_case.csv.gz`. Macro = mean over the
30 dataset x mask-kind cells of the per-cell case mean (as in `run_offline_v4.py`). Intervals:
paired clustered bootstrap over source images, resampled within 10 strata (dataset x source type:
clean canvas vs cutoff source), 10,000 draws, seed 20261217, 2.5/97.5 percentiles.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
METRICS = ["psnr", "ssim", "nrmse", "nmae", "pearson", "crps", "calib_error", "coverage_90", "unc_err_corr"]
N_BOOT = 10_000
SEED = 20261217
OLD_LOG = HERE.parent / "v4_blocker_fixes" / "logs" / "offline_396_v4_per_case.csv.gz"
OLD_NAME = {  # arm in this run -> method name in the v4.2 offline log
    "trust_the_fill_v4": "trust_the_fill_v4", "pnp_drunet_v4": "pnp_drunet_v4",
    "gp_matern_2d_mlfit": "gp_matern_2d_mlfit", "kalman_noB_uq": "kalman_noB_uq",
    "biharmonic_pnp_drunet_eqcut": "biharmonic_pnp_drunet_eqcut",
}


def load(path: Path) -> dict[str, dict[str, dict]]:
    by_arm: dict[str, dict[str, dict]] = defaultdict(dict)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            by_arm[r["arm"]][r["case_id"]] = r
    return by_arm


class Boot:
    def __init__(self, ref: dict[str, dict]):
        self.case_ids = sorted(ref)
        rows = [ref[c] for c in self.case_ids]
        self.cells = sorted({(r["dataset"], r["mask_kind"]) for r in rows})
        if len(self.cells) != 30:
            raise RuntimeError(f"Expected 30 cells, got {len(self.cells)}")
        cell_idx = np.array([self.cells.index((r["dataset"], r["mask_kind"])) for r in rows])
        self.G = np.zeros((len(rows), 30))
        self.G[np.arange(len(rows)), cell_idx] = 1.0
        cutoff_src = {r["source_id"] for r in rows if r["case_id"].endswith("__cutoff_sub")}
        sources = sorted({r["source_id"] for r in rows})
        src_of_case = np.array([sources.index(r["source_id"]) for r in rows])
        strata: dict[tuple[str, bool], list[int]] = defaultdict(list)
        ds_of_src = {r["source_id"]: r["dataset"] for r in rows}
        for i, s in enumerate(sources):
            strata[(ds_of_src[s], s in cutoff_src)].append(i)
        rng = np.random.default_rng(SEED)
        counts = np.zeros((N_BOOT, len(sources)))
        for key in sorted(strata):
            members = np.array(strata[key])
            draws = rng.integers(0, members.size, size=(N_BOOT, members.size))
            for j in range(members.size):
                np.add.at(counts, (np.arange(N_BOOT), members[draws[:, j]]), 1.0)
        self.W = counts[:, src_of_case]  # (N_BOOT, n_cases) case weights
        self.den = self.W @ self.G
        if (self.den <= 0).any():
            raise RuntimeError("A bootstrap draw left a cell empty")
        self.n_sources = len(sources)
        self.n_strata = len(strata)

    def vec(self, arm_rows: dict[str, dict], metric: str) -> np.ndarray:
        if sorted(arm_rows) != self.case_ids:
            raise RuntimeError("Arm does not cover the same cases")
        v = np.array([float(arm_rows[c][metric]) for c in self.case_ids])
        if not np.isfinite(v).all():
            raise RuntimeError(f"Non-finite {metric}")
        return v

    def cell_means(self, v: np.ndarray) -> np.ndarray:
        return (v @ self.G) / self.G.sum(axis=0)

    def macro(self, v: np.ndarray) -> float:
        return float(np.mean(self.cell_means(v)))

    def diff(self, va: np.ndarray, vb: np.ndarray) -> tuple[float, float, float]:
        d = va - vb
        boot = np.mean(((self.W * d) @ self.G) / self.den, axis=1)
        return self.macro(d), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))


def kind_mean(arm_rows: dict[str, dict], col: str, kind: str | None = None, dataset: str | None = None) -> tuple[float, int]:
    vals = [float(r[col]) for r in arm_rows.values()
            if (kind is None or r["mask_kind"] == kind) and (dataset is None or r["dataset"] == dataset)
            and r[col] not in ("", "nan") and not math.isnan(float(r[col]))]
    return (float(np.mean(vals)) if vals else float("nan")), len(vals)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=str(HERE / "logs" / "offline_396_better_per_case.csv.gz"))
    ap.add_argument("--json-out", default=str(HERE / "logs" / "analysis.json"))
    args = ap.parse_args()
    A = load(Path(args.log))
    bt = Boot(A["trust_the_fill_v4"])
    out: dict = {"n_sources": bt.n_sources, "n_strata": bt.n_strata, "n_boot": N_BOOT, "seed": SEED}
    print(f"cases={len(bt.case_ids)} sources={bt.n_sources} strata={bt.n_strata} draws={N_BOOT} seed={SEED}")

    # 1. Macro table, all 9 metrics, every arm
    out["macro"] = {}
    print("\n== Macro (mean of 30 cell means) ==")
    print("arm".ljust(28) + "".join(k[:8].rjust(10) for k in METRICS) + "   sec/case")
    for arm in A:
        mac = {k: bt.macro(bt.vec(A[arm], k)) for k in METRICS}
        sec = float(np.mean([float(r["seconds"]) for r in A[arm].values()]))
        out["macro"][arm] = {**mac, "seconds_mean": sec}
        print(arm.ljust(28) + "".join(f"{mac[k]:10.5f}" for k in METRICS) + f"   {sec:8.2f}")

    # 2. Paired differences with clustered bootstrap intervals
    pairs = [
        ("stack_gp", "gp_matern_2d_mlfit"), ("stack_gp", "trust_the_fill_v4"), ("stack_gp", "pnp_drunet_v4"),
        ("stack_gp", "kalman_noB_uq"), ("trust_the_fill_v4", "gp_matern_2d_mlfit"),
        ("stack_gp_pnp_drunet", "gp_mlfit_pnp_drunet"), ("stack_gp_pnp_drunet", "gp_matern_2d_mlfit"),
        ("stack_gp_pnp_drunet", "pnp_drunet_v4"), ("gp_mlfit_pnp_drunet", "pnp_drunet_v4"),
        ("gp_mlfit_pnp_drunet", "gp_matern_2d_mlfit"), ("pnp_drunet_v4", "gp_matern_2d_mlfit"),
        ("tier1_depthcal", "trust_the_fill_v4"), ("gp_mlfit_depthcal", "gp_matern_2d_mlfit"),
    ]
    out["diff"] = {}
    print("\n== Paired macro differences A - B [95% clustered bootstrap] ==")
    for a, b in pairs:
        if a not in A or b not in A:
            continue
        key = f"{a} - {b}"
        out["diff"][key] = {}
        parts = []
        for k in METRICS:
            p, lo, hi = bt.diff(bt.vec(A[a], k), bt.vec(A[b], k))
            out["diff"][key][k] = [p, lo, hi]
            if k in ("psnr", "crps", "calib_error", "coverage_90", "unc_err_corr"):
                parts.append(f"{k}={p:+.5f} [{lo:+.5f},{hi:+.5f}]")
        print(f"{key}: " + "; ".join(parts))

    # 3. Per-cell PSNR / CRPS wins
    out["cells"] = {}
    print("\n== Per-cell PSNR and CRPS wins (A better than B, of 30 cells) ==")
    for a, b in pairs:
        if a not in A or b not in A:
            continue
        dp = bt.cell_means(bt.vec(A[a], "psnr")) - bt.cell_means(bt.vec(A[b], "psnr"))
        dc = bt.cell_means(bt.vec(A[a], "crps")) - bt.cell_means(bt.vec(A[b], "crps"))
        worst = int(np.argmin(dp))
        out["cells"][f"{a} - {b}"] = {
            "psnr_wins": int((dp > 0).sum()), "crps_wins": int((dc < 0).sum()),
            "psnr_cell_diff": {f"{d}/{k}": float(x) for (d, k), x in zip(bt.cells, dp)},
            "worst_psnr_cell": f"{bt.cells[worst][0]}/{bt.cells[worst][1]}", "worst_psnr_diff": float(dp[worst]),
        }
        print(f"{a} - {b}: PSNR wins {int((dp > 0).sum())}/30, CRPS wins {int((dc < 0).sum())}/30, "
              f"worst PSNR cell {bt.cells[worst][0]}/{bt.cells[worst][1]} {dp[worst]:+.4f} dB")

    # 4. Edge / deep-interior Cov90 (mean over cases with such pixels), per mask kind and per modality
    out["edge_interior"] = {}
    print("\n== Cov90 edge (<=2 px) / deep interior (>2 px): mean over cases [n cases] ==")
    for arm in A:
        e = {}
        for kind in ("lakes", "scan_lines", "blobs"):
            for col in ("cov90_edge", "cov90_interior"):
                e[f"{kind}/{col}"] = kind_mean(A[arm], col, kind=kind)
        for ds in sorted({r["dataset"] for r in A[arm].values()}):
            e[f"{ds}/cov90_interior"] = kind_mean(A[arm], "cov90_interior", dataset=ds)
        out["edge_interior"][arm] = e
        print(arm.ljust(28) + "  ".join(f"{k}={v[0]:.4f}[{v[1]}]" for k, v in e.items()))

    # 5. Candidate-3 holdout bookkeeping
    for arm in ("tier1_depthcal", "gp_mlfit_depthcal"):
        if arm in A:
            metas = [json.loads(r["meta_json"]) for r in A[arm].values()]
            fb = sum(int(mt.get("dc_fallback", 0)) for mt in metas)
            ap_ = sum(int(mt.get("dc_applied", 0)) for mt in metas)
            gl = sum(int(mt.get("global_deep", 0)) for mt in metas if mt.get("dc_applied"))
            out[f"{arm}_holdout"] = {"applied": ap_, "fallback": fb, "deep_bin_global_scale": gl}
            print(f"{arm}: depth-matched holdout applied {ap_}, fallback {fb}, deep bin <200 px {gl}")
    if "stack_gp" in A:
        wg = [json.loads(r["meta_json"]) for r in A["stack_gp"].values()]
        wgp = [mt["weights"][mt["cand_names"].index("gp_mlfit")] for mt in wg if "gp_mlfit" in mt["cand_names"]]
        out["stack_gp_weight"] = {"n": len(wgp), "mean": float(np.mean(wgp)), "median": float(np.median(wgp))}
        print(f"stack_gp: GP blend weight over {len(wgp)} non-cutoff cases mean={np.mean(wgp):.4f} median={np.median(wgp):.4f}")

    # 6. Reproduction of the v4.2 logged baselines (same code, re-run here)
    out["repro_vs_v42_log"] = {}
    if OLD_LOG.exists():
        old: dict[str, dict[str, dict]] = defaultdict(dict)
        with gzip.open(OLD_LOG, "rt", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                old[r["method"]][r["case_id"]] = r
        print("\n== Re-run vs v4.2 logged per-case values: max |diff| over 396 cases ==")
        for arm, on in OLD_NAME.items():
            if arm in A and on in old:
                md = {k: max(abs(float(A[arm][c][k]) - float(old[on][c][k])) for c in bt.case_ids) for k in METRICS}
                out["repro_vs_v42_log"][arm] = md
                print(f"{arm}: " + " ".join(f"{k}={v:.2e}" for k, v in md.items()))

    # 7. Bars (PREREG.md)
    out["bars"] = bars(out, A, bt)
    Path(args.json_out).write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"\nWrote {Path(args.json_out).name}")


def bars(out: dict, A: dict, bt: Boot) -> dict:
    res: dict = {}
    D, M, C, E = out["diff"], out["macro"], out["cells"], out["edge_interior"]
    print("\n== Pre-registered bars ==")

    def show(name: str, ok: bool, detail: str) -> bool:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        return ok

    if "stack_gp" in A:
        print("Candidate 1 (stack_gp)")
        p = D["stack_gp - gp_matern_2d_mlfit"]["psnr"]
        c = D["stack_gp - gp_matern_2d_mlfit"]["crps"]
        c1 = D["stack_gp - trust_the_fill_v4"]["crps"]
        worst = C["stack_gp - trust_the_fill_v4"]["worst_psnr_diff"]
        cov = M["stack_gp"]["coverage_90"]
        ce = M["stack_gp"]["calib_error"] - M["trust_the_fill_v4"]["calib_error"]
        ok = [
            show("P1 PSNR - GP >= +0.15 dB, CI > 0", p[0] >= 0.15 and p[1] > 0, f"{p[0]:+.4f} [{p[1]:+.4f},{p[2]:+.4f}]"),
            show("P2 CRPS - GP < 0, CI < 0", c[0] < 0 and c[2] < 0, f"{c[0]:+.6f} [{c[1]:+.6f},{c[2]:+.6f}]"),
            show("P3 CRPS no worse than Tier 1", c1[0] <= 0, f"{c1[0]:+.6f}"),
            show("P4 no cell PSNR worse than Tier 1 by > 0.10 dB", worst >= -0.10, f"worst {C['stack_gp - trust_the_fill_v4']['worst_psnr_cell']} {worst:+.4f}"),
            show("P5 Cov90 in [0.88,0.92] and CalErr <= Tier1 + 0.003", 0.88 <= cov <= 0.92 and ce <= 0.003, f"Cov90 {cov:.4f}, CalErr - Tier1 {ce:+.5f}"),
        ]
        kill = p[0] < 0.05 or (p[1] <= 0 <= p[2] and c[1] <= 0 <= c[2])
        res["candidate_1"] = "pass" if all(ok) else ("kill" if kill else "fail")
        print(f"  kill condition (PSNR gain < +0.05, or both CIs include 0): {kill} -> {res['candidate_1'].upper()}")

    if "stack_gp_pnp_drunet" in A and "gp_mlfit_pnp_drunet" in A:
        print("Candidate 2 (stack_gp_pnp_drunet vs control gp_mlfit_pnp_drunet)")
        p = D["stack_gp_pnp_drunet - gp_mlfit_pnp_drunet"]["psnr"]
        c = D["stack_gp_pnp_drunet - gp_mlfit_pnp_drunet"]["crps"]
        pg = D["stack_gp_pnp_drunet - gp_matern_2d_mlfit"]["psnr"]
        cov = M["stack_gp_pnp_drunet"]["coverage_90"]
        ce = M["stack_gp_pnp_drunet"]["calib_error"] - M["pnp_drunet_v4"]["calib_error"]
        p_win = p[0] >= 0.10 and p[1] > 0
        c_win = c[0] < 0 and c[2] < 0
        ok = [
            show("P1a PSNR - control >= +0.10 dB, CI > 0", p_win, f"{p[0]:+.4f} [{p[1]:+.4f},{p[2]:+.4f}]"),
            show("P1b CRPS - control < 0, CI < 0", c_win, f"{c[0]:+.6f} [{c[1]:+.6f},{c[2]:+.6f}]"),
            show("P2 PSNR - GP-mlfit >= +0.25 dB", pg[0] >= 0.25, f"{pg[0]:+.4f} [{pg[1]:+.4f},{pg[2]:+.4f}]"),
            show("P3 Cov90 in [0.88,0.92] and CalErr <= Tier2 + 0.003", 0.88 <= cov <= 0.92 and ce <= 0.003, f"Cov90 {cov:.4f}, CalErr - Tier2 {ce:+.5f}"),
        ]
        kill = not (p[1] > 0) and not (c[2] < 0)
        res["candidate_2"] = "pass" if all(ok) else ("kill" if kill else "fail")
        print(f"  kill condition (no significant win over control on PSNR nor on CRPS): {kill} -> {res['candidate_2'].upper()}")

    if "tier1_depthcal" in A:
        print("Candidate 3 (tier1_depthcal vs trust_the_fill_v4)")
        t, b = E["tier1_depthcal"], E["trust_the_fill_v4"]
        il, isc = t["lakes/cov90_interior"][0], t["scan_lines/cov90_interior"][0]
        gain = 0.5 * ((il - b["lakes/cov90_interior"][0]) + (isc - b["scan_lines/cov90_interior"][0]))
        ce = M["tier1_depthcal"]["calib_error"] - M["trust_the_fill_v4"]["calib_error"]
        cr = M["tier1_depthcal"]["crps"] / M["trust_the_fill_v4"]["crps"] - 1.0
        el, es = t["lakes/cov90_edge"][0], t["scan_lines/cov90_edge"][0]
        ok = [
            show("P1 deep-interior Cov90 lakes >= 0.87 and scan_lines >= 0.87", il >= 0.87 and isc >= 0.87, f"lakes {il:.4f}, scan_lines {isc:.4f}"),
            show("P2 macro CalErr <= Tier1 + 0.002", ce <= 0.002, f"{ce:+.5f}"),
            show("P3 macro CRPS <= Tier1 x 1.005", cr <= 0.005, f"{100 * cr:+.3f} %"),
            show("P4 edge Cov90 <= 0.96 (lakes and scan_lines)", el <= 0.96 and es <= 0.96, f"lakes {el:.4f}, scan_lines {es:.4f}"),
        ]
        kill = gain < 0.015 or cr > 0.005
        res["candidate_3"] = "pass" if all(ok) else ("kill" if kill else "fail")
        res["candidate_3_mean_interior_gain"] = gain
        print(f"  mean deep-interior Cov90 gain (lakes, scan_lines) {gain:+.4f}; kill (gain < +0.015 or CRPS > +0.5 %): {kill} -> {res['candidate_3'].upper()}")
    return res


if __name__ == "__main__":
    main()
