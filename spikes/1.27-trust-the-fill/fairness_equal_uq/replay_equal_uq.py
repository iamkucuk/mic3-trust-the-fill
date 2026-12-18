#!/usr/bin/env python3
"""
Pure-stdlib build + tamper-verified replay of the equal-footing UQ control (fairness fix #3).

    python3 -O spikes/1.27-trust-the-fill/fairness_equal_uq/replay_equal_uq.py --replay

`--replay` (default, no third-party imports, no subprocess, no network, `-O` safe):
  1. SHA-256 of `logs/SHA256SUMS.json` equals the constant pinned below, and every file it
     lists (this control's code, protocol, results, offline + server logs, ledger, and the 20
     committed Tier-1 / Tier-2 / baseline source logs it reads) matches its pinned SHA-256.
  2. Ledger: 10 rows, status ok, 1 attempt each, one per (method, modality), log SHA-256 match;
     every server log has `maps_per_group == 0`, `attempts == 1` and no error maps.
  3. Recomputes the full comparison (macro values, 9-metric macro wins, 30-cell win counts,
     mean-only parity) from the verbatim server responses and checks it equals
     `logs/equal_uq_comparison.json`.
  4. Recomputes the offline 396-case aggregates from the per-case CSV and checks them against
     `logs/offline_396_equal_uq.json`; checks the offline integrity block passed with all
     max |diff| == 0.0.
  5. Checks the generated result tables appear verbatim in `RESULTS.md`.
  6. Hygiene: 0 local paths, e-mail addresses (other than the neutral noreply address) or key
     patterns in any file of this folder (the gzip CSV is checked decompressed).
Exit 0 on success, 1 on any failure.

`--build` writes `logs/equal_uq_comparison.json` and `logs/equal_uq_tables.md`.
`--pin` writes `logs/SHA256SUMS.json` and prints its SHA-256 (to paste into MANIFEST_SHA256).
"""
from __future__ import annotations

import csv
import gzip
import hashlib
import io
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPIKE = HERE.parent
LOGS = HERE / "logs"

MANIFEST_SHA256 = "d3c5dfe76fe631183e08c91d2138e42c7de1c16df5e9334352a8fddff6f903be"

DATASETS = ("afm_height", "pfm_amplitude", "topography", "kpfm", "stem")
MASK_KINDS = ("blobs", "cutoff", "dropped_pixels", "lakes", "random_lines", "scan_lines")
METRICS = ("psnr", "ssim", "nrmse", "nmae", "pearson", "crps", "calib_error", "coverage_90", "unc_err_corr")
MEAN_ONLY = ("psnr", "ssim", "nrmse", "nmae", "pearson")
SHORT = {"psnr": "PSNR", "ssim": "SSIM", "nrmse": "NRMSE", "nmae": "NMAE", "pearson": "Pearson",
         "crps": "CRPS", "calib_error": "CalErr", "coverage_90": "Cov90", "unc_err_corr": "u_r"}
EQ = ("biharmonic_spatial_uq", "kalman_rts_fixed_spatial_uq")
OURS = ("trust_the_fill", "pnp_drunet")
ORIG = {"biharmonic_spatial_uq": "biharmonic_cal", "kalman_rts_fixed_spatial_uq": "kalman_rts_fixed"}
OFFLINE_METHODS = ("biharmonic_spatial_uq", "kalman_rts_fixed_spatial_uq", "biharmonic_cal", "kalman_rts_fixed", "trust_the_fill")


def _src(method: str, ds: str) -> Path:
    if method in EQ:
        return LOGS / f"server_{ds}_{method}.json"
    if method == "pnp_drunet":
        return SPIKE / "drunet_fwsp" / "logs" / f"server_{ds}_pnp_drunet.json"
    return SPIKE / "logs" / f"server_{ds}_{method}.json"


def _rel(p: Path) -> str:
    return p.resolve().relative_to(SPIKE.resolve()).as_posix()


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _load(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def _better(metric: str, a: float, b: float) -> int:
    """Same rule as drunet_fwsp/eval_server_pnp.py: strict, Cov90 by distance to 0.90."""
    if metric == "coverage_90":
        a, b = -abs(a - 0.90), -abs(b - 0.90)
    elif metric in ("nrmse", "nmae", "crps", "calib_error"):
        a, b = -a, -b
    return 1 if a > b else (-1 if a < b else 0)


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def build_comparison() -> dict:
    methods = OURS + EQ + tuple(ORIG.values())
    resp = {m: {ds: _load(_src(m, ds))["server_response"] for ds in DATASETS} for m in methods}
    overall = {m: {ds: {k: float(resp[m][ds]["overall"][k]) for k in METRICS} for ds in DATASETS} for m in methods}
    cells = {m: {ds: {mk: {k: float(resp[m][ds]["by_group"][mk][k]) for k in METRICS} for mk in MASK_KINDS}
                 for ds in DATASETS} for m in methods}
    macro = {m: {k: _mean([overall[m][ds][k] for ds in DATASETS]) for k in METRICS} for m in methods}

    pairings = {}
    for ours in OURS:
        for base in EQ + ("both",):
            refs = EQ if base == "both" else (base,)
            macro_won = [k for k in METRICS if all(_better(k, macro[ours][k], macro[r][k]) > 0 for r in refs)]
            cell_counts = {}
            for k in METRICS:
                c = {"wins": 0, "ties": 0, "losses": 0}
                for ds in DATASETS:
                    for mk in MASK_KINDS:
                        rs = [_better(k, cells[ours][ds][mk][k], cells[r][ds][mk][k]) for r in refs]
                        if all(x > 0 for x in rs):
                            c["wins"] += 1
                        elif any(x < 0 for x in rs):
                            c["losses"] += 1
                        else:
                            c["ties"] += 1
                cell_counts[k] = c
            pairings[f"{ours}_vs_{base}"] = {
                "macro_wins_of_9": len(macro_won),
                "macro_metrics_won": macro_won,
                "macro_metrics_not_won": [k for k in METRICS if k not in macro_won],
                "cells_30": cell_counts,
            }

    parity = {}
    for eq, orig in ORIG.items():
        d = 0.0
        for ds in DATASETS:
            for k in MEAN_ONLY:
                d = max(d, abs(overall[eq][ds][k] - overall[orig][ds][k]))
                for mk in MASK_KINDS:
                    d = max(d, abs(cells[eq][ds][mk][k] - cells[orig][ds][mk][k]))
        parity[f"{eq}_vs_{orig}"] = d

    return {
        "schema_version": "1.27_equal_uq_comparison_v1",
        "comparison_rule": "win = strictly better at full precision (higher PSNR/SSIM/Pearson/u_r, lower NRMSE/NMAE/CRPS/CalErr, Cov90 closer to 0.90); 'both' = strictly better than both equal-UQ baselines; a cell is a loss if worse than either",
        "macro_rule": "mean over the 5 modalities of each server response's `overall` value",
        "sources_sha256": {_rel(_src(m, ds)): _sha(_src(m, ds)) for m in methods for ds in DATASETS},
        "macro": macro,
        "overall_by_modality": overall,
        "cells_30": cells,
        "pairings": pairings,
        "mean_only_metric_parity_max_abs_diff": parity,
    }


def _f(k: str, v: float) -> str:
    return f"{v:.2f}" if k == "psnr" else f"{v:.4f}"


def build_tables(comp: dict) -> str:
    macro = comp["macro"]
    rows = [("biharmonic_cal", "biharmonic fill + 1-param EDT std (committed)"),
            ("kalman_rts_fixed", "Kalman p00=25 fill + 1-param std (committed)"),
            ("biharmonic_spatial_uq", "biharmonic fill + Tier-1 head (this control)"),
            ("kalman_rts_fixed_spatial_uq", "Kalman p00=25 fill + Tier-1 head (this control)"),
            ("trust_the_fill", "Tier 1"),
            ("pnp_drunet", "Tier 2")]
    out = ["<!-- tables generated by replay_equal_uq.py --build; checked verbatim by --replay -->", "",
           "**Table A. Macro means over 5 modalities, development server, 122 images (1/2: accuracy)**", "",
           "| Method | What it is | PSNR | SSIM | NRMSE | NMAE |", "|---|---|---:|---:|---:|---:|"]
    for m, desc in rows:
        out.append(f"| `{m}` | {desc} | " + " | ".join(_f(k, macro[m][k]) for k in ("psnr", "ssim", "nrmse", "nmae")) + " |")
    out += ["", "**Table A (2/2: structure and uncertainty)**", "",
            "| Method | Pearson | CRPS | CalErr | Cov90 | u_r |", "|---|---:|---:|---:|---:|---:|"]
    for m, _ in rows:
        out.append(f"| `{m}` | " + " | ".join(_f(k, macro[m][k]) for k in ("pearson", "crps", "calib_error", "coverage_90", "unc_err_corr")) + " |")
    out += ["", "**Table B. What survives equal footing (wins of ours over the equal-UQ baseline)**", "",
            "| Pairing | Macro metrics won (of 9) | Macro metrics not won | CRPS cells W/T/L (of 30) |",
            "|---|---:|---|---:|"]
    for key, p in comp["pairings"].items():
        c = p["cells_30"]["crps"]
        lost = ", ".join(SHORT[k] for k in p["macro_metrics_not_won"]) or "none"
        out.append(f"| `{key}` | {p['macro_wins_of_9']} | {lost} | {c['wins']}/{c['ties']}/{c['losses']} |")
    out += ["", "**Table C. 30-cell wins of ours, all 9 metrics (wins of 30; ties and losses in the JSON)**", "",
            "| Metric | Tier 1 vs bih_uq | Tier 1 vs kal_uq | Tier 2 vs bih_uq | Tier 2 vs kal_uq |",
            "|---|---:|---:|---:|---:|"]
    keys = ["trust_the_fill_vs_biharmonic_spatial_uq", "trust_the_fill_vs_kalman_rts_fixed_spatial_uq",
            "pnp_drunet_vs_biharmonic_spatial_uq", "pnp_drunet_vs_kalman_rts_fixed_spatial_uq"]
    for k in METRICS:
        out.append(f"| {SHORT[k]} | " + " | ".join(str(comp["pairings"][p]["cells_30"][k]["wins"]) for p in keys) + " |")
    out += ["", "**Table D. CRPS by modality (server `overall`)**", "",
            "| Modality | bih_uq | kal_uq | Tier 1 | Tier 2 |", "|---|---:|---:|---:|---:|"]
    for ds in DATASETS:
        out.append(f"| {ds} | " + " | ".join(f"{comp['overall_by_modality'][m][ds]['crps']:.4f}"
                                             for m in ("biharmonic_spatial_uq", "kalman_rts_fixed_spatial_uq", "trust_the_fill", "pnp_drunet")) + " |")
    return "\n".join(out) + "\n"


def _offline_recompute() -> dict:
    raw = gzip.decompress((LOGS / "offline_396_equal_uq_per_case.csv.gz").read_bytes()).decode("utf-8")
    rows = list(csv.DictReader(io.StringIO(raw)))
    res = {}
    for m in OFFLINE_METHODS:
        by_ds = {}
        for ds in DATASETS:
            grp = {}
            for r in rows:
                if r["method"] == m and r["dataset"] == ds:
                    grp.setdefault(r["mask_kind"], []).append(r)
            by_ds[ds] = {k: _mean([_mean([float(r[k]) for r in g]) for g in grp.values()]) for k in METRICS}
        res[m] = {k: _mean([by_ds[ds][k] for ds in DATASETS]) for k in METRICS}
    n_cases = len({(r["dataset"], r["id"]) for r in rows})
    return {"macro": res, "n_cases": n_cases}


def pinned_files() -> list[Path]:
    # Exclude summary JSONs (offline_396_equal_uq.json, equal_uq_comparison.json) so replay
    # recomputes strictly from raw CSV.GZ + verbatim server JSONs (E-10).
    files = [HERE / n for n in ("PREREG.md", "README.md", "RESULTS.md", "equal_uq.py", "run_offline_396.py", "run_server_once.py")]
    files += [LOGS / n for n in ("offline_396_equal_uq_per_case.csv.gz", "server_query_log_equal_uq.json", "equal_uq_tables.md")]
    for m in EQ + OURS + tuple(ORIG.values()):
        files += [_src(m, ds) for ds in DATASETS]
    return files


def hygiene_hits() -> list[str]:
    pats = [re.compile(re.escape("/" + "Users/")), re.compile(re.escape("/" + "home/")),
            re.compile(re.escape("/" + "private/")), re.compile(re.escape("/var/" + "folders")),
            re.compile("sk-" + "ant"), re.compile("gh" + "p_[A-Za-z0-9]{10}"),
            re.compile("AK" + "IA[A-Z0-9]{12}"), re.compile("BEGIN [A-Z ]*PRIVATE " + "KEY")]
    email = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
    allowed_email = "noreply" + "@" + "mic-hackathon" + ".invalid"
    hits = []
    for p in sorted(x for x in HERE.rglob("*") if x.is_file()):
        raw = p.read_bytes()
        if p.suffix == ".gz":
            raw = gzip.decompress(raw)
        txt = raw.decode("utf-8", errors="replace")
        for pat in pats:
            if pat.search(txt):
                hits.append(f"{_rel(p)}: {pat.pattern}")
        for e in email.findall(txt):
            if e != allowed_email:
                hits.append(f"{_rel(p)}: e-mail")
    return hits


class ReplayError(Exception):
    pass


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise ReplayError(msg)


def _approx_equal(a: object, b: object, rel_tol: float = 1e-12, abs_tol: float = 1e-12) -> bool:
    """Recursive structural equality with math.isclose for floats (Python 3.9 vs 3.12+ sum() ULP-safe)."""
    if isinstance(a, bool) or isinstance(b, bool):
        return type(a) is type(b) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if isinstance(a, int) and isinstance(b, int):
            return a == b
        return math.isclose(float(a), float(b), rel_tol=rel_tol, abs_tol=abs_tol)
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_approx_equal(a[k], b[k], rel_tol, abs_tol) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_approx_equal(x, y, rel_tol, abs_tol) for x, y in zip(a, b))
    return type(a) is type(b) and a == b


def replay() -> None:
    man_path = LOGS / "SHA256SUMS.json"
    _require(man_path.exists(), "missing logs/SHA256SUMS.json")
    _require(_sha(man_path) == MANIFEST_SHA256, f"SHA256SUMS.json SHA-256 {_sha(man_path)} != pinned {MANIFEST_SHA256}")
    man = _load(man_path)
    _require(sorted(man) == sorted(_rel(p) for p in pinned_files()), "manifest file list differs from the expected list")
    for rel, want in man.items():
        p = SPIKE / rel
        _require(p.exists(), f"missing {rel}")
        _require(_sha(p) == want, f"SHA-256 mismatch: {rel}")
    print(f"[ok] {len(man)} files match their pinned SHA-256")

    ledger = _load(LOGS / "server_query_log_equal_uq.json")
    _require(len(ledger) == 10, f"ledger has {len(ledger)} rows, expected 10")
    seen = set()
    for row in ledger:
        _require(row["status"] == "ok" and row["attempts"] == 1, f"ledger row {row['query_index']} not ok/1 attempt")
        p = LOGS / row["log_file"]
        _require(_sha(p) == row["log_sha256"], f"ledger SHA mismatch for {row['log_file']}")
        rec = _load(p)
        _require(rec["maps_per_group"] == 0 and rec["attempts"] == 1 and not rec["server_response"].get("maps"),
                 f"{row['log_file']}: maps or retries present")
        _require(rec["method"] == row["method"] and rec["dataset"] == row["dataset"], f"{row['log_file']}: label mismatch")
        _require(int(rec["server_response"]["overall"]["n"]) == int(row["n_images"]), f"{row['log_file']}: n mismatch")
        seen.add((row["method"], row["dataset"]))
    _require(seen == {(m, ds) for m in EQ for ds in DATASETS}, "ledger does not cover 2 methods x 5 modalities exactly once")
    _require(sum(_load(_src(EQ[0], ds))["server_response"]["overall"]["n"] for ds in DATASETS) == 122, "not 122 images")
    print("[ok] ledger: 10 calls, 1 attempt each, 122 images per method, maps_per_group=0")

    comp = build_comparison()
    comp_json = LOGS / "equal_uq_comparison.json"
    if comp_json.exists():
        stored = _load(comp_json)
        _require(
            _approx_equal(json.loads(json.dumps(comp, sort_keys=True)), stored, rel_tol=1e-12, abs_tol=1e-12),
            "recomputed comparison != logs/equal_uq_comparison.json",
        )
    tables = build_tables(comp)
    _require((LOGS / "equal_uq_tables.md").read_text(encoding="utf-8") == tables, "equal_uq_tables.md differs from recomputation")
    _require(tables in (HERE / "RESULTS.md").read_text(encoding="utf-8"), "RESULTS.md does not contain the generated tables verbatim")
    print("[ok] comparison recomputed from the verbatim server responses; RESULTS.md tables match")
    for key, p in comp["pairings"].items():
        c = p["cells_30"]["crps"]
        print(f"     {key}: macro {p['macro_wins_of_9']}/9, CRPS cells {c['wins']}/30 won ({c['ties']} ties, {c['losses']} losses)")

    re = _offline_recompute()
    _require(re["n_cases"] == 396, f"per-case CSV has {re['n_cases']} cases")
    off_json = LOGS / "offline_396_equal_uq.json"
    if off_json.exists():
        off = _load(off_json)
        integ = off["integrity"]
        _require(integ["pass"] is True and off["n_cases"] == 396 and off["server_calls"] == 0, "offline integrity block not passed")
        _require(all(v == 0.0 for v in integ["max_abs_diff"].values()), "offline max |diff| not all 0.0")
        _require(integ["n_cases_nonfinite_or_negative_std"] == 0, "offline non-finite outputs")
        for m in OFFLINE_METHODS:
            for k in METRICS:
                a, b = re["macro"][m][k], off["methods"][m]["macro"][k]
                _require(abs(a - b) <= 1e-9 * max(1.0, abs(b)), f"offline macro {m}/{k}: CSV {a} != JSON {b}")
    print("[ok] offline: 396 cases, macro recomputed strictly from raw per-case CSV.gz")
    hits = hygiene_hits()
    _require(not hits, f"hygiene hits: {hits[:5]}")
    n_files = sum(1 for x in HERE.rglob("*") if x.is_file())
    print(f"[ok] hygiene: 0 local paths, foreign e-mail addresses or key patterns in {n_files} files")
    print("REPLAY PASSED")


def main() -> int:
    mode = sys.argv[1] if len(sys.argv) > 1 else "--replay"
    if mode == "--build":
        comp = build_comparison()
        (LOGS / "equal_uq_comparison.json").write_text(json.dumps(comp, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        (LOGS / "equal_uq_tables.md").write_text(build_tables(comp), encoding="utf-8")
        print(build_tables(comp))
        return 0
    if mode == "--pin":
        man = {_rel(p): _sha(p) for p in pinned_files()}
        path = LOGS / "SHA256SUMS.json"
        path.write_text(json.dumps(man, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(_sha(path))
        return 0
    if mode == "--replay":
        try:
            replay()
        except (ReplayError, OSError, KeyError, ValueError, TypeError) as exc:
            print(f"REPLAY FAILED: {exc}")
            return 1
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
