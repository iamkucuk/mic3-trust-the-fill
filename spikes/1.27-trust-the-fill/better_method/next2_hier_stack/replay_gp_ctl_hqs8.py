#!/usr/bin/env python3
"""Pure Python stdlib replay verifier for Step 2 equal-wrapper 8-step GP control (`gp_mlfit_pnp_drunet_dpir_hqs8`, `-O`-safe)."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BETTER_DIR = HERE.parent
SPIKE_DIR = BETTER_DIR.parent
REPO_DIR = SPIKE_DIR.parent.parent
LOGS = HERE / "logs"
PREDS_DIR = HERE / "preds_122_gp_ctl_hqs8"
NEXT_LOGS = BETTER_DIR / "next_dpir_hqs" / "logs"
BETTER_LOGS = BETTER_DIR / "logs"

SERVER_LEDGER = LOGS / "server_query_log_gp_ctl_hqs8.json"
INFER_CSV = LOGS / "infer_122_gp_ctl_hqs8_per_image.csv"
INFER_MANIFEST = LOGS / "infer_122_gp_ctl_hqs8_manifest.json"
MANIFEST_PATH = LOGS / "SHA256SUMS_GP_CTL_HQS8.json"

DATASETS = ("afm_height", "pfm_amplitude", "topography", "kpfm", "stem")
MASK_KINDS = ("blobs", "cutoff", "dropped_pixels", "lakes", "random_lines", "scan_lines")
NONCUT_MASKS = ("blobs", "dropped_pixels", "lakes", "random_lines", "scan_lines")
N_IMAGES = {"afm_height": 21, "pfm_amplitude": 21, "topography": 51, "kpfm": 10, "stem": 19}
METRICS = ("psnr", "ssim", "nrmse", "nmae", "pearson", "crps", "calib_error", "coverage_90", "unc_err_corr")
METHOD_NAME = "gp_mlfit_pnp_drunet_dpir_hqs8"
CONTROL_3STEP = "gp_mlfit_pnp_drunet"
PROMOTED_NAME = "stack_gp_pnp_drunet_dpir_hqs8"
FROZEN_CTL_COMMIT = "d14eeb26316513aef289ea1ef4c6df7b8a293993"
FROZEN_STATE_SHA256 = "ebafe4afd74c74bdea135380fa1ee6a5e5f24f6260f9dbd4feddb067498ec156"
N_BOOT = 10_000
SERVER_BOOT_SEED = 20261216

MANIFEST_SHA256 = "160d728b3f9ba2cb58c2e0d294f01bfb95fb0b406b8736aaef4fbeff73b54d5d"

FORBIDDEN_RE = re.compile(
    "|".join([
        "sk" + "-ant-",
        "gh" + "p_",
        "h" + "f_[A-Za-z0-9]{20,}",
        "AI" + "za",
        "BEGIN " + "PRIVATE KEY",
        "/" + "Users/",
        "/" + "home/",
        "@" + "(gmail|outlook|hotmail|yahoo|icloud)\\.",
        "\\.edu" + "\\.tr",
        "osi" + "ris",
    ]),
    re.I,
)


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
         "fifteen sixteen seventeen eighteen nineteen").split()
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")


def _int_words(n: int) -> str:
    if not 0 <= n <= 999:
        raise ValueError(f"spoken-number helper covers 0..999, got {n}")
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("-" + _ONES[n % 10] if n % 10 else "")
    rest = n % 100
    return _ONES[n // 100] + " hundred" + (" " + _int_words(rest) if rest else "")


def _spoken(printed: str) -> str:
    """Read-aloud form used in the video script: '29.76' -> 'twenty-nine point seven six', '122' -> 'one hundred twenty-two'."""
    if not re.fullmatch(r"\d+(?:\.\d+)?", printed):
        raise ValueError(f"cannot speak {printed!r}")
    whole, _, frac = printed.partition(".")
    out = _int_words(int(whole))
    if frac:
        out += " point " + " ".join(_ONES[int(c)] for c in frac)
    return out


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _mean(xs: list[float]) -> float:
    return sum(xs) / len(xs)


def _pinned_paths() -> list[Path]:
    paths = [
        HERE / "eval_server_gp_ctl_hqs8.py",
        SERVER_LEDGER,
        INFER_CSV,
        INFER_MANIFEST,
    ]
    for ds in DATASETS:
        paths.append(LOGS / f"server_{ds}_{METHOD_NAME}.json")
        paths.append(PREDS_DIR / f"{ds}_{METHOD_NAME}.npz")
    return paths


def write_manifest() -> str:
    manifest = {str(p.relative_to(SPIKE_DIR)): _sha256(p) for p in _pinned_paths()}
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return _sha256(MANIFEST_PATH)


def verify_manifest() -> int:
    _req(MANIFEST_PATH.exists(), f"Missing manifest: {MANIFEST_PATH}")
    actual_m = _sha256(MANIFEST_PATH)
    _req(actual_m == MANIFEST_SHA256, f"Manifest SHA mismatch: {actual_m} != {MANIFEST_SHA256}")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    expected_keys = sorted(str(p.relative_to(SPIKE_DIR)) for p in _pinned_paths())
    _req(sorted(manifest.keys()) == expected_keys, "SHA256SUMS_GP_CTL_HQS8.json key set mismatch")
    for rel, expected in sorted(manifest.items()):
        p = SPIKE_DIR / rel
        _req(p.exists(), f"Pinned file missing: {rel}")
        actual = _sha256(p)
        _req(actual == expected, f"SHA-256 mismatch for {rel}: expected {expected}, got {actual}")
    return len(manifest)


def check_hygiene() -> int:
    files = [HERE / "eval_server_gp_ctl_hqs8.py"]
    for p in sorted(LOGS.iterdir()):
        if "gp_ctl_hqs8" in p.name or "gp_mlfit_pnp_drunet_dpir_hqs8" in p.name or p.name == "SHA256SUMS_GP_CTL_HQS8.json":
            files.append(p)
    n5 = BETTER_DIR / "next5_dual_drunet" / "logs"
    files.extend(sorted(n5.iterdir()))
    for p in files:
        txt = p.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(txt.splitlines(), 1):
            m = FORBIDDEN_RE.search(line)
            _req(m is None, f"Forbidden string in {p.name}:{lineno}: {m.group(0) if m else ''}")
    return len(files)


def _better(metric: str, a: float, b: float) -> int:
    if metric == "coverage_90":
        a, b = -abs(a - 0.90), -abs(b - 0.90)
    elif metric in ("nrmse", "nmae", "crps", "calib_error"):
        a, b = -a, -b
    return 1 if a > b else (-1 if a < b else 0)


def _paired_boot_cells(av: list[float], bv: list[float], metric: str) -> dict[str, float | int]:
    diffs = [a - b for a, b in zip(av, bv)]
    n = len(diffs)
    rng = random.Random(SERVER_BOOT_SEED)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(N_BOOT))
    w = sum(1 for a, b in zip(av, bv) if _better(metric, a, b) > 0)
    l = sum(1 for a, b in zip(av, bv) if _better(metric, a, b) < 0)
    return {
        "diff": _mean(diffs),
        "lo": boots[int(0.025 * N_BOOT)],
        "hi": boots[int(0.975 * N_BOOT)],
        "w": w, "t": n - w - l, "l": l, "n": n,
    }


def _load_server_method(method: str) -> tuple[dict[str, dict[str, dict[str, float]]], dict[str, float]]:
    if method == METHOD_NAME:
        base = LOGS
    elif method == PROMOTED_NAME:
        base = NEXT_LOGS
    else:
        base = BETTER_LOGS
    cells: dict[str, dict[str, dict[str, float]]] = {}
    by_ds: dict[str, dict[str, float]] = {}
    for ds in DATASETS:
        rec = json.loads((base / f"server_{ds}_{method}.json").read_text(encoding="utf-8"))
        resp = rec["server_response"]
        _req(rec.get("maps_per_group", 0) == 0 and not resp.get("maps"), f"{method}/{ds}: maps present")
        if method == METHOD_NAME:
            _req(rec["method_commit"] == FROZEN_CTL_COMMIT, f"{method}/{ds}: method_commit mismatch")
            _req(rec["frozen_state_dict_sha256"] == FROZEN_STATE_SHA256, f"{method}/{ds}: weight SHA mismatch")
            _req(rec["weight_sha_checks_passed"] == 2 * N_IMAGES[ds], f"{method}/{ds}: weight check count mismatch")
        ov = resp["overall"]
        _req(int(ov["n"]) == N_IMAGES[ds], f"{method}/{ds}: n mismatch")
        cells[ds] = {mk: {k: float(resp["by_group"][mk][k]) for k in METRICS} for mk in MASK_KINDS}
        for k in METRICS:
            gm = _mean([cells[ds][mk][k] for mk in MASK_KINDS])
            _req(math.isclose(gm, float(ov[k]), rel_tol=1e-9, abs_tol=1e-9), f"{method}/{ds}/{k}: overall mismatch")
        by_ds[ds] = {k: float(ov[k]) for k in METRICS}
    macro = {k: _mean([by_ds[ds][k] for ds in DATASETS]) for k in METRICS}
    return cells, macro


# ---------------------------------------------------------------------------
# README "Side studies" section: 40-step two-network trajectory stack and its
# same-wrapper 40-step GP control (unmerged side branches; development evidence).
# Raw logs copied unchanged from side-127-next5-server @ 54a7433 and
# side-127-next5-gp-control @ 28b1f3a into better_method/next5_dual_drunet/logs/.
# ---------------------------------------------------------------------------
N5_LOGS = BETTER_DIR / "next5_dual_drunet" / "logs"
N5_MANIFEST_PATH = N5_LOGS / "SHA256SUMS_NEXT5_SIDESTUDY.json"
N5_MANIFEST_SHA256 = "3660aa2afaac38c9b5d4e41e251cfc2438de7054b143052aa9871414c1ff594b"
N5_STACK = "stack_gp_pnp_drunet_dpir_hqs40_dual_traj"
N5_GPCTL = "gp_mlfit_pnp_drunet_dpir_hqs40_dual_traj"
N5_LEDGERS = {N5_STACK: "server_query_log_dual_drunet.json", N5_GPCTL: "server_query_log_gp_ctl_dual_traj.json"}
N5_INFER = {N5_STACK: "infer_122_dual_drunet_per_image.csv", N5_GPCTL: "infer_122_gp_ctl_dual_traj_per_image.csv"}
N5_CPU_CSV = "cpu_1core_3img_timing.csv"
HQS8_INFER_CSV = NEXT_LOGS / "infer_122_dpir_hqs8_per_image.csv"
# Phrases in the README section whose digits are method names, branch names, commit IDs or
# fixed protocol labels, not results. Each is matched as a whole phrase so a changed result
# cannot hide behind it. Results are asserted through the value strings in check_next5_sidestudy.
N5_LABEL_PHRASES = (
    "8-step", "40-step", "2D", "Tier-1", "Stage-1", "26k fine-tuned", "95% paired", "34-scan external",
    "122-image", "90% coverage", "side-127-next5-server @ 54a7433", "side-127-next5-gp-control @ 28b1f3a",
    "Challenge 1.27",  # challenge name (voice pass a24382e), not a measured value
)


def _n5_pinned_paths() -> list[Path]:
    paths = [N5_LOGS / f for f in (*N5_LEDGERS.values(), *N5_INFER.values(), N5_CPU_CSV)]
    for method in (N5_STACK, N5_GPCTL):
        for ds in DATASETS:
            paths.append(N5_LOGS / f"server_{ds}_{method}.json")
    return paths


def write_n5_manifest() -> str:
    manifest = {str(p.relative_to(SPIKE_DIR)): _sha256(p) for p in _n5_pinned_paths()}
    N5_MANIFEST_PATH.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return _sha256(N5_MANIFEST_PATH)


def _n5_load(method: str) -> tuple[dict[str, dict[str, dict[str, float]]], dict[str, float], dict[str, dict]]:
    cells: dict[str, dict[str, dict[str, float]]] = {}
    by_ds: dict[str, dict[str, float]] = {}
    recs: dict[str, dict] = {}
    for ds in DATASETS:
        rec = json.loads((N5_LOGS / f"server_{ds}_{method}.json").read_text(encoding="utf-8"))
        resp = rec["server_response"]
        _req(rec["method"] == method and rec["dataset"] == ds, f"{method}/{ds}: method/dataset label mismatch")
        _req(rec["evidence_level"] == "development", f"{method}/{ds}: evidence level is not development")
        _req(rec.get("maps_per_group", 0) == 0 and not resp.get("maps"), f"{method}/{ds}: maps present")
        _req(rec["attempts"] == 1, f"{method}/{ds}: attempts != 1")
        ov = resp["overall"]
        _req(int(ov["n"]) == N_IMAGES[ds] == int(rec["n_images"]), f"{method}/{ds}: n mismatch")
        cells[ds] = {mk: {k: float(resp["by_group"][mk][k]) for k in METRICS} for mk in MASK_KINDS}
        for k in METRICS:
            gm = _mean([cells[ds][mk][k] for mk in MASK_KINDS])
            _req(math.isclose(gm, float(ov[k]), rel_tol=1e-9, abs_tol=1e-9), f"{method}/{ds}/{k}: overall mismatch")
        by_ds[ds] = {k: float(ov[k]) for k in METRICS}
        recs[ds] = rec
    return cells, {k: _mean([by_ds[ds][k] for ds in DATASETS]) for k in METRICS}, recs


def _boot(a: dict, b: dict, metric: str, masks: tuple[str, ...]) -> dict[str, float | int]:
    return _paired_boot_cells(
        [a[ds][mk][metric] for ds in DATASETS for mk in masks],
        [b[ds][mk][metric] for ds in DATASETS for mk in masks],
        metric,
    )


def _ci(r: dict, nd: int, unit: str = "") -> str:
    u = f" {unit}" if unit else ""
    return f"{r['diff']:+.{nd}f}{u} [{r['lo']:+.{nd}f}, {r['hi']:+.{nd}f}]"


def _infer_stats(path: Path) -> tuple[int, float]:
    rows = list(csv.DictReader(path.open(encoding="utf-8")))
    _req(all(int(r["reset_ok"]) == 1 and int(r["use_cal"]) == 1 for r in rows), f"{path.name}: integrity flags")
    return len(rows), _mean([float(r["seconds"]) for r in rows])


def check_next5_sidestudy(c_pro: dict, m_pro: dict, c_ctl8: dict, m_ctl8: dict) -> tuple[int, int, int, list[str]]:
    """Assert every number in the root README '## Side studies' section against raw logs."""
    _req(N5_MANIFEST_PATH.exists(), f"Missing manifest: {N5_MANIFEST_PATH}")
    actual_m = _sha256(N5_MANIFEST_PATH)
    _req(actual_m == N5_MANIFEST_SHA256, f"Side-study manifest SHA mismatch: {actual_m} != {N5_MANIFEST_SHA256}")
    manifest = json.loads(N5_MANIFEST_PATH.read_text(encoding="utf-8"))
    _req(sorted(manifest) == sorted(str(p.relative_to(SPIKE_DIR)) for p in _n5_pinned_paths()), "side-study manifest key set mismatch")
    for rel, expected in manifest.items():
        _req(_sha256(SPIKE_DIR / rel) == expected, f"SHA-256 mismatch for {rel}")

    c40, m40, r40 = _n5_load(N5_STACK)
    g40, mg40, rg40 = _n5_load(N5_GPCTL)

    # Same wrapper for both 40-step arms: 40 HQS steps, two frozen denoisers, trajectory stacking.
    for ds in DATASETS:
        for rec in (r40[ds], rg40[ds]):
            _req(rec["hqs_mode"] == "dpir_hqs40" and rec["dual_prior"] is True and rec["blend_mode"] == "traj_stack",
                 f"{rec['method']}/{ds}: wrapper fields differ from 40-step two-network trajectory stack")
        for key in ("hqs_mode", "dual_prior", "blend_mode", "frozen_state_dict_sha256", "aux_frozen_state_dict_sha256"):
            _req(r40[ds][key] == rg40[ds][key], f"{ds}: 40-step arms differ in {key}")
    n_steps = int(r40["kpfm"]["hqs_mode"].replace("dpir_hqs", ""))

    # Ledgers: 5 one-attempt development calls per arm, each pointing at its pinned raw log, only the 5 challenge datasets.
    n_calls = {}
    for method, led_name in N5_LEDGERS.items():
        ledger = json.loads((N5_LOGS / led_name).read_text(encoding="utf-8"))
        for row in ledger:
            _req(row["status"] == "ok" and row["attempts"] == 1 and row["method"] == method
                 and row["evidence_level"] == "development", f"Bad side-study ledger row: {row}")
            _req(_sha256(N5_LOGS / row["log_file"]) == row["log_sha256"], f"Ledger SHA mismatch: {row['log_file']}")
        _req(sorted(r["dataset"] for r in ledger) == sorted(DATASETS), f"{led_name}: datasets are not exactly the 5 development sets")
        _req(sum(int(r["n_images"]) for r in ledger) == 122, f"{led_name}: image count != 122")
        n_calls[method] = len(ledger)

    # Cutoff cells bypass the neural stage: identical to the 8-step logs.
    cut40 = max(abs(c40[ds]["cutoff"][k] - c_pro[ds]["cutoff"][k]) for ds in DATASETS for k in METRICS)
    cutg40 = max(abs(g40[ds]["cutoff"][k] - c_ctl8[ds]["cutoff"][k]) for ds in DATASETS for k in METRICS)
    _req(cut40 == 0.0 and cutg40 == 0.0, f"40-step cutoff cells differ from 8-step: {cut40}, {cutg40}")

    ALL, NC, CUT = MASK_KINDS, NONCUT_MASKS, ("cutoff",)
    n_all, n_nc, n_cut = len(DATASETS) * len(ALL), len(DATASETS) * len(NC), len(DATASETS) * len(CUT)
    p8_nc = _boot(c_pro, c_ctl8, "psnr", NC)
    p8_all = _boot(c_pro, c_ctl8, "psnr", ALL)
    s_psnr = _boot(c40, c_pro, "psnr", ALL)
    s_crps = _boot(c40, c_pro, "crps", ALL)
    g_psnr = _boot(g40, c_ctl8, "psnr", ALL)
    e = {(k, lab): _boot(c40, g40, k, ms) for k in ("psnr", "crps", "unc_err_corr", "calib_error")
         for lab, ms in (("all", ALL), ("nc", NC), ("cut", CUT))}
    _req(s_psnr["t"] == n_cut, "40-step vs 8-step ties are not exactly the 5 cutoff cells")
    for key in (("psnr", "all"), ("crps", "all"), ("unc_err_corr", "all"), ("psnr", "nc"), ("crps", "nc")):
        _req(e[key]["lo"] < 0.0 < e[key]["hi"], f"{key}: README calls this a statistical tie but 95% CI excludes 0")
    _req(e[("calib_error", "all")]["lo"] > 0.0, "calibration error: README says worse but CI includes 0")
    _req(e[("unc_err_corr", "nc")]["hi"] < 0.0, "non-cutoff u_r: README says loss but CI includes 0")
    _req(e[("psnr", "cut")]["w"] == n_cut and e[("crps", "cut")]["w"] == n_cut and e[("psnr", "cut")]["lo"] > 0.0
         and e[("crps", "cut")]["hi"] < 0.0, "cutoff advantage not 5/5 with CI excluding 0")
    _req(g_psnr["diff"] > s_psnr["diff"], "README says the wrapper lifted the GP control more than the stack")

    n8, mean8 = _infer_stats(HQS8_INFER_CSV)
    n40, mean40 = _infer_stats(N5_LOGS / N5_INFER[N5_STACK])
    ng40, meang40 = _infer_stats(N5_LOGS / N5_INFER[N5_GPCTL])
    _req(n8 == n40 == ng40 == 122, f"per-image timing rows != 122: {n8}, {n40}, {ng40}")
    cpu = list(csv.DictReader((N5_LOGS / N5_CPU_CSV).open(encoding="utf-8")))
    _req(all(r["mask_kind"] != "cutoff" and r["height"] == r["width"] == "256" and int(r["reset_ok"]) == 1 for r in cpu),
         "CPU timing rows are not all non-cutoff 256x256 with reset_ok")
    cpu_mean = _mean([float(r["seconds"]) for r in cpu])

    def wl(r: dict) -> str:
        return f"{r['w']} wins, {r['l']} losses"

    expected = [
        f"{m_pro['psnr']:.5f} dB PSNR and {m_pro['crps']:.5f} CRPS on the {n8}-image development server; {mean8:.2f} s per image on a remote GPU machine",
        f"8-step 2D Matérn Gaussian process (GP) control ({m_ctl8['psnr']:.5f} dB) across all {n_all} modality-by-mask cells ({_ci(p8_all, 5, 'dB')})",
        f"across the {n_nc} non-cutoff cells ({_ci(p8_nc, 5, 'dB')})",
        f"the 40-step wrapper runs {n_steps} noise-aware half-quadratic splitting steps with two frozen grayscale DRUNet denoisers",
        f"95% paired cell bootstrap confidence intervals, {N_BOOT:,} resamples; 0 calls on the 34-scan external split",
        f"{m40['psnr']:.5f} dB PSNR ({m40['crps']:.5f} CRPS, {m40['calib_error']:.5f} calibration error, {m40['coverage_90']:.5f} 90% coverage, {m40['unc_err_corr']:.5f} uncertainty-error correlation) vs. {m_pro['psnr']:.5f} dB PSNR ({m_pro['crps']:.5f} CRPS)",
        f"difference of {_ci(s_psnr, 5, 'dB')} ({s_psnr['w']} wins, {s_psnr['t']} cutoff ties, {s_psnr['l']} losses) and {_ci(s_crps, 6)} CRPS",
        f"reaches {mg40['psnr']:.5f} dB PSNR ({mg40['crps']:.5f} CRPS, {mg40['calib_error']:.5f} calibration error, {mg40['coverage_90']:.5f} 90% coverage, {mg40['unc_err_corr']:.5f} uncertainty-error correlation), a {_ci(g_psnr, 5, 'dB')} lift over the 8-step GP control",
        f"Across all {n_all} cells, PSNR is a statistical tie at {_ci(e[('psnr', 'all')], 5, 'dB')} ({wl(e[('psnr', 'all')])}; 95% interval crosses 0)",
        f"CRPS is a statistical tie at {_ci(e[('crps', 'all')], 6)} ({wl(e[('crps', 'all')])})",
        f"uncertainty-error correlation is a statistical tie at {_ci(e[('unc_err_corr', 'all')], 5)} ({wl(e[('unc_err_corr', 'all')])})",
        f"calibration error is worse by {_ci(e[('calib_error', 'all')], 5)}",
        f"On the {n_nc} non-cutoff cells where the 40-step wrapper runs, PSNR is a statistical tie at {_ci(e[('psnr', 'nc')], 5, 'dB')} ({wl(e[('psnr', 'nc')])})",
        f"CRPS is a statistical tie at {_ci(e[('crps', 'nc')], 6)} ({wl(e[('crps', 'nc')])})",
        f"uncertainty-error correlation loses by {_ci(e[('unc_err_corr', 'nc')], 5)} ({wl(e[('unc_err_corr', 'nc')])})",
        f"On the {n_cut} cutoff cells, the stack keeps its {_ci(e[('psnr', 'cut')], 5, 'dB')} ({e[('psnr', 'cut')]['w']} of {n_cut} cells) and {_ci(e[('crps', 'cut')], 6)} CRPS advantage",
        f"lifted the GP control more ({g_psnr['diff']:+.5f} dB) than the Stage-1 stack ({s_psnr['diff']:+.5f} dB)",
        f"takes {mean40:.1f} s per image on a remote GPU machine ({mean40:.3f} s mean across {n40} images; {meang40:.3f} s mean for the same-wrapper GP control)",
        f"and {cpu_mean:.0f} s per image on 1 CPU core ({cpu_mean:.3f} s mean across {len(cpu)} non-cutoff 256×256 images, about {cpu_mean / 60:.0f} min per image)",
        f"several development-server tries on the same {n40} images",
        f"{n_calls[N5_STACK]} development-server calls for the 40-step stack and {n_calls[N5_GPCTL]} for its same-wrapper GP control",
    ]

    readme = (REPO_DIR / "docs" / "results.md").read_text(encoding="utf-8")
    start = readme.index("\n## Side studies\n")
    end = readme.index("\n## ", start + 1)
    section = readme[start:end]
    covered = [False] * len(section)
    for s in expected:
        i = section.find(s)
        _req(i >= 0, f"README Side studies section is missing the raw-log value string: {s!r}")
        for j in range(i, i + len(s)):
            covered[j] = True
    for phrase in N5_LABEL_PHRASES:
        for mm in re.finditer(re.escape(phrase), section):
            for j in range(mm.start(), mm.end()):
                covered[j] = True
    # Every numeric token in the section must sit inside an asserted string or a named label.
    tokens = list(re.finditer(r"\d[\d,.]*", section))
    uncovered = [t.group(0) + " @ " + section[max(0, t.start() - 20):t.end() + 10].replace("\n", " ")
                 for t in tokens if not all(covered[t.start():t.end()])]
    _req(not uncovered, f"README Side studies numbers not asserted against raw logs: {uncovered}")

    lines = [
        f"  40-step stack : PSNR={m40['psnr']:.5f} CRPS={m40['crps']:.5f} CalErr={m40['calib_error']:.5f} Cov90={m40['coverage_90']:.5f} u_r={m40['unc_err_corr']:.5f} | mean={mean40:.3f}s (n={n40}) | CPU 1-core mean={cpu_mean:.3f}s (n={len(cpu)})",
        f"  40-step GP ctl: PSNR={mg40['psnr']:.5f} CRPS={mg40['crps']:.5f} CalErr={mg40['calib_error']:.5f} Cov90={mg40['coverage_90']:.5f} u_r={mg40['unc_err_corr']:.5f} | mean={meang40:.3f}s (n={ng40})",
        f"  stack40 - dpir_hqs8   : psnr {_ci(s_psnr, 5)} ({s_psnr['w']}W/{s_psnr['t']}T/{s_psnr['l']}L) crps {_ci(s_crps, 6)}",
        f"  gpctl40 - gp_ctl_hqs8 : psnr {_ci(g_psnr, 5)} ({g_psnr['w']}W/{g_psnr['t']}T/{g_psnr['l']}L)",
        f"  stack40 - gpctl40 all : psnr {_ci(e[('psnr', 'all')], 5)} crps {_ci(e[('crps', 'all')], 6)} u_r {_ci(e[('unc_err_corr', 'all')], 5)} calerr {_ci(e[('calib_error', 'all')], 5)}",
        f"  stack40 - gpctl40 nc  : psnr {_ci(e[('psnr', 'nc')], 5)} crps {_ci(e[('crps', 'nc')], 6)} u_r {_ci(e[('unc_err_corr', 'nc')], 5)}",
        f"  stack40 - gpctl40 cut : psnr {_ci(e[('psnr', 'cut')], 5)} crps {_ci(e[('crps', 'cut')], 6)} | cutoff_max_abs_diff vs 8-step = {max(cut40, cutg40):.3e}",
    ]
    return len(manifest), len(expected), len(tokens), lines


# ---------------------------------------------------------------------------
# Judge-facing docs (18 Dec rewrite): root README.md, docs/method.md, docs/experiments.md
# and the track README. (1) Every results-table row in the root README is recomputed from the
# raw server JSONs. (2) Every numeric token in these docs must appear in a document whose numbers
# the nine replays assert against raw logs (docs/results.md, SUMMARY_2PAGE.md and the per-study
# RESULTS.md files) or in this script's own recomputed values; a changed digit fails.
# (3) The "Expected output" block in the root README must be this script's real stdout.
# ---------------------------------------------------------------------------
JUDGE_DOCS = (REPO_DIR / "README.md", REPO_DIR / "docs" / "method.md", REPO_DIR / "docs" / "experiments.md",
              SPIKE_DIR / "README.md")
ASSERTED_SOURCES = (REPO_DIR / "docs" / "results.md", SPIKE_DIR / "submission_pack" / "SUMMARY_2PAGE.md",
                    SPIKE_DIR / "RESULTS.md", BETTER_DIR / "RESULTS.md", SPIKE_DIR / "v4_blocker_fixes" / "RESULTS.md",
                    SPIKE_DIR / "route_a_physics_proof" / "RESULTS.md", SPIKE_DIR / "fairness_equal_uq" / "RESULTS.md",
                    SPIKE_DIR / "drunet_fwsp" / "README.md")
TABLE_METHODS = (  # (method, directory of its five committed server JSONs)
    ("stack_gp_pnp_drunet_dpir_hqs8", NEXT_LOGS), ("gp_mlfit_pnp_drunet_dpir_hqs8", LOGS),
    ("stack_gp_pnp_drunet", BETTER_LOGS), ("pnp_drunet_v4", SPIKE_DIR / "v4_blocker_fixes" / "logs"),
    ("gp_matern_2d_mlfit", SPIKE_DIR / "v4_blocker_fixes" / "logs"), ("trust_the_fill_v4", SPIKE_DIR / "v4_blocker_fixes" / "logs"),
    ("kalman_rts_fixed", SPIKE_DIR / "logs"), ("linear", SPIKE_DIR / "logs"),
)
# Digits that are names, protocol labels, units or bibliographic data, not results. Each is
# matched as a whole phrase and removed before the token check, so a result cannot hide behind it.
JUDGE_LABEL_PHRASES = (
    "Challenge 1.27", "1.27-trust-the-fill", "Hackathon 3", "Python 3.9", "Python 3.13", "Python 3", "3.9.6",
    "8-step", "3-step", "40-step", "2D", "Matérn-3/2", "3/2", "D4", "3 x 3", "512 x 512", "Tier 1", "Tier 2",
    "V2", "V3", "v4", "Stage 2", "SHA-256", "26k", "95%", "90%", "10,000", "B=10000", "seed=20261216", "10^-10", "10^4",
    "Candidates 1 and 3", "Candidate 2", "replay_v4", "hqs8", "hqs40", "drunet_gray", "requirements-tier2",
    "MIT", "BSD-3-Clause", "UT Knoxville",
)
_NUM_RE = re.compile(r"(?<![\w.\-])[+-]?\d+(?:,\d{3})*(?:\.\d+)?(?:[eE][-+]?\d+)?")


def _doc_tokens(text: str) -> list[str]:
    text = re.sub(r"```(?:text|bibtex)\n.*?```", " ", text, flags=re.S)           # verbatim output / BibTeX
    text = re.sub(r"\]\([^)]*\)", "]", text)                                      # link and image targets
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"\b(?:doi|arXiv|PMID)[: ]\s*[\w./()-]+", " ", text)
    text = re.sub(r"`[^`\n]*/[^`\n]*`", " ", text)                                 # code spans holding paths/commands
    text = re.sub(r"^- [A-Z][^\n]*\(\d{4}\)\. \*[^\n]*$", " ", text, flags=re.M)    # reference-list lines
    text = re.sub(r"\(\d{1,2} Dec(?:ember)?(?: 2026)?, \d{2}:\d{2} CET\)", " ", text)  # timestamps
    text = re.sub(r"\b\d{1,2} Dec 2026, \d{2}:\d{2} CET\b", " ", text)
    text = re.sub(r"\b(?:et al\.|and \w+)\s*\(?,?\s*(?:19|20)\d{2}\)?", " ", text)  # author-year citations
    text = re.sub(r"\((?:19|20)\d{2}\)", " ", text)
    # Measured wall-clock times of the replay commands (machine-dependent, not results).
    text = re.sub(r"\| \d+(?:\.\d+)? s \|", "| |", text)
    text = re.sub(r"\b(?:about|takes?|take|in) \d+(?:\.\d+)?(?: to \d+(?:\.\d+)?)? s\b", " ", text)
    text = re.sub(r"\(about \d+(?:\.\d+)? s\)", " ", text)
    for ph in JUDGE_LABEL_PHRASES:
        text = text.replace(ph, " ")
    return [m.group(0).replace(",", "") for m in _NUM_RE.finditer(text)]


def _norm(tok: str) -> set[str]:
    out = set()
    for s in (tok.lstrip("+"), tok.lstrip("+").lstrip("-")):
        out.add(s)
        if "." in s:
            out.add(s.rstrip("0").rstrip("."))  # 0.440 == 0.44 (trailing zeros only, no rounding)
    return out


def check_judge_docs(printed: list[str]) -> tuple[int, int, int]:
    readme = (REPO_DIR / "README.md").read_text(encoding="utf-8")
    # (1) results-table rows: PSNR | SSIM | CRPS | Cov90, recomputed from raw server JSONs.
    allowed: set[str] = set()
    n_rows = 0
    for method, base in TABLE_METHODS:
        vals = {k: [] for k in METRICS}
        for ds in DATASETS:
            ov = json.loads((base / f"server_{ds}_{method}.json").read_text(encoding="utf-8"))["server_response"]["overall"]
            for k in METRICS:
                vals[k].append(float(ov[k]))
        m = {k: _mean(v) for k, v in vals.items()}
        cells = (f"{m['psnr']:.2f}", f"{m['ssim']:.4f}", f"{m['crps']:.4f}", f"{m['coverage_90']:.4f}")
        row = r"\|\s*" + r"\s*\|\s*".join(r"\**" + re.escape(c) + r"\**" for c in cells) + r"\s*\|"
        _req(re.search(row, readme) is not None, f"README.md results table: no row {cells} for {method}")
        allowed.update(cells)
        for k in METRICS:
            allowed.update({f"{m[k]:.2f}", f"{m[k]:.3f}", f"{m[k]:.4f}", f"{m[k]:.5f}"})
        n_rows += 1
    # (2) every numeric token is asserted elsewhere or recomputed here.
    for src in ASSERTED_SOURCES:
        for tok in _doc_tokens(src.read_text(encoding="utf-8")) + _NUM_RE.findall(src.read_text(encoding="utf-8")):
            allowed.update(_norm(tok.replace(",", "")))
    for line in printed:
        for tok in _NUM_RE.findall(line):
            allowed.update(_norm(tok.replace(",", "")))
    n_tok = 0
    bad: list[str] = []
    for doc in JUDGE_DOCS:
        for tok in _doc_tokens(doc.read_text(encoding="utf-8")):
            n_tok += 1
            if not (_norm(tok) & allowed):
                bad.append(f"{doc.relative_to(REPO_DIR)}:{tok}")
    _req(not bad, f"judge-doc numbers not found in any raw-asserted source: {bad}")
    # (3) README "Expected output" block equals this run's stdout (timing line by format only).
    blocks = re.findall(r"```text\n(.*?)```", readme, flags=re.S)
    _req(len(blocks) == 1, f"README.md: expected 1 text output block, found {len(blocks)}")
    n_out = 0
    for line in blocks[0].splitlines():
        if line.strip() in ("", "..."):
            continue
        if line.startswith("REPLAY GP CTL HQS8 PASSED"):
            _req(re.fullmatch(r"REPLAY GP CTL HQS8 PASSED \(\d+\.\d+s, pure stdlib\)", line) is not None, f"README output: {line!r}")
        else:
            _req(line in printed, f"README expected-output line not printed by this run: {line!r}")
        n_out += 1
    return n_rows, n_tok, n_out


def check_beyond_accuracy() -> str:
    """Recompute every number in the README 'Beyond accuracy' list from the raw per-scan timing CSVs (anchored)."""
    with (SPIKE_DIR / "v4_blocker_fixes" / "logs" / "cpu_timing_122_per_image.csv").open(newline="", encoding="utf-8") as fh:
        t1 = {(r["source_id"], r["mask_kind"]): float(r["seconds"]) for r in csv.DictReader(fh)}
    with (BETTER_DIR / "logs" / "gp_mlfit_cpu_timing_15img.csv").open(newline="", encoding="utf-8") as fh:
        gp_rows = list(csv.DictReader(fh))
    _req(len(t1) == 122, f"Tier 1 timing CSV: expected 122 scans, got {len(t1)}")
    _req(all(r["threads"] == "1" for r in gp_rows), "GP timing CSV: every row must be single-threaded")
    gp = {(r["source_id"], r["mask_kind"]): float(r["seconds"]) for r in gp_rows}
    _req(len(gp) == 15 and all(k in t1 for k in gp), "GP timing CSV: expected 15 scans, all present in the Tier 1 CSV")
    a, b = [t1[k] for k in gp], [gp[k] for k in gp]
    med_a, med_b = statistics.median(a), statistics.median(b)
    n_fast = sum(x < y for x, y in zip(a, b))
    t1v = list(t1.values())
    want = (f"all {len(t1v)} scans", f"{statistics.mean(t1v):.2f} s mean per scan", f"{max(t1v):.2f} s for the slowest scan",
            f"{sum(t1v):.1f} s in total", f"same {len(gp)} scans", f"{med_a:.3f} s median per scan", f"against {med_b:.3f} s for the GP",
            f"about {med_b / med_a:.1f}x faster by median", f"faster on {n_fast} of the {len(gp)} scans")
    readme = (REPO_DIR / "README.md").read_text(encoding="utf-8")
    sec = re.search(r"\n\*\*Beyond accuracy\*\* \(development benchmark;[^\n]*\n\n((?:- [^\n]*\n)+)", readme)
    _req(sec is not None, "README.md: 'Beyond accuracy' list not found")
    body = sec.group(1)
    for w in want:
        _req(w in body, f"README 'Beyond accuracy': missing recomputed string {w!r}")
    recomputed = set(re.findall(r"\d+(?:\.\d+)?", " ".join(want)))
    stray = [tok for tok in re.findall(r"(?<![\w.])\d+(?:\.\d+)?", body) if tok not in recomputed | {"1", "2"}]  # labels: "Tier 1", the "2D" in the GP's name
    _req(not stray, f"README 'Beyond accuracy': numbers not recomputed from the timing CSVs: {stray}")
    _req(f"about {med_b / med_a:.1f}x faster by median on the same {len(gp)} scans" in readme, "README Results: GP speed ratio must match the paired 15-scan medians")
    return (f"  Beyond accuracy: Tier 1 n={len(t1v)} mean={statistics.mean(t1v):.2f}s max={max(t1v):.2f}s total={sum(t1v):.1f}s | "
            f"paired {len(gp)} scans: Tier 1 median={med_a:.3f}s vs GP {med_b:.3f}s ({med_b / med_a:.1f}x), faster on {n_fast}/{len(gp)}")


def check_valency_section() -> str:
    """Recompute the README Valency MCP (Bond) counts from the committed call log docs/valency/bond-calls.md (anchored)."""
    log = (REPO_DIR / "docs" / "valency" / "bond-calls.md").read_text(encoding="utf-8")
    rows = re.findall(r"^\| (\d+) \| \d{4}-\d{2}-\d{2} [^|]*\| `[a-z_]+` \|[^\n]*$", log, flags=re.M)
    _req([int(r) for r in rows] == list(range(1, len(rows) + 1)), f"bond-calls.md: call rows not numbered 1..n: {rows}")
    hdr = re.search(r"\*\*Calls recorded:\*\* (\d+) \((\d+) assigned directly to Challenge 1\.27; (\d+) call filed as unclear", log)
    _req(hdr is not None, "bond-calls.md: 'Calls recorded' header not found")
    n, n_127, n_unclear = (int(x) for x in hdr.groups())
    _req(n == len(rows) == n_127 + n_unclear, f"bond-calls.md: header {n} = {n_127} + {n_unclear} must equal {len(rows)} table rows")
    _req("**Runtime usage:** **None.**" in log, "bond-calls.md: runtime usage must be recorded as None")
    table = [ln for ln in log.splitlines() if re.match(r"^\| \d+ \|", ln)]
    hits = {pid: sum(pid in ln for ln in table) for pid in ("2609.10638", "2507.14760", "2207.10984")}
    readme = (REPO_DIR / "README.md").read_text(encoding="utf-8")
    sec = re.search(r"\n## How Valency MCP \(Bond\) shaped this work\n(.*?)\n## ", readme, flags=re.S)
    _req(sec is not None, "README.md: Valency MCP (Bond) section not found")
    body = sec.group(1)
    want = [f"for {n} lookups ({n_127} filed under Challenge 1.27 and {n_unclear} filed as unclear",
            f"**Reddy and Kalinin (2026)**, returned by {hits['2609.10638']} of the {n} lookups",
            f"**Ye et al. (2025)**, returned by {hits['2507.14760']} of the {n} lookups",
            f"**Robinson et al. (2022)**, returned by {hits['2207.10984']} of the {n} lookups"]
    for w in want:
        _req(w in body, f"README Valency section: missing recomputed string {w!r}")
    # Worked example: lookup row, quoted search, first returned paper, and the result against the
    # baseline it led to (8-step default vs Kalman-RTS, recomputed from the raw by_group server JSONs).
    ex_row = next(ln for ln in table if "2609.10638" in ln)
    ex_cells = [c.strip() for c in ex_row.strip().strip("|").split("|")]
    ex_idx, ex_query, ex_papers = int(ex_cells[0]), ex_cells[3], ex_cells[4].split("<br>")
    _req("2609.10638" in ex_papers[0], "bond-calls.md: worked-example paper must be the first one returned")
    cell_psnr = {}
    for meth, base in (("stack_gp_pnp_drunet_dpir_hqs8", NEXT_LOGS), ("kalman_rts_fixed", SPIKE_DIR / "logs")):
        for ds in DATASETS:
            grp = json.loads((base / f"server_{ds}_{meth}.json").read_text(encoding="utf-8"))["server_response"]["by_group"]
            for mk in MASK_KINDS:
                cell_psnr[(meth, ds, mk)] = float(grp[mk]["psnr"])
    diffs = [cell_psnr[("stack_gp_pnp_drunet_dpir_hqs8", ds, mk)] - cell_psnr[("kalman_rts_fixed", ds, mk)] for ds in DATASETS for mk in MASK_KINDS]
    n_win = sum(d > 0 for d in diffs)
    want += [f"**Worked example** (lookup {ex_idx} of the {n} in the call log):",
             f'**Search question:** "{ex_query}".',
             f"**Paper returned (first of {len(ex_papers)}):** Reddy and Kalinin (2026)",
             "arXiv:2609.10638",
             f"beats it by {_mean(diffs):+.2f} dB PSNR averaged across all {len(diffs)} modality-mask cells and wins {n_win} of {len(diffs)} cells"]
    for w in want[-5:]:
        _req(w in body, f"README Valency worked example: missing recomputed string {w!r}")
    prose = re.sub(r"\]\([^)]*\)", "]", body)
    allowed = set(re.findall(r"\d+(?:\.\d+)?", " ".join(want))) | {"2", "8", "90"}  # labels: "2D", "8-step", "90% coverage"
    stray = [tok for tok in re.findall(r"(?<![\w.])\d+(?:\.\d+)?", prose) if tok not in allowed]
    _req(not stray, f"README Valency section: numbers not recomputed from bond-calls.md: {stray}")
    return (f"  Valency MCP (Bond): {n} lookups ({n_127} for 1.27 + {n_unclear} unclear), runtime use none; "
            f"papers returned by {hits['2609.10638']}/{hits['2507.14760']}/{hits['2207.10984']} lookups | "
            f"worked example: lookup {ex_idx}, 8-step vs Kalman-RTS {_mean(diffs):+.2f} dB over {len(diffs)} cells, {n_win} wins")


def check_valency_ledger() -> str:
    """docs/valency/bond-calls.md is the record: every Bond paper, lookup number, tool and count in the
    ledger, the README Bond section and the docs/results.md literature list must match it exactly."""
    log = (REPO_DIR / "docs" / "valency" / "bond-calls.md").read_text(encoding="utf-8")
    rows: dict[int, tuple[str, str]] = {}
    for ln in log.splitlines():
        m = re.match(r"^\| (\d+) \| [^|]+\| `([a-z_]+)` \| [^|]* \| (.*) \|$", ln)
        if m:
            rows[int(m.group(1))] = (m.group(2), m.group(3))
    n = int(re.search(r"\*\*Calls recorded:\*\* (\d+)", log).group(1))
    _req(n == len(rows) and sorted(rows) == list(range(1, n + 1)), f"bond-calls.md: {n} calls declared, rows {sorted(rows)}")
    led = (REPO_DIR / "docs" / "valency-ledger.md").read_text(encoding="utf-8")
    _req(f"It holds {n} lookups (numbered 1 to {n})" in led and f"any of the {n} Bond lookups" in led, f"valency-ledger.md: lookup count must be {n}")
    _req(led.count("## Papers returned by Bond lookups") == 1 and led.count("## Other literature (not from Bond)") == 1, "valency-ledger.md: section headings")
    bond_sec, other_sec = led.split("## Papers returned by Bond lookups")[1].split("## Other literature (not from Bond)")
    n_rows = 0
    for ln in bond_sec.splitlines():
        if not ln.startswith("| ") or ln.startswith("| Paper"):
            continue
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        ids = re.findall(r"`arXiv:(\d{4}\.\d{5})`|PMID `(\d+)`", cells[0])
        _req(len(ids) == 1, f"valency-ledger.md: Bond row needs exactly one arXiv ID or PMID: {cells[0][:80]}")
        pid = ids[0][0] or ids[0][1]
        listed = [(int(i), tool) for i, tool in re.findall(r"(\d+): `([a-z_]+)`", cells[1])]
        actual = [(i, rows[i][0]) for i in sorted(rows) if pid in rows[i][1]]
        _req(listed == actual, f"valency-ledger.md: {pid} lookups {listed} != call log {actual}")
        title = re.search(r"\*([^*]+)\*", cells[0].replace("**", "")).group(1)
        _req(all(title in rows[i][1] for i, _ in actual), f"valency-ledger.md: title {title!r} not as returned by Bond")
        n_rows += 1
    _req(n_rows > 0, "valency-ledger.md: no Bond rows")
    other_ids = re.findall(r"arXiv:(\d{4}\.\d{5})|doi:(10\.[^`\s]+)|PMID `(\d+)`", other_sec)
    for tup in other_ids:
        oid = next(x for x in tup if x)
        _req(oid not in log, f"valency-ledger.md: {oid} is in the Bond call log but listed under Other literature")
    readme = (REPO_DIR / "README.md").read_text(encoding="utf-8")
    sec = re.search(r"\n## How Valency MCP \(Bond\) shaped this work\n(.*?)\n## ", readme, flags=re.S).group(1)
    names = re.findall(r"\*\*([A-Z][^*]*\(\d{4}\))\*\*", sec)
    _req(len(names) >= 3, f"README Bond section: expected cited papers, found {names}")
    for nm in names:
        _req(f"**{nm}**" in bond_sec, f"README Bond section cites {nm}, which is not a Bond row of the ledger")
    res = (REPO_DIR / "docs" / "results.md").read_text(encoding="utf-8")
    lit = res.split("## Literature used")[1].split("\n## ")[0]
    res_ids = [a or b for a, b in re.findall(r"\[arXiv:(\d{4}\.\d{5})\]|\[PMID (\d+)\]", lit)]
    _req(res_ids and all(any(i in rows[k][1] for k in rows) for i in res_ids), f"docs/results.md literature IDs not all in the Bond log: {res_ids}")
    return (f"  Valency ledger: {n_rows} Bond rows match the {n}-lookup call log (lookup, tool, title); "
            f"{len(other_ids)} other-literature IDs absent from the log; README papers {len(names)}/{len(names)} and results.md IDs {len(res_ids)}/{len(res_ids)} traced")


class _Tee:
    def __init__(self, stream):
        self.stream, self.buf = stream, []

    def write(self, s: str) -> int:
        self.buf.append(s)
        return self.stream.write(s)

    def flush(self) -> None:
        self.stream.flush()

    def lines(self) -> list[str]:
        return "".join(self.buf).splitlines()


def main() -> None:
    ap = argparse.ArgumentParser(description="Pure-stdlib replay for 8-step equal-wrapper GP control.")
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--pin", action="store_true")
    ap.add_argument("--pin-sidestudy", action="store_true")
    args = ap.parse_args()

    t0 = time.perf_counter()
    tee = _Tee(sys.stdout)
    sys.stdout = tee
    n_hyg = check_hygiene()
    print(f"[hygiene] PASS: 0 forbidden strings across {n_hyg} files")

    if args.pin:
        m_sha = write_manifest()
        print(f"[pin] wrote {MANIFEST_PATH.name} (sha256={m_sha})")
        return
    if args.pin_sidestudy:
        m_sha = write_n5_manifest()
        print(f"[pin] wrote {N5_MANIFEST_PATH.name} (sha256={m_sha})")
        return

    n_pin = verify_manifest()
    print(f"[manifest] PASS: verified {n_pin} pinned SHA-256 digests in {MANIFEST_PATH.name} (manifest={MANIFEST_SHA256[:12]}...)")

    ledger = json.loads(SERVER_LEDGER.read_text(encoding="utf-8"))
    _req(len(ledger) == 5, f"Expected 5 server ledger rows, got {len(ledger)}")
    for row in ledger:
        _req(
            row["status"] == "ok" and row["attempts"] == 1 and row["method_commit"] == FROZEN_CTL_COMMIT,
            f"Bad server ledger row: {row}",
        )
        _req(_sha256(LOGS / row["log_file"]) == row["log_sha256"], f"Ledger SHA mismatch: {row['log_file']}")

    c_ctl8, m_ctl8 = _load_server_method(METHOD_NAME)
    c_ctl3, m_ctl3 = _load_server_method(CONTROL_3STEP)
    c_pro, m_pro = _load_server_method(PROMOTED_NAME)

    cutoff_max_diff = max(
        abs(c_ctl8[ds]["cutoff"][k] - c_ctl3[ds]["cutoff"][k])
        for ds in DATASETS for k in METRICS
    )
    _req(cutoff_max_diff == 0.0, f"Cutoff diff non-zero: {cutoff_max_diff}")

    inf_rows = list(csv.DictReader(INFER_CSV.open(encoding="utf-8")))
    _req(len(inf_rows) == 122, f"Expected 122 infer rows, got {len(inf_rows)}")
    r_ok = sum(int(r["reset_ok"]) for r in inf_rows)
    u_ok = sum(int(r["use_cal"]) for r in inf_rows)
    _req(r_ok == 122 and u_ok == 122, f"Integrity fail: reset_ok={r_ok}, use_cal={u_ok}")
    at_b = sum(int(r["at_bound_px"]) for r in inf_rows)
    tot_m = sum(int(r["n_missing"]) for r in inf_rows)
    mean_s = _mean([float(r["seconds"]) for r in inf_rows])
    med_s = statistics.median([float(r["seconds"]) for r in inf_rows])

    n_bl = 0
    for bl in (REPO_DIR / "BLIND_LOOKS.md", BETTER_DIR / "BLIND_LOOKS.md"):
        txt = bl.read_text(encoding="utf-8")
        for needle in (FROZEN_CTL_COMMIT, METHOD_NAME, "server_query_log_gp_ctl_hqs8.json"):
            _req(needle in txt, f"{bl.relative_to(REPO_DIR)}: missing {needle}")
            n_bl += 1

    boot_p8 = {
        k: _paired_boot_cells(
            [c_pro[ds][mk][k] for ds in DATASETS for mk in MASK_KINDS],
            [c_ctl8[ds][mk][k] for ds in DATASETS for mk in MASK_KINDS],
            k,
        )
        for k in METRICS
    }
    boot_nc = _paired_boot_cells(
        [c_pro[ds][mk]["psnr"] for ds in DATASETS for mk in NONCUT_MASKS],
        [c_ctl8[ds][mk]["psnr"] for ds in DATASETS for mk in NONCUT_MASKS],
        "psnr",
    )
    boot_cut = _paired_boot_cells(
        [c_pro[ds]["cutoff"]["psnr"] for ds in DATASETS],
        [c_ctl8[ds]["cutoff"]["psnr"] for ds in DATASETS],
        "psnr",
    )
    crps_pct = 100.0 * abs(boot_p8["crps"]["diff"]) / m_ctl8["crps"]
    _req(boot_p8["psnr"]["lo"] > 0.0, f"Equal-wrapper 8-step PSNR CI lo <= 0: {boot_p8['psnr']}")
    _req(boot_p8["unc_err_corr"]["lo"] < 0.0 < boot_p8["unc_err_corr"]["hi"], "u_r 95% CI should span 0 (tie)")

    # Judge-pack doc-parity assertions for equal-wrapper 8-step GP control
    d_p = re.escape(f"{boot_p8['psnr']['diff']:+.2f} [{boot_p8['psnr']['lo']:+.2f}, {boot_p8['psnr']['hi']:+.2f}]")
    d_pd = re.escape(f"{boot_p8['psnr']['diff']:+.2f} dB [{boot_p8['psnr']['lo']:+.2f}, {boot_p8['psnr']['hi']:+.2f}]")
    d_nc = re.escape(f"{boot_nc['diff']:+.3f} dB")
    d_cut = re.escape(f"{boot_cut['diff']:+.3f} dB")
    d_ss = re.escape(f"{boot_p8['ssim']['diff']:+.4f} SSIM")
    d_cr = re.escape(f"{boot_p8['crps']['diff']:+.5f} CRPS")
    d_ur = re.escape(f"{boot_p8['unc_err_corr']['diff']:+.4f} [{boot_p8['unc_err_corr']['lo']:+.4f}, {boot_p8['unc_err_corr']['hi']:+.4f}]")

    n_doc = 0
    su_txt = (SPIKE_DIR / "submission_pack" / "SUMMARY_2PAGE.md").read_text(encoding="utf-8")
    # SUMMARY after the readable-127 rewrite: Table 1 control row, Table 2 paired row, short prose.
    for pat in (
        rf"8-step GP \+ DRUNet \(no physics\) \| {m_ctl8['psnr']:.2f} \| {m_ctl8['ssim']:.4f} \| {m_ctl8['crps']:.4f} \| {m_ctl8['coverage_90']:.4f}",
        rf"8-step GPU headline vs 8-step GP \+ DRUNet \(no physics\)\*\* \| 122 development scans \| "
        + re.escape(f"**{boot_p8['psnr']['diff']:+.2f}** | [{boot_p8['psnr']['lo']:+.2f}, {boot_p8['psnr']['hi']:+.2f}] | {boot_p8['psnr']['w']}/30"),
        rf"raising PSNR by {re.escape(format(boot_p8['psnr']['diff'], '+.2f'))} dB overall and {d_cut} on cutoffs",
    ):
        _req(re.search(pat, su_txt) is not None, f"SUMMARY_2PAGE.md equal-wrapper 8-step check failed: {pat}")
        n_doc += 1

    # Root README headline table: the equal-wrapper 8-step control row (all 9 metrics, 4 decimals; PSNR 2 decimals)
    rd_txt = (REPO_DIR / "docs" / "results.md").read_text(encoding="utf-8")
    row = (rf"\| \*\*Equal-wrapper 8-step control \(`gp_mlfit_pnp_drunet_dpir_hqs8`\)\*\* \|[^\n]*\| `{m_ctl8['psnr']:.2f}` \| `{m_ctl8['ssim']:.4f}` \| "
           rf"`{m_ctl8['nrmse']:.4f}` \| `{m_ctl8['nmae']:.4f}` \| `{m_ctl8['pearson']:.4f}` \| `{m_ctl8['crps']:.4f}` \| `{m_ctl8['calib_error']:.4f}` \| "
           rf"`{m_ctl8['coverage_90']:.4f}` \| `{m_ctl8['unc_err_corr']:.4f}` \|")
    _req(re.search(row, rd_txt) is not None, f"README.md missing equal-wrapper 8-step control row: {row}")
    n_doc += 1

    vs_txt = (SPIKE_DIR / "submission_pack" / "VIDEO_SCRIPT_120S.md").read_text(encoding="utf-8")
    _req(
        # read-aloud text (voice pass a24382e): numbers are spelled out
        re.search(rf"beats the same pipeline without physics by {_spoken(format(boot_p8['psnr']['diff'], '.2f'))}\.", vs_txt) is not None,
        "VIDEO_SCRIPT_120S.md missing equal-wrapper 8-step GP control comparison",
    )
    n_doc += 1

    fb_txt = (SPIKE_DIR / "submission_pack" / "FORM_BLURB.md").read_text(encoding="utf-8")
    _req(
        re.search(rf"equal-depth no-physics control by \+{boot_p8['psnr']['diff']:.2f} dB", fb_txt) is not None,
        "FORM_BLURB.md missing equal-wrapper 8-step GP control comparison",
    )
    n_doc += 1

    print("\n== 8-Step Equal-Wrapper Control Macro Summary (122-img dev server, development) ==")
    print(f"  dpir_hqs8     : PSNR={m_pro['psnr']:.5f} SSIM={m_pro['ssim']:.5f} CRPS={m_pro['crps']:.5f} CalErr={m_pro['calib_error']:.5f} Cov90={m_pro['coverage_90']:.5f} u_r={m_pro['unc_err_corr']:.5f}")
    print(f"  gp_ctl_hqs8   : PSNR={m_ctl8['psnr']:.5f} SSIM={m_ctl8['ssim']:.5f} CRPS={m_ctl8['crps']:.5f} CalErr={m_ctl8['calib_error']:.5f} Cov90={m_ctl8['coverage_90']:.5f} u_r={m_ctl8['unc_err_corr']:.5f}")
    print(f"  gp_ctl_3step  : PSNR={m_ctl3['psnr']:.5f} SSIM={m_ctl3['ssim']:.5f} CRPS={m_ctl3['crps']:.5f} CalErr={m_ctl3['calib_error']:.5f} Cov90={m_ctl3['coverage_90']:.5f} u_r={m_ctl3['unc_err_corr']:.5f}")

    print(f"\n== dpir_hqs8 - gp_ctl_hqs8 (8-step equal-wrapper) (B={N_BOOT}, seed={SERVER_BOOT_SEED}) ==")
    for k in METRICS:
        r = boot_p8[k]
        print(f"  {k:14s}: {r['diff']:+.5f} [{r['lo']:+.5f}, {r['hi']:+.5f}] ({r['w']}W/{r['t']}T/{r['l']}L)")

    print(
        f"\n== Control Runtime, Integrity & Judge-Pack Docs ==\n"
        f"  n=122 reset_ok={r_ok}/122 use_cal={u_ok}/122 mean={mean_s:.3f}s median={med_s:.3f}s | at_bound={at_b}/{tot_m:,}\n"
        f"  cutoff_max_abs_diff (gp_ctl_hqs8 vs gp_ctl_3step) = {cutoff_max_diff:.3e}\n"
        f"  BLIND_LOOKS checks passed: {n_bl}/6 | judge-pack doc assertions passed: {n_doc}/{n_doc}"
    )
    n5_pin, n5_str, n5_tok, n5_lines = check_next5_sidestudy(c_pro, m_pro, c_ctl8, m_ctl8)
    print(
        f"\n== README Side Studies: 40-step two-network stack & same-wrapper 40-step GP control (122-img dev server, development) ==\n"
        f"  side-study manifest: {n5_pin} pinned raw logs (manifest={N5_MANIFEST_SHA256[:12]}...) | 10 server logs, 2 ledgers x 5 calls"
    )
    for line in n5_lines:
        print(line)
    print(f"  README Side studies: {n5_str} value strings matched; {n5_tok}/{n5_tok} numeric tokens asserted or named labels")
    if args.replay:
        print(check_beyond_accuracy())
        print(check_valency_section())
        print(check_valency_ledger())
        n_rows, n_tok, n_out = check_judge_docs(tee.lines())
        print(f"  Judge docs: {n_rows} README table rows recomputed from server JSONs; {n_tok} numeric tokens traced to raw-asserted sources; {n_out} expected-output lines match this run")
    dt = time.perf_counter() - t0
    print(f"REPLAY GP CTL HQS8 PASSED ({dt:.2f}s, pure stdlib)")


if __name__ == "__main__":
    main()
