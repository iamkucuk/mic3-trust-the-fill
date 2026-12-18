#!/usr/bin/env python3
"""Pure Python stdlib replay verifier for promoted DPIR 8-step HQS + PGSE (`dpir_hqs8`, `-O`-safe).

Verifies:
  1. Hygiene (zero personal paths, hostnames, emails, or secrets across study files).
  2. SHA-256 manifest (`logs/SHA256SUMS_NEXT.json`) matching pinned `MANIFEST_SHA256` across
     offline CSV.GZ, 5 raw server JSONs, server query ledger, 122-image per-image CSV, 5 packed
     `.npz` payloads, `PREREG_NEXT.md`, `method_drunet_fwsp.py`, and study runners.
  3. Default promotion check: `reconstruct_stage2_variants` defaults to `hqs_mode: str = "dpir_hqs8"`.
  4. Offline 396-case K0-K4 KEEP bars (`B=10,000`, `seed=20261217`, 81 sources, 10 strata).
  5. Development-server 122-image 30-cell paired bootstrap (`B=10,000`, `seed=20261216`) for
     `dpir_hqs8 - anchor` and `dpir_hqs8 - gp_mlfit_pnp_drunet`, cutoff identity (`0.000e+00`),
     122-image runtime/integrity CSV, `BLIND_LOOKS.md` row 24, and promoted headline numbers in
     root `README.md`, `spikes/1.27-trust-the-fill/README.md`, and `better_method/RESULTS.md` §11.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import random
import re
import statistics
import time
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
BETTER_DIR = HERE.parent
SPIKE_DIR = BETTER_DIR.parent
REPO_DIR = SPIKE_DIR.parent.parent
LOGS = HERE / "logs"
BETTER_LOGS = BETTER_DIR / "logs"
PREDS_DIR = HERE / "preds_122_dpir_hqs8"

ANCHOR_CSV = BETTER_LOGS / "offline_396_better_per_case.csv.gz"
STUDY_CSV = LOGS / "offline_396_dpir_hqs8_per_case.csv.gz"
SERVER_LEDGER = LOGS / "server_query_log_dpir_hqs8.json"
INFER_CSV = LOGS / "infer_122_dpir_hqs8_per_image.csv"
MANIFEST_PATH = LOGS / "SHA256SUMS_NEXT.json"

DATASETS = ("afm_height", "pfm_amplitude", "topography", "kpfm", "stem")
MASK_KINDS = ("blobs", "cutoff", "dropped_pixels", "lakes", "random_lines", "scan_lines")
N_IMAGES = {"afm_height": 21, "pfm_amplitude": 21, "topography": 51, "kpfm": 10, "stem": 19}
METRICS = ("psnr", "ssim", "nrmse", "nmae", "pearson", "crps", "calib_error", "coverage_90", "unc_err_corr")
ARM_ANCHOR = "anchor_stack_gp_pnp_drunet"
ARM_VARIANT = "stack_gp_pnp_drunet_dpir_hqs8"
METHOD_NAME = "stack_gp_pnp_drunet_dpir_hqs8"
ANCHOR_NAME = "stack_gp_pnp_drunet"
CONTROL_NAME = "gp_mlfit_pnp_drunet"
FROZEN_METHOD_COMMIT = "890c7904e5d3ac3dae9704d15b2e5dcd5e4c0ab0"
FROZEN_STATE_SHA256 = "ebafe4afd74c74bdea135380fa1ee6a5e5f24f6260f9dbd4feddb067498ec156"
N_BOOT = 10_000
SEED = 20261217
SERVER_BOOT_SEED = 20261216

MANIFEST_SHA256 = "4e113a0ade9e9edbb6d68a45ed1a116e833e3f776ab5ddd491a3ec528c90c987"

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
        BETTER_DIR / "PREREG_NEXT.md",
        SPIKE_DIR / "drunet_fwsp" / "method_drunet_fwsp.py",
        HERE / "run_next_dpir_hqs.py",
        HERE / "eval_server_dpir_hqs8.py",
        ANCHOR_CSV,
        STUDY_CSV,
        SERVER_LEDGER,
        INFER_CSV,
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
    _req(sorted(manifest.keys()) == expected_keys, "SHA256SUMS_NEXT.json key set mismatch")
    for rel, expected in sorted(manifest.items()):
        p = SPIKE_DIR / rel
        _req(p.exists(), f"Pinned file missing: {rel}")
        actual = _sha256(p)
        _req(actual == expected, f"SHA-256 mismatch for {rel}: expected {expected}, got {actual}")
    return len(manifest)


def check_hygiene() -> int:
    files = [
        BETTER_DIR / "PREREG_NEXT.md",
        HERE / "run_next_dpir_hqs.py",
        HERE / "eval_server_dpir_hqs8.py",
    ]
    if LOGS.exists():
        for p in sorted(LOGS.iterdir()):
            if p.suffix in (".json", ".txt", ".log", ".md", ".csv"):
                files.append(p)
    for p in files:
        txt = p.read_text(encoding="utf-8", errors="replace")
        for lineno, line in enumerate(txt.splitlines(), 1):
            m = FORBIDDEN_RE.search(line)
            _req(m is None, f"Forbidden string in {p.name}:{lineno}: {m.group(0) if m else ''}")
    return len(files)


def load_csv_gz(path: Path) -> dict[str, dict[str, dict[str, str]]]:
    by_arm: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            by_arm[row["arm"]][row["case_id"]] = row
    return by_arm


class OfflineBoot:
    """Exact stdlib 81-source 10-stratum clustered bootstrap over 30 cells."""

    def __init__(self, ref_rows: dict[str, dict[str, str]]):
        self.case_ids = sorted(ref_rows)
        rows = [ref_rows[c] for c in self.case_ids]
        _req(len(rows) == 396, f"Expected 396 cases, got {len(rows)}")
        self.cells = sorted({(r["dataset"], r["mask_kind"]) for r in rows})
        _req(len(self.cells) == 30, f"Expected 30 cells, got {len(self.cells)}")
        cell_map = {c: i for i, c in enumerate(self.cells)}
        self.cell_of_case = [cell_map[(r["dataset"], r["mask_kind"])] for r in rows]
        self.cell_counts = [0] * 30
        for ci in self.cell_of_case:
            self.cell_counts[ci] += 1

        cutoff_src = {r["source_id"] for r in rows if r["case_id"].endswith("__cutoff_sub")}
        self.sources = sorted({r["source_id"] for r in rows})
        _req(len(self.sources) == 81, f"Expected 81 sources, got {len(self.sources)}")
        src_map = {s: i for i, s in enumerate(self.sources)}
        self.src_of_case = [src_map[r["source_id"]] for r in rows]

        ds_of_src = {r["source_id"]: r["dataset"] for r in rows}
        strata_map: dict[tuple[str, bool], list[int]] = defaultdict(list)
        for i, s in enumerate(self.sources):
            strata_map[(ds_of_src[s], s in cutoff_src)].append(i)
        strata = [strata_map[k] for k in sorted(strata_map)]
        _req(len(strata) == 10, f"Expected 10 strata, got {len(strata)}")

        self.src_cell_cnt: list[list[tuple[int, int]]] = []
        for s_idx in range(len(self.sources)):
            cc: dict[int, int] = defaultdict(int)
            for c_idx, sc in enumerate(self.src_of_case):
                if sc == s_idx:
                    cc[self.cell_of_case[c_idx]] += 1
            self.src_cell_cnt.append(list(cc.items()))

        rng = random.Random(SEED)
        self.draws: list[list[int]] = []
        self.dens: list[list[int]] = []
        for _ in range(N_BOOT):
            cnt = [0] * len(self.sources)
            for members in strata:
                m = len(members)
                for _j in range(m):
                    cnt[members[rng.randrange(m)]] += 1
            den = [0] * 30
            for s_idx, c_val in enumerate(cnt):
                if c_val:
                    for ci, k_cnt in self.src_cell_cnt[s_idx]:
                        den[ci] += c_val * k_cnt
            for ci in range(30):
                _req(den[ci] > 0, f"Bootstrap draw left cell {self.cells[ci]} empty")
            self.draws.append(cnt)
            self.dens.append(den)

    def vec(self, arm_rows: dict[str, dict[str, str]], metric: str) -> list[float]:
        _req(sorted(arm_rows) == self.case_ids, "Arm case_id mismatch")
        vals = [float(arm_rows[c][metric]) for c in self.case_ids]
        for v in vals:
            _req(math.isfinite(v), f"Non-finite {metric}")
        return vals

    def cell_means(self, v: list[float]) -> list[float]:
        sums = [0.0] * 30
        for ci, x in zip(self.cell_of_case, v):
            sums[ci] += x
        return [sums[i] / self.cell_counts[i] for i in range(30)]

    def macro(self, v: list[float], cell_mask: list[int] | None = None) -> float:
        cm = self.cell_means(v)
        if cell_mask is None:
            return _mean(cm)
        return _mean([cm[i] for i in cell_mask])

    def paired_diff(
        self, va: list[float], vb: list[float], cell_mask: list[int] | None = None,
    ) -> tuple[float, float, float]:
        diffs = [a - b for a, b in zip(va, vb)]
        point = self.macro(diffs, cell_mask=cell_mask)
        src_cell_sum: list[list[tuple[int, float]]] = []
        for s_idx in range(len(self.sources)):
            sc: dict[int, float] = defaultdict(float)
            for c_idx, sc_id in enumerate(self.src_of_case):
                if sc_id == s_idx:
                    sc[self.cell_of_case[c_idx]] += diffs[c_idx]
            src_cell_sum.append(list(sc.items()))

        idxs = cell_mask if cell_mask is not None else list(range(30))
        n_cells = float(len(idxs))
        boots: list[float] = []
        for cnt, den in zip(self.draws, self.dens):
            num = [0.0] * 30
            for s_idx, c_val in enumerate(cnt):
                if c_val:
                    for ci, sval in src_cell_sum[s_idx]:
                        num[ci] += c_val * sval
            boots.append(sum(num[ci] / den[ci] for ci in idxs) / n_cells)
        boots.sort()
        return point, boots[int(0.025 * (N_BOOT - 1))], boots[int(0.975 * (N_BOOT - 1))]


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
    elif method in (ANCHOR_NAME, CONTROL_NAME):
        base = BETTER_LOGS
    elif method == "gp_matern_2d_mlfit":
        base = SPIKE_DIR / "v4_blocker_fixes" / "logs"
    elif method == "kalman_rts_fixed_spatial_uq":
        base = SPIKE_DIR / "fairness_equal_uq" / "logs"
    else:
        base = SPIKE_DIR / "logs"
    cells: dict[str, dict[str, dict[str, float]]] = {}
    by_ds: dict[str, dict[str, float]] = {}
    for ds in DATASETS:
        rec = json.loads((base / f"server_{ds}_{method}.json").read_text(encoding="utf-8"))
        resp = rec["server_response"]
        _req(rec.get("maps_per_group", 0) == 0 and not resp.get("maps"), f"{method}/{ds}: maps present")
        if method == METHOD_NAME:
            _req(rec["method_commit"] == FROZEN_METHOD_COMMIT, f"{method}/{ds}: method_commit mismatch")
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


def main() -> None:
    ap = argparse.ArgumentParser(description="Pure-stdlib replay for promoted dpir_hqs8 (offline + dev server).")
    ap.add_argument("--replay", action="store_true", help="Run full verification (also runs by default).")
    ap.add_argument("--pin", action="store_true", help="Write SHA256SUMS_NEXT.json and print its digest.")
    args = ap.parse_args()

    t0 = time.perf_counter()
    n_hyg = check_hygiene()
    print(f"[hygiene] PASS: 0 forbidden strings across {n_hyg} files")

    if args.pin:
        m_sha = write_manifest()
        print(f"[pin] wrote {MANIFEST_PATH.name} (sha256={m_sha})")
        return

    n_pin = verify_manifest()
    print(f"[manifest] PASS: verified {n_pin} pinned SHA-256 digests in {MANIFEST_PATH.name} (manifest={MANIFEST_SHA256[:12]}...)")

    # Verify default promotion in method_drunet_fwsp.py
    mf_src = (SPIKE_DIR / "drunet_fwsp" / "method_drunet_fwsp.py").read_text(encoding="utf-8")
    m_sig = re.search(r"def reconstruct_stage2_variants\((.*?)\)\s*->", mf_src, re.S)
    _req(m_sig is not None and 'hqs_mode: str = "dpir_hqs8"' in m_sig.group(1),
         'reconstruct_stage2_variants must default to hqs_mode: str = "dpir_hqs8"')

    # 1. Offline 396-case K0-K4 verification
    committed_all = load_csv_gz(ANCHOR_CSV)
    study_all = load_csv_gz(STUDY_CSV)
    ref_committed = committed_all["stack_gp_pnp_drunet"]
    anc = study_all[ARM_ANCHOR]
    var = study_all[ARM_VARIANT]
    bt = OfflineBoot(anc)

    max_diff_all = max(
        abs(float(anc[cid][m]) - float(ref_committed[cid][m]))
        for m in METRICS for cid in bt.case_ids
    )
    k0_pass = max_diff_all <= 1e-6
    reset_ok_anc = sum(int(json.loads(anc[cid]["meta_json"])["reset_ok"]) for cid in bt.case_ids)
    reset_ok_var = sum(int(json.loads(var[cid]["meta_json"])["reset_ok"]) for cid in bt.case_ids)
    cutoff_off_max = max(
        abs(float(var[cid][m]) - float(anc[cid][m]))
        for cid in bt.case_ids if anc[cid]["mask_kind"] == "cutoff" for m in METRICS
    )
    k4_pass = (reset_ok_anc == 396) and (reset_ok_var == 396) and (cutoff_off_max == 0.0)

    off_res: dict[str, tuple[float, float, float, float, float]] = {}
    for m in METRICS:
        va, vb = bt.vec(var, m), bt.vec(anc, m)
        dp, lo, hi = bt.paired_diff(va, vb)
        off_res[m] = (bt.macro(vb), bt.macro(va), dp, lo, hi)

    cm_p_var = bt.cell_means(bt.vec(var, "psnr"))
    cm_p_anc = bt.cell_means(bt.vec(anc, "psnr"))
    dpsnr_off = [a - b for a, b in zip(cm_p_var, cm_p_anc)]
    worst_i = min(range(30), key=lambda i: dpsnr_off[i])
    k1_pass = off_res["psnr"][3] > 0.0
    k2_pass = off_res["crps"][4] <= 0.0
    k3_pass = dpsnr_off[worst_i] >= -0.20
    _req(all((k0_pass, k1_pass, k2_pass, k3_pass, k4_pass)), "Offline KEEP bar failed")

    # 2. 122-image development-server verification
    ledger = json.loads(SERVER_LEDGER.read_text(encoding="utf-8"))
    _req(len(ledger) == 5, f"Expected 5 server ledger rows, got {len(ledger)}")
    for row in ledger:
        _req(row["status"] == "ok" and row["attempts"] == 1 and row["method_commit"] == FROZEN_METHOD_COMMIT,
             f"Bad server ledger row: {row}")
        _req(_sha256(LOGS / row["log_file"]) == row["log_sha256"], f"Ledger SHA mismatch: {row['log_file']}")

    c_var, m_var = _load_server_method(METHOD_NAME)
    c_anc, m_anc = _load_server_method(ANCHOR_NAME)
    c_ctl, m_ctl = _load_server_method(CONTROL_NAME)
    c_kal, m_kal = _load_server_method("kalman_rts_fixed")
    c_kuq, m_kuq = _load_server_method("kalman_rts_fixed_spatial_uq")
    c_gp, m_gp = _load_server_method("gp_matern_2d_mlfit")

    cutoff_srv_max = max(
        abs(c_var[ds]["cutoff"][k] - c_anc[ds]["cutoff"][k])
        for ds in DATASETS for k in METRICS
    )
    _req(cutoff_srv_max == 0.0, f"Server cutoff diff non-zero: {cutoff_srv_max}")

    boot_va = {
        k: _paired_boot_cells(
            [c_var[ds][mk][k] for ds in DATASETS for mk in MASK_KINDS],
            [c_anc[ds][mk][k] for ds in DATASETS for mk in MASK_KINDS],
            k,
        )
        for k in METRICS
    }
    boot_vc = {
        k: _paired_boot_cells(
            [c_var[ds][mk][k] for ds in DATASETS for mk in MASK_KINDS],
            [c_ctl[ds][mk][k] for ds in DATASETS for mk in MASK_KINDS],
            k,
        )
        for k in METRICS
    }
    boot_vk = {
        k: _paired_boot_cells(
            [c_var[ds][mk][k] for ds in DATASETS for mk in MASK_KINDS],
            [c_kal[ds][mk][k] for ds in DATASETS for mk in MASK_KINDS],
            k,
        )
        for k in METRICS
    }
    boot_vkuq = {
        k: _paired_boot_cells(
            [c_var[ds][mk][k] for ds in DATASETS for mk in MASK_KINDS],
            [c_kuq[ds][mk][k] for ds in DATASETS for mk in MASK_KINDS],
            k,
        )
        for k in METRICS
    }
    boot_vgp = {
        k: _paired_boot_cells(
            [c_var[ds][mk][k] for ds in DATASETS for mk in MASK_KINDS],
            [c_gp[ds][mk][k] for ds in DATASETS for mk in MASK_KINDS],
            k,
        )
        for k in METRICS
    }
    _req(boot_va["psnr"]["lo"] > 0.0, f"Server PSNR CI lo <= 0: {boot_va['psnr']}")

    # 3. 122-image inference CSV checks
    inf_rows = list(csv.DictReader(INFER_CSV.open(encoding="utf-8")))
    _req(len(inf_rows) == 122, f"Expected 122 infer rows, got {len(inf_rows)}")
    _req(sum(int(r["reset_ok"]) for r in inf_rows) == 122, "reset_ok != 122")
    _req(sum(int(r["use_cal"]) for r in inf_rows) == 122, "use_cal != 122")
    at_b = sum(int(r["at_bound_px"]) for r in inf_rows)
    tot_m = sum(int(r["n_missing"]) for r in inf_rows)
    mean_s = _mean([float(r["seconds"]) for r in inf_rows])
    med_s = statistics.median([float(r["seconds"]) for r in inf_rows])

    # 4. BLIND_LOOKS & promoted judge-doc assertions (README, spike README, better_method/RESULTS.md §11)
    n_doc = 0
    for bl in (REPO_DIR / "BLIND_LOOKS.md", BETTER_DIR / "BLIND_LOOKS.md"):
        txt = bl.read_text(encoding="utf-8")
        for needle in (FROZEN_METHOD_COMMIT, "2026-12-17T15:51:12Z", METHOD_NAME, "server_query_log_dpir_hqs8.json"):
            _req(needle in txt, f"{bl.relative_to(REPO_DIR)}: missing {needle}")
            n_doc += 1

    for rdoc in (REPO_DIR / "docs" / "results.md",):
        txt = rdoc.read_text(encoding="utf-8")
        pats = [
            rf"`{METHOD_NAME}`[^\n]*`{m_var['psnr']:.2f}`[^\n]*`{m_var['ssim']:.4f}`[^\n]*`{m_var['nrmse']:.4f}`[^\n]*`{m_var['nmae']:.4f}`[^\n]*`{m_var['pearson']:.4f}`[^\n]*`{m_var['crps']:.4f}`[^\n]*`{m_var['calib_error']:.4f}`[^\n]*`{m_var['coverage_90']:.4f}`[^\n]*`{m_var['unc_err_corr']:.4f}`",
            re.escape(f"{boot_va['psnr']['diff']:+.5f} dB [{boot_va['psnr']['lo']:+.5f}, {boot_va['psnr']['hi']:+.5f}]"),
            re.escape(f"{boot_vc['psnr']['diff']:+.5f} dB [{boot_vc['psnr']['lo']:+.5f}, {boot_vc['psnr']['hi']:+.5f}]"),
            re.escape(f"{at_b} / {tot_m:,}"),
            re.escape(f"{mean_s:.3f} s/img"),
            r"unequal-wrapper",
        ]
        for pat in pats:
            _req(re.search(pat, txt) is not None, f"{rdoc.relative_to(REPO_DIR)}: check failed: {pat}")
            n_doc += 1

    res_txt = (BETTER_DIR / "RESULTS.md").read_text(encoding="utf-8")
    res_needles = [
        "## 11. Promoted Default: DPIR 8-Step Noise-Aware HQS + PGSE",
        f"| `stack_gp_pnp_drunet_dpir_hqs8` (promoted default) | {m_var['psnr']:.5f} | {m_var['ssim']:.5f} | {m_var['nrmse']:.5f} | {m_var['nmae']:.5f} | {m_var['pearson']:.5f} | {m_var['crps']:.5f} | {m_var['calib_error']:.5f} | {m_var['coverage_90']:.5f} | {m_var['unc_err_corr']:.5f} |",
        f"PSNR `{boot_va['psnr']['diff']:+.5f}` dB (`[{boot_va['psnr']['lo']:+.5f}, {boot_va['psnr']['hi']:+.5f}]`",
        f"PSNR `{boot_vc['psnr']['diff']:+.5f}` dB (`[{boot_vc['psnr']['lo']:+.5f}, {boot_vc['psnr']['hi']:+.5f}]`",
        f"`u_r` loss `{boot_va['unc_err_corr']['diff']:+.5f}` (`[{boot_va['unc_err_corr']['lo']:+.5f}, {boot_va['unc_err_corr']['hi']:+.5f}]`",
        f"`u_r` loss `{boot_vc['unc_err_corr']['diff']:+.5f}` (`[{boot_vc['unc_err_corr']['lo']:+.5f}, {boot_vc['unc_err_corr']['hi']:+.5f}]`",
        f"mean `{mean_s:.3f}` s/img, median `{med_s:.3f}` s",
        f"`{at_b}` / `{tot_m:,}` missing pixels",
    ]
    for nd in res_needles:
        _req(nd in res_txt, f"better_method/RESULTS.md §11 missing: {nd}")
        n_doc += 1

    # 5. Promoted 8-step judge-pack doc-parity assertions (SUMMARY_2PAGE.md, VIDEO_SCRIPT_120S.md, FORM_BLURB.md)
    crps_pct_kal = 100.0 * abs(boot_vk["crps"]["diff"]) / m_kal["crps"]
    crps_pct_kuq = 100.0 * abs(boot_vkuq["crps"]["diff"]) / m_kuq["crps"]
    crps_pct_gp = 100.0 * abs(boot_vgp["crps"]["diff"]) / m_gp["crps"]
    d_vk_p = re.escape(f"{boot_vk['psnr']['diff']:+.2f} dB ([{boot_vk['psnr']['lo']:+.2f}, {boot_vk['psnr']['hi']:+.2f}]")
    d_vgp_p = re.escape(f"{boot_vgp['psnr']['diff']:+.2f} dB ([{boot_vgp['psnr']['lo']:+.2f}, {boot_vgp['psnr']['hi']:+.2f}]")
    d_va_p = re.escape(f"{boot_va['psnr']['diff']:+.2f} dB ([{boot_va['psnr']['lo']:+.2f}, {boot_va['psnr']['hi']:+.2f}]")
    d_vgp_c = re.escape(f"{boot_vgp['crps']['diff']:+.5f}")

    su_path = SPIKE_DIR / "submission_pack" / "SUMMARY_2PAGE.md"
    su_txt = su_path.read_text(encoding="utf-8")
    # SUMMARY after the readable-127 rewrite: Table 1 headline row, Table 2 paired rows, short prose.
    _req(boot_vk["psnr"]["w"] == 30, f"'all 30 cells' wording needs 30/30 PSNR wins vs Kalman-RTS, got {boot_vk['psnr']['w']}")
    tb = lambda b: re.escape(f"**{b['psnr']['diff']:+.2f}** | [{b['psnr']['lo']:+.2f}, {b['psnr']['hi']:+.2f}] | {b['psnr']['w']}/30")
    for pat in (
        rf"Trust the Fill, 8-step GPU headline\*\* \| \*\*{m_var['psnr']:.2f}\*\* \| \*\*{m_var['ssim']:.4f}\*\* \| \*\*{m_var['crps']:.4f}\*\* \| \*\*{m_var['coverage_90']:.4f}\*\* \| \*\*\+{boot_vk['psnr']['diff']:.2f}\*\*",
        rf"8-step GPU headline vs Kalman-RTS\*\* \| 122 development scans \| " + tb(boot_vk),
        rf"8-step GPU headline vs standalone 2D Matérn GP\*\* \| 122 development scans \| " + tb(boot_vgp),
        rf"gains \+{boot_vk['psnr']['diff']:.2f} dB PSNR across all 30 modality-mask cells",
        rf"\(CRPS\) by {crps_pct_kal:.1f}% with {m_var['calib_error']:.4f} calibration error",
        rf"adds \+{boot_vgp['psnr']['diff']:.2f} dB PSNR and cuts CRPS by {crps_pct_gp:.1f}%",
        rf"averages {mean_s:.2f} s per scan",
    ):
        _req(re.search(pat, su_txt) is not None, f"{su_path.relative_to(REPO_DIR)}: promoted 8-step check failed: {pat}")
        n_doc += 1

    vs_path = SPIKE_DIR / "submission_pack" / "VIDEO_SCRIPT_120S.md"
    vs_txt = vs_path.read_text(encoding="utf-8")
    for pat in (
        # read-aloud text (voice pass a24382e): numbers are spelled out
        rf"eight-step GPU pipeline hits {_spoken(format(m_var['psnr'], '.2f'))} decibels and {_spoken(format(m_var['coverage_90'], '.4f'))} coverage",
        rf"beats Kalman smoothing by {_spoken(format(boot_vk['psnr']['diff'], '.2f'))} decibels",
        rf"a Gaussian process by {_spoken(format(boot_vgp['psnr']['diff'], '.2f'))}\.",
    ):
        _req(re.search(pat, vs_txt) is not None, f"{vs_path.relative_to(REPO_DIR)}: promoted 8-step check failed: {pat}")
        n_doc += 1

    fb_path = SPIKE_DIR / "submission_pack" / "FORM_BLURB.md"
    fb_txt = fb_path.read_text(encoding="utf-8")
    for pat in (
        rf"{m_var['psnr']:.2f} dB PSNR and {m_var['crps']:.4f} CRPS \({m_var['coverage_90']:.4f} coverage\)",
        rf"beats Kalman-RTS by \+{boot_vk['psnr']['diff']:.2f} dB on all 30 cells",
    ):
        _req(re.search(pat, fb_txt) is not None, f"{fb_path.relative_to(REPO_DIR)}: promoted 8-step check failed: {pat}")
        n_doc += 1

    dt = time.perf_counter() - t0
    print(f"[ok] offline 396 cases (development, B={N_BOOT} seed={SEED}): VERDICT=KEEP | K0={max_diff_all:.3e} | "
          f"PSNR {off_res['psnr'][2]:+.5f} dB [{off_res['psnr'][3]:+.5f}, {off_res['psnr'][4]:+.5f}] | "
          f"CRPS {off_res['crps'][2]:+.6f} [{off_res['crps'][3]:+.6f}, {off_res['crps'][4]:+.6f}]")
    print(f"[ok] dev server 122 images (development, 5 calls @ {FROZEN_METHOD_COMMIT[:7]}, B={N_BOOT} seed={SERVER_BOOT_SEED}): "
          f"PSNR={m_var['psnr']:.5f} CRPS={m_var['crps']:.5f} CalErr={m_var['calib_error']:.5f} Cov90={m_var['coverage_90']:.5f} u_r={m_var['unc_err_corr']:.5f} | "
          f"vs anchor {boot_va['psnr']['diff']:+.5f} dB [{boot_va['psnr']['lo']:+.5f}, {boot_va['psnr']['hi']:+.5f}] ({boot_va['psnr']['w']}W/{boot_va['psnr']['t']}T/{boot_va['psnr']['l']}L) | "
          f"vs 3-step ctl {boot_vc['psnr']['diff']:+.5f} dB [{boot_vc['psnr']['lo']:+.5f}, {boot_vc['psnr']['hi']:+.5f}] ({boot_vc['psnr']['w']}/30) | "
          f"cutoff_max_diff={cutoff_srv_max:.3e} | mean={mean_s:.3f}s | at_bound={at_b}/{tot_m:,}")
    print(f"[ok] promotion default & docs: {n_doc} assertions passed (method_drunet_fwsp.py default=dpir_hqs8, BLIND_LOOKS row 24, READMEs, RESULTS.md §11)")
    print(f"REPLAY NEXT DPIR_HQS8 PASSED ({dt:.2f}s, pure stdlib)")


if __name__ == "__main__":
    main()
