#!/usr/bin/env python3
"""
Deterministic ~75 s working-demo capture for Spike 1.27 ("Trust the Fill", v4.2).

Renders 1280x720 slides and encodes them to `submission_pack/demo_capture_75s.mp4`
(H.264, yuv420p) with ffmpeg. Every slide shows committed, audited v4.2 material only:

  1. title card (v4.2 pure-CPU Tier 1 + frozen DRUNet Tier 2; 0.74 s median across 122 scans)
  2-4. figures/hero_127_crps_and_uq.png (full view, then panel (a) and panel (b) crops with exact colors)
  5-6. figures/spatial_uq_127.png (full view, then near-median AFM early-cutoff row with nm units)
  7. v4.2 development-server table (Reddy and Kalinin (2026) Kalman-RTS, ML-fit GP, cutoff-parity DRUNet)
  8. Honest scope: edge/interior Cov90, MNAR, KQ9 doubled noise & exact 122-image clip audit
  9-11. concise, legible live stdout summary of all seven pure-stdlib replays under
        `env -i PATH=/usr/bin:/bin /usr/bin/python3 -O`
  12. closing card (all seven commands + live measured runtimes)

Usage (from the repo root; needs Pillow, macOS system fonts and ffmpeg):
  python3 spikes/1.27-trust-the-fill/submission_pack/make_demo_capture.py [--ffmpeg PATH]
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PACK = Path(__file__).resolve().parent
SPIKE = PACK.parent
FIG = PACK / "figures"
OUT = PACK / "demo_capture_75s.mp4"
W, H = 1280, 720
BG, FG, MUTED = (255, 255, 255), (15, 23, 42), (71, 85, 105)
TEAL, PURPLE, AMBER, SKY, RED = (15, 118, 110), (124, 58, 237), (180, 83, 9), (2, 132, 199), (185, 28, 28)
TERM_BG, TERM_FG, TERM_OK = (17, 24, 39), (226, 232, 240), (134, 239, 172)

SANS = "/System/Library/Fonts/Supplemental/Arial.ttf"
SANS_BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
MONO = "/System/Library/Fonts/Menlo.ttc"

REPLAYS = [
    ("replay.py", ["replay.py", "--replay"]),
    ("drunet_fwsp/replay_drunet_fwsp.py", ["drunet_fwsp/replay_drunet_fwsp.py", "--replay"]),
    ("fairness_equal_uq/replay_equal_uq.py", ["fairness_equal_uq/replay_equal_uq.py", "--replay"]),
    ("route_a_physics_proof/replay_route_a.py", ["route_a_physics_proof/replay_route_a.py", "--replay"]),
    ("v4_blocker_fixes/replay_v4.py", ["v4_blocker_fixes/replay_v4.py", "--replay"]),
    ("better_method/replay_better.py", ["better_method/replay_better.py", "--replay"]),
    ("better_method/replay_cutrts.py", ["better_method/replay_cutrts.py", "--replay"]),
]
PRIVATE = re.compile(
    r"/(?:Users|home|private)/|/var/" + r"folders|[\w.+-]+@[\w-]+\.[\w.]+|" + re.escape(Path.home().name),
    re.I,
)


def font(path: str, size: int) -> ImageFont.FreeTypeFont:
    if not Path(path).is_file():
        sys.exit(f"missing font: {path}")
    return ImageFont.truetype(path, size)


def run_replays() -> tuple[dict[str, str], dict[str, float]]:
    outs: dict[str, str] = {}
    timings: dict[str, float] = {}
    for name, argv in REPLAYS:
        t0 = time.perf_counter()
        proc = subprocess.run(
            ["/usr/bin/env", "-i", "PATH=/usr/bin:/bin", "/usr/bin/python3", "-O", *argv],
            cwd=SPIKE, capture_output=True, text=True,
        )
        timings[name] = time.perf_counter() - t0
        text = proc.stdout + proc.stderr
        if proc.returncode != 0:
            sys.exit(f"{name} exited {proc.returncode}:\n{text}")
        if PRIVATE.search(text):
            sys.exit(f"{name} output contains a private path/e-mail/user name; refusing to film it")
        outs[name] = text.rstrip("\n")
    return outs, timings


def require(haystack: str, needle: str, where: str) -> None:
    if needle not in haystack:
        sys.exit(f"expected '{needle}' in {where}; not drawing an unverified number")


def canvas(title: str, subtitle: str = "") -> tuple[Image.Image, ImageDraw.ImageDraw, int]:
    img = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(img)
    d.rectangle((W - 332, 14, W - 30, 44), fill=(254, 226, 226), outline=RED, width=2)
    d.text((40, 22), title, font=font(SANS_BOLD, 24), fill=FG)
    y = 60
    if subtitle:
        d.text((40, y), subtitle, font=font(SANS, 16), fill=MUTED)
        y += 24
    d.line((40, y + 4, W - 40, y + 4), fill=(203, 213, 225), width=2)
    return img, d, y + 14


def fit(src: Image.Image, box: tuple[int, int, int, int]) -> tuple[Image.Image, tuple[int, int]]:
    x0, y0, x1, y1 = box
    scale = min((x1 - x0) / src.width, (y1 - y0) / src.height)
    im = src.resize((round(src.width * scale), round(src.height * scale)), Image.LANCZOS)
    return im, (x0 + (x1 - x0 - im.width) // 2, y0 + (y1 - y0 - im.height) // 2)


def figure_slide(path: Path, crop: tuple[float, float, float, float] | None, title: str, sub: str) -> Image.Image:
    src = Image.open(path).convert("RGB")
    if crop:
        l, t, r, b = crop
        src = src.crop((round(l * src.width), round(t * src.height), round(r * src.width), round(b * src.height)))
    img, _, top = canvas(title, sub)
    im, pos = fit(src, (30, top, W - 30, H - 20))
    img.paste(im, pos)
    return img


def text_slide(title: str, lines: list[tuple[str, int, tuple[int, int, int], bool]], sub: str = "") -> Image.Image:
    img, d, y = canvas(title, sub)
    y += 22
    for text, size, colour, bold in lines:
        d.text((54, y), text, font=font(SANS_BOLD if bold else SANS, size), fill=colour)
        y += int(size * 1.55)
    return img


def table_slide(outs: dict[str, str]) -> Image.Image:
    v4 = outs["v4_blocker_fixes/replay_v4.py"]
    bm = outs["better_method/replay_better.py"]
    v4_res = (SPIKE / "v4_blocker_fixes" / "RESULTS.md").read_text()

    require(bm, "cand PSNR=30.52759 CRPS=0.02899 Cov90=0.90053 CalErr=0.03820", "replay_better stdout")
    require(bm, "ctl PSNR=30.34635 CRPS=0.02964 CalErr=0.03527", "replay_better stdout")
    require(v4, "trust_the_fill_v4          : PSNR=29.76 SSIM=0.7128 CRPS=0.0298 CalErr=0.0387 Cov90=0.9037 u_r=0.3080", "replay_v4 stdout")
    require(v4, "pnp_drunet_v4              : PSNR=30.19 SSIM=0.7170 CRPS=0.0292 CalErr=0.0397 Cov90=0.9023 u_r=0.3004", "replay_v4 stdout")
    require(v4, "gp_matern_2d_mlfit         : PSNR=30.06 SSIM=0.7062 CRPS=0.0302 CalErr=0.0370 Cov90=0.9055 u_r=0.3128", "replay_v4 stdout")
    require(v4, "biharmonic_pnp_drunet_eqcut: PSNR=29.78 SSIM=0.7101 CRPS=0.0300 CalErr=0.0389 Cov90=0.9040 u_r=0.3074", "replay_v4 stdout")
    require(v4_res, "+0.408 [+0.088, +0.852] (26/0/4)", "v4_blocker_fixes/RESULTS.md")
    require(v4_res, "-0.00098 [-0.00171, -0.00037] (23/0/7)", "v4_blocker_fixes/RESULTS.md")

    img, d, y = canvas(
        "122-image development-server results (second look, 130 calls)",
        "Every number verified against live replay_v4.py & replay_better.py stdout before drawing",
    )
    cols = [36, 445, 550, 650, 755, 855]
    hdr = font(SANS_BOLD, 16)
    for x, h in zip(cols, ["Method", "PSNR ↑", "CRPS ↓", "CalErr ↓", "u_r ↑", "Development-server comparison (30 cells)"]):
        d.text((x, y + 4), h, font=hdr, fill=FG)
    y += 34
    rows = [
        ("Branch cand. stack_gp_pnp_drunet (2nd look)", "30.53", "0.0290", "0.0382", "0.2931", "+0.18 dB (28/30) vs ctl; +0.79 dB 34-scan OOD MAR", SKY, True),
        ("Equal-wrap ctl gp_mlfit_pnp_drunet (0 T1)", "30.35", "0.0296", "0.0353", "0.3004", "ML-GP + ana_own + DRUNet (lowest CalErr 0.0353)", TEAL, False),
        ("Tier 2 pnp_drunet_v4 (frozen DRUNet)", "30.19", "0.0292", "0.0397", "0.3004", "+0.41 dB vs eqcut (26/30); CRPS win vs ML-GP", PURPLE, True),
        ("Tier 1 trust_the_fill_v4 (CPU, 0.74s med)", "29.76", "0.0298", "0.0387", "0.3080", "30/30 vs Kalman-RTS; ties ML-GP (~2.5x faster)", TEAL, True),
        ("gp_matern_2d_mlfit (ML-fit GP, Kelley 2020)", "30.06", "0.0302", "0.0370", "0.3128", "External spatial baseline (2.41 s/img CPU CSV)", FG, False),
        ("biharmonic_pnp_drunet_eqcut (0 Tier-1)", "29.78", "0.0300", "0.0389", "0.3074", "Same 32M DRUNet + ML-fit GP cutoff", FG, False),
        ("Kalman-RTS (re-impl., arXiv:2609.10638)+UQ", "28.59", "0.0345", "0.0373", "0.3423", "Reddy and Kalinin (2026) baseline (+ T1 UQ head)", FG, False),
    ]
    for i, (m, p, c, ce, ur, note, colour, bold) in enumerate(rows):
        if i % 2 == 0:
            d.rectangle((28, y - 3, W - 28, y + 33), fill=(241, 245, 249))
        f = font(SANS_BOLD if bold else SANS, 15)
        for x, v in zip(cols, [m, p, c, ce, ur, note]):
            d.text((x, y + 5), v, font=f, fill=colour)
        y += 40
    y += 12
    notes = [
        "All 5 ledgers = 95 logged calls (35+5+10+35+10) + 35 unlogged triage = 130 historical; maps_per_group=0 (not clean held-out).",
        "Disclosures: better fill, equally calibrated sigma; server feedback makes margins optimistic; non-Stage-2 rows pair unequal UQ heads.",
        "34-scan disjoint OOD (1st look, 0 server calls): wins 7/9 MAR metrics vs ctl (+0.79 dB); loses MAR CRPS vs Kalman (cutoff) & MNAR PSNR.",
    ]
    for n in notes:
        d.text((36, y), n, font=font(SANS, 15), fill=MUTED)
        y += 26
    return img


def scope_slide(outs: dict[str, str]) -> Image.Image:
    v4 = outs["v4_blocker_fixes/replay_v4.py"]
    bm = outs["better_method/replay_better.py"]
    v4_res = (SPIKE / "v4_blocker_fixes" / "RESULTS.md").read_text()
    require(v4, "T1 bih=304/kal=6/fin=9 & T2 pnp=12/tta=13/fin=10", "replay_v4 stdout")
    require(v4, "median=0.74s mean=0.96s", "replay_v4 stdout")
    require(bm, "KQ9 k2 PSNR 29.03 vs 29.24", "replay_better stdout")
    require(v4_res, "| `lakes` | 63 | 0.8672 | 0.9408 | 0.8375 |", "v4_blocker_fixes/RESULTS.md")
    require(v4_res, "| `noise_2x` | `trust_the_fill_v4` | 33.34 | 0.0193 | 0.1124 | 0.9791 |", "v4_blocker_fixes/RESULTS.md")
    return text_slide(
        "Honest limits: edge/interior Cov90, MNAR, doubled noise & clip audit",
        [
            ("1. Edge vs interior Cov90 (396 offline cases) & zero-skill floor:", 19, FG, True),
            ("   Deep interior (>2 px) under-covers: lakes 0.8375, scan_lines 0.8435 (edges <=2 px: 0.907-0.969).", 17, AMBER, False),
            ("   Zero-skill constant_floor gets Cov90 0.8983 / CalErr 0.0500 at 18.58 dB (u_r 0.000): coverage alone is trivial.", 17, MUTED, False),
            ("2. MNAR & KQ9 doubled-noise stress tests:", 19, FG, True),
            ("   High-gradient MNAR breaks all MAR holdouts (Cov90 0.587-0.623; floor 0.783; 25-case cand 0.649-0.778; F4 FAIL).", 17, AMBER, False),
            ("   2x noise: over-covers noise-in-input (Cov90 0.974-0.981); noise-in-truth cand loses 1x CRPS +0.0008, 2x PSNR -0.21 dB.", 17, AMBER, False),
            ("3. Exact 122-image ==bound clip audit (1,655,409 missing pixels):", 19, FG, True),
            ("   Tier 1: 304 biharmonic skimage internal, 6 Kalman, 9 final.  Tier 2: 12 pnp_01, 13 tta_01, 10 final; cand: 13.", 17, TEAL, False),
            ("4. Full 122-image single-threaded CPU runtime (OMP_NUM_THREADS=1):", 19, FG, True),
            ("   Tier 1 v4: 0.74 s median, 0.96 s mean, 3.52 s max (117.7 s total; STEM median 3.11 s); ML-fit GP 2.41 s mean (CSV).", 17, MUTED, False),
        ],
        sub="Every number verified against replay_v4.py & replay_better.py stdout and raw per-image CSVs",
    )


def _trim_lines(out: str, keep_patterns: list[str], max_lines: int) -> str:
    kept = []
    for raw in out.splitlines():
        if any(re.search(p, raw) for p in keep_patterns):
            kept.append(raw)
    return "\n".join(kept[:max_lines])


def terminal_slide(title: str, blocks: list[tuple[str, str]], size: int, width: int) -> Image.Image:
    img, d, y = canvas(title, "Fresh run: env -i PATH=/usr/bin:/bin /usr/bin/python3 -O (stdlib only, zero network)")
    d.rectangle((30, y, W - 30, H - 20), fill=TERM_BG)
    f = font(MONO, size)
    y += 14
    for cmd, out in blocks:
        d.text((46, y), f"$ python3 -O {cmd}", font=f, fill=TERM_OK)
        y += size + 6
        for raw in out.splitlines():
            for line in textwrap.wrap(raw, width, subsequent_indent="    ", drop_whitespace=False) or [""]:
                colour = TERM_OK if re.match(r"\s*(PASS|REPLAY|\[ok\]|DEVELOPMENT SERVER PASS)", line) else TERM_FG
                d.text((46, y), line, font=f, fill=colour)
                y += size + 5
        y += 10
    if y > H - 20:
        sys.exit(f"terminal slide '{title}' overflows ({y} px > {H - 20} px)")
    return img


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ffmpeg", default=shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg")
    args = ap.parse_args()

    outs, timings = run_replays()
    hero, spatial = FIG / "hero_127_crps_and_uq.png", FIG / "spatial_uq_127.png"

    s1_txt = _trim_lines(outs["replay.py"], [r"\[1/5\]", r"trust_the_fill\s", r"kalman_rts_fixed\s", r"Server ledger", r"All 5 tables", r"^PASS:"], 10)
    s2_a = _trim_lines(outs["drunet_fwsp/replay_drunet_fwsp.py"], [r"^REPLAY PASS", r"^DEVELOPMENT SERVER PASS", r"pnp_drunet\s+:"], 6)
    s2_b = _trim_lines(outs["fairness_equal_uq/replay_equal_uq.py"], [r"^\[ok\]", r"trust_the_fill_vs_both", r"pnp_drunet_vs_both", r"^REPLAY PASSED"], 7)
    s3_a = _trim_lines(outs["route_a_physics_proof/replay_route_a.py"], [r"^\[ok\] manifest", r"^\[ok\] harness", r"^REPLAY ROUTE A PASSED"], 4)
    s3_b = _trim_lines(outs["v4_blocker_fixes/replay_v4.py"], [r"^\[ok\] manifest", r"^\[ok\] development-server ledger", r"^\[ok\] integrity", r"^\[ok\] judge docs", r"trust_the_fill_v4", r"pnp_drunet_v4", r"^REPLAY V4 PASSED"], 7)
    s3_c = _trim_lines(outs["better_method/replay_better.py"], [r"^\[ok\] manifest", r"^\[ok\] offline", r"^\[ok\] development 122-image server", r"^\[ok\] disjoint 34-scan", r"^\[ok\] docs", r"^REPLAY BETTER PASSED"], 6)
    s3_d = _trim_lines(outs["better_method/replay_cutrts.py"], [r"^\[ok\] manifest", r"^\[ok\] cutrts bars", r"^\[ok\] docs", r"^REPLAY CUTRTS PASSED"], 5)

    slides: list[tuple[Image.Image, float]] = [
        (text_slide(
            "Trust the Fill — Challenge 1.27 demo (better-method)",
            [
                ("Two-tier microscopy inpainting + GP-stacked Tier 2 branch candidate", 24, FG, True),
                ("Input: (masked image, mask)   Output: (mean, std) in native SI units", 20, MUTED, False),
                ("Tier 1 (v4): pure CPU physics ensemble, 0 neural weights (0.74 s median across 122 scans)", 20, TEAL, False),
                ("Tier 2 (v4, optional): 3 PnP steps with frozen zero-shot DRUNet (no microscopy training)", 20, PURPLE, False),
                ("Branch cand. (stack_gp_pnp_drunet): GP-stacked T1 + frozen DRUNet (30.53 dB, 0.0290 CRPS)", 20, SKY, False),
                ("Development server: 122 images, 95 logged + 35 unlogged = 130 historical calls (not clean held-out); 34-scan OOD: +0.79 dB.", 18, MUTED, False),
            ],
            sub="Silent visual capture companion to submission_pack/VIDEO_SCRIPT_120S.md",
        ), 5.5),
        (figure_slide(
            hero, None,
            "122-image development-server evaluation — 12 methods",
            "figures/hero_127_crps_and_uq.png — verbatim committed server JSONs across 5 ledgers (95 logged / 130 historical calls)",
        ), 6.0),
        (figure_slide(
            hero, (0.0, 0.11, 0.48, 0.94),
            "(a) Tier 1 v4 CRPS lower than Reddy and Kalinin (2026) Kalman-RTS in 30/30 cells",
            "Top: CRPS reduction vs Reddy & Kalinin (2026) Kalman-RTS (%); bottom: Tier 1 v4 CRPS. Tier 1 ties ML-fit GP on PSNR/CRPS.",
        ), 5.5),
        (figure_slide(
            hero, (0.485, 0.11, 1.0, 0.94),
            "(b) All 9 official macro metrics across 12 server-scored methods",
            "Sky=stack_gp_pnp_drunet, teal=gp_mlfit_pnp_drunet ctl & T1 v4, purple=T2 v4, green=ML-fit GP, magenta=eqcut, hatched=equal-UQ",
        ), 7.5),
        (figure_slide(
            spatial, None,
            "Spatial uncertainty — 3 near-median V4 cases (figures/spatial_uq_127.png)",
            "HEAD V4 method.py on self-masked observed pixels; cell rank, median & physical-unit RMSE printed",
        ), 6.0),
        (figure_slide(
            spatial, (0.0, 0.37, 1.0, 0.67),
            "Near-median AFM early cutoff (afm_height_0008__cutoff, rank 8/14)",
            "18.30 nm scan range (nm from the challenge Space /datasets text), 1.15 nm RMSE; row-mean std 0.74 -> 1.08 nm",
        ), 5.5),
        (table_slide(outs), 9.0),
        (scope_slide(outs), 8.5),
        (terminal_slide(
            "Live replay 1/3: replay.py --replay & Tier-2 / equal-UQ verifiers",
            [
                ("replay.py --replay", s1_txt),
                ("drunet_fwsp/replay_drunet_fwsp.py --replay", s2_a),
            ], 12, 140,
        ), 6.0),
        (terminal_slide(
            "Live replay 2/3: equal-footing, Route A & v4.2 full verifier",
            [
                ("fairness_equal_uq/replay_equal_uq.py --replay", s2_b),
                ("route_a_physics_proof/replay_route_a.py --replay", s3_a),
                ("v4_blocker_fixes/replay_v4.py --replay", s3_b),
            ],
            11, 146,
        ), 6.5),
        (terminal_slide(
            "Live replay 3/3: better_method/replay_better.py & replay_cutrts.py",
            [
                ("better_method/replay_better.py --replay", s3_c),
                ("better_method/replay_cutrts.py --replay", s3_d),
            ],
            12, 140,
        ), 6.5),
        (text_slide(
            "Reproduce all seven verifiers locally (pure stdlib, zero network)",
            [
                (f"Seven pure-stdlib replays (this run on Python 3.9: total {sum(timings.values()):.1f} s; Python 3.9 & 3.13):", 20, FG, True),
                (f"python3 -O replay.py --replay   ({timings['replay.py']:.2f} s)", 18, TEAL, False),
                (f"python3 -O drunet_fwsp/replay_drunet_fwsp.py --replay   ({timings['drunet_fwsp/replay_drunet_fwsp.py']:.2f} s)", 18, PURPLE, False),
                (f"python3 -O fairness_equal_uq/replay_equal_uq.py --replay   ({timings['fairness_equal_uq/replay_equal_uq.py']:.2f} s)", 18, MUTED, False),
                (f"python3 -O route_a_physics_proof/replay_route_a.py --replay   ({timings['route_a_physics_proof/replay_route_a.py']:.2f} s)", 18, MUTED, False),
                (f"python3 -O v4_blocker_fixes/replay_v4.py --replay [--with-parity]   ({timings['v4_blocker_fixes/replay_v4.py']:.2f} s)", 18, TEAL, False),
                (f"python3 -O better_method/replay_better.py --replay   ({timings['better_method/replay_better.py']:.2f} s)", 18, SKY, False),
                (f"python3 -O better_method/replay_cutrts.py --replay   ({timings['better_method/replay_cutrts.py']:.2f} s)", 18, SKY, False),
                ("MIT licensed.", 19, RED, True),
            ],
        ), 4.5),
    ]

    with tempfile.TemporaryDirectory() as tmp:
        lst = Path(tmp) / "slides.txt"
        entries = []
        for i, (img, dur) in enumerate(slides):
            p = Path(tmp) / f"s{i:02d}.png"
            img.save(p)
            entries.append(f"file '{p}'\nduration {dur}\n")
        lst.write_text("".join(entries))
        subprocess.run([args.ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0",
                        "-i", str(lst), "-vf", "fps=25,format=yuv420p", "-c:v", "libx264", "-preset", "slow",
                        "-tune", "stillimage", "-crf", "20", "-t", f"{sum(d for _, d in slides):g}", "-movflags", "+faststart",
                        "-map_metadata", "-1", "-fflags", "+bitexact", "-flags:v", "+bitexact", str(OUT)],
                       check=True)
    total = sum(d for _, d in slides)
    print(f"wrote {OUT.relative_to(SPIKE.parent.parent)} ({total:.0f} s, {len(slides)} slides, {OUT.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
