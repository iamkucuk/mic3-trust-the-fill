# Trust the Fill: Implementation and Verification Code

This directory holds the solver code, committed evaluation logs, SHA-256 manifests, and offline verification scripts for **Trust the Fill** (Machine Learning for Microscopy Hackathon 3, Challenge 1.27).

For the overview, headline results, and quickstart, see the root [README.md](../../README.md) and the 2-page [SUMMARY.pdf](../../SUMMARY.pdf). Full tables, method details, and the experiment record live in:

- [docs/results.md](../../docs/results.md): full 15-method and 9-metric tables, paired bootstrap intervals, per-mask coverage, external 34-scan evaluation, and runtime and clip checks
- [docs/method.md](../../docs/method.md): Tier 1 pure-CPU physics stack, optional 8-step GPU stage, uncertainty calibration, and optional GPU setup
- [docs/experiments.md](../../docs/experiments.md): version progression, server call summary, and unadopted experiments
- [BLIND_LOOKS.md](../../BLIND_LOOKS.md): ledger of every development-server and external-split evaluation

## Directory guide

| Path | Role |
|---|---|
| `method.py`, `backbone.py`, `stem_lockin.py` | Pure-CPU Tier 1 physics stack, Bragg detector, 2D GPA crystal lock-in, and 2-fold uncertainty calibration |
| `metrics.py`, `local_val.py`, `ablate.py` | Local metric calculations, 396-case self-masked validation harness, and ablations |
| `scoring_client.py`, `eval_server.py` | Vendored MIT scoring client (Kalinin Group, UT Knoxville) and server evaluation runner |
| `replay.py`, `logs/`, `RESULTS.md` | Early Tier 1 logs, Bragg and mask routing checks, and 57-case STEM lock-in ablation |
| `drunet_fwsp/` | Frozen grayscale DRUNet wrapper (`drunet_model.py`), 396-case offline neural benchmark, and `requirements-tier2.txt` |
| `fairness_equal_uq/` | Equal-uncertainty control comparisons on 122 server scans and 396 offline cases |
| `route_a_physics_proof/` | Offline uncertainty ceiling analysis and variance checks |
| `v4_blocker_fixes/` | Standalone ML-fit 2D Matérn GP and cutoff-parity neural baselines, CPU timing, clip counts, MNAR, and noise sweeps |
| `better_method/` | GP-stacked 3-step and 8-step GPU methods, equal-wrapper GP controls, 34-scan external evaluation logs, and side-study logs |
| `submission_pack/` | Source markdown, LaTeX, figure scripts, and demo video script for `SUMMARY.pdf` and the release video |

## Offline verification (CPU only, standard-library Python 3)

Run all nine commands from the repository root (no package installs, no network access; about 30 s total on Python 3.13 or 62 s on Python 3.9.6):

```bash
python3 -O spikes/1.27-trust-the-fill/better_method/next2_hier_stack/replay_gp_ctl_hqs8.py --replay
python3 -O spikes/1.27-trust-the-fill/better_method/next_dpir_hqs/replay_next_dpir_hqs.py --replay
python3 -O spikes/1.27-trust-the-fill/better_method/replay_better.py --replay
python3 -O spikes/1.27-trust-the-fill/v4_blocker_fixes/replay_v4.py --replay
python3 -O spikes/1.27-trust-the-fill/replay.py --replay
python3 -O spikes/1.27-trust-the-fill/drunet_fwsp/replay_drunet_fwsp.py --replay
python3 -O spikes/1.27-trust-the-fill/fairness_equal_uq/replay_equal_uq.py --replay
python3 -O spikes/1.27-trust-the-fill/route_a_physics_proof/replay_route_a.py --replay
python3 -O spikes/1.27-trust-the-fill/better_method/replay_cutrts.py --replay
```

For live synthetic CPU solver parity, install `requirements.txt` (exact lock in `requirements-lock.txt`) and pass `--with-parity` to `replay.py` or `v4_blocker_fixes/replay_v4.py`. For optional GPU inference, install `drunet_fwsp/requirements-tier2.txt` (requires PyTorch and a one-time 125 MB SHA-256-verified download of `drunet_gray.pth`; see [THIRD_PARTY.md](../../THIRD_PARTY.md)).
