# Equal-footing uncertainty control (fairness audit fix #3)

Open BLOCKERs disclosed as limits: **E-6** (equal-wrapper `gp_mlfit_pnp_drunet` with analytic GP `ana_own` is now server-scored at frozen `ca68fc5` in `../better_method/RESULTS.md`; pure-`noB` Tier-1 equal-UQ controls remain offline-only) and **E-7** (Bragg `p2 > 35.0` and mask-classifier thresholds set transductively on the 122 masked inputs/manifests; `95` logged across 5 ledgers + `35` unlogged = `130` cumulative server calls and per-cell feedback selection for `side-127-better-method` mean server margins are optimistic by an unknown amount and not a clean held-out estimate; see `../../../BLIND_LOOKS.md`).

**Question.** Tier 1 `trust_the_fill` and Tier 2 `pnp_drunet` beat the committed calibrated
baselines on 9 of 9 macro metrics. How many of those wins remain when the two strongest
baseline fills (`biharmonic`, `kalman_rts_fixed` with p00 = 25.0) get our own Tier-1 spatial
uncertainty head, unchanged?

**Answer (one development-server pass, 122 images, 10 calls, pre-registered; development / second look).**
- Tier 1 wins 7 of 9 macro metrics and 28 of 30 CRPS cells against both baselines.
- Tier 2 wins 7 of 9 macro metrics and 29 of 30 CRPS cells against both baselines.
- Lost: `u_r` (std-error correlation) against both, and CalErr against the Kalman baseline.
- Narrow: the macro Cov90 win (0.0011 from 0.90 vs 0.0024 and 0.0032); Tier 1 wins only 13 to 14 of 30 Cov90 cells.

Full tables and caveats: [RESULTS.md](RESULTS.md).

**Disclosure: the head's features are Tier 1's.** The baselines keep their own fill as the
mean. Their std comes from `method._fit_unc_weights_and_scale`, unchanged, on the same
observed-pixel holdout, using Tier 1's feature fields bit for bit. These fields include the
spread between Tier 1's physics candidates and a signal proxy built from Tier 1's mean. Only
the residuals the head is fitted to come from the baseline fill. This reading favours the
baselines.

| File | What it is |
|---|---|
| `PREREG.md` | Protocol, committed before any run |
| `equal_uq.py` | Baseline fill + unchanged Tier-1 head (read-only imports from `../method.py`, `../backbone.py`, `../drunet_fwsp/stage1_bridge.py`) |
| `run_offline_396.py` | The single offline pass with integrity checks (0 server calls) |
| `run_server_once.py` | The single development-server pass (10 calls, 1 attempt each; refuses to run twice) |
| `replay_equal_uq.py` | Pure-stdlib SHA-256 tamper check and recomputation of all tables |
| `logs/` | 10 verbatim server responses, 10-row ledger, offline JSON + per-case CSV, comparison JSON, `SHA256SUMS.json` |

```bash
env -i /usr/bin/python3 -O spikes/1.27-trust-the-fill/fairness_equal_uq/replay_equal_uq.py --replay
```
