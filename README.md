# wam-repro: small-scale partial reproduction

A small-scale partial reproduction of an action-conditioned world-model study: a frame encoder, a latent predictor with an action head, and a chunk selector. Scale is deliberately small (CPU, offline, a fixture video) and is not a replication of any published result.

## Quickstart

```
python3 -m venv .venv && .venv/bin/pip install -e '.[dev,video]' && .venv/bin/python scripts/smoke.py
```

The `video` extra (`av`) is needed by the fixture and the smoke run; `pyarrow` is a core dependency.

## Claim

Fast-WAM (arXiv:2603.16666), Claim A: video co-training matters ("removing video co-training causes a much larger performance drop"). Claim B: test-time imagination is not needed. Both pre-registered with pass/fail rules before any run (docs/PAPER.md, docs/COMPARISON_DESIGN.md). The paper's own numbers are in PAPER.md and are never mixed with ours.

## Setup

Frozen random conv encoder (shared, 64x64 frames), small transformer predictor (80,334 trained parameters), 5,000 steps, batch 64, AdamW lr 3e-4, 3 seeds, episode split seed 1234 (80/20), datasets resampled to about 10 Hz, full held-out set evaluated. V-CO = action loss + video loss; V-NO = action loss only. Datasets: pusht, aloha_sim_insertion_human, svla_so101_pickplace. Every number below traces to a manifest in `results/` (`scripts/run_experiments.py`, `scripts/aggregate.py`, full tables in `results/SUMMARY.md`).

## Results (held-out, mean ± sample std over 3 seeds, normalised units)

| dataset | action MSE V-CO | action MSE V-NO | latent MSE V-CO | latent MSE V-NO | latent MSE copy-current |
|---|---|---|---|---|---|
| pusht | 0.1531 ± 0.0039 | 0.1538 ± 0.0070 | 0.4166 | 0.6465 | 0.4986 |
| aloha_sim_insertion_human | 0.1916 ± 0.0085 | 0.1924 ± 0.0103 | 0.3240 | 0.5858 | 0.3751 |
| svla_so101_pickplace | 0.1343 ± 0.0027 | 0.1451 ± 0.0087 | 0.3225 | 1.0960 | 0.9514 |

- **Claim A (action error): does not reproduce** under the pre-registered rule (gap must exceed one pooled std on at least 2 of 3 datasets). Gap exceeds it only on so101 (0.0108 vs 0.0064); on pusht (0.0007 vs 0.0057) and aloha (0.0008 vs 0.0095) it does not. The latent-error gap is not evidence for the claim: V-NO never trains its video head (its latent error is that of an untrained head), so V-CO beating it and the copy-current floor is true by construction. No significance test beyond the one-pooled-std rule was run, and the so101 pass is thin (0.0108 vs 0.0064) with 3 seeds.
- **Claim B (direct action prediction is not worse than imagine-select): passes the rule, but it is a sanity check, not strong evidence.** Candidate 0 is the direct prediction and the other 15 are Gaussian perturbations of it, so selection can at best match direct and the rule can hardly fail. It passes on all three datasets. Direct readout beats best-of-16 selection by predicted latents (e.g. pusht 0.153 direct vs 0.363 selected vs 0.380 random). The selector uses an oracle goal (the true future latent), so this is an offline proxy, not the paper's imagine-then-execute loop. Selection beats a random pick on the three real datasets (so the video head carries some goal signal) but not on the tiny fixture used by the smoke script (0.4985 selected vs 0.4870 random); the smoke script reports this rather than asserting it.
- Data scaling on pusht (10 / 40 / 165 episodes), compute per step and the cost estimate: `docs/FEASIBILITY.md`.

## Reproduce the results

Needs the LeRobot v3 datasets under `../datasets/<name>/` (or set `WAM_DATASETS`): `pusht`, `aloha_sim_insertion_human`, `svla_so101_pickplace`. Then:

```
for d in pusht aloha_sim_insertion_human svla_so101_pickplace; do .venv/bin/python scripts/run_experiments.py --dataset $d; done
for n in 10 40; do .venv/bin/python scripts/run_experiments.py --dataset pusht --train-episodes $n; done
.venv/bin/python scripts/aggregate.py   # writes results/SUMMARY.md and results/summary.json
```

Each run writes a manifest (config, seed, git sha, metrics) under `results/`; existing manifests are skipped.

## Matches / differs / untested

- Matches: with vs without video co-training, everything else equal, same budget, 3 seeds; direct action prediction without test-time imagination.
- Differs: ~80 k trained parameters from scratch, not a 6 B video-pretrained backbone; random frozen encoder; offline action MSE on held-out episodes, not LIBERO / RoboTwin task success; oracle goal for selection.
- Differs (data): actions are taken at the subsampled frame, not aggregated over the stride interval (aloha, stride 5, skips intermediate actions). Twelve of the 18 Claim A manifests (aloha, so101) record `git_dirty: true`: they were run from a working tree with uncommitted edits. The later commits changed only the scaling path (`train_episodes` stats handling, `prepare(stats_ds=...)`), test files and docs, which do not affect `train_episodes=None` runs; the pusht Claim A and all scaling manifests are clean.
- Untested: closed-loop success, video-pretrained initialisation, latent CEM planning, bootstrap CIs on selection error vs N, mean-action floor, model-size curve, GPU/MPS timing.

## Checklist

- [x] Frame encoder, latent predictor, action head, chunk selector (`src/wam_repro/models/`)
- [x] Unit tests for models, data, selector known answer, runner (`tests/`)
- [x] Latency and memory bench on CPU (`scripts/bench_latency.py`)
- [x] Smoke script (`scripts/smoke.py`): 57 s on a quiet host; asserts world model beats copy-current and selector invariants
- [x] Two-variant comparison on three real datasets, 3 seeds, pre-registered rule applied
- [x] Data-scaling curve and feasibility memo (`docs/FEASIBILITY.md`)
- [ ] Closed-loop evaluation, video-pretrained backbone, MPS / GPU timing

## Layout

- `src/wam_repro/data/` data loading and fixture (separate module)
- `src/wam_repro/models/` encoder, world model, selector
- `src/wam_repro/train.py` training loop, 3-seed runner, claim rule
- `scripts/smoke.py`, `scripts/bench_latency.py`
