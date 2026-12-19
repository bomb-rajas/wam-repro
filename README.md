# wam-repro: small-scale partial reproduction

A small-scale partial reproduction of an action-conditioned world-model study: a frame encoder, a latent predictor with an action head, and a chunk selector. Scale is deliberately small (CPU, offline, a fixture video) and is not a replication of any published result.

## Quickstart

```
python3 -m venv .venv && .venv/bin/pip install -e '.[dev,video]' && .venv/bin/python scripts/smoke.py
```

The `video` extra (`av`) is needed by the fixture and the smoke run; `pyarrow` is a core dependency.

## Claim

Pending paper selection (see docs/PAPER.md).

## Results

Smoke run on the fixture (`scripts/smoke.py`, 3 seeds, 600 steps). V-CO mean +- std over seeds; the random column is a mean over candidates with no std printed.

| variant | latent MSE (model) | latent MSE (copy-current) | action MSE direct | action MSE selected | action MSE random |
|---|---|---|---|---|---|
| V-CO | 1.7287 +- 0.0415 | 1.7997 | 0.4202 +- 0.0351 | 0.4985 +- 0.0308 | 0.4870 |
| V-NO | 1.9306 +- 0.0059 | 1.7997 | 0.4585 +- 0.0253 | 0.5145 +- 0.0305 | 0.5258 |

The selector does not beat random (V-CO selected 0.4985 vs random 0.4870), so the smoke selector assertion fails and no selector result is claimed. Diagnosis: the chunk-conditioned video head barely uses the chunk on held-out windows (it fits the chunk on training windows), so the end-latent goal distance carries little signal about chunk error. Candidate noise also perturbed the zero-padded action dims; that is fixed, but it did not change the outcome. The smoke assertions were not changed.

## Checklist

- [x] Frame encoder, latent predictor, action head, chunk selector (`src/wam_repro/models/`)
- [x] Unit tests for models and training (`tests/test_models_*.py`)
- [x] Latency and memory bench on CPU (`scripts/bench_latency.py`)
- [ ] Smoke script runs under 90 s on CPU: 62 s on the pre-change code; 117-122 s for the current code while host load average was 40-57 (`scripts/smoke.py`)
- [ ] Smoke assertions pass: selector beating random selection currently fails
- [ ] Two-variant comparison on the chosen paper's datasets (see docs/COMPARISON_DESIGN.md)
- [ ] Results on real datasets
- [ ] MPS / GPU timing

## Layout

- `src/wam_repro/data/` data loading and fixture (separate module)
- `src/wam_repro/models/` encoder, world model, selector
- `src/wam_repro/train.py` training loop, 3-seed runner, claim rule
- `scripts/smoke.py`, `scripts/bench_latency.py`
