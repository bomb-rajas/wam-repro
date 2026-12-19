# wam-repro: small-scale partial reproduction

A small-scale partial reproduction of an action-conditioned world-model study: a frame encoder, a latent predictor with an action head, and a chunk selector. Scale is deliberately small (CPU, offline, a fixture video) and is not a replication of any published result.

## Quickstart

```
python -m venv .venv && pip install -e '.[dev]' && python scripts/smoke.py
```

Optional video loading: `pip install -e '.[video]'`.

## Claim

Pending paper selection (see docs/PAPER.md).

## Results

Pending. The smoke script currently fails its selector assertion on the fixture; no result is claimed here.

## Checklist

- [x] Frame encoder, latent predictor, action head, chunk selector (`src/wam_repro/models/`)
- [x] Unit tests for models and training (`tests/test_models_*.py`)
- [x] Latency and memory bench on CPU (`scripts/bench_latency.py`)
- [x] Smoke script runs on the fixture in under 90 s on CPU (`scripts/smoke.py`)
- [ ] Smoke assertions pass: selector beating random selection currently fails
- [ ] Two-variant comparison on the chosen paper's datasets (see docs/COMPARISON_DESIGN.md)
- [ ] Results on real datasets
- [ ] MPS / GPU timing

## Layout

- `src/wam_repro/data/` data loading and fixture (separate module)
- `src/wam_repro/models/` encoder, world model, selector
- `src/wam_repro/train.py` training loop, 3-seed runner, claim rule
- `scripts/smoke.py`, `scripts/bench_latency.py`
