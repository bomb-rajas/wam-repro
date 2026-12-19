# Feasibility memo: what a small latent world-action model costs, and what it needs

All "measured" numbers come from commands in this repo (manifests in `results/`, `scripts/bench_latency.py`). Anything marked ESTIMATE or EXTRAPOLATION is not measured. Setup: M1 MacBook Air, CPU, torch 2.16, 4 threads, 64x64 frames, frozen random conv encoder, 2-layer d=64 transformer predictor.

## 1. Compute per step (measured)

`scripts/bench_latency.py` (median of 20, B=64, context 4 + horizon 8 frames, host load ~5):

| item | value |
|---|---|
| frozen encoder + predictor forward | 308.5 ms |
| train step incl. encoder forward on raw frames | 333.4 ms |
| selector decision (K=16 candidates, H=8, one window) | 2.68 ms |
| peak process RSS | 831.8 MB |
| parameters | encoder 320,064 (frozen) + predictor 80,334 (trained) |

In the real runs latents are precomputed once per dataset, so training touches only the predictor: about 28 ms per step at B=64 (observed in a 100-step timing under heavy host load; not recorded in a manifest). One 5,000-step run plus a full held-out evaluation took 72-251 s of wall clock (`results/*/*/*.json`, field `wall_seconds`); encoding all windows of a dataset once took roughly 189-319 s (observed from runner output, not recorded in manifests). The 18 pre-registered Claim A runs plus 12 scaling runs finished in a few hours of wall clock including waits for other jobs. The step cost is dominated by the frozen encoder, which is why caching latents matters.

## 2. Data needs: scaling with episodes (measured, pusht, 3 seeds, held-out action MSE, normalised units)

| train episodes | V-CO (with video loss) | V-NO (action loss only) |
|---|---|---|
| 10 | 0.3953 ± 0.0214 | 0.3532 ± 0.0161 |
| 40 | 0.2563 ± 0.0048 | 0.2368 ± 0.0078 |
| 165 (all) | 0.1531 ± 0.0039 | 0.1538 ± 0.0070 |

The held-out episodes are identical at every point and action targets use full-train normalisation statistics; the latent inputs are z-scored with the statistics of the kept train episodes, so their scale differs slightly with N, a known caveat (the subsample is taken after the split). Error falls with data at every point and has not flattened at 165 episodes. A log-log fit through the two end points gives an exponent of about -0.34 (V-CO) and -0.30 (V-NO). EXTRAPOLATION from three points: under that exponent, halving the error from 0.153 would need roughly 7-8x more episodes (about 1,200), and the fit is not evidence the trend continues. At 10 and 40 episodes the video loss did not help; it was worse than action-only at 10 episodes (gap larger than the pooled std). Both models are small and the encoder is random, so this says little about large pretrained models.

A model-size curve was not run (not enough value at this scale; listed as untested).

## 3. Cost of the paper's setting (ESTIMATE, not measured)

The paper (arXiv:2603.16666) uses a ~6B-parameter backbone and states 8 GPUs (LIBERO) and 64 GPUs (RoboTwin) in its repo README; it does not state training time or GPU type (see PAPER.md). Assuming 1-3 days of wall clock, which is our assumption and not the paper's, that is about 190-580 GPU-hours (LIBERO) and 1,500-4,600 GPU-hours (RoboTwin). At an assumed $2 per GPU-hour that is roughly $400-1,200 and $3,000-9,000. Our own model is about 5 orders of magnitude smaller in parameters (80 k trained vs ~6 B), so none of our timings extrapolate to it.

## 4. Recommendation

- **Defer** investing in this small-scale design as a way to settle the video co-training question. At this scale the ingredient ablation shows no reliable action benefit on 2 of 3 datasets (pre-registered rule: Claim A fails to reproduce), and the effect is negative at 10 episodes.
- **Invest** the next test where the claim has a chance: start both arms from a video-pretrained backbone (as the paper does), which needs GPU time, and report on a closed-loop simulator, not offline action MSE.
- Cheap next tests on this machine: a frozen pretrained encoder instead of a random one; longer horizon; a goal that is not the oracle future latent (our selector uses the oracle, so its result is an upper bound on a real goal proxy).
- Evidence this rests on: `results/SUMMARY.md`, 30 manifests. Offline action MSE is not closed-loop success.
