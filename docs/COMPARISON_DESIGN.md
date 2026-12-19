# Comparison design: with vs without video co-training (Fast-WAM, arXiv:2603.16666)

Status: pre-registered before any code or result. Numbers marked PROPOSED may be changed only before the first training run, and the change must be recorded here with a date.

## 1. The two variants compared

Primary comparison (Claim A). Exactly two variants, identical in every respect except one term:

- **V-CO (with co-training):** the claimed ingredient. Loss = L_action + lambda * L_video, lambda = 1.0 (PROPOSED).
- **V-NO (without co-training):** same network, same data, same optimiser. Loss = L_action only, i.e. the video loss weight is set to 0.

Both variants use **direct action prediction** at test time (no candidate scoring). This isolates the training-time ingredient.

Architecture, shared by both (PROPOSED, to be fixed in code before the first run):
- Frozen encoder E produces latents z_t from frames (stop-gradient; never trained). Default: a frozen, randomly initialised conv encoder, so the test suite runs offline with no downloads. A frozen pretrained encoder is an optional extra and must be chosen before the first run. Either way it is the same for both variants and for the baseline.
- Predictor: small transformer over (z_{<=t}, action chunk a_{t:t+8}) that outputs predicted future latents z_hat_{t+1:t+8} and an action head a_hat_{t:t+8}.
- Video loss L_video = MSE(z_hat_{t+1:t+8}, z_{t+1:t+8}).
- Action loss L_action = MSE(a_hat, a_{t:t+8}).
- Parameter count: to be printed and recorded at build time. Both variants must have identical counts (checked by a test).

Note on the paper: the paper's "w.o. co-train" arm still starts from Wan2.2-5B (video-pretrained). Ours starts both arms from scratch. This is a difference, recorded in PAPER.md.

## 2. Budget (held fixed across variants)

- Optimizer steps: 5,000 (PROPOSED). Same for both variants.
- Batch size: 64 windows (PROPOSED). Same.
- Optimiser: AdamW, lr 3e-4, weight decay 1e-4, no schedule (PROPOSED).
- Time base: all datasets resampled to 10 Hz. Chunk length 8 steps; latent horizon 8 steps (PROPOSED).
- Wall-clock and FLOPs are reported separately. V-CO does extra forward work for the video head, so equal steps is not equal compute. We do not match compute.
- If one run takes more than 30 min on the M1 at this budget, the step count is cut and the cut is recorded here **before** any result is seen.

## 3. Data split and seeds

- Split by episode, never by frame. Fixed split seed 1234 for every run, so the test episodes are the same across all seeds.
- Per dataset: 80% train episodes, 20% held-out test episodes. No early stopping, no tuning on test.
- pusht: 206 episodes. aloha_sim_insertion_human: 50 episodes. svla_so101_pickplace: 50 episodes.
- Seeds: 0, 1, 2 (3 seeds per variant per dataset). Seeds change model init and batch order only.
- Total runs for Claim A: 2 variants x 3 datasets x 3 seeds = 18 training runs.

## 4. Metrics

All computed on held-out episodes at every test window (stride 1 over the test set).

1. **Latent-prediction error:** MSE between predicted future latents z_hat and frozen-encoder latents z, averaged over horizon 1-8.
2. **Action error:** MSE between predicted action chunk a_hat and ground-truth chunk a, averaged over the chunk.
3. **Action-selection score:** (Claim B, see section 6.) Lower is better. Defined as the ground-truth action MSE of the chunk chosen by the selector.
4. **"Next frame = current frame" baseline:** predicted future latents are z_t repeated for all 8 horizons (copy-current). Its latent error is computed with the same encoder and the same horizon. Any world model must beat this on metric 1. Its action error is not defined (no action output), so it is reported only for metric 1.
5. Latency (ms per step) and peak memory (MB) per variant, measured on the M1 with a fixed batch, reported separately from quality. Measured by our code only; not compared with the paper's 190 ms.

Reported per dataset, per variant: mean and sample std (ddof=1) over the 3 seeds.

## 5. Pre-registered pass / fail rules (Claim A)

Definitions:
- For each dataset D and variant v, let m_v = mean over 3 seeds of held-out action error (metric 2).
- s_v = sample std of the 3 per-seed values for variant v.
- Pooled std s_p = sqrt((s_CO^2 + s_NO^2) / 2).
- Gap g_D = m_NO - m_CO (positive means co-training is better).

Rule:
- Claim A **reproduces** on dataset D if g_D > s_p (co-training lower by more than one pooled std).
- Claim A **fails to reproduce** overall if g_D <= s_p on at least 2 of the 3 datasets.
- Otherwise Claim A is **inconclusive**.

Also reported, not used for the rule: latent error (metric 1) with the same gap rule, and each variant vs the copy-current baseline (metric 1). A variant that does not beat copy-current on latent error on 2 of 3 datasets is reported as a failure of the world model itself.

## 6. Claim B (secondary, separately pre-registered)

Uses the V-CO checkpoint only. No third model is trained.

- **Direct:** predicted action chunk a_hat (no imagination).
- **Imagine-select:** draw K = 16 candidate chunks: the direct prediction plus 15 Gaussian perturbations (std 0.1 of the action range, PROPOSED). Score each candidate by the distance between its predicted future latents and a goal latent. Pick the argmin. Report its ground-truth action MSE.
- The goal latent is the true future latent z_{t+8} from the held-out episode. This is an **oracle goal**. It is an offline proxy, not the paper's imagine-then-execute loop. Labelled "differs" in PAPER.md.

Rule (mirrors Claim A):
- Claim B **fails to reproduce** if, on at least 2 of 3 datasets, Direct action MSE exceeds Imagine-select action MSE by more than one pooled std (over 3 seeds).

## 7. Tests that must exist before results are reported

- Both variants have identical parameter counts and identical module names (except the video head, which is present in both but unused in V-NO's loss; if so, the count must be identical).
- Setting lambda = 0 makes the V-CO loss equal the V-NO loss for the same batch and seed (unit test).
- Split: no episode appears in both train and test; test set identical across seeds (unit test on the fixture).
- Copy-current baseline: on a synthetic sequence with constant latents, copy-current error is 0 (unit test).

## 8. What would make this design invalid

- Frozen encoder not frozen (gradients reach it): the latent loss can shrink by changing the encoder, so the metric measures nothing. Guard: test that encoder parameters have no grad after a step.
- Test episodes leaking into training or into the chosen step count. Guard: split test and no tuning.
- Changing the step budget, lr or lambda after seeing results. Not allowed; would require a new pre-registration.
