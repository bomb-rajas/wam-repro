# Paper choice: Fast-WAM (arXiv:2603.16666)

Status: written before any code. Facts below were fetched on 2026-12-19. Anything marked UNVERIFIED was not confirmed from a primary source.

## 1. Candidate check

| arXiv ID | Title (verified on abstract page) | Decision |
|---|---|---|
| 2603.16666 | "Fast-WAM: Do World Action Models Need Test-time Future Imagination?" (v2, 23 Mar 2026) | **Chosen** |
| 2504.02792 | "Unified World Models: Coupling Video and Action Diffusion for Pretraining on Large Robotic Datasets" | Rejected: repo has no license (GitHub API `license: null`, no LICENSE file, raw URL 404). Results appear only as images, so the numbers could not be read. |
| 2506.09985 | "V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning" | Rejected: headline is zero-shot planning on Franka arms after pretraining on over 1M hours of video. Not testable on a laptop. Code repo is MIT. |

All three IDs resolved to the titles above.

## 2. Exact claim under test

Source: abstract of arXiv:2603.16666 v2.

- Claim A (ingredient): video co-training during training matters. "Removing video co-training causes a much larger performance drop."
- Claim B (test-time imagination is not needed): Fast-WAM "skips future prediction at test time" and "remains competitive with imagine-then-execute variants."
- Latency (reported, not the headline): 190 ms per step, "over 4x faster" than imagine-then-execute WAMs.

**Headline we test: Claim A**, the claim the comparison is designed around. Claim B is a second, separately pre-registered comparison (see COMPARISON_DESIGN.md, section 4).

## 3. The paper's own numbers (cited, not ours)

Verbatim from the arXiv HTML (v2) tables. The rows were read from flattened HTML and row alignment was reconstructed. Averages were checked by hand: LIBERO 97.6 = (98.2+100.0+97.0+95.2)/4; w.o. co-train 93.5 = (89.2+99.2+95.4+90.0)/4 = 93.45; RoboTwin 91.8 = (91.88+91.78)/2; w.o. 83.8 = (82.76+84.80)/2.

**Table 2, "Results on LIBERO"** (Spatial / Object / Goal / Long / Average; no embodied pretraining for Fast-WAM)
- Fast-WAM: 98.2 / 100.0 / 97.0 / 95.2 / **97.6**
- Fast-WAM-Joint: 99.6 / 99.4 / 98.2 / 96.8 / 98.5
- Fast-WAM-IDM: 98.8 / 97.8 / 97.8 / 97.6 / 98.0
- Fast-WAM w.o. video co-train: 89.2 / 99.2 / 95.4 / 90.0 / **93.5**

**Table 1, "Results on RoboTwin"** (Clean / Rand. / Average)
- Fast-WAM: 91.88 / 91.78 / **91.8**
- Fast-WAM-Joint: 90.84 / 90.32 / 90.6
- Fast-WAM-IDM: 91.16 / 91.34 / 91.3
- Fast-WAM w.o. video co-train: 82.76 / 84.80 / **83.8**

Metric: success rate (%). Table captions say Fast-WAM "remains close to" / "highly comparable" with the imagine-then-execute variants, and that removing video co-training "causes a substantial drop" (RoboTwin) / "outperforms ... by a clear margin" (LIBERO).

Latency: 190 ms for Fast-WAM and 810 ms for Fast-WAM-IDM (text and Figure 4, right panel; no latency table). Measured on one RTX 5090D V2 32GB. Fast-WAM-Joint and w.o.-co-train latency: not stated in the text.

Per-suite numbers were taken from one HTML pass. The row order and averages were cross-checked above. Mark as read-from-HTML, not re-read from the PDF.

## 4. Paper setup (what the paper used)

- Backbone: Wan2.2-5B (video DiT, text encoder, video VAE), plus a 1B action expert (hidden dim 1024). About 6B parameters total. Source: arXiv HTML, section on the model.
- Benchmarks: LIBERO (500 demos per suite, 10 tasks per suite, per the paper's dataset description; 50 demos per task is our arithmetic, not stated by the paper), RoboTwin 2.0 (2,500 clean + 25,000 randomized demos), plus real-world (60 h teleoperated).
- Training hardware: 8 GPUs for LIBERO and 64 GPUs for RoboTwin (repo README). The paper does not state total training compute. UNVERIFIED: exact GPU type for training.
- Software (repo README): Python 3.10, PyTorch 2.7.1 with CUDA cu128, `pip install -e .`, mujoco 3.3.2 for LIBERO.

## 5. Code license

- Repo: https://github.com/yuantianyuan01/FastWAM (1705 stars at fetch time).
- GitHub API reports `license: other` / `NOASSERTION`.
- The LICENSE file in the repo root is **MIT** (full text read). Its wording: "Except for third-party code and files that retain their original license headers, this repository is released under the MIT License." Copyright line: "(c) 2026 The FastWAM Authors".
- The two readings disagree only because GitHub could not auto-detect the license. The file itself is MIT.
- `third_party/RoboTwin` is vendored. Its license is UNVERIFIED (not checked). The README says RoboTwin evaluation code is adapted from the upstream RoboTwin repo.
- The README has no license section.
- Paper text: arXiv license badge is CC BY 4.0 (this is the paper, not the code).

## 6. What we shrink, and why

We cannot test the paper's claim at its scale on an M1 laptop. A 6B-parameter video DiT, 8-64 GPU training, and LIBERO/RoboTwin simulators are out of reach. We keep the **ingredient ablation** (with vs without video co-training, everything else equal) and shrink everything else.

| Paper | Ours | Why |
|---|---|---|
| Wan2.2-5B video DiT, 1B action expert | Small model written from scratch: a small latent predictor plus an action head, parameters chosen to fit one M1 run (exact size: to be fixed in COMPARISON_DESIGN.md before the first run) | Laptop memory and time |
| Video-pretrained init (the "w.o. co-train" arm still starts from Wan2.2) | No video pretraining in either arm | No pretrained video weights on laptop; the "w.o." arm is then not the same as the paper's |
| LIBERO, RoboTwin (simulator success rate) | pusht, aloha_sim_insertion_human, svla_so101_pickplace (offline, held-out episodes) | No simulator rollouts offline; the datasets are local |
| Success rate | Offline proxies: held-out latent error, held-out action error, action-selection score (see COMPARISON_DESIGN.md) | Success rate needs a simulator |
| Full-scale training | Fixed step budget, 3 seeds | Laptop budget |

Dataset facts (from `meta/info.json` and README, read 2026-12-19):
- `pusht`: 206 episodes, 25,650 frames, 10 fps. Image key `observation.image`, 96x96x3. State and action 2-D. License mit (README).
- `aloha_sim_insertion_human`: 50 episodes, 25,000 frames, 50 fps. Image key `observation.images.top`, 480x640x3. State and action 14-D. License mit (README).
- `svla_so101_pickplace`: 50 episodes, 11,939 frames, 30 fps. Image keys `observation.images.up` and `observation.images.side`, each 480x640x3. State and action 6-D. License apache-2.0 (README).
- Extra datasets present but not in the plan: `koch_pick_place_1_lego`, `xarm_lift_medium`. Not used.

Time-base decision: resample all datasets to 10 Hz so horizons mean the same thing across datasets. Chunk length and latent horizon: 8 steps. Both are proposals; they are fixed in COMPARISON_DESIGN.md before the first run.

Note: the prompt says pusht has 206 episodes. Confirmed.

## 7. Pre-registered result that counts as failing to reproduce

Fixed now, before any result exists. Full definitions are in COMPARISON_DESIGN.md, section 5.

- **Claim A fails to reproduce** if, on at least 2 of the 3 datasets, the co-trained arm's mean held-out action MSE is not lower than the no-co-train arm's by more than one pooled standard deviation across the 3 seeds.
- **Claim B fails to reproduce** if, on at least 2 of the 3 datasets, direct action prediction (no test-time imagination) has held-out action MSE worse than imagination-based selection by more than one pooled standard deviation.
- A "pass" on either claim is a **partial** reproduction only. The paper's headline is success rate on simulators we do not run.

The paper's own gaps are cited for reference only and are not our threshold: Claim A, LIBERO 97.6 vs 93.5 (+4.1 points), RoboTwin 91.8 vs 83.8 (+8.0 points). Claim B, Fast-WAM vs IDM, LIBERO 97.6 vs 98.0 (-0.4), RoboTwin 91.8 vs 91.3 (+0.5).

## 8. Matches / differs / untestable (filled 2026-12-20 from results/SUMMARY.md)

| Item | Status | Result |
|---|---|---|
| Claim A direction (co-training lowers held-out action error) | does NOT reproduce under the pre-registered rule | gap > pooled std on 1 of 3 datasets (so101 only); pusht 0.0007 vs 0.0057, aloha 0.0008 vs 0.0095. Latent error is lower with co-training on all 3, but V-NO's video head is untrained, so this is uninformative. |
| Claim A magnitude vs paper's +4.1 / +8.0 points | untestable (different metric and benchmarks) | n/a |
| Claim B (direct prediction competitive with imagination) | consistent (reproduces under the rule), oracle-goal proxy | direct beats best-of-16 selection on all 3 datasets; weak test because candidates are perturbations of the direct prediction |
| Success rate on LIBERO / RoboTwin | untestable offline (no simulator rollouts) | n/a |
| Video-pretrained backbone (Wan2.2-5B) | differs (shrunk, from scratch) | n/a |
| "w.o. co-train" arm with video-pretrained init | differs (ours has no video pretraining in either arm) | n/a |
| Candidate-chunk scoring by predicted latents | differs (not the paper's Joint or IDM mechanism; our proxy uses an oracle future-latent goal) | n/a |
| Latency 190 ms on RTX 5090D | untestable on M1; we measure our own latency only | train step 333 ms, selector 2.7 ms (docs/FEASIBILITY.md) |
| Real-world tasks (60 h teleop) | untestable | n/a |
| Joint and IDM variants | differs / not run | n/a |

## 9. Unverified details

- Per-suite numbers come from one HTML read (cross-checked only by averages).
- Training GPU type and total compute: not stated in the paper text we read.
- `third_party/RoboTwin` license: not checked.
- Dataset license mapping: from README front matter, one grep pass.
- Full PDF not read; only the arXiv HTML v2 and abstract page.
