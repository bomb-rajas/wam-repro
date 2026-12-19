"""Measure CPU latency (median over repeats) and peak memory for model steps."""
import platform
import resource
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch  # noqa: E402

from wam_repro.models.selector import candidates, goal_scores  # noqa: E402
from wam_repro.train import TrainConfig, make_encoder, make_predictor, seed_everything  # noqa: E402

REPEATS = 20
WARMUP = 3


def timed(fn):
    for _ in range(WARMUP):
        fn()
    times = []
    for _ in range(REPEATS):
        t0 = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t0) * 1e3)
    return statistics.median(times)


def peak_rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # ru_maxrss is bytes on macOS, KiB on Linux
    return r / 2**20 if platform.system() == "Darwin" else r / 2**10


def main():
    seed_everything(0)
    cfg = TrainConfig()
    size = 64
    enc = make_encoder(cfg)
    pred = make_predictor(cfg)
    opt = torch.optim.AdamW(pred.parameters(), lr=cfg.lr)
    C, H, A, B = cfg.context, cfg.horizon, 14, cfg.batch
    frames = torch.rand(B, C + H, 3, size, size)
    acts = torch.randn(B, C - 1 + H, A)
    mask = torch.ones(A, dtype=torch.bool)
    gen = torch.Generator().manual_seed(0)

    def forward():
        with torch.no_grad():
            z = enc(frames[:, :C + H])
            pred.video_pass(z[:, :C], acts[:, :C - 1], acts[:, C - 1:C - 1 + H])

    z1 = enc(frames[:1, :C])[0]
    d1 = pred.action_pass(z1[None], acts[:1, :C - 1])[0]

    def select():
        with torch.no_grad():
            cands = candidates(d1, cfg.k_candidates, 0.1, gen)
            goal_scores(pred, z1, acts[0, :C - 1], cands, z1[-1])

    def train_step():
        z = enc(frames[:, :C + H]).detach()
        p = pred.video_pass(z[:, :C], acts[:, :C - 1], acts[:, C - 1:C - 1 + H])
        loss = ((p - z[:, C:]) ** 2).mean() + ((pred.action_pass(z[:, :C], acts[:, :C - 1]) - acts[:, C - 1:C - 1 + H]) ** 2 * mask).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    rows = [
        (f"encoder+predictor forward (B={B})", timed(forward)),
        (f"selector decision (K={cfg.k_candidates}, H={H})", timed(select)),
        (f"train step (B={B}, lambda=1)", timed(train_step)),
    ]
    print(f"device=cpu torch={torch.__version__} threads={torch.get_num_threads()} repeats={REPEATS}")
    for name, ms in rows:
        print(f"{name:<40} median {ms:8.2f} ms")
    print(f"peak process RSS {peak_rss_mb():.1f} MB (max over run)")
    print(f"params encoder={sum(p.numel() for p in enc.parameters())} predictor={sum(p.numel() for p in pred.parameters())}")


if __name__ == "__main__":
    main()
