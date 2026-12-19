"""Claim A comparison (docs/COMPARISON_DESIGN.md): V-CO (lambda_video=1) vs V-NO (lambda_video=0).

Encoder is frozen (random conv, fixed seed, shared by every run). Latents are precomputed once per
dataset, so each training step only touches the predictor. Items are SeqDataset windows:
frames [C+H,3,H,W] float, actions [C+H-1,14], chunk [H,14], action_mask [14] bool.
"""
import math
import random
from dataclasses import asdict, dataclass

import numpy as np
import torch

from .models.encoder import FrameEncoder
from .models.selector import candidates, goal_scores, select_index, selection_report
from .models.world_model import Predictor, masked_mse

VARIANTS = {"V-CO": 1.0, "V-NO": 0.0}  # lambda on the video loss


@dataclass
class TrainConfig:
    lambda_video: float = 1.0
    latent_dim: int = 64
    d_model: int = 64
    layers: int = 2
    heads: int = 4
    context: int = 4
    horizon: int = 8
    steps: int = 5000
    batch: int = 64
    lr: float = 3e-4
    weight_decay: float = 1e-4
    k_candidates: int = 16
    noise_frac: float = 0.1        # candidate noise std = noise_frac * mean action span (PROPOSED in design)
    eval_windows: int = 2000       # shortcut: evenly spaced cap on held-out windows; full set for the real run


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)  # fixed for reproducible CPU results
    torch.use_deterministic_algorithms(True)


def make_encoder(cfg: TrainConfig) -> FrameEncoder:
    """Frozen random encoder. Fixed seed so every variant, seed and baseline sees the same latents."""
    torch.manual_seed(0)
    enc = FrameEncoder(cfg.latent_dim).eval()
    enc.requires_grad_(False)
    return enc


@torch.no_grad()
def precompute(ds, enc: FrameEncoder, cfg: TrainConfig) -> dict:
    """Encode every window once. Returns tensors: z [N,W,D], a_past [N,C-1,A], chunk [N,H,A], mask [A]."""
    c = cfg.context
    zs, ap, ch = [], [], []
    for i in range(len(ds)):
        it = ds[i]
        zs.append(enc(it["frames"][None])[0])
        ap.append(it["actions"][: c - 1])
        ch.append(it["chunk"])
    mask = ds[0]["action_mask"].bool()
    return {"z": torch.stack(zs), "a_past": torch.stack(ap), "chunk": torch.stack(ch), "mask": mask}


def prepare(train_ds, val_ds, cfg: TrainConfig, stats_ds=None) -> tuple[dict, dict]:
    """Frozen-encode both splits, then z-score latents with TRAIN-split stats (per dim).

    Needed because the frozen random encoder gives latents with std ~1e-3, so raw MSE is
    meaningless (copy-current baseline is ~0 at that scale). Same transform for every variant.
    stats_ds: optional dataset whose latents give the stats (the full train split when train_ds is a subsample).
    """
    enc = make_encoder(cfg)
    tr, va = precompute(train_ds, enc, cfg), precompute(val_ds, enc, cfg)
    src = tr if stats_ds is None else precompute(stats_ds, enc, cfg)
    z = src["z"].reshape(-1, src["z"].shape[-1])
    mu, sd = z.mean(0), z.std(0).clamp_min(1e-6)
    for c in (tr, va):
        c["z"] = (c["z"] - mu) / sd
    return tr, va


def make_predictor(cfg: TrainConfig) -> Predictor:
    return Predictor(cfg.latent_dim, cfg.context, cfg.horizon, d_model=cfg.d_model,
                     layers=cfg.layers, heads=cfg.heads)


def losses(pred: Predictor, z, a_past, chunk, mask, lam: float):
    """Returns (total, action_loss, video_loss). lam=0 skips the video pass (V-NO)."""
    c = pred.C
    l_act = masked_mse(pred.action_pass(z[:, :c], a_past), chunk, mask)
    if lam == 0.0:
        return l_act, l_act, None
    l_vid = ((pred.video_pass(z[:, :c], a_past, chunk) - z[:, c:]) ** 2).mean()
    return l_act + lam * l_vid, l_act, l_vid


def train(cache: dict, cfg: TrainConfig, seed: int) -> tuple[Predictor, list]:
    seed_everything(seed)
    pred = make_predictor(cfg)
    opt = torch.optim.AdamW(pred.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    gen = torch.Generator().manual_seed(seed)
    n = cache["z"].shape[0]
    log = []
    for step in range(cfg.steps):
        idx = torch.randint(n, (cfg.batch,), generator=gen)
        loss, l_act, l_vid = losses(pred, cache["z"][idx], cache["a_past"][idx], cache["chunk"][idx],
                                    cache["mask"], cfg.lambda_video)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % max(1, cfg.steps // 5) == 0 or step == cfg.steps - 1:
            log.append({"step": step, "loss": float(loss.detach()), "act": float(l_act.detach())})
    return pred, log


def action_span(cache: dict) -> float:
    """Mean over real action dims of (max - min) of the expert chunks: the scale for candidate noise."""
    ch = cache["chunk"][:, :, cache["mask"]].reshape(-1, int(cache["mask"].sum()))
    return float((ch.max(0).values - ch.min(0).values).mean())


@torch.no_grad()
def evaluate(pred: Predictor, cache: dict, cfg: TrainConfig, noise_std: float, seed: int) -> dict:
    n = cache["z"].shape[0]
    idx = np.linspace(0, n - 1, min(n, cfg.eval_windows)).astype(int)
    gen = torch.Generator().manual_seed(seed + 1000)
    c = cfg.context
    lat_m, lat_c, act_d, sel, orc, rnd = [], [], [], [], [], []
    mask = cache["mask"]
    for i in idx:
        z, ap, chunk = cache["z"][i], cache["a_past"][i], cache["chunk"][i]
        z_fut = z[c:]
        zh = pred.video_pass(z[None, :c], ap[None], chunk[None])[0]           # GT chunk, teacher-forced
        lat_m.append(float(((zh - z_fut) ** 2).mean()))
        lat_c.append(float(((z[c - 1].expand_as(z_fut) - z_fut) ** 2).mean()))  # next-frame = current-frame
        direct = pred.action_pass(z[None, :c], ap[None])[0]
        act_d.append(_mse(direct, chunk, mask))
        cands = candidates(direct, cfg.k_candidates, noise_std, gen, mask)
        scores = goal_scores(pred, z[:c], ap, cands, z[-1])                  # oracle goal: z_{t+H}
        rep = selection_report(cands, chunk, mask, select_index(scores))
        sel.append(rep["selected"]); orc.append(rep["oracle"]); rnd.append(rep["random"])
    return {"latent_mse_model": float(np.mean(lat_m)), "latent_mse_copy": float(np.mean(lat_c)),
            "action_mse_direct": float(np.mean(act_d)),
            "action_mse_selected": float(np.mean(sel)), "action_mse_oracle": float(np.mean(orc)),
            "action_mse_random": float(np.mean(rnd))}


def _mse(pred, target, mask) -> float:
    return float(masked_mse(pred[None], target[None], mask))


def run_once(cfg: TrainConfig, train_cache: dict, val_cache: dict, seed: int) -> dict:
    pred, log = train(train_cache, cfg, seed)
    out = evaluate(pred, val_cache, cfg, cfg.noise_frac * action_span(train_cache), seed)
    out.update(seed=seed, train_log=log)
    return out


def run_seeds(cfg: TrainConfig, train_cache: dict, val_cache: dict, seeds=(0, 1, 2)) -> dict:
    runs = [run_once(cfg, train_cache, val_cache, s) for s in seeds]
    keys = [k for k in runs[0] if k not in ("seed", "train_log")]
    mean = {k: float(np.mean([r[k] for r in runs])) for k in keys}
    std = {k: float(np.std([r[k] for r in runs], ddof=1)) if len(runs) > 1 else 0.0 for k in keys}
    return {"config": asdict(cfg), "runs": runs, "mean": mean, "std": std}


def claim_a_rule(co_vals: list[float], no_vals: list[float]) -> dict:
    """COMPARISON_DESIGN section 5 on one dataset. Lower error is better; gap = NO - CO.
    Reproduces if gap > pooled sample std (ddof=1) over the seeds."""
    m_co, m_no = float(np.mean(co_vals)), float(np.mean(no_vals))
    s_co = float(np.std(co_vals, ddof=1)) if len(co_vals) > 1 else 0.0
    s_no = float(np.std(no_vals, ddof=1)) if len(no_vals) > 1 else 0.0
    pooled = math.sqrt((s_co ** 2 + s_no ** 2) / 2)
    gap = m_no - m_co
    return {"gap": gap, "pooled_std": pooled, "reproduces": gap > pooled}
