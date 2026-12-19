import torch

from wam_repro.models.world_model import ACTION_DIM
from wam_repro.train import (TrainConfig, claim_a_rule, losses, make_encoder, make_predictor,
                             precompute, run_once, run_seeds, train)

C, H, HW = 2, 3, 16


def _items(n=3, t=12, seed=0):
    """Fake SeqDataset windows: frames [C+H,3,HW,HW] float, actions [C+H-1,14], chunk [H,14], mask [14]."""
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        for _ in range(t - (C + H) + 1):
            frames = torch.rand(C + H, 3, HW, HW, generator=g)
            acts = torch.randn(C + H - 1, 2, generator=g)
            acts = torch.nn.functional.pad(acts, (0, ACTION_DIM - 2))
            mask = torch.arange(ACTION_DIM) < 2
            out.append({"frames": frames, "actions": acts, "chunk": acts[C - 1:C - 1 + H].clone(),
                        "action_mask": mask})
    return out


class _DS:
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def _cfg(**kw):
    base = dict(latent_dim=8, d_model=16, layers=1, heads=2, context=C, horizon=H, steps=5,
                batch=4, k_candidates=4, eval_windows=10)
    base.update(kw)
    return TrainConfig(**base)


def _cache(cfg, seed=0):
    return precompute(_DS(_items(seed=seed)), make_encoder(cfg), cfg)


def test_config_fields_match_design():
    c = TrainConfig()
    assert (c.steps, c.batch, c.lr, c.weight_decay, c.horizon, c.context) == (5000, 64, 3e-4, 1e-4, 8, 4)


def test_precompute_shapes_and_frozen_encoder():
    cfg = _cfg()
    enc = make_encoder(cfg)
    assert all(not p.requires_grad for p in enc.parameters())
    cache = precompute(_DS(_items()), enc, cfg)
    n = len(_items())
    assert cache["z"].shape == (n, C + H, 8)
    assert cache["a_past"].shape == (n, C - 1, ACTION_DIM)
    assert cache["chunk"].shape == (n, H, ACTION_DIM)


def test_lambda_zero_loss_equals_action_loss_and_skips_video_head():
    cfg = _cfg()
    cache = _cache(cfg)
    pred = make_predictor(cfg)
    z, ap = cache["z"][:4, :C], cache["a_past"][:4]
    ch, mask = cache["chunk"][:4], cache["mask"]
    total0, act0, vid0 = losses(pred, cache["z"][:4], ap, ch, mask, lam=0.0)
    assert vid0 is None and torch.equal(total0, act0)
    total1, act1, vid1 = losses(pred, cache["z"][:4], ap, ch, mask, lam=1.0)
    assert torch.allclose(total1, act1 + vid1)


def test_lambda_zero_gives_no_gradient_to_video_head():
    cfg = _cfg()
    cache = _cache(cfg)
    pred = make_predictor(cfg)
    loss, _, _ = losses(pred, cache["z"][:4], cache["a_past"][:4], cache["chunk"][:4], cache["mask"], 0.0)
    loss.backward()
    assert pred.vid_out.weight.grad is None or float(pred.vid_out.weight.grad.abs().sum()) == 0.0


def test_train_is_deterministic_per_seed():
    cfg = _cfg()
    cache = _cache(cfg)
    a, _ = train(cache, cfg, seed=3)
    b, _ = train(cache, cfg, seed=3)
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.equal(pa, pb)


def test_run_once_metrics_and_oracle_bound():
    cfg = _cfg()
    r = run_once(cfg, _cache(cfg, seed=0), _cache(cfg, seed=5), seed=1)
    assert r["action_mse_oracle"] <= r["action_mse_selected"] + 1e-9
    assert r["action_mse_oracle"] <= r["action_mse_random"] + 1e-9
    assert r["latent_mse_copy"] > 0


def test_run_seeds_three_seeds_aggregate():
    cfg = _cfg()
    r = run_seeds(cfg, _cache(cfg, seed=0), _cache(cfg, seed=5), seeds=(0, 1, 2))
    assert len(r["runs"]) == 3 and "latent_mse_model" in r["mean"] and r["std"]["latent_mse_model"] >= 0


def test_claim_a_rule_pooled_std():
    r = claim_a_rule([1.0, 1.0, 1.0], [2.0, 2.0, 2.0])
    assert r["gap"] == 1.0 and r["pooled_std"] == 0.0 and r["reproduces"]
    r2 = claim_a_rule([1.0, 2.0, 3.0], [1.5, 2.5, 3.5])
    assert not r2["reproduces"]  # gap 0.5 < pooled std 1.0


def _const_cache(n=6, c=4, h=8, d=64, a=14):
    import torch
    return dict(z=torch.ones(n, c + h, d), a_past=torch.zeros(n, c - 1, a), chunk=torch.zeros(n, h, a),
                mask=torch.ones(a, dtype=torch.bool))


def test_copy_current_is_zero_on_constant_latents_and_eval_covers_all_windows():
    from wam_repro.train import TrainConfig, evaluate, make_predictor
    cache = _const_cache()
    cfg = TrainConfig(eval_windows=10**9, k_candidates=3)
    pred = make_predictor(cfg)
    full = evaluate(pred, cache, cfg, 0.1, 0)
    assert full["latent_mse_copy"] == 0.0
    capped = evaluate(pred, cache, TrainConfig(eval_windows=6, k_candidates=3), 0.1, 0)
    assert full == capped  # cap >= n windows evaluates every window, identically


def test_prepare_stats_ds_controls_latent_zscore(tmp_path):
    from wam_repro.data.fixture import make_fixture
    from wam_repro.data.sequences import SeqDataset
    from wam_repro.train import TrainConfig, prepare
    root = str(make_fixture(tmp_path / "fixture"))
    kw = dict(ctx=2, future=2, horizon=2, image_size=32, seed=1)
    cfg = TrainConfig(context=2, horizon=2)
    full, sub, val = (SeqDataset(root, "train", **kw), SeqDataset(root, "train", train_episodes=2, **kw),
                      SeqDataset(root, "val", **kw))
    ref = prepare(full, val, cfg)[1]["z"]
    assert not torch.allclose(prepare(sub, val, cfg)[1]["z"], ref)
    assert torch.allclose(prepare(sub, val, cfg, stats_ds=full)[1]["z"], ref)
