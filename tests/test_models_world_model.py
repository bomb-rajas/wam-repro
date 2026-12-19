import torch

from wam_repro.models.world_model import ACTION_DIM, Predictor, masked_mse

C, H, D = 4, 3, 8


def _p(seed=0):
    torch.manual_seed(seed)
    return Predictor(latent_dim=D, context=C, horizon=H, d_model=16, layers=1, heads=2)


def test_pass_shapes():
    p = _p()
    z = torch.randn(2, C, D)
    a_past = torch.randn(2, C - 1, ACTION_DIM)
    chunk = torch.randn(2, H, ACTION_DIM)
    assert p.action_pass(z, a_past).shape == (2, H, ACTION_DIM)
    assert p.video_pass(z, a_past, chunk).shape == (2, H, D)


def test_action_pass_takes_no_chunk():
    # direct prediction has no access to the future chunk by construction
    import inspect
    assert list(inspect.signature(_p().action_pass).parameters) == ["z", "a_past"]


def test_video_pass_depends_on_chunk():
    p = _p()
    z = torch.randn(1, C, D)
    a_past = torch.randn(1, C - 1, ACTION_DIM)
    c1 = torch.randn(1, H, ACTION_DIM)
    assert not torch.allclose(p.video_pass(z, a_past, c1), p.video_pass(z, a_past, c1 + 1.0))


def test_video_pass_depends_on_past_latents():
    p = _p()
    z = torch.randn(1, C, D)
    a_past = torch.randn(1, C - 1, ACTION_DIM)
    chunk = torch.randn(1, H, ACTION_DIM)
    z2 = z.clone()
    z2[:, 0] += 1.0
    assert not torch.allclose(p.video_pass(z, a_past, chunk), p.video_pass(z2, a_past, chunk))


def test_masked_mse_ignores_padded_dims():
    pred = torch.zeros(2, H, ACTION_DIM)
    target = torch.zeros(2, H, ACTION_DIM)
    target[..., 5:] = 100.0
    mask = torch.arange(ACTION_DIM) < 5
    assert masked_mse(pred, target, mask).item() == 0.0
