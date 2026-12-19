import torch

from wam_repro.models.encoder import FrameEncoder


def test_encoder_shape_for_any_hw():
    enc = FrameEncoder(latent_dim=16)
    for hw in (32, 48):
        x = torch.rand(2, 5, 3, hw, hw)
        assert enc(x).shape == (2, 5, 16)


def test_encoder_accepts_uint8_and_scales_to_unit_range():
    enc = FrameEncoder(latent_dim=8).eval()
    x = torch.randint(0, 256, (1, 2, 3, 32, 32), dtype=torch.uint8)
    z_u8 = enc(x)
    z_f = enc(x.float() / 255.0)
    assert torch.allclose(z_u8, z_f, atol=1e-6)


def test_encoder_deterministic_given_seed():
    torch.manual_seed(0)
    a = FrameEncoder(latent_dim=8)(torch.rand(1, 3, 3, 32, 32))
    torch.manual_seed(0)
    b = FrameEncoder(latent_dim=8)(torch.rand(1, 3, 3, 32, 32))
    assert torch.equal(a, b)
