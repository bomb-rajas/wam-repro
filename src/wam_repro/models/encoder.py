import torch
from torch import nn


class FrameEncoder(nn.Module):
    """Conv encoder: [B,T,3,H,W] (uint8 or float in [0,1]) -> [B,T,latent_dim].

    Pools to a fixed 8x8 grid so spatial position survives (needed for moving objects)
    and so any H,W >= 16 works.
    """

    def __init__(self, latent_dim: int = 32, width: int = 32):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, width, 5, stride=2, padding=2), nn.GELU(),
            nn.Conv2d(width, 2 * width, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv2d(2 * width, 2 * width, 3, stride=2, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d((8, 8)),
        )
        self.proj = nn.Linear(2 * width * 64, latent_dim)

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        if frames.dtype == torch.uint8:
            frames = frames.float() / 255.0
        b, t = frames.shape[:2]
        x = self.conv(frames.flatten(0, 1))
        return self.proj(x.flatten(1)).view(b, t, -1)
