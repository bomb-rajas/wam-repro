import torch
from torch import nn

ACTION_DIM = 14  # SeqDataset pads every dataset to 14 dims; action_mask marks the real ones


class Predictor(nn.Module):
    """Small transformer predictor shared by the action head and the video (latent) head.

    Context: C frames' latents + the C-1 past actions. Tokens are (z_s, a_s), last action zeroed.
    action_pass(z, a_past)       -> a_hat [B,H,A]     (direct action prediction; sees no chunk)
    video_pass(z, a_past, chunk) -> z_hat [B,H,D]     (future latents conditioned on a candidate chunk)
    Both passes use the same trunk weights, so both variants have identical parameters.
    """

    def __init__(self, latent_dim: int, context: int, horizon: int, action_dim: int = ACTION_DIM,
                 d_model: int = 64, layers: int = 2, heads: int = 4):
        super().__init__()
        self.C, self.H, self.A = context, horizon, action_dim
        self.ctx_in = nn.Linear(latent_dim + action_dim, d_model)
        self.chunk_in = nn.Linear(action_dim, d_model)
        self.act_q = nn.Parameter(torch.randn(horizon, d_model) * 0.02)
        self.vid_q = nn.Parameter(torch.randn(horizon, d_model) * 0.02)
        self.pos = nn.Parameter(torch.randn(context + 2 * horizon, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, heads, 2 * d_model, dropout=0.0,
                                           batch_first=True, norm_first=True)
        self.trunk = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.act_out = nn.Linear(d_model, action_dim)
        self.vid_out = nn.Linear(d_model, latent_dim)

    def _ctx(self, z: torch.Tensor, a_past: torch.Tensor) -> torch.Tensor:
        a = torch.cat([a_past, a_past.new_zeros(a_past.shape[0], 1, self.A)], 1)
        return self.ctx_in(torch.cat([z, a], -1))

    def action_pass(self, z: torch.Tensor, a_past: torch.Tensor) -> torch.Tensor:
        b = z.shape[0]
        tok = torch.cat([self._ctx(z, a_past), self.act_q.expand(b, -1, -1)], 1)
        h = self.trunk(tok + self.pos[: self.C + self.H])
        return self.act_out(h[:, self.C:])

    def video_pass(self, z: torch.Tensor, a_past: torch.Tensor, chunk: torch.Tensor) -> torch.Tensor:
        b = z.shape[0]
        tok = torch.cat([self._ctx(z, a_past), self.chunk_in(chunk), self.vid_q.expand(b, -1, -1)], 1)
        h = self.trunk(tok + self.pos)
        return z[:, -1:] + self.vid_out(h[:, self.C + self.H:])  # residual on the last context latent


def masked_mse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """pred/target [B,H,A], mask [A] (True = real dim). Padded dims contribute nothing."""
    m = mask.to(pred.dtype).expand_as(pred)
    return ((pred - target) ** 2 * m).sum() / m.sum().clamp_min(1.0)
