import torch

from .world_model import Predictor


def candidates(direct: torch.Tensor, k: int, noise_std: float,
               generator: torch.Generator | None = None, mask: torch.Tensor | None = None) -> torch.Tensor:
    """K chunks [K,H,A]: candidate 0 is the direct prediction, the rest add Gaussian noise.
    mask [A] (True = real dim): padded dims are zeroed and never perturbed, matching the zero-padded
    expert chunks the video head is trained on (noise there would be off-distribution input)."""
    m = torch.ones(direct.shape[-1]) if mask is None else mask.to(direct.dtype)
    out = direct[None].repeat(k, 1, 1) * m
    out[1:] += torch.randn((k - 1, *direct.shape), generator=generator) * noise_std * m
    return out


def goal_scores(pred: Predictor, z: torch.Tensor, a_past: torch.Tensor,
                chunks: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
    """z [C,D], a_past [C-1,A], chunks [K,H,A]: distance of each candidate's predicted final
    latent to the goal latent. Lower is better. Returns [K]."""
    k = chunks.shape[0]
    z_hat = pred.video_pass(z[None].expand(k, -1, -1), a_past[None].expand(k, -1, -1), chunks)
    return (z_hat[:, -1] - z_goal[None]).norm(dim=-1)


def select_index(scores: torch.Tensor) -> int:
    return int(torch.argmin(scores))


def chunk_mse(pred: torch.Tensor, expert: torch.Tensor, mask: torch.Tensor) -> float:
    m = mask.to(pred.dtype).expand_as(pred)
    return float(((pred - expert) ** 2 * m).sum() / m.sum().clamp_min(1.0))


def selection_report(chunks: torch.Tensor, expert: torch.Tensor, mask: torch.Tensor, selected: int) -> dict:
    """Action MSE vs the expert chunk: the selected pick, the oracle (best candidate), and the
    expected MSE of a uniform random pick (mean over candidates, analytic not sampled)."""
    per = [chunk_mse(c, expert, mask) for c in chunks]
    return {"selected": per[selected], "oracle": min(per), "random": sum(per) / len(per)}
