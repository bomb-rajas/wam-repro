import torch

from wam_repro.models.selector import candidates, chunk_mse, goal_scores, select_index, selection_report
from wam_repro.models.world_model import ACTION_DIM, Predictor

C, H, D = 4, 3, 8


def _p():
    torch.manual_seed(0)
    return Predictor(latent_dim=D, context=C, horizon=H, d_model=16, layers=1, heads=2)


def test_candidates_first_is_direct_and_rest_differ():
    direct = torch.randn(H, ACTION_DIM)
    gen = torch.Generator().manual_seed(0)
    c = candidates(direct, k=5, noise_std=0.5, generator=gen)
    assert c.shape == (5, H, ACTION_DIM)
    assert torch.equal(c[0], direct)
    assert not torch.allclose(c[1], direct)


def test_goal_scores_match_manual_video_pass():
    p = _p()
    z = torch.randn(C, D)
    a_past = torch.randn(C - 1, ACTION_DIM)
    chunks = torch.randn(5, H, ACTION_DIM)
    goal = torch.randn(D)
    scores = goal_scores(p, z, a_past, chunks, goal)
    for k in range(5):
        end = p.video_pass(z[None], a_past[None], chunks[k][None])[0, -1]
        assert torch.allclose(scores[k], (end - goal).norm(), atol=1e-5)


def test_select_index_is_argmin():
    assert select_index(torch.tensor([3.0, 0.5, 2.0])) == 1


class _StubPred:
    """video_pass end-state = mean of the chunk, broadcast over D and every horizon step."""

    def video_pass(self, z, a_past, chunk):
        end = chunk.mean(dim=(1, 2))
        return end[:, None, None].expand(chunk.shape[0], chunk.shape[1], z.shape[-1])


def test_goal_scores_and_select_known_answer():
    K = 5
    chunks = torch.stack([torch.full((H, ACTION_DIM), float(j)) for j in range(K)])
    z_goal = torch.full((D,), 3.0)
    scores = goal_scores(_StubPred(), torch.zeros(C, D), torch.zeros(C - 1, ACTION_DIM), chunks, z_goal)
    assert torch.allclose(scores, torch.tensor([3.0, 2.0, 1.0, 0.0, 1.0]) * D ** 0.5)
    assert select_index(scores) == 3
    assert scores[3].item() == 0.0


def test_selection_report_selected_is_oracle_when_pick_is_expert():
    torch.manual_seed(2)
    expert = torch.randn(H, ACTION_DIM)
    chunks = torch.randn(5, H, ACTION_DIM)
    chunks[2] = expert
    mask = torch.ones(ACTION_DIM, dtype=torch.bool)
    rep = selection_report(chunks, expert, mask, selected=2)
    assert rep["selected"] == 0.0
    assert rep["oracle"] == rep["selected"]


def test_selection_report_oracle_bounds_selected_and_random():
    for seed in range(10):
        torch.manual_seed(seed)
        expert = torch.randn(H, ACTION_DIM)
        chunks = torch.randn(6, H, ACTION_DIM)
        mask = torch.arange(ACTION_DIM) < 5
        rep = selection_report(chunks, expert, mask, selected=seed % 6)
        assert rep["oracle"] <= rep["selected"] + 1e-12
        assert rep["oracle"] <= rep["random"] + 1e-12


def test_chunk_mse_masks_padded_dims():
    pred = torch.zeros(H, ACTION_DIM)
    exp = torch.zeros(H, ACTION_DIM)
    exp[:, 5:] = 9.0
    mask = torch.arange(ACTION_DIM) < 5
    assert chunk_mse(pred, exp, mask) == 0.0


def test_selection_report_oracle_and_random_mean():
    torch.manual_seed(1)
    expert = torch.zeros(H, ACTION_DIM)
    chunks = torch.randn(5, H, ACTION_DIM)
    mask = torch.ones(ACTION_DIM, dtype=torch.bool)
    rep = selection_report(chunks, expert, mask, selected=2)
    per = torch.tensor([chunk_mse(c, expert, mask) for c in chunks])
    assert abs(rep["selected"] - per[2].item()) < 1e-6
    assert abs(rep["oracle"] - per.min().item()) < 1e-6
    assert abs(rep["random"] - per.mean().item()) < 1e-6


def test_candidates_leave_padded_dims_at_zero():
    direct = torch.randn(H, ACTION_DIM)
    mask = torch.arange(ACTION_DIM) < 2
    c = candidates(direct, k=6, noise_std=0.5, generator=torch.Generator().manual_seed(0), mask=mask)
    assert torch.equal(c[:, :, ~mask], torch.zeros(6, H, ACTION_DIM - 2))
    assert torch.equal(c[0, :, mask], direct[:, mask])
    assert not torch.allclose(c[1, :, mask], direct[:, mask])
