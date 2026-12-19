from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest
import torch

from wam_repro.data import sequences
from wam_repro.data.fixture import make_fixture, N_EPISODES, EPISODE_LEN, FPS, SIZE
from wam_repro.data.sequences import SeqDataset
from wam_repro.data.video import decode_frames

CTX, FUT, HOR = 3, 2, 2
W = CTX + FUT


@pytest.fixture(scope="module", autouse=True)
def _cache(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.setattr(sequences, "CACHE_DIR", tmp_path_factory.mktemp("cache"))
    yield
    mp.undo()


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    return str(make_fixture(tmp_path_factory.mktemp("seq") / "fixture"))


def _ds(root, split, **kw):
    args = dict(ctx=CTX, future=FUT, horizon=HOR, image_size=SIZE, seed=0, val_frac=0.25)
    args.update(kw)
    return SeqDataset(root, split, **args)


def _raw_actions(root):
    t = pq.read_table(Path(root) / "data/chunk-000/file-000.parquet")
    ep = t["episode_index"].to_numpy()
    fr = t["frame_index"].to_numpy()
    order = np.lexsort((fr, ep))
    return ep[order], np.stack(t["action"].to_numpy(zero_copy_only=False))[order]


def test_item_shapes_and_contracts(root):
    ds = _ds(root, "train")
    item = ds[0]
    assert item["frames"].shape == (W, 3, SIZE, SIZE) and item["frames"].dtype == torch.float32
    assert 0.0 <= item["frames"].min() and item["frames"].max() <= 1.0
    assert item["actions"].shape == (W - 1, 14) and item["actions"].dtype == torch.float32
    assert item["chunk"].shape == (HOR, 14)
    assert torch.equal(item["chunk"], item["actions"][CTX - 1:CTX - 1 + HOR])
    assert item["action_mask"].dtype == torch.bool and item["action_mask"].shape == (14,)
    assert item["action_mask"].tolist() == [True, True] + [False] * 12
    assert item["state"].shape == (14,) and item["state"].dtype == torch.float32
    assert torch.all(item["actions"][:, 2:] == 0) and torch.all(item["state"][2:] == 0)
    assert int(item["embodiment_id"]) == 0


def test_deterministic_and_seed_changes_split(root):
    a, b = _ds(root, "train"), _ds(root, "train")
    assert len(a) == len(b) and a.episodes == b.episodes
    for i in (0, len(a) // 2, len(a) - 1):
        for k in a[i]:
            assert torch.equal(a[i][k], b[i][k]), k
    assert _ds(root, "val", seed=1).episodes != _ds(root, "val", seed=0).episodes


def test_split_disjoint_and_complete(root):
    tr, va = _ds(root, "train"), _ds(root, "val")
    assert set(tr.episodes).isdisjoint(va.episodes)
    assert sorted(tr.episodes + va.episodes) == list(range(N_EPISODES))
    assert len(va.episodes) == round(N_EPISODES * 0.25)


def test_windows_never_cross_episode_end(root):
    for split in ("train", "val"):
        ds = _ds(root, split)
        for e, s in ds._win:
            assert 0 <= s and s + W <= ds.episode_lengths[e] == EPISODE_LEN
        assert len(ds) == len(ds._win) == len(ds.episodes) * (EPISODE_LEN - W + 1)


def test_action_alignment_and_normalisation(root):
    # decode the square in each frame of a window; actions de-normalised must equal its displacement
    ds = _ds(root, "val")
    st = ds.stats
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    for i in (0, 7, len(ds) - 1):
        item = ds[i]
        cs = []
        for f in item["frames"].numpy():
            m = f[0] > 0.5
            cs.append((xx[m].mean(), yy[m].mean()))
        cs = np.asarray(cs)
        raw = item["actions"].numpy()[:, :2] * st["action_std"][:2] + st["action_mean"][:2]
        np.testing.assert_allclose(raw, np.diff(cs, axis=0), atol=0.5)


def test_stats_from_train_episodes_only(root):
    tr, va = _ds(root, "train"), _ds(root, "val")
    ep, act = _raw_actions(root)
    rows = np.isin(ep, tr.episodes)
    np.testing.assert_allclose(tr.stats["action_mean"][:2], act[rows, :2].mean(0), atol=1e-5)
    np.testing.assert_allclose(tr.stats["action_std"][:2], act[rows, :2].std(0), atol=1e-5)
    np.testing.assert_allclose(va.stats["action_mean"], tr.stats["action_mean"])
    assert np.all(tr.stats["action_mean"][2:] == 0) and np.all(tr.stats["action_std"][2:] == 1)


def test_max_episodes_and_bad_horizon(root):
    ds = _ds(root, "train", max_episodes=4)
    assert len(ds.episodes) + len(_ds(root, "val", max_episodes=4).episodes) == 4
    with pytest.raises(ValueError):
        _ds(root, "train", horizon=FUT + 1)


def test_stride_matches_stride1_frames_actions_state(root):
    # stride-2 window of W frames == stride-1 window of 2*(W-1)+1 frames from the same start, taken at 0,2,4,...
    W1 = 2 * (W - 1) + 1
    ctx1 = 2 * (CTX - 1) + 1
    ds2 = _ds(root, "val", stride=2)
    ds1 = _ds(root, "val", ctx=ctx1, future=W1 - ctx1)
    assert ds2.episodes == ds1.episodes and len(ds2) == len(ds2.episodes) * (EPISODE_LEN - 2 * (W - 1))
    for i in (0, len(ds2) // 2, len(ds2) - 1):
        e, s = ds2._win[i]
        j = int(np.where((ds1._win == [e, s]).all(1))[0][0])
        item2, item1 = ds2[i], ds1[j]
        assert item2["frames"].shape == (W, 3, SIZE, SIZE)
        assert torch.equal(item2["frames"], item1["frames"][::2])
        assert torch.equal(item2["actions"], item1["actions"][::2])
        assert torch.equal(item2["chunk"], item1["actions"][::2][CTX - 1:CTX - 1 + HOR])
        assert torch.equal(item2["state"], item1["state"])
    with pytest.raises(ValueError):
        _ds(root, "val", stride=0)


def test_train_episodes_subset_keeps_val_and_permutation_order(root):
    full_tr, full_va = _ds(root, "train"), _ds(root, "val")
    small_tr, small_va = _ds(root, "train", train_episodes=2), _ds(root, "val", train_episodes=2)
    assert small_va.episodes == full_va.episodes and len(small_va) == len(full_va)
    assert len(small_tr.episodes) == 2 and set(small_tr.episodes) <= set(full_tr.episodes)
    # kept episodes are the first 2 of the seeded permutation's train part (then sorted)
    order = np.random.default_rng(0).permutation(N_EPISODES)
    n_val = round(N_EPISODES * 0.25)
    assert small_tr.episodes == sorted(int(e) for e in order[n_val:][:2])
    with pytest.raises(ValueError):
        _ds(root, "train", train_episodes=0)


def test_stride_for_and_dataset_stride(root):
    assert sequences.stride_for(50) == 5 and sequences.stride_for(30) == 3 and sequences.stride_for(10) == 1
    assert sequences.dataset_stride(root) == sequences.stride_for(FPS) == 1


def test_train_episodes_keeps_stats_and_val_targets(tmp_path):
    from wam_repro.data.fixture import make_fixture
    root = str(make_fixture(tmp_path / "fixture"))
    kw = dict(ctx=2, future=2, horizon=2, image_size=32, seed=1)
    full_v, small_v = (SeqDataset(root, "val", **kw), SeqDataset(root, "val", train_episodes=2, **kw))
    assert np.array_equal(full_v.stats["action_mean"], small_v.stats["action_mean"])
    assert np.array_equal(full_v[0]["chunk"].numpy(), small_v[0]["chunk"].numpy())
