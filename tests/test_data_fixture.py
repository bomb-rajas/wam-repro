from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

from wam_repro.data import sequences
from wam_repro.data.fixture import make_fixture, N_EPISODES, EPISODE_LEN, SIDE, SIZE
from wam_repro.data.video import decode_frames


@pytest.fixture(scope="module", autouse=True)
def _cache(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.setattr(sequences, "CACHE_DIR", tmp_path_factory.mktemp("cache"))
    yield
    mp.undo()


@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    return Path(make_fixture(tmp_path_factory.mktemp("fx") / "fixture"))


def _rows(root):
    t = pq.read_table(root / "data/chunk-000/file-000.parquet")
    ep = np.asarray(t["episode_index"].to_numpy())
    fr = np.asarray(t["frame_index"].to_numpy())
    order = np.lexsort((fr, ep))
    state = np.stack(t["observation.state"].to_numpy(zero_copy_only=False))[order]
    action = np.stack(t["action"].to_numpy(zero_copy_only=False))[order]
    return ep[order], state, action


def test_layout_and_info(fx):
    import json

    info = json.loads((fx / "meta/info.json").read_text())
    assert info["total_episodes"] == N_EPISODES
    assert info["fps"] == 10
    assert info["features"]["action"]["shape"] == [2]
    assert info["features"]["observation.image"]["shape"] == [SIZE, SIZE, 3]
    assert (fx / "videos/observation.image/chunk-000/file-000.mp4").exists()
    ep = pq.read_table(fx / "meta/episodes/chunk-000/file-000.parquet").to_pydict()
    assert ep["length"] == [EPISODE_LEN] * N_EPISODES


def test_dynamics_match_video(fx):
    # the white square's centroid in the video must track the state, and action[t] must be the displacement to t+1
    frames, _ = decode_frames(str(fx / "videos/observation.image/chunk-000/file-000.mp4"), SIZE, 10)
    assert frames.shape == (N_EPISODES * EPISODE_LEN, SIZE, SIZE, 3)
    ep, state, action = _rows(fx)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE]
    for g in range(len(frames)):
        mask = frames[g, ..., 0] > 127
        cy, cx = yy[mask].mean(), xx[mask].mean()
        assert abs(cx - 3.5 - state[g, 0]) < 0.5 and abs(cy - 3.5 - state[g, 1]) < 0.5
    for e in range(N_EPISODES):
        rows = np.where(ep == e)[0]
        s, a = state[rows], action[rows]
        np.testing.assert_allclose(a[:-1], s[1:] - s[:-1], atol=1e-6)
        assert np.all(a[-1] == 0)
        assert s.min() >= 0 and s.max() <= SIZE - SIDE
        assert np.abs(a).max() <= 3


def test_bounces_happen(fx):
    _, _, action = _rows(fx)
    ep, _, _ = _rows(fx)
    flips = 0
    for e in range(N_EPISODES):
        a = action[ep == e][:-1]
        flips += int(np.sum(np.sign(a[1:]) != np.sign(a[:-1]), axis=0).sum())
    assert flips > 0


def test_deterministic(tmp_path):
    a = Path(make_fixture(tmp_path / "a"))
    b = Path(make_fixture(tmp_path / "b"))
    assert pq.read_table(a / "data/chunk-000/file-000.parquet").equals(
        pq.read_table(b / "data/chunk-000/file-000.parquet"))
    va = decode_frames(str(a / "videos/observation.image/chunk-000/file-000.mp4"), SIZE, 10)[0]
    vb = decode_frames(str(b / "videos/observation.image/chunk-000/file-000.mp4"), SIZE, 10)[0]
    np.testing.assert_array_equal(va, vb)
