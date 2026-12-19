import shutil
from pathlib import Path

import numpy as np
import pytest

from wam_repro.data import video
from wam_repro.data.fixture import make_fixture, SIZE


@pytest.fixture(scope="module")
def mp4(tmp_path_factory):
    root = Path(make_fixture(tmp_path_factory.mktemp("v") / "fixture"))
    return str(root / "videos/observation.image/chunk-000/file-000.mp4")


def test_decode_shapes_and_times(mp4):
    frames, times = video.decode_frames(mp4, SIZE, 10)
    assert frames.dtype == np.uint8 and frames.shape[1:] == (SIZE, SIZE, 3)
    assert len(times) == len(frames) == 480
    np.testing.assert_allclose(np.diff(times), 0.1, atol=1e-6)


@pytest.mark.skipif(shutil.which("ffmpeg") is None and not Path("/opt/homebrew/bin/ffmpeg").exists(),
                    reason="ffmpeg CLI not installed")
def test_ffmpeg_fallback_matches_pyav(mp4):
    a, _ = video._decode_av(mp4, SIZE)
    b, _ = video._decode_ffmpeg(mp4, SIZE, 10)
    assert a.shape == b.shape
    assert np.abs(a.astype(int) - b.astype(int)).mean() < 2
