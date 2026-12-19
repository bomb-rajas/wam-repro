import os
from pathlib import Path

import pytest

from wam_repro.data import sequences
from wam_repro.data.sequences import SeqDataset, datasets_root

ROOT = datasets_root()
CASES = [
    ("pusht", None, 2, 0),
    ("aloha_sim_insertion_human", None, 14, 1),
    ("svla_so101_pickplace", "observation.images.up", 6, 2),
]


@pytest.fixture(scope="module", autouse=True)
def _cache(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.setattr(sequences, "CACHE_DIR", tmp_path_factory.mktemp("cache"))
    yield
    mp.undo()


@pytest.mark.parametrize("name,camera,dim,emb", CASES)
def test_real_dataset_contract(name, camera, dim, emb):
    root = ROOT / name
    if not (root / "meta/info.json").exists():
        pytest.skip(f"{root} absent (set WAM_DATASETS)")
    ds = SeqDataset(str(root), "train", ctx=2, future=2, horizon=2, image_size=64,
                    camera=camera, max_episodes=3)
    item = ds[0]
    assert item["frames"].shape == (4, 3, 64, 64)
    assert item["frames"].max() > 0
    assert item["action_mask"].sum() == dim
    assert int(item["embodiment_id"]) == emb
    assert item["actions"].shape == (3, 14)
