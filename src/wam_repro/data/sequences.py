"""Episode-split sliding-window dataset over LeRobot v3 datasets (camera frames + actions)."""
import hashlib
import json
import os
from glob import glob
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from wam_repro.data.video import decode_frames

PAD_DIM = 14
EMBODIMENTS = {"pusht": 0, "aloha_sim_insertion_human": 1, "svla_so101_pickplace": 2, "fixture": 0}
REPO = Path(__file__).resolve().parents[3]
CACHE_DIR = REPO / "data" / "cache"


def datasets_root() -> Path:
    return Path(os.environ.get("WAM_DATASETS", REPO.parent / "datasets"))


def stride_for(fps, target=10):
    return max(1, round(fps / target))


def dataset_stride(root) -> int:
    return stride_for(json.loads((Path(root) / "meta/info.json").read_text())["fps"])


def _read(pattern):
    return pa.concat_tables([pq.read_table(f) for f in sorted(glob(pattern))])


def _col(table, name):
    col = table[name]
    return np.stack(col.to_numpy(zero_copy_only=False)) if "list" in str(col.type) else col.to_numpy()


def _pad(x):
    out = np.zeros((len(x), PAD_DIM), np.float32)
    out[:, :x.shape[1]] = x
    return out


def _load(root: Path, camera, size):
    """Per-frame arrays for all episodes (sorted by episode_index), frames cached as uint8 npy."""
    info = json.loads((root / "meta/info.json").read_text())
    cams = [k for k, v in info["features"].items() if v["dtype"] == "video"]
    cam = camera or cams[0]
    if cam not in cams:
        raise ValueError(f"camera {cam!r} not in {cams}")
    eps = _read(str(root / "meta/episodes/*/*.parquet"))
    data = _read(str(root / "data/*/*.parquet"))
    ep_ids = _col(eps, "episode_index")
    order_e = np.argsort(ep_ids)
    ep_ids = ep_ids[order_e]
    lengths = _col(eps, "length")[order_e].astype(np.int64)
    offsets = np.concatenate([[0], np.cumsum(lengths)[:-1]])

    ep_all, fr_all = _col(data, "episode_index"), _col(data, "frame_index")
    order = np.lexsort((fr_all, ep_all))
    if not np.array_equal(np.bincount(np.searchsorted(ep_ids, ep_all[order]), minlength=len(ep_ids)), lengths):
        raise ValueError(f"{root}: data rows per episode disagree with meta/episodes length")
    state = _pad(_col(data, "observation.state")[order])
    action = _pad(_col(data, "action")[order])
    action_dim = int(info["features"]["action"]["shape"][0])

    def col(name):
        return _col(eps, name)[order_e].astype(np.int64)

    fps = info["fps"]
    vids = sorted({str(p) for p in glob(str(root / "videos" / cam / "**/*.mp4"), recursive=True)})
    key = hashlib.sha1(repr((str(root.resolve()), cam, size, [(p, os.stat(p).st_mtime_ns) for p in vids]))
                       .encode()).hexdigest()[:16]
    cache = CACHE_DIR / f"{key}.npy"
    if not cache.exists():
        frames = np.empty((int(lengths.sum()), size, size, 3), np.uint8)
        ch, fi = col(f"videos/{cam}/chunk_index"), col(f"videos/{cam}/file_index")
        t0 = _col(eps, f"videos/{cam}/from_timestamp")[order_e]
        for c, f in sorted({(int(a), int(b)) for a, b in zip(ch, fi)}):
            path = root / info["video_path"].format(video_key=cam, chunk_index=c, file_index=f)
            imgs, times = decode_frames(path, size, fps)
            for e in np.where((ch == c) & (fi == f))[0]:
                sel = (times >= t0[e] - 0.5 / fps) & (times < t0[e] + lengths[e] / fps - 0.5 / fps)
                if sel.sum() != lengths[e]:
                    raise ValueError(f"{path}: episode {ep_ids[e]} has {sel.sum()} frames, expected {lengths[e]}")
                frames[offsets[e]:offsets[e] + lengths[e]] = imgs[sel]
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        tmp = CACHE_DIR / f"{key}.tmp.npy"
        np.save(tmp, frames)
        os.replace(tmp, cache)
    return dict(frames=np.load(cache, mmap_mode="r"), lengths=lengths, offsets=offsets,
                state=state, action=action, action_dim=action_dim, ep_ids=ep_ids)


class SeqDataset(torch.utils.data.Dataset):
    """Sliding windows of ctx+future consecutive frames, taken only inside one episode.

    Item:
      frames       float32 [ctx+future, 3, H, W] in 0..1; frames[:ctx] is context, frames[ctx:] the future.
      actions      float32 [ctx+future-1, 14]; actions[t] moves frame t -> t+1 inside the window (z-scored).
      chunk        float32 [horizon, 14]; actions[ctx-1 : ctx-1+horizon], the chunk from the last context
                   frame (added: horizon is the chunk length, 1 <= horizon <= future).
      action_mask  bool [14]; True for the dataset's real action dims (pusht 2, svla 6, aloha 14).
      state        float32 [14]; observation.state at frame ctx-1 (z-scored, zero-padded).
      embodiment_id int64 scalar.
    Actions and state are z-scored with mean/std over train-episode frames only (`self.stats`), so
    model outputs must be de-normalised with `self.stats` before comparing to raw actions.
    Episodes are split by a seeded permutation (val_frac of episodes to val); windows are stride 1.
    stride: take every `stride`-th frame inside a window (e.g. `dataset_stride(root)` to resample to ~10 Hz);
    the window then spans stride*(ctx+future-1)+1 source frames. Default 1 keeps the original behaviour.
    train_episodes: keep only the first N train episodes of the seeded permutation order (val is unchanged,
    z-score stats still use the FULL train split, so targets are in identical units at every N). Default None keeps all train episodes.
    """

    def __init__(self, root: str, split: str, ctx: int, future: int, horizon: int, image_size: int = 64,
                 camera: str | None = None, seed: int = 0, val_frac: float = 0.2,
                 max_episodes: int | None = None, stride: int = 1, train_episodes: int | None = None):
        if split not in ("train", "val"):
            raise ValueError(f"split must be 'train' or 'val', got {split!r}")
        if ctx < 1 or future < 1 or not 1 <= horizon <= future:
            raise ValueError(f"need ctx>=1, future>=1, 1<=horizon<=future; got {ctx}, {future}, {horizon}")
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")
        if train_episodes is not None and train_episodes < 1:
            raise ValueError(f"train_episodes must be >= 1, got {train_episodes}")
        root = Path(root)
        if root.name not in EMBODIMENTS:
            raise ValueError(f"unknown dataset {root.name!r}; add it to EMBODIMENTS")
        d = _load(root, camera, image_size)
        dim, lengths, offsets = d["action_dim"], d["lengths"], d["offsets"]

        order = np.random.default_rng(seed).permutation(len(lengths))
        if max_episodes is not None:
            order = order[:max_episodes]
        n_val = int(round(len(order) * val_frac))
        val, full_train = np.sort(order[:n_val]), np.sort(order[n_val:])
        train = np.sort(order[n_val:][:train_episodes])  # None keeps all
        if len(train) == 0 or (split == "val" and len(val) == 0):
            raise ValueError(f"split {split!r} has no episodes (total {len(order)}, val_frac {val_frac})")
        chosen = train if split == "train" else val

        tr_rows = np.concatenate([np.arange(offsets[e], offsets[e] + lengths[e]) for e in full_train])
        self.stats = {}
        for key, x in (("action", d["action"]), ("state", d["state"])):
            mu = np.zeros(PAD_DIM, np.float32)
            sd = np.ones(PAD_DIM, np.float32)
            mu[:dim] = x[tr_rows, :dim].mean(0)
            sd[:dim] = np.maximum(x[tr_rows, :dim].std(0), 1e-6)
            self.stats[f"{key}_mean"], self.stats[f"{key}_std"] = mu, sd
        self._action = ((d["action"] - self.stats["action_mean"]) / self.stats["action_std"]).astype(np.float32)
        self._state = ((d["state"] - self.stats["state_mean"]) / self.stats["state_std"]).astype(np.float32)

        W = ctx + future
        span = stride * (W - 1)
        self._win = np.array([(e, s) for e in chosen for s in range(lengths[e] - span)], np.int64).reshape(-1, 2)
        if len(self._win) == 0:
            raise ValueError(f"no windows: episodes shorter than ctx+future={W} at stride {stride}")
        self.episodes = [int(e) for e in chosen]
        self.episode_lengths = lengths
        self._offsets = offsets
        self._frames = d["frames"]
        self.ctx, self.future, self.horizon, self.stride = ctx, future, horizon, stride
        self.action_mask = torch.arange(PAD_DIM) < dim
        self.embodiment_id = EMBODIMENTS[root.name]

    def __len__(self):
        return len(self._win)

    def __getitem__(self, i):
        e, s = self._win[i]
        W = self.ctx + self.future
        idx = self._offsets[e] + s + self.stride * np.arange(W)
        frames = np.asarray(self._frames[idx], np.float32) / 255.0
        acts = self._action[idx[:W - 1]]
        return {
            "frames": torch.from_numpy(frames.transpose(0, 3, 1, 2).copy()),
            "actions": torch.from_numpy(acts.copy()),
            "chunk": torch.from_numpy(acts[self.ctx - 1:self.ctx - 1 + self.horizon].copy()),
            "action_mask": self.action_mask,
            "state": torch.from_numpy(self._state[idx[self.ctx - 1]].copy()),
            "embodiment_id": torch.tensor(self.embodiment_id, dtype=torch.long),
        }
