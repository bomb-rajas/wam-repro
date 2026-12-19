"""Tiny offline LeRobot-v3-style dataset: one white 8x8 square bouncing in a 64x64 frame.

Dynamics: action[t] = pos[t+1] - pos[t] (the square's displacement, in pixels); last action of
each episode is 0. state = top-left corner (x, y). Bounces reflect off the walls.
"""
import json
from pathlib import Path

import av
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

N_EPISODES, EPISODE_LEN, FPS, SIZE, SIDE, VMAX = 12, 40, 10, 64, 8, 3
CAMERA = "observation.image"


def _trajectory(rng):
    hi = SIZE - SIDE
    pos = rng.integers(0, hi + 1, size=2)
    vel = rng.integers(-VMAX, VMAX + 1, size=2)
    vel[vel == 0] = 1
    pos_t, act_t = [pos.copy()], []
    for _ in range(EPISODE_LEN - 1):
        q = pos + vel
        for k in range(2):
            if q[k] < 0:
                q[k], vel[k] = -q[k], -vel[k]
            elif q[k] > hi:
                q[k], vel[k] = 2 * hi - q[k], -vel[k]
        act_t.append(q - pos)
        pos = q
        pos_t.append(pos.copy())
    act_t.append(np.zeros(2, int))
    return np.asarray(pos_t), np.asarray(act_t)


def make_fixture(tmp_path) -> str:
    root = Path(tmp_path)
    for d in ("meta/episodes/chunk-000", "data/chunk-000", f"videos/{CAMERA}/chunk-000"):
        (root / d).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    frames, states, actions = [], [], []
    for _ in range(N_EPISODES):
        pos, act = _trajectory(rng)
        states.append(pos.astype(np.float32))
        actions.append(act.astype(np.float32))
        for x, y in pos:
            img = np.zeros((SIZE, SIZE, 3), np.uint8)
            img[y:y + SIDE, x:x + SIDE] = 255
            frames.append(img)

    total = N_EPISODES * EPISODE_LEN
    ep_idx = np.repeat(np.arange(N_EPISODES), EPISODE_LEN)
    frame_idx = np.tile(np.arange(EPISODE_LEN), N_EPISODES)
    pq.write_table(pa.table({
        "observation.state": pa.array(np.concatenate(states).tolist(), pa.list_(pa.float32())),
        "action": pa.array(np.concatenate(actions).tolist(), pa.list_(pa.float32())),
        "episode_index": pa.array(ep_idx, pa.int64()),
        "frame_index": pa.array(frame_idx, pa.int64()),
        "timestamp": pa.array(frame_idx / FPS, pa.float32()),
        "index": pa.array(np.arange(total), pa.int64()),
        "task_index": pa.array(np.zeros(total, np.int64)),
    }), root / "data/chunk-000/file-000.parquet")

    starts = np.arange(N_EPISODES) * EPISODE_LEN
    pq.write_table(pa.table({
        "episode_index": pa.array(np.arange(N_EPISODES), pa.int64()),
        "data/chunk_index": pa.array(np.zeros(N_EPISODES, np.int64)),
        "data/file_index": pa.array(np.zeros(N_EPISODES, np.int64)),
        "dataset_from_index": pa.array(starts, pa.int64()),
        "length": pa.array(np.full(N_EPISODES, EPISODE_LEN), pa.int64()),
        f"videos/{CAMERA}/chunk_index": pa.array(np.zeros(N_EPISODES, np.int64)),
        f"videos/{CAMERA}/file_index": pa.array(np.zeros(N_EPISODES, np.int64)),
        f"videos/{CAMERA}/from_timestamp": pa.array(starts / FPS, pa.float64()),
        f"videos/{CAMERA}/to_timestamp": pa.array((starts + EPISODE_LEN) / FPS, pa.float64()),
    }), root / "meta/episodes/chunk-000/file-000.parquet")

    video = root / f"videos/{CAMERA}/chunk-000/file-000.mp4"
    with av.open(str(video), "w") as out:
        stream = out.add_stream("libx264", rate=FPS, options={"crf": "0"})
        stream.codec_context.width = stream.codec_context.height = SIZE
        stream.codec_context.pix_fmt = "yuv420p"
        for i, img in enumerate(frames):
            vf = av.VideoFrame.from_ndarray(img, format="rgb24")
            vf.pts = i
            for pkt in stream.encode(vf):
                out.mux(pkt)
        for pkt in stream.encode():
            out.mux(pkt)

    info = {
        "codebase_version": "v3.0", "robot_type": "fixture", "total_episodes": N_EPISODES,
        "total_frames": total, "total_tasks": 1, "chunks_size": 1000, "fps": FPS,
        "splits": {"train": f"0:{N_EPISODES}"},
        "data_path": "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet",
        "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4",
        "features": {
            CAMERA: {"dtype": "video", "shape": [SIZE, SIZE, 3], "names": ["height", "width", "channel"],
                     "video_info": {"video.fps": float(FPS), "video.codec": "h264",
                                    "video.pix_fmt": "yuv420p", "has_audio": False}},
            "observation.state": {"dtype": "float32", "shape": [2]},
            "action": {"dtype": "float32", "shape": [2]},
        },
    }
    (root / "meta/info.json").write_text(json.dumps(info, indent=2))
    return str(root)
