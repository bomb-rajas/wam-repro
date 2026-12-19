"""Decode a video file to square uint8 RGB frames: PyAV first, ffmpeg CLI fallback."""
import shutil
import subprocess
import warnings
from pathlib import Path

import numpy as np

FFMPEG = shutil.which("ffmpeg") or "/opt/homebrew/bin/ffmpeg"


def _decode_av(path, image_size):
    import av  # optional dependency; ImportError triggers the CLI fallback

    frames, times = [], []
    with av.open(str(path)) as container:
        for f in container.decode(container.streams.video[0]):
            frames.append(f.reformat(width=image_size, height=image_size, format="rgb24",
                                     interpolation="AREA").to_ndarray())
            times.append(float(f.time))
    return np.stack(frames), np.asarray(times)


def _decode_ffmpeg(path, image_size, fps):
    cmd = [FFMPEG, "-v", "error", "-i", str(path), "-vf", f"scale={image_size}:{image_size}:flags=area",
           "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    frames = np.frombuffer(raw, np.uint8).reshape(-1, image_size, image_size, 3).copy()
    return frames, np.arange(len(frames)) / fps


def decode_frames(path, image_size, fps):
    """Return (frames uint8 [N,S,S,3], times float seconds [N]) for every frame of the file."""
    try:
        return _decode_av(path, image_size)
    except Exception as exc:  # PyAV missing or codec unsupported
        warnings.warn(f"PyAV decode of {path} failed ({exc!r}); using ffmpeg CLI")
        return _decode_ffmpeg(path, image_size, fps)
