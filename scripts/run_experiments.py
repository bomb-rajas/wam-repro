"""Run the pre-registered Claim A comparison (docs/COMPARISON_DESIGN.md), one JSON manifest per run.

Example: python scripts/run_experiments.py --dataset pusht --train-episodes 50
"""
import argparse
import dataclasses
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

import torch  # noqa: E402

from wam_repro.data.fixture import make_fixture  # noqa: E402
from wam_repro.data.sequences import SeqDataset, dataset_stride, datasets_root  # noqa: E402
from wam_repro.train import VARIANTS, TrainConfig, make_predictor, prepare, run_once  # noqa: E402

DATASETS = ["pusht", "aloha_sim_insertion_human", "svla_so101_pickplace", "fixture"]
CAMERAS = {"svla_so101_pickplace": "observation.images.up"}  # other datasets: first video key
CONTEXT, HORIZON, IMAGE_SIZE, SPLIT_SEED, VAL_FRAC = 4, 8, 64, 1234, 0.2
NO_CAP = 10**9  # evaluate the FULL validation set (design section 4)


def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return None


def _kw(root: str, dataset: str):
    return dict(ctx=CONTEXT, future=HORIZON, horizon=HORIZON, image_size=IMAGE_SIZE, camera=CAMERAS.get(dataset),
              seed=SPLIT_SEED, val_frac=VAL_FRAC, stride=dataset_stride(root))


def _build(root: str, dataset: str, train_episodes):
    kw = _kw(root, dataset)
    # Val ignores train_episodes anyway; stats come from the full train split, so units match across N.
    return (SeqDataset(root, "train", train_episodes=train_episodes, **kw),
            SeqDataset(root, "val", train_episodes=train_episodes, **kw))


def main(argv=None) -> list[Path]:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", required=True, choices=DATASETS)
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--variants", nargs="+", default=["V-CO", "V-NO"], choices=list(VARIANTS))
    ap.add_argument("--train-episodes", type=int, default=None)
    ap.add_argument("--out", default="results/")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--time-only", action="store_true",
                    help="run first variant x first seed, print wall time, write no manifest")
    a = ap.parse_args(argv)

    tag = "claim_a" if a.train_episodes is None else f"scaling_n{a.train_episodes}"

    def manifest_path(v, s):
        return Path(a.out) / tag / a.dataset / f"{v}_seed{s}.json"

    jobs = [(v, s) for v in a.variants for s in a.seeds]
    if a.time_only:
        jobs = jobs[:1]
    else:
        for v, s in jobs:
            if manifest_path(v, s).exists():
                print(f"skip {tag} {a.dataset} {v} seed={s} (manifest exists)")
        jobs = [(v, s) for v, s in jobs if not manifest_path(v, s).exists()]
        if not jobs:
            return []

    base = TrainConfig(steps=a.steps, batch=a.batch, context=CONTEXT, horizon=HORIZON, eval_windows=NO_CAP)
    git_sha = (_git("rev-parse", "HEAD") or "").strip() or None
    git_dirty = bool((_git("status", "--porcelain", "--", ".", ":(exclude)results") or "").strip())
    written = []
    with tempfile.TemporaryDirectory() as tmp:
        root = make_fixture(Path(tmp) / "fixture") if a.dataset == "fixture" else str(datasets_root() / a.dataset)
        t0 = time.perf_counter()
        tr_ds, va_ds = _build(str(root), a.dataset, a.train_episodes)
        full_ds = None if a.train_episodes is None else SeqDataset(
            str(root), "train", **_kw(str(root), a.dataset))
        tr, va = prepare(tr_ds, va_ds, base, stats_ds=full_ds)
        prep_s = time.perf_counter() - t0
        print(f"prepared {tag} {a.dataset}: train windows={len(tr_ds)} val windows={len(va_ds)} "
              f"prepare={prep_s:.1f}s")
        param_count = sum(p.numel() for p in make_predictor(base).parameters())

        for v, s in jobs:
            cfg = dataclasses.replace(base, lambda_video=VARIANTS[v])
            started = datetime.now(timezone.utc).isoformat()
            t0 = time.perf_counter()
            res = run_once(cfg, tr, va, s)
            wall = time.perf_counter() - t0
            if a.time_only:
                print(f"time-only {a.dataset} {v} seed={s} steps={a.steps} train+eval wall={wall:.2f}s "
                      f"(prepare={prep_s:.1f}s, no manifest)")
                return []
            man = dict(
                dataset=a.dataset, variant=v, seed=s, config=dataclasses.asdict(cfg), stride=tr_ds.stride,
                train_episodes=a.train_episodes, n_train_windows=len(tr_ds), n_val_windows=len(va_ds),
                n_train_episodes_used=len(tr_ds.episodes), n_val_episodes=len(va_ds.episodes),
                param_count=param_count, metrics={k: x for k, x in res.items() if k != "train_log"},
                train_log=res["train_log"], wall_seconds=wall, git_sha=git_sha, git_dirty=git_dirty,
                torch_version=torch.__version__, started_utc=started)
            path = manifest_path(v, s)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = path.with_suffix(".tmp")
            tmp_path.write_text(json.dumps(man, indent=2))
            os.replace(tmp_path, path)  # atomic: a killed run never leaves a manifest that looks complete
            written.append(path)
            print(f"{tag} {a.dataset} {v} seed={s} wall={wall:.1f}s -> {path}")
    return written


if __name__ == "__main__":
    main()
