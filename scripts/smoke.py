"""Offline smoke run (<90 s CPU): fixture data, V-CO vs V-NO over 3 seeds, Claim B selector check.

Asserts: (1) V-CO latent MSE beats copy-current; (2) V-CO oracle action MSE <= selected and <= random
(invariants that hold for any training quality); (3) all V-CO means are finite.
Claim B (selected vs random vs direct) is printed, not asserted: pre-registered claims allow a negative result.
"""
import math
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wam_repro.data.fixture import make_fixture  # noqa: E402
from wam_repro.data.sequences import SeqDataset  # noqa: E402
from wam_repro.train import VARIANTS, TrainConfig, claim_a_rule, prepare, run_seeds  # noqa: E402

SEEDS = (0, 1, 2)
CFG = dict(context=4, horizon=8, steps=600, batch=32, eval_windows=200)


def main() -> None:
    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        root = str(make_fixture(Path(tmp) / "fixture"))
        kw = dict(ctx=CFG["context"], future=CFG["horizon"], horizon=CFG["horizon"], image_size=64, seed=1234)
        tr = SeqDataset(root, "train", **kw)
        va = SeqDataset(root, "val", **kw)
        results = {}
        for name, lam in VARIANTS.items():
            cfg = TrainConfig(lambda_video=lam, **CFG)
            tr_c, va_c = prepare(tr, va, cfg)
            results[name] = run_seeds(cfg, tr_c, va_c, SEEDS)
    m = {n: r["mean"] for n, r in results.items()}
    s = {n: r["std"] for n, r in results.items()}
    print(f"fixture: train windows={len(tr)} val windows={len(va)} seeds={SEEDS} steps={CFG['steps']}")
    print(f"{'variant':8} {'latent_mse':>22} {'copy_mse':>12} {'act_direct':>22} {'act_selected':>22} {'act_random':>12}")
    for n in VARIANTS:
        mm, ss = m[n], s[n]
        print(f"{n:8} {mm['latent_mse_model']:.4f}+-{ss['latent_mse_model']:.4f} {mm['latent_mse_copy']:12.4f} "
              f"{mm['action_mse_direct']:.4f}+-{ss['action_mse_direct']:.4f} "
              f"{mm['action_mse_selected']:.4f}+-{ss['action_mse_selected']:.4f} {mm['action_mse_random']:12.4f}")
    co_lat = [r["latent_mse_model"] for r in results["V-CO"]["runs"]]
    no_lat = [r["latent_mse_model"] for r in results["V-NO"]["runs"]]
    co_act = [r["action_mse_direct"] for r in results["V-CO"]["runs"]]
    no_act = [r["action_mse_direct"] for r in results["V-NO"]["runs"]]
    print("claim A (action MSE, gap = NO - CO):", claim_a_rule(co_act, no_act))
    print("claim A (latent MSE, gap = NO - CO):", claim_a_rule(co_lat, no_lat))
    print("note: fixture is synthetic; claim A/B lines here are not results (real runs: scripts/run_experiments.py)")
    print(f"elapsed {time.time() - t0:.1f}s")
    co = m["V-CO"]
    print(f"claim B (reported, not asserted): selected {co['action_mse_selected']:.4f} "
          f"vs random {co['action_mse_random']:.4f} vs direct {co['action_mse_direct']:.4f}")
    assert co["latent_mse_model"] < co["latent_mse_copy"], "world model does not beat copy-current"
    assert co["action_mse_oracle"] <= co["action_mse_selected"] + 1e-9, "oracle worse than selected"
    assert co["action_mse_oracle"] <= co["action_mse_random"] + 1e-9, "oracle worse than random"
    assert all(math.isfinite(v) for v in co.values()), "non-finite V-CO metric"


if __name__ == "__main__":
    main()
