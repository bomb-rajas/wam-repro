"""Tiny tests for scripts/run_experiments.py and scripts/aggregate.py (fixture data, steps=10)."""
import json
import sys
import tempfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import aggregate  # noqa: E402
import run_experiments  # noqa: E402

MANIFEST_FIELDS = {"dataset", "variant", "seed", "config", "stride", "train_episodes", "n_train_windows",
                   "n_val_windows", "n_train_episodes_used", "n_val_episodes", "param_count", "metrics",
                   "train_log", "wall_seconds", "git_sha", "git_dirty", "torch_version", "started_utc"}


@pytest.fixture(scope="module")
def fixture_run():
    with tempfile.TemporaryDirectory() as tmp:
        args = ["--dataset", "fixture", "--steps", "10", "--seeds", "0", "1", "--variants", "V-CO", "V-NO",
                "--out", tmp]
        run_experiments.main(args)
        yield tmp


def test_runner_writes_manifests_and_resumes(fixture_run):
    paths = sorted(Path(fixture_run, "claim_a", "fixture").glob("*.json"))
    assert [p.name for p in paths] == ["V-CO_seed0.json", "V-CO_seed1.json", "V-NO_seed0.json", "V-NO_seed1.json"]
    man = json.loads(paths[0].read_text())
    assert MANIFEST_FIELDS <= set(man)
    assert man["config"]["context"] == 4 and man["config"]["horizon"] == 8 and man["config"]["steps"] == 10
    assert man["config"]["eval_windows"] == 10**9
    assert man["stride"] == 1 and man["train_episodes"] is None
    assert man["n_val_episodes"] == 2 and man["n_train_episodes_used"] == 10
    assert set(man["metrics"]) >= {"latent_mse_model", "action_mse_direct", "action_mse_selected", "seed"}
    assert "train_log" not in man["metrics"]
    mtimes = {p: p.stat().st_mtime_ns for p in paths}
    assert run_experiments.main(["--dataset", "fixture", "--steps", "10", "--seeds", "0", "1",
                                 "--variants", "V-CO", "V-NO", "--out", fixture_run]) == []
    assert {p: p.stat().st_mtime_ns for p in paths} == mtimes


def test_aggregate_writes_summary(fixture_run, tmp_path):
    out = tmp_path / "SUMMARY.md"
    summary = aggregate.main(["--results", fixture_run, "--out", str(out)])
    text = out.read_text()
    assert "V-CO" in text and "claim_a / fixture" in text
    saved = json.loads((tmp_path / "summary.json").read_text())
    assert saved["n_manifests"] == 4 and saved == json.loads(json.dumps(summary))
    assert saved["claim_a"]["verdict"].startswith("incomplete")  # fixture is not one of the 3 datasets


def _manifest(ds, v, seed, action, latent=0.5, train_episodes=None):
    return {"dataset": ds, "variant": v, "seed": seed, "train_episodes": train_episodes, "n_train_episodes_used": 10,
            "metrics": {"seed": seed, "action_mse_direct": action, "action_mse_selected": action,
                        "latent_mse_model": latent, "latent_mse_copy": 1.0}}


def _claim_a_verdict(co_vals, no_vals):
    ms = []
    for ds in aggregate.KNOWN:
        ms += [_manifest(ds, "V-CO", s, x) for s, x in enumerate(co_vals)]
        ms += [_manifest(ds, "V-NO", s, x) for s, x in enumerate(no_vals)]
    return aggregate.summarize(ms)["claim_a"]["verdict"]


def test_claim_a_verdict_reproduces_and_fails():
    assert _claim_a_verdict([0.5, 0.52, 0.48], [0.7, 0.72, 0.68]) == "reproduces"
    assert _claim_a_verdict([0.7, 0.72, 0.68], [0.5, 0.52, 0.48]) == "fails"


def test_claim_b_uses_selected_vs_direct():
    ms = []
    for ds in aggregate.KNOWN:
        ms += [dict(_manifest(ds, "V-CO", s, 0.5), metrics={**_manifest(ds, "V-CO", s, 0.5)["metrics"],
                                                            "action_mse_selected": 0.3}) for s in range(3)]
        ms += [_manifest(ds, "V-NO", s, 0.7) for s in range(3)]
    b = aggregate.summarize(ms)["claim_b"]
    # direct (0.5) is worse than imagine-select (0.3): imagination helps, so Claim B fails
    assert b["verdict"] == "fails" and all(r["direct_worse"] for r in b["per_dataset"].values())
