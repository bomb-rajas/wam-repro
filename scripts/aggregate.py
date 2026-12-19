"""Aggregate run manifests into Markdown + summary.json (COMPARISON_DESIGN sections 4-6)."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wam_repro.train import claim_a_rule  # noqa: E402

KNOWN = ["pusht", "aloha_sim_insertion_human", "svla_so101_pickplace"]
PAIR = ("V-CO", "V-NO")


def tag_of(m: dict) -> str:
    return "claim_a" if m["train_episodes"] is None else f"scaling_n{m['train_episodes']}"


def load_manifests(results: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(results.glob("*/*/*_seed*.json"))]


def verdict(rep: dict[str, bool]) -> str:
    """rep: dataset -> True if it reproduces. Reproduces on >=2 of 3, fails on >=2 of 3, else inconclusive."""
    if len(rep) < len(KNOWN):
        return f"incomplete ({len(rep)} of {len(KNOWN)} datasets)"
    yes = sum(rep.values())
    if yes >= 2:
        return "reproduces"
    if len(rep) - yes >= 2:
        return "fails"
    return "inconclusive"


def _mean_std(vals):
    arr = np.asarray(vals, float)
    return {"mean": float(arr.mean()), "std": float(arr.std(ddof=1)) if len(arr) > 1 else None, "n": len(arr)}


def _vals(ms, key):
    return [m["metrics"][key] for m in ms]  # manifests are sorted by seed


def _group(manifests):
    g = {}
    for m in sorted(manifests, key=lambda m: (tag_of(m), m["dataset"], m["variant"], m["seed"])):
        g.setdefault(tag_of(m), {}).setdefault(m["dataset"], {}).setdefault(m["variant"], []).append(m)
    return g


def _claim_a(by_ds):
    per = {}
    for ds in KNOWN:
        vs = by_ds.get(ds, {})
        if not all(v in vs for v in PAIR):
            continue
        co, no = vs["V-CO"], vs["V-NO"]
        row = {k: claim_a_rule(_vals(co, k), _vals(no, k)) for k in ("action_mse_direct", "latent_mse_model")}
        row["latent_beats_copy"] = {
            v: bool(np.mean(_vals(vs[v], "latent_mse_model")) < np.mean(_vals(vs[v], "latent_mse_copy")))
            for v in PAIR}
        per[ds] = row
    return {"per_dataset": per, "verdict": verdict({d: r["action_mse_direct"]["reproduces"] for d, r in per.items()})}


def _claim_b(by_ds):
    # V-CO only. claim_a_rule(selected, direct): gap = direct - selected; its "reproduces" flag means direct is
    # WORSE than imagine-select by > pooled std. Claim B (imagination not needed) fails then, so invert (design s6).
    per = {}
    for ds in KNOWN:
        co = by_ds.get(ds, {}).get("V-CO")
        if co:
            r = claim_a_rule(_vals(co, "action_mse_selected"), _vals(co, "action_mse_direct"))
            per[ds] = {**r, "direct_worse": r.pop("reproduces")}
    return {"per_dataset": per, "verdict": verdict({d: not r["direct_worse"] for d, r in per.items()})}


def _scaling(g):
    rows = []
    for tag, dsets in g.items():
        vs = dsets.get("pusht", {})
        if not all(v in vs for v in PAIR):
            continue
        label = "all" if tag == "claim_a" else tag[len("scaling_n"):]
        rows.append({"train_episodes": label, "n_train_episodes_used": vs["V-CO"][0]["n_train_episodes_used"],
                     **{v: _mean_std(_vals(vs[v], "action_mse_direct")) for v in PAIR}})
    rows.sort(key=lambda r: (r["train_episodes"] == "all", 0 if r["train_episodes"] == "all" else int(r["train_episodes"])))
    return rows


def summarize(manifests: list[dict]) -> dict:
    g = _group(manifests)
    stats = {tag: {ds: {v: {"seeds": [m["seed"] for m in ms],
                            "metrics": {k: _mean_std(_vals(ms, k)) for k in ms[0]["metrics"] if k != "seed"}}
                        for v, ms in vs.items()}
                   for ds, vs in dsets.items()}
             for tag, dsets in g.items()}
    return {"n_manifests": len(manifests), "stats": stats, "claim_a": _claim_a(g.get("claim_a", {})),
            "claim_b": _claim_b(g.get("claim_a", {})), "scaling_pusht": _scaling(g)}


def _ms(d):
    if d is None:
        return "n/a"
    return f"{d['mean']:.4g} ± {d['std']:.3g}" if d["std"] is not None else f"{d['mean']:.4g} (n=1)"


def render(s: dict) -> str:
    out = [f"# Comparison summary\n\nManifests read: {s['n_manifests']}. Mean ± sample std (ddof=1) over seeds.\n"]
    a = s["claim_a"]
    out.append(f"## Claim A (V-CO vs V-NO, action_mse_direct): **{a['verdict']}**\n")
    out.append("| dataset | action gap (NO-CO) | pooled std | reproduces | latent gap (uninformative: V-NO video head untrained) | latent reproduces (not in verdict) | V-CO latent < copy | V-NO latent < copy |")
    out.append("|---|---|---|---|---|---|---|---|")
    for ds, r in a["per_dataset"].items():
        ac, la = r["action_mse_direct"], r["latent_mse_model"]
        out.append(f"| {ds} | {ac['gap']:.4g} | {ac['pooled_std']:.3g} | {ac['reproduces']} | {la['gap']:.4g} | "
                   f"{la['reproduces']} | {r['latent_beats_copy']['V-CO']} | {r['latent_beats_copy']['V-NO']} |")
    if not a["per_dataset"]:
        out.append("| _no dataset with both variants_ | | | | | | | |")
    b = s["claim_b"]
    out.append(f"\n## Claim B (V-CO only, direct vs imagine-select with oracle goal): **{b['verdict']}**\n")
    out.append("| dataset | direct - selected | pooled std | direct worse (Claim B fails here) |")
    out.append("|---|---|---|---|")
    for ds, r in b["per_dataset"].items():
        out.append(f"| {ds} | {r['gap']:.4g} | {r['pooled_std']:.3g} | {r['direct_worse']} |")
    out.append("\n## Scaling (pusht, action_mse_direct)\n")
    out.append("| train_episodes | episodes used | V-CO | V-NO |")
    out.append("|---|---|---|---|")
    for r in s["scaling_pusht"]:
        out.append(f"| {r['train_episodes']} | {r['n_train_episodes_used']} | {_ms(r['V-CO'])} | {_ms(r['V-NO'])} |")
    if not s["scaling_pusht"]:
        out.append("| _no pusht runs with both variants_ | | | |")
    out.append("\n## Per tag and dataset: all metrics\n")
    for tag, dsets in s["stats"].items():
        for ds, vs in dsets.items():
            out.append(f"### {tag} / {ds}\n")
            out.append("| metric | " + " | ".join(f"{v} (seeds {vs[v]['seeds']})" for v in vs) + " |")
            out.append("|---|" + "---|" * len(vs))
            for k in vs[next(iter(vs))]["metrics"]:
                out.append(f"| {k} | " + " | ".join(_ms(vs[v]["metrics"].get(k)) for v in vs) + " |")
            out.append("")
    return "\n".join(out) + "\n"


def main(argv=None) -> dict:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", default="results/")
    ap.add_argument("--out", default="results/SUMMARY.md")
    a = ap.parse_args(argv)
    summary = summarize(load_manifests(Path(a.results)))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = render(summary)
    out.write_text(text)
    (out.parent / "summary.json").write_text(json.dumps(summary, indent=2))
    print(text)
    return summary


if __name__ == "__main__":
    main()
