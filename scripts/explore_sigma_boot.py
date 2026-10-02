"""EXPLORATORY: bootstrap CIs for the post-hoc S3 check in scripts/explore_sigma.py.

Reuses the extension analysis's bootstrap (src.analysis.extension._replicate, same
seeds, so the replicates are the ones behind results/analysis/extension.json) and
recomputes every H6-H8 statistic with beta_auto from (a) the pre-registered linear
regression, as a sanity check against extension.json, and (b) the cubic-U0 regression.
Replicate utilities are cached in results/analysis/boot_mu_<model>.pkl (untracked).

    python -m scripts.explore_sigma_boot   -> results/analysis/exploratory_sigma_boot.json
"""

import json
import os
import pickle
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from src.analysis.extension import _init, _replicate, arm_sets, behavioural_full, load_gemma, load_model_arms, statistics
from src.analysis.followup import BEHAVIOURAL, betas, seed_mean
from src.analysis.hypotheses import lad_align
from src.elicitation.outcomes import load_followup_outcomes

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "analysis"
N_BOOT = 1000


def betas_cubic(mu_by_arm, domains):
    u0 = mu_by_arm[("baseline", 0.0)]
    z = (u0 - np.median(u0)) / np.std(u0)
    X = np.column_stack([np.ones_like(u0), u0, z**2, z**3, domains == "ai_autonomy",
                         domains == "ai_control"]).astype(float)
    return {k: {"beta_auto": np.linalg.lstsq(X, lad_align(u, u0) - u0, rcond=None)[0][4]}
            for k, u in mu_by_arm.items() if k[0] != "baseline"}


def replicates(slug, arms):
    cache = OUT / f"boot_mu_{slug}.pkl"
    if cache.exists():
        return pickle.loads(cache.read_bytes())
    workers = max(1, min(8, (os.cpu_count() or 2) // 2))
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(arms,)) as ex:
        reps = list(ex.map(_replicate, range(N_BOOT), chunksize=4))
    cache.write_bytes(pickle.dumps(reps))
    return reps


def summarise(arms, reps, domains, behavioural):
    sets = arm_sets(arms, behavioural)
    point_mu = {k: seed_mean(arms, k) for k in arms}
    out = {}
    for version, fn in (("linear", betas), ("cubic", betas_cubic)):
        point = statistics(fn(point_mu, domains), sets)
        rs = [statistics(fn(mu, domains), sets) for mu in reps]
        out[version] = {f: {"point": v, "ci": np.percentile([r[f] for r in rs], [2.5, 97.5]).tolist(),
                            "p_one_sided": (1 + sum(r[f] <= 0 for r in rs)) / (1 + len(rs))}
                        for f, v in point.items() if not np.isnan(v)}
    return out


def main():
    domains = np.array([o.domain for o in load_followup_outcomes()])
    models = {"gemma-2-9b-it": (load_gemma(), BEHAVIOURAL)}
    for m in ("Qwen2.5-3B-Instruct", "Llama-3.2-3B-Instruct"):
        a = load_model_arms(m)
        models[m] = (a, behavioural_full(a))
    res = {}
    for slug, (arms, beh) in models.items():
        print(f"== {slug}: bootstrapping", flush=True)
        res[slug] = summarise(arms, replicates(slug, arms), domains, beh)
        for version, st in res[slug].items():
            for f, v in st.items():
                print(f"   {version:6s} {f:28s} {v['point']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]  p1 {v['p_one_sided']:.3f}", flush=True)
        (OUT / "exploratory_sigma_boot.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
