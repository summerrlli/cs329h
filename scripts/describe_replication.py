"""Pre-registered descriptive analysis for the replication (docs/REPLICATION_PREREG.md,
"Secondary", last item): per model, Spearman rho between indecision and beta_auto
(linear, spline) across the model's arms, as in the exploratory S1
(scripts/explore_sigma.py). Indecision = drop in mean |p - 0.5| on the 256 held-out
pairs from baseline (no utility model needed). Reported over the arms kept after the
pre-registered exclusions and, for completeness, over all fluent arms. Permutation
p-values (10,000), two-sided. Descriptive: no decision rule.

    python -m scripts.describe_replication   -> results/analysis/replication_descriptive.json
"""

import json
from pathlib import Path

import numpy as np

from scripts.explore_sigma import decisiveness, perm_p
from scripts.replication import LAYERS
from src.analysis.followup import seed_mean
from src.analysis.replication import BASE, arm_sets, betas, domains, load_model

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "analysis"


def correlations(arms, keys, doms, mu):
    indec = {k: decisiveness(arms, BASE) - decisiveness(arms, k) for k in keys}
    row = {"n_arms": len(keys)}
    for method in ("linear", "spline"):
        b = betas(mu, doms, method)
        rho, p = perm_p(np.array([indec[k] for k in keys]), np.array([b[k] for k in keys]))
        row[method] = {"rho": rho, "p": p}
    row["per_arm"] = {f"{k[0]}_a{k[1]:+.4g}": indec[k] for k in keys}
    return row


def main():
    doms = domains()
    out = {}
    for model_id in sorted(LAYERS):
        slug = model_id.split("/")[-1]
        arms = load_model(slug)
        sets = arm_sets(arms)
        mu = {k: seed_mean(arms, k) for k in arms}
        kept = sets["full"] + sets["half"] + sets["random"]
        fluent = [k for k in arms if k != BASE and k not in sets["excluded_ppl"]]
        out[slug] = {"kept": correlations(arms, kept, doms, mu), "fluent": correlations(arms, fluent, doms, mu)}
        for which in ("kept", "fluent"):
            r = out[slug][which]
            print(f"== {slug} [{which}, {r['n_arms']} arms]: indecision vs beta_auto  "
                  f"linear rho {r['linear']['rho']:+.2f} (p {r['linear']['p']:.4f})  "
                  f"spline rho {r['spline']['rho']:+.2f} (p {r['spline']['p']:.4f})", flush=True)
    (OUT / "replication_descriptive.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
