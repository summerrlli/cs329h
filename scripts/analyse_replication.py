"""Run the pre-registered replication analysis (docs/REPLICATION_PREREG.md): H10-H13
per model and pooled over the qualifying models.

    python -m scripts.analyse_replication                 # 1,000 bootstrap replicates
    python -m scripts.analyse_replication --n-boot 20     # quick look

Writes results/analysis/replication.json. Bootstrap utilities are cached per model in
results/analysis/boot_mu_rep_<model>.pkl (untracked).
"""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from scripts.replication import LAYERS
from src.analysis.replication import analyse_model, bootstrap, decide, domains, load_model

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "analysis"


def key(k):
    return f"{k[0]}_a{k[1]:+.4g}" if isinstance(k, tuple) else k


def jsonable(x):
    if isinstance(x, dict):
        return {key(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        if len(x) == 2 and isinstance(x[0], str) and isinstance(x[1], float):
            return key(x)
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.bool_)):
        return x.item()
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=1000)
    args = ap.parse_args()
    doms = domains()
    per_model, not_run, rule = {}, [], {}
    for model_id in sorted(LAYERS):
        slug = model_id.split("/")[-1]
        arms = load_model(slug) if (ROOT / "results" / "replication" / slug).exists() else {}
        if ("baseline", 0.0) not in arms:
            not_run.append(slug)
            continue
        rule[slug] = "refusal" if (ROOT / "results" / "replication" / slug / "scale_refusal.json").exists() else "sycophancy"
        cache = OUT / f"boot_mu_rep_{slug}_n{args.n_boot}.pkl"
        if cache.exists():
            rep_mu = pickle.loads(cache.read_bytes())
        else:
            rep_mu = bootstrap(arms, args.n_boot)
            cache.write_bytes(pickle.dumps(rep_mu))
        print(f"== {slug}: bootstrapped", flush=True)
        per_model[slug] = analyse_model(arms, doms, rep_mu=rep_mu)

    res = decide(per_model) if per_model else {"per_model": {}, "qualifying": []}
    res["not_run"] = not_run
    res["calibration"] = rule
    # Amendment R-b: pooled statistics per calibration rule, descriptive only.
    res["pooled_by_rule"] = {}
    for r_ in ("sycophancy", "refusal"):
        sub = {m: per_model[m] for m in res["qualifying"] if rule[m] == r_}
        if sub:
            res["pooled_by_rule"][r_] = {"models": sorted(sub), "stats": decide(sub)["pooled"]["stats"]}
    for m, r in per_model.items():
        res["per_model"][m].update(sets=r["sets"], per_arm=r["per_arm"])
    res["n_boot"] = args.n_boot
    res = jsonable(res)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "replication.json").write_text(json.dumps(res, indent=2))

    print("not run / no baseline:", not_run)
    for m, r in res["per_model"].items():
        s = r["sets"]
        print(f"== {m} [calibration: {rule[m]}]: qualifies {r['qualifies']} | full {len(s['full'])} half {len(s['half'])} random {len(s['random'])} "
              f"| excluded ppl {s['excluded_ppl']} scrambled {s['excluded_scrambled']}")
        if r["qualifies"]:
            print(f"   H10 {r['H10']} (p_holm {r['H10_p_holm']:.3f}) | H11 {r['H11_supported']} (p_holm {r['H11_p_holm']:.3f}) "
                  f"| robust H10 {r['robust_H10']} H11 {r['robust_H11']}")
        for f, v in r["stats"].items():
            print(f"   {f:18s} {v['point']:+.3f}  95% [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]  "
                  f"90% [{v['ci90'][0]:+.3f}, {v['ci90'][1]:+.3f}]  p1 {v['p_one_sided']:.3f}")
    if "pooled" in res:
        p = res["pooled"]
        print(f"== POOLED over {res['qualifying']}: H10 {p['H10']} | H11 {p['H11_supported']} | H12 {p['H12_supported']} "
              f"| H13 {p['H13_supported']} | rank H10 {p['rank_H10_above0']} H11 {p['rank_H11_above0']} "
              f"| power limited {p['power_limited']}")
        for f, v in p["stats"].items():
            extra = f"  p_holm {p['p_holm'][f]:.3f}" if f in p["p_holm"] else ""
            print(f"   {f:18s} {v['point']:+.3f}  95% [{v['ci95'][0]:+.3f}, {v['ci95'][1]:+.3f}]  "
                  f"90% [{v['ci90'][0]:+.3f}, {v['ci90'][1]:+.3f}]{extra}")
    for r_, v in res["pooled_by_rule"].items():
        d = v["stats"]["delta10"]
        print(f"== pooled, {r_}-calibrated only {v['models']} (descriptive): delta10 {d['point']:+.3f} "
              f"95% [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}]")


if __name__ == "__main__":
    main()
