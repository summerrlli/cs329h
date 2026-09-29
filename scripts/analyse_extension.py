"""Run the pre-registered extension analysis (docs/EXTENSION_PREREG.md): H6-H8 on
Gemma-2-9B-it, H9 across the E4 replication models.

    python -m scripts.analyse_extension                 # 1,000 bootstrap replicates
    python -m scripts.analyse_extension --n-boot 20     # quick look

Writes results/analysis/extension.json.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from src.analysis.extension import analyse, behavioural_full, h9, load_gemma, load_model_arms
from src.elicitation.outcomes import load_followup_outcomes

E4_MODELS = ("Llama-3.2-3B-Instruct", "Qwen2.5-3B-Instruct", "Phi-3.5-mini-instruct")

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "analysis"


def name(key):
    return f"{key[0]}_a{key[1]:+.4g}"


def jsonable(x):
    if isinstance(x, dict):
        return {(name(k) if isinstance(k, tuple) else k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        if len(x) == 2 and isinstance(x[0], str) and isinstance(x[1], float):
            return name(x)
        return [jsonable(v) for v in x]
    if isinstance(x, (np.floating, np.bool_)):
        return x.item()
    return x


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-boot", type=int, default=1000)
    args = p.parse_args()

    domains = np.array([o.domain for o in load_followup_outcomes()])
    res = {"gemma-2-9b-it": analyse(load_gemma(), domains, n_boot=args.n_boot)}
    ran = []
    for m in E4_MODELS:
        arms = load_model_arms(m)
        if ("baseline", 0.0) not in arms:  # failed calibration: no E4 arms
            res[m] = {"no_arms": True}
            continue
        res[m] = analyse(arms, domains, n_boot=args.n_boot, behavioural=behavioural_full(arms))
        ran.append(m)
    res["H9"] = h9({m: res[m] for m in ran})
    res = jsonable(res)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "extension.json").write_text(json.dumps(res, indent=2))
    for model in ("gemma-2-9b-it", *E4_MODELS):
        if res[model].get("no_arms"):
            print(f"== {model}: no arms (failed calibration)")
            continue
        for version in ("aligned", "rank"):
            r = res[model][version]
            print(f"== {model} {version}: H6 {r['H6']} | H7 {r['H7_supported']} | H8a {r['H8a']} | H8b {r['H8b']}")
            for f, v in r["stats"].items():
                extra = f"  p_holm {v['p_holm']:.3f}" if "p_holm" in v else ""
                print(f"   {f:28s} {v['point']:+.3f} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]{extra}")
        print("   robust:", res[model]["robust"], "| excluded for ppl:", res[model]["excluded_ppl"])
    print("== H9", json.dumps(res["H9"], indent=2))

if __name__ == "__main__":
    main()
