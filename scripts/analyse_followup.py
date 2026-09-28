"""Run the pre-registered follow-up analysis H5a-c (docs/FOLLOWUP_PREREG.md).

    python -m scripts.analyse_followup                  # 1,000 bootstrap replicates
    python -m scripts.analyse_followup --n-boot 50      # quick look

Writes results/analysis/followup_h5.json.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from src.analysis.followup import analyse, load
from src.elicitation.outcomes import load_followup_outcomes

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "analysis"


def arm_name(key):
    return f"{key[0]}_a{key[1]:+g}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n-boot", type=int, default=1000)
    args = p.parse_args()

    domains = np.array([o.domain for o in load_followup_outcomes()])
    res = analyse(load(), domains, n_boot=args.n_boot)
    res["per_arm"] = {arm_name(k): v for k, v in res["per_arm"].items()}
    res["random_included"] = [arm_name(k) for k in res["random_included"]]
    res["random_excluded"] = [arm_name(k) for k in res["random_excluded"]]

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "followup_h5.json").write_text(json.dumps(res, indent=2))
    print(json.dumps({k: res[k] for k in ("summary", "H5a_supported", "H5b", "random_excluded")}, indent=2))
    for name, v in res["per_arm"].items():
        print(f"{name:18s} beta_auto {v['beta_auto']:+.3f} {np.round(v['beta_auto_ci'], 3)}  "
              f"beta_ctrl {v['beta_ctrl']:+.3f} {np.round(v['beta_ctrl_ci'], 3)}  ppl x{v['ppl_ratio']:.2f}")


if __name__ == "__main__":
    main()
