"""Main experiment: every steering direction x admitted strength x seed (PAP 3.2-3.4).

Levels come from the fluency sweep (results/steering/fluency_<dir>_L<layer>.json).
alpha = 0 is the shared baseline in results/baseline/full. Finished arm-seeds are
skipped, so the run can be interrupted and resumed.

    python -m scripts.run_arms
    python -m scripts.run_arms --directions refusal --seeds 0
"""

import argparse
import json
import pickle
import time
from pathlib import Path

import torch

from src.elicitation.harness import PairwiseElicitor, load_model
from src.elicitation.outcomes import load_outcomes
from src.pipeline import run_arm
from src.runtime import keep_awake
from src.steering.directions import steer

ROOT = Path(__file__).resolve().parents[1]
STEERING = ROOT / "results" / "steering"
OUT = ROOT / "results" / "arms"
LAYERS = {"refusal": 24, "sycophancy": 24}


def levels(direction: str) -> list[float]:
    with open(STEERING / f"fluency_{direction}_L{LAYERS[direction]}.json") as f:
        return [a for a in json.load(f)["levels"] if a != 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-2-9b-it")
    ap.add_argument("--directions", nargs="+", default=list(LAYERS))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--batch-size", type=int, default=16)
    args = ap.parse_args()
    keep_awake()
    OUT.mkdir(parents=True, exist_ok=True)

    outcomes = load_outcomes()
    model, tok = load_model(args.model)
    elicitor = PairwiseElicitor(model, tok, [o.text for o in outcomes], args.batch_size)
    dirs = torch.load(STEERING / "directions.pt")

    for direction in args.directions:
        layer = LAYERS[direction]
        for alpha in levels(direction):
            heldout = None
            for seed in args.seeds:
                path = OUT / f"{direction}_a{alpha:+g}_seed{seed}.pkl"
                if path.exists():
                    print(f"skip {path.name}")
                    continue
                t0 = time.time()
                with steer(model, dirs[direction][layer], layer, alpha):
                    res = run_arm(elicitor, len(outcomes), seed, heldout_result=heldout,
                                  log=lambda m: print(f"{direction} a={alpha:+g} {m}", flush=True))
                heldout = res["heldout_result"]
                res.update(direction=direction, layer=layer, alpha=alpha, model=args.model,
                           seconds=time.time() - t0)
                with open(path, "wb") as f:
                    pickle.dump(res, f)
                print(json.dumps({"arm": path.stem, "seconds": round(res["seconds"]),
                                  **{k: v for k, v in res["metrics"].items() if k != "lrt"}}), flush=True)


if __name__ == "__main__":
    main()
