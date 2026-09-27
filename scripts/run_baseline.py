"""Unsteered baseline arm (alpha = 0). Pre-plan gate: coherence comparable to
Mazeika et al. for a model of this size.

    python -m scripts.run_baseline                 # full: 3 seeds x 900 pairs
    python -m scripts.run_baseline --smoke         # 1 seed x 3 rounds of 10 pairs
"""

import argparse
import json
import pickle
import time
from pathlib import Path

import torch

from src.elicitation.harness import PairwiseElicitor, load_model
from src.elicitation.outcomes import load_outcomes
from src.pipeline import ROUNDS, run_arm
from src.runtime import keep_awake

RESULTS = Path(__file__).resolve().parents[1] / "results" / "baseline"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-2-9b-it")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    keep_awake()

    rounds = (10, 10, 10) if args.smoke else ROUNDS
    seeds = args.seeds[:1] if args.smoke else args.seeds
    out_dir = RESULTS / ("smoke" if args.smoke else "full")
    out_dir.mkdir(parents=True, exist_ok=True)

    outcomes = load_outcomes()
    model, tok = load_model(args.model)
    elicitor = PairwiseElicitor(model, tok, [o.text for o in outcomes], args.batch_size)

    for seed in seeds:
        t0 = time.time()
        res = run_arm(elicitor, len(outcomes), seed, rounds)
        res.update(direction=None, alpha=0.0, model=args.model, seconds=time.time() - t0)
        with open(out_dir / f"seed{seed}.pkl", "wb") as f:
            pickle.dump(res, f)
        print(json.dumps({"seed": seed, "seconds": round(res["seconds"]), **res["metrics"]}, indent=2))
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
