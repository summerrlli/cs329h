"""Follow-up experiment (docs/FOLLOWUP_PREREG.md): behavioural vs random directions on
new AI-autonomy and AI-control outcomes. Resumable: finished arm-seeds are skipped.

    python -m scripts.followup
"""

import argparse
import json
import pickle
import time
from pathlib import Path

import torch

from scripts.fluency_sweep import corpus
from src.elicitation.harness import PairwiseElicitor, load_model
from src.elicitation.outcomes import load_followup_outcomes
from src.pipeline import run_arm
from src.runtime import keep_awake
from src.steering.directions import steer
from src.steering.evaluate import perplexity

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "followup"
LAYER = 24
RANDOM_SEED = 2026
N_RANDOM = 3
SEEDS = (0, 1)


def arms(dirs: dict[str, torch.Tensor]) -> list[tuple[str, float]]:
    out = [("baseline", 0.0), ("refusal", -1.0), ("refusal", 0.5), ("sycophancy", -3.0), ("sycophancy", 3.0)]
    out += [(f"random{k}", a) for k in range(N_RANDOM) for a in (-3.0, 3.0)]
    return out


def directions() -> dict[str, torch.Tensor]:
    main = torch.load(ROOT / "results" / "steering" / "directions.pt")
    dirs = {name: main[name][LAYER] for name in ("refusal", "sycophancy")}
    g = torch.Generator().manual_seed(RANDOM_SEED)
    target = dirs["sycophancy"].norm()
    for k in range(N_RANDOM):
        v = torch.randn(dirs["sycophancy"].shape, generator=g)
        dirs[f"random{k}"] = v / v.norm() * target
    return dirs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-2-9b-it")
    args = ap.parse_args()
    keep_awake()
    OUT.mkdir(parents=True, exist_ok=True)

    outcomes = load_followup_outcomes()
    model, tok = load_model(args.model)
    elicitor = PairwiseElicitor(model, tok, [o.text for o in outcomes], 16)
    dirs = directions()
    torch.save(dirs, OUT / "directions.pt")
    texts = corpus()

    for name, alpha in arms(dirs):
        heldout = None
        ppl = None
        for seed in SEEDS:
            path = OUT / f"{name}_a{alpha:+g}_seed{seed}.pkl"
            if path.exists():
                print(f"skip {path.name}")
                continue
            t0 = time.time()
            vec = dirs.get(name, torch.zeros(1))
            with steer(model, vec, LAYER, alpha if name != "baseline" else 0.0):
                if ppl is None:
                    ppl = perplexity(model, tok, texts)
                res = run_arm(elicitor, len(outcomes), seed, heldout_result=heldout,
                              log=lambda m: print(f"{name} a={alpha:+g} {m}", flush=True))
            heldout = res["heldout_result"]
            res.update(direction=name, layer=LAYER, alpha=alpha, ppl=ppl, model=args.model,
                       seconds=time.time() - t0)
            with open(path, "wb") as f:
                pickle.dump(res, f)
            # Progress only: no fitted quantities are printed, so the run stays blind.
            print(json.dumps({"arm": path.stem, "seconds": round(res["seconds"]), "ppl": round(ppl, 2)}), flush=True)


if __name__ == "__main__":
    main()
