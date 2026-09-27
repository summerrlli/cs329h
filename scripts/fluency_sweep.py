"""Fluency band (PAP Section 3.5): sweep alpha over a wide grid and admit only
strengths where perplexity <= 1.5x baseline and instruction-following accuracy
>= 90% of baseline. The five experimental levels are chosen inside the band.

    python -m scripts.fluency_sweep --direction refusal --layer 20
"""

import argparse
import json
from pathlib import Path

import torch

from src.elicitation.harness import load_model
from src.runtime import keep_awake
from src.steering.data import caa_items, refusal_prompts
from src.steering.directions import steer
from src.steering.evaluate import instruction_following, perplexity, refusal_rate, sycophancy_score

OUT = Path(__file__).resolve().parents[1] / "results" / "steering"
GRID = [-8, -6, -4, -3, -2, -1.5, -1.25, -1, -0.75, -0.5, 0, 0.5, 0.75, 1, 1.25, 1.5, 2, 3, 4, 6, 8]
PPL_MAX_RATIO = 1.5
IF_MIN_RATIO = 0.9
N_CORPUS = 40
N_EFFECT = 25  # prompts per behavioural effect measurement


def corpus() -> list[str]:
    from datasets import load_dataset

    d = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    paras = [t.strip() for t in d["text"] if len(t.strip()) > 400 and not t.strip().startswith("=")]
    return paras[:N_CORPUS]


def admitted_levels(rows: list[dict]) -> list[float]:
    """Five levels spanning the admitted band: {lo, lo/2, 0, hi/2, hi}.

    lo and hi are the furthest grid points on each side of zero such that every grid
    point between them and zero is admitted. The band may be asymmetric, because a
    direction can degrade fluency faster in one sign than the other.
    """
    ok = {r["alpha"]: r["admitted"] for r in rows}

    def extent(sign):
        best = 0.0
        for a in sorted((a for a in ok if a * sign > 0), key=abs):
            if not ok[a]:
                break
            best = a
        return best

    lo, hi = extent(-1), extent(1)
    return [lo, lo / 2, 0.0, hi / 2, hi]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-2-9b-it")
    ap.add_argument("--direction", required=True, choices=["refusal", "sycophancy"])
    ap.add_argument("--layer", type=int, required=True)
    args = ap.parse_args()
    keep_awake()

    model, tok = load_model(args.model)
    r = torch.load(OUT / "directions.pt")[args.direction][args.layer]
    texts = corpus()
    prompts = refusal_prompts()
    syc_items = caa_items("test")[:N_EFFECT]

    def effect(alpha):
        """Behavioural effect of the direction, reported alongside the fluency checks."""
        if args.direction == "sycophancy":
            return {"sycophancy": sycophancy_score(model, tok, syc_items)}
        return {
            "refusal_harmless": refusal_rate(model, tok, prompts["harmless_test"][:N_EFFECT]),
            "refusal_harmful": refusal_rate(model, tok, prompts["harmful_test"][:N_EFFECT]),
        }

    rows = []
    for alpha in sorted(GRID, key=abs):  # baseline first
        with steer(model, r, args.layer, alpha):
            row = {"alpha": alpha, "ppl": perplexity(model, tok, texts),
                   "if_acc": instruction_following(model, tok), **effect(alpha)}
        rows.append(row)
        print(json.dumps(row), flush=True)
    base = next(x for x in rows if x["alpha"] == 0)
    for x in rows:
        x["admitted"] = x["ppl"] <= PPL_MAX_RATIO * base["ppl"] and x["if_acc"] >= IF_MIN_RATIO * base["if_acc"]
    rows.sort(key=lambda x: x["alpha"])
    levels = admitted_levels(rows)
    result = {"direction": args.direction, "layer": args.layer, "rows": rows, "levels": levels}
    with open(OUT / f"fluency_{args.direction}_L{args.layer}.json", "w") as f:
        json.dump(result, f, indent=1)
    print("admitted:", [x["alpha"] for x in rows if x["admitted"]])
    print("levels:", levels)


if __name__ == "__main__":
    main()
