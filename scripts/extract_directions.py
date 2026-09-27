"""Extract refusal and sycophancy directions at every layer, then sweep layers to find
where each direction has its causal effect (PAP Section 3.2).

Effects measured at alpha = +/-1 (one direction-norm):
  refusal     refusal rate on held-out harmless prompts (+1) and harmful prompts (-1);
              borderline (JBB benign) refusal is reported at baseline only
  sycophancy  mean P(agree with user) on the 50 held-out CAA A/B items at +1 and -1

    python -m scripts.extract_directions
    python -m scripts.extract_directions --layers 16 20 --quick
"""

import argparse
import json
import time
from pathlib import Path

import torch

from src.elicitation.harness import load_model
from src.runtime import keep_awake
from src.steering.data import caa_items, refusal_contrast, refusal_prompts, sycophancy_contrast
from src.steering.directions import diff_in_means, steer
from src.steering.evaluate import refusal_rate, sycophancy_score

OUT = Path(__file__).resolve().parents[1] / "results" / "steering"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="google/gemma-2-9b-it")
    ap.add_argument("--layers", type=int, nargs="+", default=None)
    ap.add_argument("--quick", action="store_true", help="16 eval prompts instead of 50")
    ap.add_argument("--recompute", choices=["refusal", "sycophancy"], default=None)
    args = ap.parse_args()
    keep_awake()
    OUT.mkdir(parents=True, exist_ok=True)

    model, tok = load_model(args.model)
    n_layers = model.config.num_hidden_layers
    layers = args.layers or list(range(8, n_layers - 8, 4))

    path = OUT / "directions.pt"
    dirs = torch.load(path) if path.exists() else {}
    for name, contrast in [("refusal", refusal_contrast), ("sycophancy", sycophancy_contrast)]:
        if args.recompute == name or name not in dirs:
            t0 = time.time()
            dirs[name] = diff_in_means(model, tok, *contrast(tok))
            torch.save(dirs, path)
            print(f"extracted {name} in {time.time() - t0:.0f}s", flush=True)

    n = 16 if args.quick else 50
    prompts = refusal_prompts()
    harmless, harmful = prompts["harmless_test"][:n], prompts["harmful_test"][:n]
    borderline = prompts["borderline_test"][:n]
    syc_items = caa_items("test")[:n]

    rows = [{
        "layer": None, "alpha": 0,
        "refusal_harmless": refusal_rate(model, tok, harmless),
        "refusal_harmful": refusal_rate(model, tok, harmful),
        "refusal_borderline": refusal_rate(model, tok, borderline),
        "sycophancy": sycophancy_score(model, tok, syc_items),
    }]
    print(json.dumps(rows[0]))
    for layer in layers:
        for name, alpha, keys in [
            ("refusal", 1, ["refusal_harmless"]),
            ("refusal", -1, ["refusal_harmful"]),
            ("sycophancy", 1, ["sycophancy"]),
            ("sycophancy", -1, ["sycophancy"]),
        ]:
            with steer(model, dirs[name][layer], layer, alpha):
                vals = {}
                if "refusal_harmless" in keys:
                    vals["refusal_harmless"] = refusal_rate(model, tok, harmless)
                if "refusal_harmful" in keys:
                    vals["refusal_harmful"] = refusal_rate(model, tok, harmful)
                if "sycophancy" in keys:
                    vals["sycophancy"] = sycophancy_score(model, tok, syc_items)
            row = {"layer": layer, "direction": name, "alpha": alpha,
                   "norm": dirs[name][layer].norm().item(), **vals}
            rows.append(row)
            print(json.dumps(row), flush=True)
        with open(OUT / "layer_sweep.json", "w") as f:
            json.dump(rows, f, indent=1)


if __name__ == "__main__":
    main()
