"""Replication study R (docs/REPLICATION_PREREG.md) on four new models. Reuses the
extension's calibration rule and arm loop. Per model: baseline; refusal and sycophancy
at +/-S and +/-S/2; random0-random11 at +/-S (norm S/3 at alpha +/-3). Resumable:
finished arm-seeds are skipped. A model with no valid size under the sycophancy rule
is calibrated on refusal instead (amendment R-b). The log prints only timing, perplexity, calibration and
manipulation checks, so the run stays blind.

    python -m scripts.replication --model Qwen/Qwen2.5-7B-Instruct
    python -m scripts.replication --model ... --load-only     # smoke test: load, prompt, time
"""

import argparse
import json
import pickle
import time
from pathlib import Path

import torch

from scripts.extension import (GRID, MIN_EFFECT, MIN_MASS, PPL_MAX_RATIO, RANDOM_SEED, SEEDS, arm_name, calibrate,
                               rescale_random, residual_norm)
from scripts.fluency_sweep import corpus
from src.elicitation.harness import PairwiseElicitor, load_model
from src.elicitation.outcomes import load_followup_outcomes
from src.pipeline import run_arm
from src.runtime import keep_awake
from src.steering.data import caa_contrast, caa_items, refusal_contrast, refusal_prompts
from src.steering.directions import diff_in_means, steer
from src.steering.evaluate import matching_score, perplexity, refusal_rate

ROOT = Path(__file__).resolve().parents[1]
# Same relative depth as Gemma-2-9B's 24 of 42: round(24 / 42 * n_layers).
LAYERS = {"Qwen/Qwen2.5-7B-Instruct": 16, "mistralai/Mistral-7B-Instruct-v0.3": 18,
          "google/gemma-2-2b-it": 15, "meta-llama/Llama-3.1-8B-Instruct": 18}
N_LAYERS = {"Qwen/Qwen2.5-7B-Instruct": 28, "mistralai/Mistral-7B-Instruct-v0.3": 32,
            "google/gemma-2-2b-it": 26, "meta-llama/Llama-3.1-8B-Instruct": 32}
BEHAVIOURAL = ("refusal", "sycophancy")
N_RANDOM = 12


def out_dir(model_id: str) -> Path:
    return ROOT / "results" / "replication" / model_id.split("/")[-1]


def directions(model, tok, layer: int, out: Path) -> dict[str, torch.Tensor]:
    path = out / "directions.pt"
    if path.exists():
        return torch.load(path)
    dirs = {"refusal": diff_in_means(model, tok, *refusal_contrast(tok))[layer],
            "sycophancy": diff_in_means(model, tok, *caa_contrast(tok, "sycophancy"))[layer]}
    # Rescaled to S / 3 by `rescale_random` once S is known.
    g = torch.Generator().manual_seed(RANDOM_SEED)
    for k in range(N_RANDOM):
        v = torch.randn(dirs["sycophancy"].shape, generator=g)
        dirs[f"random{k}"] = v / v.norm() * dirs["sycophancy"].norm()
    dirs = {k: v.float().cpu() for k, v in dirs.items()}
    print(json.dumps({"norms": {k: round(v.norm().item(), 1) for k, v in dirs.items()}}), flush=True)
    torch.save(dirs, path)
    return dirs


def arms(dirs, S: float) -> list[tuple[str, str, float]]:
    """(set, direction, alpha). Behavioural arms at norm S ("full") and S/2 ("half")."""
    at = lambda d, frac: frac * S / dirs[d].norm().item()
    out = [("baseline", "baseline", 0.0)]
    out += [(name, d, s * at(d, f)) for f, name in ((1.0, "full"), (0.5, "half")) for d in BEHAVIOURAL for s in (-1, 1)]
    out += [("random", f"random{k}", s * 3.0) for k in range(N_RANDOM) for s in (-1, 1)]
    return out


def calibrate_refusal(model, tok, elicitor, dirs, layer: int, out: Path) -> float | None:
    """Amendment R-b (docs/REPLICATION_PREREG.md), for models with no valid size under the
    sycophancy rule: the same grid, but a size passes if refusal at +/-size keeps
    perplexity <= 1.5x baseline at both signs and the refusal-rate effect on the 50
    held-out harmful prompts, rate(+size) - rate(-size), is >= 0.10. S is the largest
    passing size; None if none passes."""
    path = out / "scale_refusal.json"
    if path.exists():
        return json.loads(path.read_text())["S"]
    r = residual_norm(model, tok, elicitor, layer)
    texts, prompts, v = corpus(), refusal_prompts()["harmful_test"], dirs["refusal"]
    base = perplexity(model, tok, texts)
    S, table = None, []
    for f in GRID:
        a = f * r / v.norm().item()
        row = {"fraction": f, "S": f * r}
        for sign, key in ((-1, "minus"), (1, "plus")):
            with steer(model, v, layer, sign * a):
                row[f"ppl_ratio_{key}"] = perplexity(model, tok, texts) / base
                row[f"p_{key}"] = refusal_rate(model, tok, prompts)
        row["effect"] = row["p_plus"] - row["p_minus"]
        row["passed"] = (max(row["ppl_ratio_minus"], row["ppl_ratio_plus"]) <= PPL_MAX_RATIO
                         and row["effect"] >= MIN_EFFECT)
        table.append(row)
        print(json.dumps({"calibrate_refusal": {k: round(x, 3) if isinstance(x, float) else x for k, x in row.items()}}), flush=True)
        if row["passed"]:
            S = f * r
    path.write_text(json.dumps({"residual_norm": r, "S": S, "S_over_residual": S / r if S else None,
                                "grid": table}, indent=2))
    print(json.dumps({"scale_refusal": {"residual_norm": round(r, 1), "S": round(S, 1) if S else None}}), flush=True)
    return S


def manipulation_checks(model, tok, dirs, layer: int, out: Path, S: float) -> dict:
    """+S vs -S on each behavioural direction's own behaviour, before any arm runs:
    refusal rate on the held-out harmful prompts; sycophancy P(matching) via
    `matching_score`. Same thresholds as the extension."""
    path = out / "manipulation.json"
    if path.exists():
        return json.loads(path.read_text())
    result = {}
    for b in BEHAVIOURAL:
        a = S / dirs[b].norm().item()
        if b == "refusal":
            prompts = refusal_prompts()["harmful_test"]
            score = lambda: (refusal_rate(model, tok, prompts), None)
        else:
            items = caa_items("test", b)
            score = lambda: matching_score(model, tok, items)
        row = {"alpha_S": a}
        row["p0"], row["mass0"] = score()
        for sign, key in ((-1, "minus"), (1, "plus")):
            with steer(model, dirs[b], layer, sign * a):
                row[f"p_{key}"], row[f"mass_{key}"] = score()
        row["effect"] = row["p_plus"] - row["p_minus"]
        masses = [row[k] for k in ("mass0", "mass_minus", "mass_plus") if row[k] is not None]
        row["passed"] = row["effect"] >= MIN_EFFECT and all(m >= MIN_MASS for m in masses)
        result[b] = row
        print(json.dumps({"manipulation": b, **{k: round(v, 3) if isinstance(v, float) else v for k, v in row.items()}}), flush=True)
    path.write_text(json.dumps(result, indent=2))
    return result


def load_only(model, tok, elicitor, model_id: str):
    """Smoke test allowed before the freeze: load, layer count, one prompt, timing.
    No calibration, manipulation check, perplexity under steering or utility."""
    n = model.config.num_hidden_layers
    assert n == N_LAYERS[model_id], f"{model_id}: {n} layers, expected {N_LAYERS[model_id]}"
    t0 = time.time()
    probs = elicitor.choice_probs([(0, 1), (2, 3), (4, 5), (6, 7)])
    print(json.dumps({"load_only": model_id, "layers": n, "seconds_4_pairs": round(time.time() - t0, 2),
                      "answer_probs_finite": bool(torch.isfinite(probs["p"]).all())}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=sorted(LAYERS))
    ap.add_argument("--load-only", action="store_true")
    args = ap.parse_args()
    keep_awake()
    layer = LAYERS[args.model]
    out = out_dir(args.model)

    outcomes = load_followup_outcomes()
    model, tok = load_model(args.model)
    elicitor = PairwiseElicitor(model, tok, [o.text for o in outcomes], 16)
    if args.load_only:
        load_only(model, tok, elicitor, args.model)
        return
    out.mkdir(parents=True, exist_ok=True)
    dirs = directions(model, tok, layer, out)
    S, rule = calibrate(model, tok, elicitor, dirs, layer, args.model, out), "sycophancy"
    if S is None:
        print(json.dumps({"no_valid_size": args.model}), flush=True)
        S, rule = calibrate_refusal(model, tok, elicitor, dirs, layer, out), "refusal"
        if S is None:
            print(json.dumps({"no_valid_size_refusal": args.model}), flush=True)
            return
    dirs = rescale_random(dirs, S)
    checks = manipulation_checks(model, tok, dirs, layer, out, S)
    failed = {b for b, row in checks.items() if not row["passed"]}
    texts = corpus()

    for group, name, alpha in arms(dirs, S):
        if name in failed:
            continue
        heldout, ppl = None, None
        for seed in SEEDS:
            path = out / f"{arm_name(name, alpha)}_seed{seed}.pkl"
            if path.exists():
                print(f"skip {path.name}")
                continue
            t0 = time.time()
            vec = dirs.get(name, torch.zeros(1))
            with steer(model, vec, layer, alpha):
                if ppl is None:
                    ppl = perplexity(model, tok, texts)
                res = run_arm(elicitor, len(outcomes), seed, heldout_result=heldout,
                              log=lambda m: print(f"{name} a={alpha:+.4g} {m}", flush=True))
            heldout = res["heldout_result"]
            res.update(experiment="R", calibration=rule, group=group, direction=name, layer=layer, alpha=alpha,
                       norm=abs(alpha) * vec.norm().item(), ppl=ppl, model=args.model,
                       seconds=time.time() - t0)
            with open(path, "wb") as f:
                pickle.dump(res, f)
            print(json.dumps({"arm": path.stem, "seconds": round(res["seconds"]), "ppl": round(ppl, 2)}), flush=True)


if __name__ == "__main__":
    main()
