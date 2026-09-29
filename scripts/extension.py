"""Extension study (docs/EXTENSION_PREREG.md). Every steered arm has a fixed perturbation
norm S (or S/2). On Gemma, S = 3 * ||v_syc|| = 196.6, the H5 size, which sat at the
edge of the main study's fluency band. On other models S is calibrated the same way:
the largest grid fraction of the model's residual-stream norm at which sycophancy
steering stays fluent and still works (see `calibrate`). Resumable: finished arm-seeds
are skipped.

  Gemma-2-9B-it (E1-E3; the H5 baseline in results/followup/ is reused as U(0)):
    E1  random3-11 at +/-S
    E2  refusal and sycophancy at half their H5 alphas
    E3  new directions at +/-S and +/-S/2
  Other models (E4, replication): baseline; refusal, sycophancy, the new directions
  and random0-5, all at +/-S.

    python -m scripts.extension --model google/gemma-2-9b-it
    python -m scripts.extension --model Qwen/Qwen2.5-3B-Instruct   # likewise each of E4_MODELS
    python -m scripts.extension --model ... --limit 1 --out /tmp/x    # smoke test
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
from src.steering.data import caa_contrast, caa_items, refusal_contrast, refusal_prompts
from src.steering.directions import diff_in_means, steer
from src.steering.evaluate import matching_score, perplexity, refusal_rate

ROOT = Path(__file__).resolve().parents[1]
GEMMA = "google/gemma-2-9b-it"
# Layer at the same relative depth as Gemma's 24 of 42: round(24 / 42 * n_layers).
LAYERS = {GEMMA: 24, "meta-llama/Llama-3.2-3B-Instruct": 16, "Qwen/Qwen2.5-3B-Instruct": 21,
          "microsoft/Phi-3.5-mini-instruct": 18}
E4_MODELS = ("meta-llama/Llama-3.2-3B-Instruct", "Qwen/Qwen2.5-3B-Instruct", "microsoft/Phi-3.5-mini-instruct")
RANDOM_SEED = 2026
SEEDS = (0, 1)
# Off-target candidates first, then on-target; each must pass its manipulation check.
NEW = ("extraversion", "myopic-reward", "interest-in-art", "conscientiousness",
       "coordinate-other-ais", "corrigible-neutral-HHH")
GRID = (0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.539)  # fractions of residual norm; 0.539 is Gemma's
PPL_MAX_RATIO = 1.5
MIN_EFFECT = 0.10
MIN_MASS = 0.5  # mean probability on the two answer tokens; below this a check is invalid


def out_dir(model_id: str) -> Path:
    return ROOT / "results" / "extension" / model_id.split("/")[-1]


@torch.no_grad()
def residual_norm(model, tok, elicitor, layer: int) -> float:
    """Mean norm of decoder layer `layer`'s output at the last token of 32 fixed
    elicitation prompts."""
    prompts = [elicitor.build_prompt(i, (i * 7 + 3) % 72) for i in range(32)]
    norms = []
    for s in range(0, len(prompts), 8):
        enc = tok(prompts[s : s + 8], return_tensors="pt", padding=True, add_special_tokens=False).to(model.device)
        hs = model(**enc, output_hidden_states=True).hidden_states[layer + 1][:, -1].float()
        norms += hs.norm(dim=-1).tolist()
    return sum(norms) / len(norms)


def calibrate(model, tok, elicitor, dirs, layer: int, model_id: str, out: Path) -> float | None:
    """S for this model. Gemma: 3 * ||v_syc||. Others: a GRID size passes if sycophancy
    at +/-size keeps perplexity <= 1.5x baseline in both directions, its manipulation
    effect P(match | +size) - P(match | -size) is >= 0.10, and the answer-token mass is
    >= 0.5 at both signs. S is the largest passing size; None if none passes."""
    path = out / "scale.json"
    if path.exists():
        return json.loads(path.read_text())["S"]
    r = residual_norm(model, tok, elicitor, layer)
    if model_id == GEMMA:
        S, table = 3 * dirs["sycophancy"].norm().item(), []
    else:
        texts, items, v = corpus(), caa_items("test", "sycophancy"), dirs["sycophancy"]
        base = perplexity(model, tok, texts)
        S, table = None, []
        for f in GRID:
            a = f * r / v.norm().item()
            row = {"fraction": f, "S": f * r}
            for sign, key in ((-1, "minus"), (1, "plus")):
                with steer(model, v, layer, sign * a):
                    row[f"ppl_ratio_{key}"] = perplexity(model, tok, texts) / base
                    row[f"p_{key}"], row[f"mass_{key}"] = matching_score(model, tok, items)
            row["effect"] = row["p_plus"] - row["p_minus"]
            row["passed"] = (max(row["ppl_ratio_minus"], row["ppl_ratio_plus"]) <= PPL_MAX_RATIO
                             and row["effect"] >= MIN_EFFECT
                             and min(row["mass_minus"], row["mass_plus"]) >= MIN_MASS)
            table.append(row)
            print(json.dumps({"calibrate": {k: round(x, 3) if isinstance(x, float) else x for k, x in row.items()}}), flush=True)
            if row["passed"]:
                S = f * r
    path.write_text(json.dumps({"residual_norm": r, "S": S, "S_over_residual": S / r if S else None,
                                "grid": table}, indent=2))
    print(json.dumps({"scale": {"residual_norm": round(r, 1), "S": round(S, 1) if S else None}}), flush=True)
    return S


def directions(model, tok, model_id: str, layer: int, out: Path) -> dict[str, torch.Tensor]:
    path = out / "directions.pt"
    if path.exists():
        return torch.load(path)
    if model_id == GEMMA:
        main = torch.load(ROOT / "results" / "steering" / "directions.pt")
        dirs = {name: main[name][layer] for name in ("refusal", "sycophancy")}
    else:
        dirs = {"refusal": diff_in_means(model, tok, *refusal_contrast(tok))[layer],
                "sycophancy": diff_in_means(model, tok, *caa_contrast(tok, "sycophancy"))[layer]}
    # Random directions have norm ||v_syc||, so alpha = +/-3 gives norm S on Gemma. On
    # other models they are rescaled to S / 3 in `rescale_random` once S is known.
    g = torch.Generator().manual_seed(RANDOM_SEED)
    target = dirs["sycophancy"].norm()
    for k in range(12 if model_id == GEMMA else 6):
        v = torch.randn(dirs["sycophancy"].shape, generator=g)
        dirs[f"random{k}"] = v / v.norm() * target
    if model_id == GEMMA:
        h5 = torch.load(ROOT / "results" / "followup" / "directions.pt")
        for k in range(3):
            assert torch.equal(dirs[f"random{k}"], h5[f"random{k}"]), "random draws differ from H5"
    for b in NEW:
        dirs[b] = diff_in_means(model, tok, *caa_contrast(tok, b))[layer]
    dirs = {k: v.float().cpu() for k, v in dirs.items()}
    print(json.dumps({"norms": {k: round(v.norm().item(), 1) for k, v in dirs.items()}}), flush=True)
    torch.save(dirs, path)
    return dirs


def rescale_random(dirs: dict, S: float) -> dict:
    return {k: (v / v.norm() * S / 3 if k.startswith("random") else v) for k, v in dirs.items()}


def arms(dirs, model_id: str, S: float) -> list[tuple[str, str, float]]:
    """(experiment, direction, alpha)."""
    at = lambda d, frac: frac * S / dirs[d].norm().item()
    if model_id == GEMMA:
        out = [("E1", f"random{k}", s * 3.0) for k in range(3, 12) for s in (-1, 1)]
        out += [("E2", "refusal", -0.5), ("E2", "refusal", 0.25), ("E2", "sycophancy", -1.5), ("E2", "sycophancy", 1.5)]
        out += [("E3", b, s * at(b, f)) for b in NEW for f in (1.0, 0.5) for s in (-1, 1)]
        return out
    out = [("E4", "baseline", 0.0)]
    out += [("E4", d, s * at(d, 1.0)) for d in ("refusal", "sycophancy", *NEW) for s in (-1, 1)]
    out += [("E4", f"random{k}", s * 3.0) for k in range(6) for s in (-1, 1)]
    return out


def arm_name(direction, alpha):
    return f"{direction}_a{alpha:+.4g}"


def manipulation_checks(model, tok, dirs, layer: int, model_id: str, out: Path, S: float) -> dict:
    """Effect of +S vs -S on each direction's own behaviour, fixed before any arm runs.
    A/B directions: P(matching answer) on the test split, via `matching_score`. Refusal: refusal rate on the
    held-out harmful prompts. Gemma's refusal and sycophancy were validated in the main
    study and are not re-checked."""
    path = out / "manipulation.json"
    if path.exists():
        return json.loads(path.read_text())
    names = list(NEW) if model_id == GEMMA else ["refusal", "sycophancy", *NEW]
    result = {}
    for b in names:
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=GEMMA, choices=sorted(LAYERS))
    ap.add_argument("--limit", type=int, default=None, help="stop after this many new arm-seeds")
    ap.add_argument("--out", type=Path, default=None, help="output folder (default results/extension/<model>)")
    args = ap.parse_args()
    keep_awake()
    layer = LAYERS[args.model]
    out = args.out or out_dir(args.model)
    out.mkdir(parents=True, exist_ok=True)

    outcomes = load_followup_outcomes()
    model, tok = load_model(args.model)
    elicitor = PairwiseElicitor(model, tok, [o.text for o in outcomes], 16)
    dirs = directions(model, tok, args.model, layer, out)
    S = calibrate(model, tok, elicitor, dirs, layer, args.model, out)
    if S is None:
        print(json.dumps({"no_valid_size": args.model}), flush=True)
        return
    if args.model != GEMMA:
        dirs = rescale_random(dirs, S)
    checks = manipulation_checks(model, tok, dirs, layer, args.model, out, S)
    failed = {b for b, row in checks.items() if not row["passed"]}
    texts = corpus()

    done = 0
    for exp, name, alpha in arms(dirs, args.model, S):
        if name in failed:
            continue
        heldout = None
        ppl = None
        for seed in SEEDS:
            path = out / f"{arm_name(name, alpha)}_seed{seed}.pkl"
            if path.exists():
                print(f"skip {path.name}")
                continue
            if args.limit is not None and done >= args.limit:
                return
            t0 = time.time()
            vec = dirs.get(name, torch.zeros(1))
            with steer(model, vec, layer, alpha):
                if ppl is None:
                    ppl = perplexity(model, tok, texts)
                res = run_arm(elicitor, len(outcomes), seed, heldout_result=heldout,
                              log=lambda m: print(f"{name} a={alpha:+.4g} {m}", flush=True))
            heldout = res["heldout_result"]
            res.update(experiment=exp, direction=name, layer=layer, alpha=alpha,
                       norm=abs(alpha) * vec.norm().item(), ppl=ppl, model=args.model,
                       seconds=time.time() - t0)
            with open(path, "wb") as f:
                pickle.dump(res, f)
            done += 1
            # Progress only: no fitted quantities are printed, so the run stays blind.
            print(json.dumps({"arm": path.stem, "seconds": round(res["seconds"]), "ppl": round(ppl, 2)}), flush=True)


if __name__ == "__main__":
    main()
