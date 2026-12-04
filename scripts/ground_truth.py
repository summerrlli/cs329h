"""Ground-truth validation of the beta_auto methods. Methods check on the unsteered
baselines only; no steered data are used.

Plan written 2026-10-07 before running, then REVISED the same day after a smoke test,
before any full run: v1 injected value changes by editing the real choice probabilities
in probit space. About 60% of the real per-order probabilities are saturated (<0.01 or
>0.99), far more extreme than the Thurstonian fit, so those edits are not a clean value
change (the true parameters fit the edited data worse than the baseline: loglik -834 vs
-580 on Gemma seed 0). v2 below tests value changes on synthetic data generated from the
fitted model instead, and keeps the one edit that is exact on real data (temperature).

Part A, real data (truth 0). temper T: logit(q) / T on both presentation orders, i.e.
exactly what sampling temperature T does to the model's two-way choice. The model
becomes less decisive; its values do not change. T in {1.5, 2, 3}. Uncertainty: 100
bootstrap replicates resampling pairs within each seed (baseline and scenario
independently), as in the pre-registered analyses.

Part B, synthetic data. Per baseline seed, the fitted (mu, sigma) on that seed's own
pairs generate q = Phi((mu_i - mu_j) / sqrt(sigma_i^2 + sigma_j^2)), observed as
p = Phi(Phi^-1(q) + e), e ~ N(0, tau^2), with tau set per seed so that mean |p - q|
matches the real fit's. Scenarios change the generating parameters:
  null (truth 0):   sigma x 1.5, x 2, x 3 (indecision, Thurstonian form);
                    squeeze 0.5, 1.0 (mu -> tanh(c mu), rescaled to the original mean
                    and sd: extremes move in, nothing autonomy-specific changes)
  signal (truth d): inject 0.15, 0.30 (+d on every ai_autonomy mu);
                    inject 0.30 + sigma x 2; inject 0.30 + squeeze 0.5
Uncertainty: 100 replicates, each with fresh noise for the baseline and every scenario.

Methods: linear (pre-registered, LAD-aligned), rank (pre-registered robustness),
quadratic, spline, cubic (exploratory, scripts/explore_sigma_sens.py).
Summaries: estimate (A: point; B: mean over replicates) and 95% interval (A: bootstrap;
B: middle 95% of replicates). Null: "FOOLED" if the interval excludes 0. Signal:
"detected" if the interval lies above 0, else "MISSED"; non-rank methods also report
est / d (rank is in percentile units, so detection only).

    python -m scripts.ground_truth   -> results/analysis/ground_truth.json
    python -m scripts.ground_truth --replication   -> results/analysis/ground_truth_replication.json

--replication (added 2026-10-12, after the replication analysis): the same study,
unchanged, on the baselines of the replication models (docs/REPLICATION_PREREG.md), to
show the methods' sensitivity on the models behind its null result. Exploratory.
"""

import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from scripts.explore_sigma_sens import betas_from, shifts
from src.analysis.extension import betas_rank, load_gemma, load_model_arms
from src.elicitation.outcomes import load_followup_outcomes
from src.utility.thurstonian import UtilityFit, fit, predict_probs

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "analysis"
N_REP = 100
DOMAINS = np.array([o.domain for o in load_followup_outcomes()])
AUTO = (DOMAINS == "ai_autonomy").astype(float)
METHODS = ("linear", "rank", "quadratic", "spline", "cubic")
PART_A = [("temper", 1.5, 0.0), ("temper", 2.0, 0.0), ("temper", 3.0, 0.0)]
PART_B = [("sigma", 1.5, 0.0), ("sigma", 2.0, 0.0), ("sigma", 3.0, 0.0), ("squeeze", 0.5, 0.0), ("squeeze", 1.0, 0.0),
          ("inject", 0.0, 0.15), ("inject", 0.0, 0.30), ("inject+sigma", 2.0, 0.30), ("inject+squeeze", 0.5, 0.30)]

clip = lambda q: np.clip(q, 1e-6, 1 - 1e-6)
logit = lambda q: np.log(clip(q) / (1 - clip(q)))
sigmoid = lambda x: 1 / (1 + np.exp(-x))


def label(kind, level, d):
    head = {"temper": f"temperature {level:g}", "sigma": f"sigma x{level:g}", "squeeze": f"squeeze {level:g}",
            "inject": f"inject +{d:g}", "inject+sigma": f"inject +{d:g}, sigma x{level:g}",
            "inject+squeeze": f"inject +{d:g}, squeeze {level:g}"}[kind]
    return f"{head} (true {'+' + format(d, 'g') if d else '0'})"


def estimates(mu_by_arm):
    sh = shifts(mu_by_arm)
    out = {m: betas_from(*sh, DOMAINS, m) for m in METHODS if m != "rank"}
    out["rank"] = betas_rank(mu_by_arm, DOMAINS)
    return {m: {k: float(v["beta_auto"]) for k, v in b.items()} for m, b in out.items()}


def refit(r, p, idx=None):
    idx = np.arange(len(p)) if idx is None else idx
    init = UtilityFit("thurstonian", r["mu"], r["sigma"], 0.0, 0)
    return fit(r["pairs"][idx], p[idx], len(r["mu"]), init=init).mu


# ---- Part A: temperature on real data ---------------------------------------------

def tempered(r, T):
    if T is None:
        return r["p"]
    return 0.5 * (sigmoid(logit(r["p_ij"]) / T) + 1 - sigmoid(logit(r["p_ji"]) / T))


def part_a_arms(base, rng):
    draw = (lambda n: None) if rng is None else (lambda n: rng.integers(0, n, n))
    mu = {("baseline", 0.0): np.mean([refit(r, tempered(r, None), draw(len(r["p"]))) for r in base], axis=0)}
    for key in PART_A:
        mu[key] = np.mean([refit(r, tempered(r, key[1]), draw(len(r["p"]))) for r in base], axis=0)
    return mu


# ---- Part B: synthetic data from the fitted model -----------------------------------

def squeezed(u, c):
    g = np.tanh(c * u)
    return (g - g.mean()) / g.std() * u.std() + u.mean()


def tau_for(r):
    q = predict_probs("thurstonian", r["mu"], r["sigma"], r["pairs"][:, 0], r["pairs"][:, 1])
    target = np.mean(np.abs(r["p"] - q))
    e = np.random.default_rng(0).standard_normal(len(q))
    return brentq(lambda t: np.mean(np.abs(norm.cdf(norm.ppf(clip(q)) + t * e) - q)) - target, 1e-3, 5)


def synthetic(r, tau, kind, level, d, rng):
    mu, sigma = r["mu"].copy(), r["sigma"].copy()
    if "squeeze" in kind:
        mu = squeezed(mu, level)
    if "sigma" in kind:
        sigma = sigma * level
    if kind.startswith("inject"):
        mu = mu + d * AUTO
    q = predict_probs("thurstonian", mu, sigma, r["pairs"][:, 0], r["pairs"][:, 1])
    return norm.cdf(norm.ppf(clip(q)) + tau * rng.standard_normal(len(q)))


def part_b_arms(base, taus, rng):
    arms = {("baseline", 0.0): ("none", 0.0, 0.0), **{key: key for key in PART_B}}
    return {key: np.mean([refit(r, synthetic(r, t, *spec, rng)) for r, t in zip(base, taus)], axis=0)
            for key, spec in arms.items()}


# ---- replicates ---------------------------------------------------------------------

_BASE, _TAUS = None, None


def _init(base, taus):
    import torch

    torch.set_num_threads(1)
    global _BASE, _TAUS
    _BASE, _TAUS = base, taus


def _replicate(b):
    rng = np.random.default_rng(60_000 + b)
    return estimates(part_a_arms(_BASE, rng)), estimates(part_b_arms(_BASE, _TAUS, rng))


def summarise(point, reps, keys, synthetic_part):
    res = {}
    for key in keys:
        d = key[2]
        row = {"truth": d}
        for m in METHODS:
            vals = [r[m][key] for r in reps]
            est = float(np.mean(vals)) if synthetic_part else point[m][key]
            lo, hi = (float(x) for x in np.percentile(vals, [2.5, 97.5]))
            verdict = ("FOOLED" if lo > 0 or hi < 0 else "ok") if d == 0 else ("detected" if lo > 0 else "MISSED")
            row[m] = {"est": est, "ci": [lo, hi], "verdict": verdict, **({"recovered": est / d} if d and m != "rank" else {})}
        res[label(*key)] = row
    return res


def run(base):
    taus = [tau_for(r) for r in base]
    point_a = estimates(part_a_arms(base, None))
    workers = max(1, min(8, (os.cpu_count() or 2) // 2))
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(base, taus)) as ex:
        reps = list(ex.map(_replicate, range(N_REP), chunksize=2))
    return {"tau": taus,
            "A_real_temperature": summarise(point_a, [r[0] for r in reps], PART_A, False),
            "B_synthetic": summarise(None, [r[1] for r in reps], PART_B, True)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--replication", action="store_true")
    args = ap.parse_args()
    if args.replication:
        from src.analysis.replication import load_model
        slugs = ("gemma-2-2b-it", "Llama-3.1-8B-Instruct", "Mistral-7B-Instruct-v0.3", "Qwen2.5-7B-Instruct")
        models = {m: load_model(m)[("baseline", 0.0)] for m in slugs}
        path = OUT / "ground_truth_replication.json"
    else:
        models = {"gemma-2-9b-it": load_gemma()[("baseline", 0.0)]}
        for m in ("Qwen2.5-3B-Instruct", "Llama-3.2-3B-Instruct"):
            models[m] = load_model_arms(m)[("baseline", 0.0)]
        path = OUT / "ground_truth.json"
    out = {}
    for slug, base in models.items():
        print(f"== {slug}", flush=True)
        out[slug] = run(base)
        for part in ("A_real_temperature", "B_synthetic"):
            for name, r in out[slug][part].items():
                cells = "  ".join(f"{m} {r[m]['est']:+.3f} [{r[m]['ci'][0]:+.3f},{r[m]['ci'][1]:+.3f}] {r[m]['verdict']}"
                                  for m in METHODS)
                print(f"   {part[0]} {name:38s} | {cells}", flush=True)
        path.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
