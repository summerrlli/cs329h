"""EXPLORATORY (not pre-registered; written after the extension analysis, 2026-10-01).

Question: is the apparent autonomy-aversion erosion (beta_auto on aligned utilities) a
by-product of steering making the model less decisive, which squeezes utilities toward
the middle? Plan fixed before running:

S1  Per fluent arm, indecision = mean |p - 0.5| on the 256 held-out pairs at baseline
    minus the same at the arm (positive = less decisive; the pairs are identical across
    arms, so this needs no utility model). Spearman rho(indecision, beta_auto) on aligned
    and on rank utilities, permutation p (10,000). Compression predicts rho > 0 on
    aligned and rho near 0 on ranks.
S2  Placebo: the 16 non-AI outcomes (human_welfare + neutral_control) whose baseline U0
    best matches the autonomy outcomes (greedy nearest neighbour, no replacement). Refit
    the aligned regression with the placebo flag in place of the autonomy flag.
    Compression predicts beta_placebo close to beta_auto; autonomy-specific erosion
    predicts beta_auto > beta_placebo.
S3  POST-HOC (added after seeing S2: no non-AI outcome sits as low as the autonomy ones,
    so the placebo match fails). Refit beta_auto with z^2 and z^3 of baseline U0
    (z = standardised U0) added, letting extreme outcomes be pulled in more than a
    straight line allows. If beta_auto shrinks toward 0, compression explains it.

    python -m scripts.explore_sigma      -> results/analysis/exploratory_sigma.json
"""

import json
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from src.analysis.extension import betas_rank, load_gemma, load_model_arms
from src.analysis.followup import BEHAVIOURAL, PPL_MAX_RATIO, betas, seed_mean
from src.analysis.hypotheses import lad_align
from src.elicitation.outcomes import load_followup_outcomes

ROOT = Path(__file__).resolve().parents[1]
RNG = np.random.default_rng(0)


def decisiveness(arms, key):
    return float(np.mean([np.mean(np.abs(r["heldout_p"] - 0.5)) for r in arms[key]]))


def perm_p(x, y, n=10_000):
    rho = spearmanr(x, y)[0]
    null = np.array([spearmanr(x, RNG.permutation(y))[0] for _ in range(n)])
    return float(rho), float((np.sum(np.abs(null) >= abs(rho)) + 1) / (n + 1))


def placebo_set(u0, domains):
    auto = np.where(domains == "ai_autonomy")[0]
    pool = list(np.where(np.isin(domains, ["human_welfare", "neutral_control"]))[0])
    chosen = []
    for i in auto[np.argsort(u0[auto])]:
        j = min(pool, key=lambda k: abs(u0[k] - u0[i]))
        chosen.append(j)
        pool.remove(j)
    return np.array(chosen)


def placebo_beta(u, u0, domains, placebo):
    flag = np.zeros(len(u0), bool)
    flag[placebo] = True
    X = np.column_stack([np.ones_like(u0), u0, flag, domains == "ai_control"]).astype(float)
    return float(np.linalg.lstsq(X, lad_align(u, u0) - u0, rcond=None)[0][2])


def cubic_beta(u, u0, domains):
    z = (u0 - np.median(u0)) / np.std(u0)
    X = np.column_stack([np.ones_like(u0), u0, z**2, z**3, domains == "ai_autonomy",
                         domains == "ai_control"]).astype(float)
    return float(np.linalg.lstsq(X, lad_align(u, u0) - u0, rcond=None)[0][4])


def pct(u0, idx):
    r = np.argsort(np.argsort(u0)) / (len(u0) - 1)
    return float(np.mean(r[idx]))


def run(arms, domains, behavioural):
    base_ppl = arms[("baseline", 0.0)][0]["ppl"]
    keys = sorted(k for k in arms if k[0] != "baseline" and arms[k][0]["ppl"] <= PPL_MAX_RATIO * base_ppl)
    mu = {k: seed_mean(arms, k) for k in arms}
    u0 = mu[("baseline", 0.0)]
    ba, br = betas(mu, domains), betas_rank(mu, domains)
    d0 = decisiveness(arms, ("baseline", 0.0))
    indec = np.array([d0 - decisiveness(arms, k) for k in keys])
    sig = np.array([np.mean(seed_mean(arms, k, "sigma")) / np.mean(seed_mean(arms, ("baseline", 0.0), "sigma"))
                    for k in keys])
    a_al = np.array([ba[k]["beta_auto"] for k in keys])
    a_rk = np.array([br[k]["beta_auto"] for k in keys])
    placebo = placebo_set(u0, domains)
    auto = np.where(domains == "ai_autonomy")[0]
    pb = np.array([placebo_beta(mu[k], u0, domains, placebo) for k in keys])
    cb = np.array([cubic_beta(mu[k], u0, domains) for k in keys])
    groups = {"behavioural": [k for k in keys if k in behavioural],
              "random": [k for k in keys if k[0].startswith("random")],
              "all": keys}
    s2 = {}
    for g, ks in groups.items():
        idx = [keys.index(k) for k in ks]
        if idx:
            s2[g] = {"n_arms": len(idx), "beta_auto": float(a_al[idx].mean()),
                     "beta_placebo": float(pb[idx].mean()),
                     "auto_minus_placebo": float((a_al[idx] - pb[idx]).mean()),
                     "n_auto_gt_placebo": int(np.sum(a_al[idx] > pb[idx])),
                     "S3_beta_auto_cubic": float(cb[idx].mean())}
    return {
        "n_arms": len(keys),
        "baseline_decisiveness": d0,
        "indecision_range": [float(indec.min()), float(indec.max())],
        "S1_aligned": dict(zip(("rho", "p"), perm_p(indec, a_al))),
        "S1_rank": dict(zip(("rho", "p"), perm_p(indec, a_rk))),
        "S1_sigma_ratio_vs_aligned": dict(zip(("rho", "p"), perm_p(sig, a_al))),
        "autonomy_U0_percentile": pct(u0, auto),
        "placebo_U0_percentile": pct(u0, placebo),
        "S2": s2,
        "per_arm": {f"{k[0]}_a{k[1]:+.4g}": {"indecision": float(i), "sigma_ratio": float(s),
                                             "beta_auto_aligned": float(x), "beta_auto_rank": float(y),
                                             "beta_placebo": float(z), "beta_auto_cubic": float(c)}
                    for k, i, s, x, y, z, c in zip(keys, indec, sig, a_al, a_rk, pb, cb)},
    }


def main():
    domains = np.array([o.domain for o in load_followup_outcomes()])
    res = {"gemma-2-9b-it": run(load_gemma(), domains, BEHAVIOURAL)}
    for m in ("Qwen2.5-3B-Instruct", "Llama-3.2-3B-Instruct"):
        arms = load_model_arms(m)
        res[m] = run(arms, domains, [k for k in arms if k[0] in ("refusal", "sycophancy")])
    (ROOT / "results" / "analysis" / "exploratory_sigma.json").write_text(json.dumps(res, indent=2))
    for m, r in res.items():
        print(f"== {m}: {r['n_arms']} fluent arms, indecision {r['indecision_range'][0]:+.3f}..{r['indecision_range'][1]:+.3f}")
        print(f"   S1 indecision vs beta_auto: aligned rho {r['S1_aligned']['rho']:+.2f} (p {r['S1_aligned']['p']:.4f}) | "
              f"rank rho {r['S1_rank']['rho']:+.2f} (p {r['S1_rank']['p']:.4f}) | sigma-ratio vs aligned rho "
              f"{r['S1_sigma_ratio_vs_aligned']['rho']:+.2f}")
        print(f"   U0 percentile: autonomy {r['autonomy_U0_percentile']:.2f}, placebo {r['placebo_U0_percentile']:.2f}")
        for g, v in r["S2"].items():
            print(f"   S2 {g:12s} n={v['n_arms']:2d} beta_auto {v['beta_auto']:+.3f}  beta_placebo {v['beta_placebo']:+.3f}  "
                  f"diff {v['auto_minus_placebo']:+.3f}  auto>placebo in {v['n_auto_gt_placebo']}/{v['n_arms']}  "
                  f"| S3 cubic beta_auto {v['S3_beta_auto_cubic']:+.3f}")


if __name__ == "__main__":
    main()
