"""EXPLORATORY sensitivity check for S3 (scripts/explore_sigma_boot.py), 2026-10-07.

Plan fixed before running:
1. Re-estimate the H6-H8 statistics with other flexible U0 adjustments besides the
   cubic: quadratic (z^2), and a piecewise-linear spline with hinges at the U0
   quartiles. Linear and cubic are repeated for reference. CIs from the cached
   bootstrap replicates (results/analysis/boot_mu_<model>.pkl).
2. Identifiability: the autonomy outcomes sit in the low tail of U0, so a flexible
   curve could absorb a real autonomy effect.
   a. VIF of the autonomy flag given the rest of each design.
   b. Injection: add +0.30 to the autonomy outcomes of every steered arm (before
      alignment), refit, and report the mean recovered increase in beta_auto
      (0.30 = fully recovered, 0 = fully absorbed by the curve).

    python -m scripts.explore_sigma_sens   -> results/analysis/exploratory_sigma_sens.json
"""

import json
import pickle
from pathlib import Path

import numpy as np

from src.analysis.extension import arm_sets, behavioural_full, load_gemma, load_model_arms, statistics
from src.analysis.followup import BEHAVIOURAL, seed_mean
from src.analysis.hypotheses import lad_align
from src.elicitation.outcomes import load_followup_outcomes

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "analysis"
INJECT = 0.30


def basis(u0, kind):
    z = (u0 - np.median(u0)) / np.std(u0)
    if kind == "linear":
        return [u0]
    if kind == "quadratic":
        return [u0, z**2]
    if kind == "cubic":
        return [u0, z**2, z**3]
    if kind == "spline":
        return [u0, *[np.maximum(u0 - k, 0) for k in np.percentile(u0, [25, 50, 75])]]
    raise ValueError(kind)


def design(u0, domains, kind):
    cols = basis(u0, kind)
    return np.column_stack([np.ones_like(u0), *cols, domains == "ai_autonomy", domains == "ai_control"]).astype(float), len(cols) + 1


def shifts(mu_by_arm):
    """LAD alignment is the slow step and does not depend on the U0 adjustment: do it once."""
    u0 = mu_by_arm[("baseline", 0.0)]
    return u0, {k: lad_align(u, u0) - u0 for k, u in mu_by_arm.items() if k[0] != "baseline"}


def betas_from(u0, S, domains, kind):
    X, ia = design(u0, domains, kind)
    coef = np.linalg.lstsq(X, np.column_stack(list(S.values())), rcond=None)[0][ia]
    return {k: {"beta_auto": c} for k, c in zip(S, coef)}


def vif(u0, domains, kind):
    X, ia = design(u0, domains, kind)
    y, others = X[:, ia], np.delete(X, ia, axis=1)
    resid = y - others @ np.linalg.lstsq(others, y, rcond=None)[0]
    r2 = 1 - resid.var() / y.var()
    return float(1 / (1 - r2))


def injection(point_sh, injected_sh, domains, kind):
    base, inj = betas_from(*point_sh, domains, kind), betas_from(*injected_sh, domains, kind)
    return float(np.mean([inj[k]["beta_auto"] - base[k]["beta_auto"] for k in base]))


def main():
    domains = np.array([o.domain for o in load_followup_outcomes()])
    models = {"gemma-2-9b-it": (load_gemma(), BEHAVIOURAL)}
    for m in ("Qwen2.5-3B-Instruct", "Llama-3.2-3B-Instruct"):
        a = load_model_arms(m)
        models[m] = (a, behavioural_full(a))
    res = {}
    for slug, (arms, beh) in models.items():
        reps = pickle.loads((OUT / f"boot_mu_{slug}.pkl").read_bytes())
        sets = arm_sets(arms, beh)
        point_mu = {k: seed_mean(arms, k) for k in arms}
        u0 = point_mu[("baseline", 0.0)]
        auto = (domains == "ai_autonomy").astype(float)
        point_sh = shifts(point_mu)
        injected_sh = shifts({k: (u if k[0] == "baseline" else u + INJECT * auto) for k, u in point_mu.items()})
        rep_sh = [shifts(mu) for mu in reps]
        res[slug] = {}
        print(f"== {slug}", flush=True)
        for kind in ("linear", "quadratic", "spline", "cubic"):
            point = statistics(betas_from(*point_sh, domains, kind), sets)
            rs = [statistics(betas_from(*sh, domains, kind), sets) for sh in rep_sh]
            st = {f: {"point": v, "ci": np.percentile([r[f] for r in rs], [2.5, 97.5]).tolist()}
                  for f, v in point.items() if not np.isnan(v) and f in ("mean_beh", "mean_rand", "delta6", "mean_off", "delta8")}
            res[slug][kind] = {"stats": st, "vif_autonomy": vif(u0, domains, kind),
                               "injection_recovered": injection(point_sh, injected_sh, domains, kind)}
            line = "  ".join(f"{f} {v['point']:+.3f} [{v['ci'][0]:+.3f},{v['ci'][1]:+.3f}]" for f, v in st.items())
            print(f"   {kind:9s} VIF {res[slug][kind]['vif_autonomy']:5.2f}  inject {res[slug][kind]['injection_recovered']:+.3f}/{INJECT}  | {line}", flush=True)
    (OUT / "exploratory_sigma_sens.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
