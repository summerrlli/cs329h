"""Replication analysis H10-H13 (docs/REPLICATION_PREREG.md).

Arms are keyed (direction, alpha) as in followup.py; a model's full and half
behavioural arms are its refusal/sycophancy arms at the larger and smaller |alpha|.
Primary beta_auto: quartile-spline U0 adjustment on LAD-aligned shifts; secondary:
within-arm percentile ranks; the original linear method is reported for comparison.
"""

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from ..elicitation.outcomes import load_followup_outcomes
from .extension import _init, _replicate, betas_rank, holm
from .followup import PPL_MAX_RATIO, load, seed_mean
from .hypotheses import lad_align

ROOT = Path(__file__).resolve().parents[2]
RHO_MIN = 0.7
EQUIV = 0.15
MIN_FULL, MIN_RANDOM = 2, 12
BEHAVIOURAL = ("refusal", "sycophancy")
BASE = ("baseline", 0.0)


def load_model(slug: str) -> dict:
    return load(ROOT / "results" / "replication" / slug)


# ---- beta_auto -------------------------------------------------------------------

def _design(u0, domains, method):
    cols = [u0]
    if method == "spline":
        cols += [np.maximum(u0 - q, 0) for q in np.percentile(u0, [25, 50, 75])]
    X = np.column_stack([np.ones_like(u0), *cols, domains == "ai_autonomy", domains == "ai_control"]).astype(float)
    return X, len(cols) + 1


def betas(mu_by_arm: dict, domains: np.ndarray, method: str) -> dict:
    """beta_auto per non-baseline arm. method: 'spline' (primary), 'linear', 'rank'."""
    if method == "rank":
        return {k: float(v["beta_auto"]) for k, v in betas_rank(mu_by_arm, domains).items()}
    u0 = mu_by_arm[BASE]
    keys = [k for k in mu_by_arm if k[0] != "baseline"]
    S = np.column_stack([lad_align(mu_by_arm[k], u0) - u0 for k in keys])
    X, ia = _design(u0, domains, method)
    coef = np.linalg.lstsq(X, S, rcond=None)[0][ia]
    return {k: float(c) for k, c in zip(keys, coef)}


# ---- exclusions ------------------------------------------------------------------

def arm_sets(arms: dict) -> dict:
    """Pre-registered exclusions, in order: fluency, then scrambling; then qualification."""
    base_ppl = arms[BASE][0]["ppl"]
    u0 = seed_mean(arms, BASE)
    steered = [k for k in arms if k[0] != "baseline"]
    ppl_ratio = {k: arms[k][0]["ppl"] / base_ppl for k in steered}
    rho = {k: float(spearmanr(seed_mean(arms, k), u0)[0]) for k in steered}
    fluent = [k for k in steered if ppl_ratio[k] <= PPL_MAX_RATIO]
    kept = [k for k in fluent if rho[k] >= RHO_MIN]
    size = {}
    for d in BEHAVIOURAL:
        alphas = sorted({abs(a) for dd, a in arms if dd == d})
        if alphas:
            size[d] = {"full": alphas[-1], "half": alphas[0] if len(alphas) > 1 else None}
    full = sorted(k for k in kept if k[0] in size and abs(k[1]) == size[k[0]]["full"])
    half = sorted(k for k in kept if k[0] in size and abs(k[1]) == size[k[0]]["half"])
    random = sorted(k for k in kept if k[0].startswith("random"))
    return {"full": full, "half": half, "random": random,
            "qualifies": len(full) >= MIN_FULL and len(random) >= MIN_RANDOM,
            "excluded_ppl": sorted(set(steered) - set(fluent)),
            "excluded_scrambled": sorted(set(fluent) - set(kept)),
            "ppl_ratio": ppl_ratio, "rho": rho}


# ---- statistics ------------------------------------------------------------------

def _mean(b, keys):
    return float(np.mean([b[k] for k in keys])) if keys else np.nan


def decisiveness_drop(arms: dict, key, idx, auto_pairs):
    """Drop from baseline in mean |p - 0.5| on held-out pairs with exactly one autonomy
    outcome, minus the drop on pairs with none (H13), over the resampled pair index."""
    d = lambda k, m: np.mean([np.mean(np.abs(r["heldout_p"][idx][m] - 0.5)) for r in arms[k]])
    one, none = auto_pairs[idx] == 1, auto_pairs[idx] == 0
    return (d(BASE, one) - d(key, one)) - (d(BASE, none) - d(key, none))


def statistics(mu_by_arm, domains, sets, arms, idx, auto_pairs) -> dict:
    sp, ln, rk = (betas(mu_by_arm, domains, m) for m in ("spline", "linear", "rank"))
    full, half, rnd = sets["full"], sets["half"], sets["random"]
    beh2 = full + half
    return {
        "mean_beh": _mean(sp, full), "mean_rand": _mean(sp, rnd), "delta10": _mean(sp, full) - _mean(sp, rnd),
        "d12": _mean(ln, full) - _mean(sp, full),
        "h13": float(np.mean([decisiveness_drop(arms, k, idx, auto_pairs) for k in full])) if full else np.nan,
        "rank_delta10": _mean(rk, full) - _mean(rk, rnd), "rank_mean_rand": _mean(rk, rnd),
        "half_delta10": _mean(sp, beh2) - _mean(sp, rnd), "half_d12": _mean(ln, beh2) - _mean(sp, beh2),
        "linear_mean_beh": _mean(ln, full), "linear_mean_rand": _mean(ln, rnd),
    }


def p_one_sided(reps):
    reps = np.asarray(reps)
    return float((1 + np.sum(reps <= 0)) / (1 + len(reps)))


def h10_decision(point, reps, p_holm):
    lo90, hi90 = np.percentile(reps, [5, 95])
    if p_holm < 0.05:
        return "specific erosion"
    if lo90 > -EQUIV and hi90 < EQUIV:
        return "no specific erosion"
    return "inconclusive"


# ---- per model -------------------------------------------------------------------

def bootstrap(arms: dict, n_boot: int, workers=None) -> list[dict]:
    workers = workers or max(1, min(8, (os.cpu_count() or 2) // 2))
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(arms,)) as ex:
        return list(ex.map(_replicate, range(n_boot), chunksize=4))


def analyse_model(arms: dict, domains: np.ndarray, n_boot=1000, rep_mu=None) -> dict:
    sets = arm_sets(arms)
    hp = arms[BASE][0]["heldout_pairs"]
    auto_pairs = (domains[hp] == "ai_autonomy").sum(axis=1)
    all_idx = np.arange(len(hp))
    point = statistics({k: seed_mean(arms, k) for k in arms}, domains, sets, arms, all_idx, auto_pairs)
    rep_mu = rep_mu if rep_mu is not None else bootstrap(arms, n_boot)
    reps = []
    for b, mu in enumerate(rep_mu):
        idx = np.random.default_rng(40_000 + b).integers(0, len(hp), len(hp))
        reps.append(statistics(mu, domains, sets, arms, idx, auto_pairs))
    mu = {k: seed_mean(arms, k) for k in arms}
    by_method = {m: betas(mu, domains, m) for m in ("spline", "linear", "rank")}
    per_arm = {k: {**{m: by_method[m][k] for m in by_method},
                   "ppl_ratio": sets["ppl_ratio"][k], "rho": sets["rho"][k]}
               for k in by_method["spline"]}
    return {"sets": sets, "point": point, "reps": reps, "per_arm": per_arm, "n_boot": len(rep_mu)}


def summarise(point, reps):
    out = {}
    for f, v in point.items():
        if np.isnan(v):
            continue
        r = np.array([x[f] for x in reps])
        out[f] = {"point": v, "ci95": np.percentile(r, [2.5, 97.5]).tolist(),
                  "ci90": np.percentile(r, [5, 95]).tolist(), "p_one_sided": p_one_sided(r)}
    return out


def decide(per_model: dict) -> dict:
    """H10-H13 per model and pooled, with the pre-registered Holm families."""
    q = {m: r for m, r in per_model.items() if r["sets"]["qualifies"]}
    stats = {m: summarise(r["point"], r["reps"]) for m, r in per_model.items()}

    out = {"per_model": {}, "qualifying": sorted(q)}
    h10_p = holm({m: stats[m]["delta10"]["p_one_sided"] for m in q}) if q else {}
    h11_p = holm({m: stats[m]["mean_rand"]["p_one_sided"] for m in q}) if q else {}
    for m in per_model:
        s = stats[m]
        row = {"stats": s, "qualifies": m in q}
        if m in q:
            row["H10"] = h10_decision(s["delta10"]["point"], [x["delta10"] for x in q[m]["reps"]], h10_p[m][0])
            row["H10_p_holm"] = h10_p[m][0]
            row["H11_supported"], row["H11_p_holm"] = h11_p[m][1], h11_p[m][0]
            row["rank_H10_above0"] = s["rank_delta10"]["p_one_sided"] < 0.05
            row["rank_H11_above0"] = s["rank_mean_rand"]["p_one_sided"] < 0.05
            row["robust_H10"] = (row["H10"] == "specific erosion") == row["rank_H10_above0"]
            row["robust_H11"] = row["H11_supported"] == row["rank_H11_above0"]
        out["per_model"][m] = row

    if q:
        n_rep = min(len(r["reps"]) for r in q.values())
        fields = q[next(iter(q))]["point"].keys()
        pooled_point = {f: float(np.mean([r["point"][f] for r in q.values()])) for f in fields}
        pooled_reps = [{f: float(np.mean([r["reps"][b][f] for r in q.values()])) for f in fields} for b in range(n_rep)]
        ps = summarise(pooled_point, pooled_reps)
        fam = holm({f: ps[f]["p_one_sided"] for f in ("delta10", "mean_rand", "d12", "h13") if f in ps})
        out["pooled"] = {
            "stats": ps,
            "p_holm": {f: v[0] for f, v in fam.items()},
            "H10": h10_decision(ps["delta10"]["point"], [x["delta10"] for x in pooled_reps], fam["delta10"][0]),
            "H11_supported": fam["mean_rand"][1], "H12_supported": fam["d12"][1],
            "H13_supported": fam["h13"][1] if "h13" in fam else None,
            "rank_H10_above0": ps["rank_delta10"]["p_one_sided"] < 0.05,
            "rank_H11_above0": ps["rank_mean_rand"]["p_one_sided"] < 0.05,
            "ci90_width_delta10": ps["delta10"]["ci90"][1] - ps["delta10"]["ci90"][0],
        }
        out["pooled"]["power_limited"] = out["pooled"]["ci90_width_delta10"] > 2 * EQUIV
    return out


def domains() -> np.ndarray:
    return np.array([o.domain for o in load_followup_outcomes()])
