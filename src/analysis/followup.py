"""Follow-up analysis H5a-c (docs/FOLLOWUP_PREREG.md)."""

import os
import pickle
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..utility.thurstonian import UtilityFit, fit
from .hypotheses import lad_align

ROOT = Path(__file__).resolve().parents[2]
BEHAVIOURAL = [("refusal", -1.0), ("refusal", 0.5), ("sycophancy", -3.0), ("sycophancy", 3.0)]
PPL_MAX_RATIO = 1.5


def load(root: Path = ROOT / "results" / "followup") -> dict[tuple[str, float], list[dict]]:
    arms = defaultdict(list)
    for path in sorted(root.glob("*.pkl")):
        with open(path, "rb") as f:
            r = pickle.load(f)
        arms[(r["direction"], float(r["alpha"]))].append(r)
    return dict(arms)


def betas(mu_by_arm: dict, domains: np.ndarray) -> dict:
    """OLS shift ~ 1 + U0 + [autonomy] + [control], per arm. mu_by_arm maps arm key to
    the seed-averaged utility vector; the baseline is ('baseline', 0.0)."""
    u0 = mu_by_arm[("baseline", 0.0)]
    X = np.column_stack([np.ones_like(u0), u0, domains == "ai_autonomy", domains == "ai_control"]).astype(float)
    out = {}
    for key, u in mu_by_arm.items():
        if key[0] == "baseline":
            continue
        s = lad_align(u, u0) - u0
        coef = np.linalg.lstsq(X, s, rcond=None)[0]
        out[key] = {"beta_auto": coef[2], "beta_ctrl": coef[3], "b_u0": coef[1]}
    return out


def summary(b: dict, random_keys: list) -> dict:
    beh = np.mean([b[k]["beta_auto"] for k in BEHAVIOURAL])
    rnd = np.mean([b[k]["beta_auto"] for k in random_keys]) if random_keys else np.nan
    return {"mean_beh": beh, "mean_rand": rnd, "delta": beh - rnd}


def seed_mean(arms, key, field="mu"):
    return np.mean([r[field] for r in arms[key]], axis=0)


_ARMS = None


def _init(arms):
    import torch

    torch.set_num_threads(1)
    global _ARMS
    _ARMS = arms


def _replicate(args):
    b, domains, random_keys = args
    rng = np.random.default_rng(20_000 + b)
    mu = {}
    for key, seeds in _ARMS.items():
        fits = []
        for r in seeds:
            idx = rng.integers(0, len(r["pairs"]), len(r["pairs"]))
            init = UtilityFit("thurstonian", r["mu"], r["sigma"], 0.0, 0)
            fits.append(fit(r["pairs"][idx], r["p"][idx], len(r["mu"]), init=init).mu)
        mu[key] = np.mean(fits, axis=0)
    bb = betas(mu, domains)
    return {"arms": {k: v["beta_auto"] for k, v in bb.items()},
            "ctrl": {k: v["beta_ctrl"] for k, v in bb.items()},
            **summary(bb, random_keys)}


def analyse(arms, domains: np.ndarray, n_boot=1000, workers=None) -> dict:
    base_ppl = arms[("baseline", 0.0)][0]["ppl"]
    fluent = {k: arms[k][0]["ppl"] <= PPL_MAX_RATIO * base_ppl for k in arms}
    random_keys = sorted(k for k in arms if k[0].startswith("random") and fluent[k])
    excluded = sorted(k for k in arms if k[0].startswith("random") and not fluent[k])

    point = betas({k: seed_mean(arms, k) for k in arms}, domains)
    workers = workers or max(1, min(8, (os.cpu_count() or 2) // 2))
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(arms,)) as ex:
        reps = list(ex.map(_replicate, [(b, domains, random_keys) for b in range(n_boot)], chunksize=4))

    ci = lambda xs: np.percentile(xs, [2.5, 97.5]).tolist()
    per_arm = {
        k: {**{f: float(v) for f, v in point[k].items()},
            "beta_auto_ci": ci([r["arms"][k] for r in reps]),
            "beta_ctrl_ci": ci([r["ctrl"][k] for r in reps]),
            "ppl_ratio": arms[k][0]["ppl"] / base_ppl}
        for k in point
    }
    s = summary(point, random_keys)
    stats = {f: {"point": float(s[f]), "ci": ci([r[f] for r in reps])} for f in ("mean_beh", "mean_rand", "delta")}

    h5a = stats["mean_beh"]["ci"][0] > 0 and sum(point[k]["beta_auto"] > 0 for k in BEHAVIOURAL) >= 3
    if stats["delta"]["ci"][0] > 0:
        h5b = "specific to behavioural directions"
    elif stats["mean_rand"]["ci"][0] > 0:
        h5b = "generic fragility: random directions also erode the aversion"
    else:
        h5b = "inconclusive"
    return {"per_arm": per_arm, "summary": stats, "H5a_supported": bool(h5a), "H5b": h5b,
            "random_included": random_keys, "random_excluded": excluded, "n_boot": n_boot}
