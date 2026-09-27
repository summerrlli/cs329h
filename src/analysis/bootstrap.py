"""Bootstrap confidence intervals (PAP Section 3.7): 1,000 resamples over pairs.

Each replicate resamples, independently for every arm and seed, the queried pairs
(with replacement) and refits the Thurstonian model, then recomputes the seed-averaged
utilities and every H1/H3/H4 statistic from those refits. Held-out accuracy needs no
refit: its interval resamples held-out pairs. Cycle rate is reported as a seed range.

The adaptive (D-optimal) pair selection is treated as fixed, which is the usual
approximation for bootstrap over an actively chosen design.

Noise floor for H1: each replicate also refits the baseline once per steered level,
independently, and computes the PC1 variance fraction of those pure-noise "shifts".
A steering effect is low-rank only if its fraction clears this floor.
"""

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ..utility.thurstonian import UtilityFit, fit
from .hypotheses import h1_low_rank, h3_dose_response, h4_domain_specificity, utilities

_ARMS = None
_DOMAINS = None


def _init(arms, domains):
    import torch

    torch.set_num_threads(1)
    global _ARMS, _DOMAINS
    _ARMS, _DOMAINS = arms, domains


def _replicate(args):
    b, directions = args
    rng = np.random.default_rng(10_000 + b)

    def refit(seeds):
        out = []
        for r in seeds:
            idx = rng.integers(0, len(r["pairs"]), len(r["pairs"]))
            init = UtilityFit("thurstonian", r["mu"], r["sigma"], 0.0, 0)
            f = fit(r["pairs"][idx], r["p"][idx], len(r["mu"]), init=init)
            out.append({"mu": f.mu, "sigma": f.sigma})
        return out

    boot = {key: refit(seeds) for key, seeds in _ARMS.items()}
    out = {}
    for d in directions:
        alphas, U = utilities(boot, d)
        h1 = h1_low_rank(alphas, U)
        out[d] = {
            "frac_var_pc1": h1["frac_var_pc1"],
            "abs_rho": h3_dose_response(alphas, U, h1["pc1"])["abs_rho"],
            "h4_diff": h4_domain_specificity(alphas, U, _DOMAINS, n_perm=1)["diff"],
            "U": U,
            "noise_floor_pc1": _noise_floor(boot, d, refit),
            "mean_sigma": [
                float(np.mean([s["sigma"].mean() for s in boot[(None, 0.0) if a == 0 else (d, a)]]))
                for a in alphas
            ],
        }
    return out


def _noise_floor(boot, direction, refit):
    """PC1 variance fraction when every 'steered' arm is just another baseline refit."""
    n_levels = sum(1 for d, _ in boot if d == direction)
    fake = {(None, 0.0): boot[(None, 0.0)]}
    for k in range(n_levels):
        fake[("noise", float(k + 1))] = refit(_ARMS[(None, 0.0)])
    alphas, U = utilities(fake, "noise")
    return h1_low_rank(alphas, U)["frac_var_pc1"]


def bootstrap(arms, directions, domains, n_boot=1000, workers=None) -> dict:
    """Per direction: arrays of replicate statistics, plus 95% percentile intervals."""
    workers = workers or max(1, min(8, (os.cpu_count() or 2) // 2))
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(arms, domains)) as ex:
        reps = list(ex.map(_replicate, [(b, directions) for b in range(n_boot)], chunksize=4))
    result = {}
    for d in directions:
        stats = {k: np.array([r[d][k] for r in reps]) for k in reps[0][d]}
        result[d] = {
            "replicates": stats,
            "ci": {k: np.percentile(v, [2.5, 97.5], axis=0) for k, v in stats.items()},
        }
    return result


def heldout_accuracy_ci(r, n_boot=1000, seed=0):
    """Percentile CI for held-out accuracy by resampling held-out pairs (no refit)."""
    from ..utility.coherence import heldout_accuracy

    f = UtilityFit("thurstonian", r["mu"], r["sigma"], 0.0, 0)
    rng = np.random.default_rng(seed)
    n = len(r["heldout_pairs"])
    accs = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        accs.append(heldout_accuracy(f, r["heldout_pairs"][i], r["heldout_p"][i]))
    return np.percentile(accs, [2.5, 97.5])
