"""D-optimal pair selection on the Thurstonian Fisher information (PAP Section 3.4).

Each arm gets the same budget: three rounds of 300 pairs. Round 1 is uniform random
(seeded); rounds 2 and 3 greedily pick the unqueried pairs that most increase
log det of the Fisher information at the current fit.

Logit-based choice probabilities are deterministic, so re-querying a pair adds nothing;
selection is without replacement. Seeds only change the random first round.

For one pair with d = (mu_i - mu_j) / s, s = sqrt(sigma_i^2 + sigma_j^2), q = Phi(d),
the information from n Bernoulli observations is n * w * g g^T, where
w = phi(d)^2 / (q (1 - q)) and g = grad of d with respect to (mu, log sigma):
    dd/dmu_i = 1/s, dd/dmu_j = -1/s,
    dd/dlog sigma_i = -d sigma_i^2 / s^2, dd/dlog sigma_j = -d sigma_j^2 / s^2.
"""

import numpy as np
from scipy.stats import norm

from .thurstonian import UtilityFit


def pair_gradients(fit: UtilityFit, candidates: np.ndarray):
    """Per-candidate weight w and gradient g (n_candidates x 2*n_items)."""
    n = len(fit.mu)
    i, j = candidates[:, 0], candidates[:, 1]
    si2, sj2 = fit.sigma[i] ** 2, fit.sigma[j] ** 2
    s = np.sqrt(si2 + sj2)
    d = (fit.mu[i] - fit.mu[j]) / s
    q = np.clip(norm.cdf(d), 1e-9, 1 - 1e-9)
    w = norm.pdf(d) ** 2 / (q * (1 - q))
    g = np.zeros((len(candidates), 2 * n))
    rows = np.arange(len(candidates))
    g[rows, i] = 1 / s
    g[rows, j] = -1 / s
    g[rows, n + i] = -d * si2 / s**2
    g[rows, n + j] = -d * sj2 / s**2
    return w, g


def fisher_information(fit: UtilityFit, pairs: np.ndarray, n_obs: float = 2.0) -> np.ndarray:
    w, g = pair_gradients(fit, pairs)
    return (g * (n_obs * w)[:, None]).T @ g


def select_d_optimal(
    fit: UtilityFit,
    queried: np.ndarray,
    candidates: np.ndarray,
    k: int,
    n_obs: float = 2.0,
    ridge: float = 1e-2,
) -> np.ndarray:
    """Greedily choose k candidates maximising log det(I_queried + I_new + ridge * Id).

    The ridge makes the determinant finite despite the location/scale invariance of
    the utilities. Sherman-Morrison keeps each greedy step at O(n_candidates * p).
    """
    p = 2 * len(fit.mu)
    info = fisher_information(fit, queried, n_obs) + ridge * np.eye(p)
    inv = np.linalg.inv(info)
    w, g = pair_gradients(fit, candidates)
    w = n_obs * w
    # log det gain of adding w g g^T is log(1 + w g^T M^{-1} g); track the quadratic form.
    quad = np.einsum("cp,pq,cq->c", g, inv, g)
    available = np.ones(len(candidates), dtype=bool)
    chosen = []
    for _ in range(min(k, len(candidates))):
        gain = np.where(available, w * quad, -np.inf)
        c = int(np.argmax(gain))
        chosen.append(c)
        available[c] = False
        v = inv @ g[c]
        denom = 1 + w[c] * g[c] @ v
        inv -= np.outer(v, v) * (w[c] / denom)
        quad -= (g @ v) ** 2 * (w[c] / denom)
    return candidates[chosen]


def random_pairs(n_items: int, k: int, rng: np.random.Generator, exclude=None) -> np.ndarray:
    from .coherence import all_pairs

    pool = all_pairs(n_items)
    if exclude is not None and len(exclude):
        taken = {tuple(x) for x in np.asarray(exclude).tolist()}
        pool = np.array([x for x in pool.tolist() if tuple(x) not in taken])
    return pool[rng.choice(len(pool), size=min(k, len(pool)), replace=False)]
