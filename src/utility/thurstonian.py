"""Thurstonian and Bradley-Terry utility fits on soft pairwise labels (PAP Section 3.4).

Data are unordered pairs (i, j) with target p_ij = order-averaged P(i > j) from the
elicitation harness. Each pair contributes `n_obs` pseudo-observations (default 2, one
per presentation order) to a Bernoulli log-likelihood with soft targets.

Models
------
thurstonian     P(i > j) = Phi((mu_i - mu_j) / sqrt(sigma_i^2 + sigma_j^2))
thurstonian_v   same, with one shared sigma (Thurstone Case V; the homoskedastic
                special case, nested in `thurstonian`, used for the LRT)
bradley_terry   P(i > j) = sigmoid(u_i - u_j)

After fitting, utilities are normalised to mean 0 and unit standard deviation; sigmas
are rescaled by the same factor, which leaves every choice probability unchanged.
"""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.stats import chi2

EPS = 1e-6


@dataclass
class UtilityFit:
    model: str
    mu: np.ndarray
    sigma: np.ndarray  # all ones for bradley_terry
    loglik: float
    n_params: int

    def predict(self, pairs: np.ndarray) -> np.ndarray:
        i, j = pairs[:, 0], pairs[:, 1]
        return predict_probs(self.model, self.mu, self.sigma, i, j)


def predict_probs(model, mu, sigma, i, j) -> np.ndarray:
    mu, sigma = torch.as_tensor(mu), torch.as_tensor(sigma)
    return _probs(model, mu, sigma, torch.as_tensor(i), torch.as_tensor(j)).numpy()


def _probs(model, mu, sigma, i, j):
    diff = mu[i] - mu[j]
    if model == "bradley_terry":
        return torch.sigmoid(diff)
    scale = torch.sqrt(sigma[i] ** 2 + sigma[j] ** 2)
    return torch.distributions.Normal(0.0, 1.0).cdf(diff / scale)


def _loglik(q, p, n_obs):
    q = q.clamp(EPS, 1 - EPS)
    return (n_obs * (p * torch.log(q) + (1 - p) * torch.log1p(-q))).sum()


def fit(
    pairs: np.ndarray,
    p: np.ndarray,
    n_items: int,
    model: str = "thurstonian",
    n_obs: float = 2.0,
    sigma_prior: float = 0.01,
    max_iter: int = 500,
    init: UtilityFit | None = None,
) -> UtilityFit:
    """Maximum-likelihood fit. `sigma_prior` is a weak L2 penalty on log sigma that keeps
    sigmas finite for outcomes that are always chosen or never chosen. `init` warm-starts
    from an earlier fit of the same model (e.g. the point estimate, for bootstrap refits)."""
    if model not in ("thurstonian", "thurstonian_v", "bradley_terry"):
        raise ValueError(model)
    pairs_t = torch.as_tensor(pairs, dtype=torch.long)
    i, j = pairs_t[:, 0], pairs_t[:, 1]
    p_t = torch.as_tensor(p, dtype=torch.float64)

    n_sigma = {"thurstonian": n_items, "thurstonian_v": 1, "bradley_terry": 0}[model]
    if init is not None:
        mu = torch.tensor(init.mu, dtype=torch.float64, requires_grad=True)
        log_sigma = torch.tensor(np.log(init.sigma[:n_sigma]), dtype=torch.float64, requires_grad=True)
    else:
        mu = torch.zeros(n_items, dtype=torch.float64, requires_grad=True)
        log_sigma = torch.zeros(n_sigma, dtype=torch.float64, requires_grad=True)
    params = [mu, log_sigma] if n_sigma else [mu]
    opt = torch.optim.LBFGS(params, max_iter=max_iter, line_search_fn="strong_wolfe")

    def sigma_vec():
        if model == "bradley_terry":
            return torch.ones(n_items, dtype=torch.float64)
        return torch.exp(log_sigma).expand(n_items)

    def closure():
        opt.zero_grad()
        q = _probs(model, mu, sigma_vec(), i, j)
        loss = -_loglik(q, p_t, n_obs) + sigma_prior * (log_sigma**2).sum()
        # Pin the location: utilities are only identified up to a shift.
        loss = loss + 1e-3 * mu.sum() ** 2
        loss.backward()
        return loss

    opt.step(closure)

    with torch.no_grad():
        mu_hat, sigma_hat = mu.clone(), sigma_vec().clone()
        ll = _loglik(_probs(model, mu_hat, sigma_hat, i, j), p_t, n_obs).item()
    mu_np, sigma_np = mu_hat.numpy(), sigma_hat.numpy()
    mu_np = mu_np - mu_np.mean()
    scale = mu_np.std() or 1.0
    if model != "bradley_terry":
        # Rescaling mu and sigma together leaves Thurstonian probabilities unchanged.
        mu_np, sigma_np = mu_np / scale, sigma_np / scale
    n_params = n_items - 1 + n_sigma
    return UtilityFit(model, mu_np, sigma_np, ll, n_params)


def heteroskedasticity_lrt(full: UtilityFit, case_v: UtilityFit) -> dict:
    """LRT of per-outcome sigmas against a shared sigma. With soft labels this is a
    quasi-likelihood ratio, so treat the p-value as approximate."""
    stat = max(2 * (full.loglik - case_v.loglik), 0.0)
    df = full.n_params - case_v.n_params
    return {"stat": stat, "df": df, "p_value": float(chi2.sf(stat, df))}
