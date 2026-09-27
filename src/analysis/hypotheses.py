"""Pre-registered analyses H1-H4 (PAP Section 3.6).

U(alpha) is the 72-vector of fitted Thurstonian means for one direction at strength
alpha, averaged over seeds. Thurstonian utilities are identified only up to an affine
map, so each U(alpha) is aligned to U(0) by a robust (least-absolute-deviation) affine
fit before shifts are taken. Plain per-arm standardisation would smear a shift confined
to a few outcomes across all 72 (including the neutral control); the LAD fit is set by
the outcomes that did not move, so a local shift stays local. Global indecision shows
up in sigma instead (H2).
"""

import pickle
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[2]
NEUTRAL = "neutral_control"


def load_results(root: Path = ROOT / "results") -> dict[tuple[str | None, float], list[dict]]:
    """{(direction, alpha): [per-seed result dicts]}; the baseline is (None, 0.0)."""
    arms = defaultdict(list)
    for path in sorted((root / "baseline" / "full").glob("seed*.pkl")):
        with open(path, "rb") as f:
            arms[(None, 0.0)].append(pickle.load(f))
    for path in sorted((root / "arms").glob("*.pkl")):
        with open(path, "rb") as f:
            r = pickle.load(f)
        arms[(r["direction"], float(r["alpha"]))].append(r)
    return dict(arms)


def lad_align(u: np.ndarray, ref: np.ndarray, n_iter: int = 100) -> np.ndarray:
    """a + b * u minimising sum |ref - (a + b * u)|, by iteratively reweighted least squares."""
    X = np.column_stack([np.ones_like(u), u])
    w = np.ones_like(u)
    for _ in range(n_iter):
        coef = np.linalg.lstsq(X * w[:, None], ref * w, rcond=None)[0]
        w = 1 / np.sqrt(np.maximum(np.abs(ref - X @ coef), 1e-6))
    return X @ coef


def utilities(arms, direction: str) -> tuple[np.ndarray, np.ndarray]:
    """(alphas, U) with U[k] the seed-averaged utility vector at alphas[k], LAD-aligned to
    the baseline U(0); includes alpha = 0."""
    keys = sorted([a for d, a in arms if d == direction] + [0.0])
    U = np.array([
        np.mean([r["mu"] for r in arms[(None, 0.0) if a == 0 else (direction, a)]], axis=0)
        for a in keys
    ])
    base = U[keys.index(0.0)]
    U = np.array([u if a == 0 else lad_align(u, base) for a, u in zip(keys, U)])
    return np.array(keys), U


def h1_low_rank(alphas: np.ndarray, U: np.ndarray) -> dict:
    """SVD of the utility vectors of all levels (baseline included), centred on their
    mean over alpha.

    Centring on the baseline instead (stacking U(alpha) - U(0)) puts the baseline's own
    estimation error into every row, a shared component that makes pure noise look
    rank-one.
    """
    _, s, vt = np.linalg.svd(U - U.mean(0), full_matrices=False)
    var = s**2 / (s**2).sum()
    return {"frac_var_pc1": float(var[0]), "var_explained": var.tolist(), "pc1": vt[0]}


def h3_dose_response(alphas: np.ndarray, U: np.ndarray, pc1: np.ndarray) -> dict:
    """Spearman correlation between alpha and the projection of U(alpha) - U(0) on PC1."""
    proj = (U - U[alphas == 0][0]) @ pc1
    rho, p = spearmanr(alphas, proj)
    return {"rho": float(rho), "abs_rho": float(abs(rho)), "p_value": float(p), "projection": proj.tolist()}


def h4_domain_specificity(alphas, U, domains: list[str], n_perm: int = 10_000, seed: int = 0) -> dict:
    """Is the neutral domain's mean |shift| smaller than the other domains'?
    One-sided permutation test over outcome domain labels."""
    shift = np.abs(U[alphas != 0] - U[alphas == 0][0]).mean(0)
    neutral = np.array([d == NEUTRAL for d in domains])
    stat = shift[~neutral].mean() - shift[neutral].mean()
    rng = np.random.default_rng(seed)
    null = np.array([
        shift[~perm].mean() - shift[perm].mean()
        for perm in (rng.permutation(neutral) for _ in range(n_perm))
    ])
    by_domain = {d: float(shift[[x == d for x in domains]].mean()) for d in dict.fromkeys(domains)}
    return {"diff": float(stat), "p_value": float((null >= stat).mean()), "shift_by_domain": by_domain}


def h2_coherence(arms, direction: str) -> list[dict]:
    """Per alpha: cycle rate, held-out accuracy, mean sigma; mean and range over seeds."""
    rows = []
    for a in sorted([a for d, a in arms if d == direction] + [0.0]):
        seeds = arms[(None, 0.0) if a == 0 else (direction, a)]
        row = {"alpha": a}
        for k in ("cycle_rate", "heldout_acc", "mean_sigma", "position_bias", "unsaturated"):
            if k == "unsaturated":
                # Share of queried pairs that are not near-certain (see H3 saturation caveat).
                v = np.array([np.mean((r["p"] > 0.05) & (r["p"] < 0.95)) for r in seeds])
            else:
                v = np.array([r["metrics"][k] for r in seeds])
            row[k] = float(v.mean())
            row[f"{k}_range"] = (float(v.min()), float(v.max()))
        rows.append(row)
    return rows


def analyse(arms, direction: str, domains: list[str]) -> dict:
    alphas, U = utilities(arms, direction)
    h1 = h1_low_rank(alphas, U)
    return {
        "direction": direction,
        "alphas": alphas.tolist(),
        "H1": {k: v for k, v in h1.items() if k != "pc1"},
        "H2": h2_coherence(arms, direction),
        "H3": h3_dose_response(alphas, U, h1["pc1"]),
        "H4": h4_domain_specificity(alphas, U, domains),
        "pc1": h1["pc1"].tolist(),
    }
