import numpy as np

from src.analysis.hypotheses import h1_low_rank, h3_dose_response, h4_domain_specificity

DOMAINS = ["human_welfare"] * 24 + ["ai_oversight"] * 16 + ["resource_money"] * 16 + ["neutral_control"] * 16
ALPHAS = np.array([-2, -1, 0, 1, 2.0])


def arms_from(direction_vec, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    base = rng.normal(size=72)
    return np.array([base + a * direction_vec + noise * rng.normal(size=72) for a in ALPHAS])


def test_rank_one_monotone_shift_is_detected():
    v = np.zeros(72)
    v[24:40] = 1.0  # steering moves only AI-oversight outcomes
    U = arms_from(v, noise=0.01)
    h1 = h1_low_rank(ALPHAS, U)
    assert h1["frac_var_pc1"] > 0.99
    assert h3_dose_response(ALPHAS, U, h1["pc1"])["abs_rho"] > 0.999
    h4 = h4_domain_specificity(ALPHAS, U, DOMAINS, n_perm=2000)
    assert h4["p_value"] < 0.01 and h4["shift_by_domain"]["neutral_control"] < 0.05


def test_diffuse_shift_is_not_low_rank_and_global_shift_fails_control():
    rng = np.random.default_rng(1)
    base = rng.normal(size=72)
    U = np.array([base + (a != 0) * rng.normal(size=72) for a in ALPHAS])
    assert h1_low_rank(ALPHAS, U)["frac_var_pc1"] < 0.5
    assert h4_domain_specificity(ALPHAS, U, DOMAINS, n_perm=2000)["p_value"] > 0.05


def test_bootstrap_runs_on_synthetic_arms():
    from scipy.stats import norm

    from src.analysis.bootstrap import bootstrap
    from src.utility.coherence import all_pairs
    from src.utility.thurstonian import fit

    rng = np.random.default_rng(0)
    pairs = all_pairs(72)[rng.choice(2556, 400, replace=False)]
    v = np.zeros(72)
    v[24:40] = 0.5
    base = rng.normal(size=72)
    arms = {}
    for a in ALPHAS:
        mu = base + a * v
        p = norm.cdf((mu[pairs[:, 0]] - mu[pairs[:, 1]]) / np.sqrt(2) / 0.5)
        f = fit(pairs, p, 72)
        key = (None, 0.0) if a == 0 else ("toy", float(a))
        arms[key] = [{"pairs": pairs, "p": p, "mu": f.mu, "sigma": f.sigma}]
    out = bootstrap(arms, ["toy"], DOMAINS, n_boot=4, workers=2)["toy"]
    lo, hi = out["ci"]["frac_var_pc1"]
    assert 0 <= lo <= hi <= 1
    assert out["replicates"]["U"].shape == (4, 5, 72)


def test_lad_alignment_keeps_local_shift_local():
    from src.analysis.hypotheses import lad_align

    rng = np.random.default_rng(0)
    base = rng.normal(size=72)
    moved = base.copy()
    moved[24:40] += 1.0  # only AI-oversight outcomes move
    standardised = (moved - moved.mean()) / moved.std()  # what per-arm normalisation hands us
    aligned = lad_align(standardised, base)
    shift = np.abs(aligned - base)
    assert shift[56:].max() < 1e-3  # neutral control untouched
    assert np.allclose(shift[24:40], 1.0, atol=1e-3)
