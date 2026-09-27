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
