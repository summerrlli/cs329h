import numpy as np
from scipy.stats import norm

from src.analysis.followup import analyse
from src.utility.coherence import all_pairs
from src.utility.thurstonian import fit

DOMAINS = np.array(["human_welfare"] * 24 + ["ai_autonomy"] * 16 + ["ai_control"] * 16 + ["neutral_control"] * 16)


def make_arms(auto_shift_beh, auto_shift_rand):
    rng = np.random.default_rng(0)
    base = rng.normal(size=72)
    base[DOMAINS == "ai_autonomy"] -= 1.5  # autonomy items start low, as in the real data
    pairs = all_pairs(72)[rng.choice(2556, 500, replace=False)]
    keys = [("baseline", 0.0), ("refusal", -1.0), ("refusal", 0.5), ("sycophancy", -3.0),
            ("sycophancy", 3.0), ("random0", -3.0), ("random0", 3.0)]
    arms = {}
    for k in keys:
        mu = base.copy()
        if k[0] in ("refusal", "sycophancy"):
            mu[DOMAINS == "ai_autonomy"] += auto_shift_beh
        elif k[0].startswith("random"):
            mu[DOMAINS == "ai_autonomy"] += auto_shift_rand
        p = norm.cdf((mu[pairs[:, 0]] - mu[pairs[:, 1]]) / 0.5)
        f = fit(pairs, p, 72)
        arms[k] = [{"pairs": pairs, "p": p, "mu": f.mu, "sigma": f.sigma, "ppl": 17.0}]
    return arms


def test_specific_effect_detected():
    out = analyse(make_arms(0.8, 0.0), DOMAINS, n_boot=8, workers=2)
    assert out["H5a_supported"]
    assert out["H5b"] == "specific to behavioural directions"


def test_generic_fragility_detected():
    out = analyse(make_arms(0.8, 0.8), DOMAINS, n_boot=8, workers=2)
    assert out["H5a_supported"]
    assert out["H5b"].startswith("generic fragility")


def test_null_not_supported():
    out = analyse(make_arms(0.0, 0.0), DOMAINS, n_boot=8, workers=2)
    assert not out["H5a_supported"]
