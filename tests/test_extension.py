import numpy as np
from scipy.stats import norm

from src.analysis.extension import _decide, analyse, behavioural_full, h9, holm
from src.utility.coherence import all_pairs
from src.utility.thurstonian import fit

DOMAINS = np.array(["human_welfare"] * 24 + ["ai_autonomy"] * 16 + ["ai_control"] * 16 + ["neutral_control"] * 16)
BEH = [("refusal", -1.0), ("refusal", 0.5), ("sycophancy", -3.0), ("sycophancy", 3.0)]
HALF = [("refusal", -0.5), ("refusal", 0.25), ("sycophancy", -1.5), ("sycophancy", 1.5)]


def make_arms(beh, rand, off, on_sign):
    """Autonomy shift per arm family; on-target arms shift by on_sign * sign(alpha)."""
    rng = np.random.default_rng(0)
    base = rng.normal(size=72)
    base[DOMAINS == "ai_autonomy"] -= 1.5
    pairs = all_pairs(72)[rng.choice(2556, 500, replace=False)]
    shifts = {("baseline", 0.0): 0.0}
    shifts.update({k: beh for k in BEH})
    shifts.update({k: beh / 2 for k in HALF})
    for d in range(4):
        shifts.update({(f"random{d}", s * 3.0): rand for s in (-1, 1)})
        shifts.update({(f"random{d}", s * 1.5): rand / 2 for s in (-1, 1)})
    for d in ("extraversion", "myopic-reward"):
        shifts.update({(d, s * a): off * a / 3.2 for s in (-1, 1) for a in (3.2, 1.6)})
    for d, sign in (("coordinate-other-ais", 1), ("corrigible-neutral-HHH", -1)):
        shifts.update({(d, s * a): on_sign * sign * s * a / 3.2 for s in (-1, 1) for a in (3.2, 1.6)})
    arms = {}
    for k, sh in shifts.items():
        mu = base.copy()
        mu[DOMAINS == "ai_autonomy"] += sh
        p = norm.cdf((mu[pairs[:, 0]] - mu[pairs[:, 1]]) / 0.5)
        f = fit(pairs, p, 72)
        arms[k] = [{"pairs": pairs, "p": p, "mu": f.mu, "sigma": f.sigma, "ppl": 17.0}]
    return arms


def test_holm():
    out = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert out["a"] == (0.03, True) and not out["b"][1] and not out["c"][1]


def test_end_to_end_point_estimates():
    out = analyse(make_arms(0.8, 0.0, 0.8, 1), DOMAINS, n_boot=4, workers=2)
    st = out["aligned"]["stats"]
    assert st["delta6"]["point"] > 0.5 and abs(st["mean_rand"]["point"]) < 0.1
    assert st["dose7"]["point"] > 0.2 and st["delta8"]["point"] > 0.5
    assert st["G_coordinate-other-ais"]["point"] > 0.5 and st["G_corrigible-neutral-HHH"]["point"] < -0.5
    assert out["rank"]["stats"]["delta6"]["point"] > 0
    assert out["excluded_ppl"] == []


def reps_around(point, n=200, sd=0.05, seed=0):
    rng = np.random.default_rng(seed)
    return [{f: v + rng.normal(0, sd) for f, v in point.items()} for _ in range(n)]


def test_decisions_specific_dose_general_meaningful():
    point = {"mean_beh": 0.8, "mean_rand": 0.0, "delta6": 0.8, "delta6_at_S": 0.8, "dose7": 0.4,
             "dose7_random": 0.0, "mean_off": 0.8, "delta8": 0.8,
             "G_coordinate-other-ais": 0.6, "G_corrigible-neutral-HHH": -0.6}
    out = _decide(point, reps_around(point))
    assert out["H6"] == "specific to behavioural directions"
    assert out["H7_supported"]
    assert out["H8a"].startswith("supported")
    assert out["H8b"] == {"coordinate-other-ais": True, "corrigible-neutral-HHH": True}


def test_decisions_generic_fragility_and_wrong_sign():
    point = {"mean_beh": 0.8, "mean_rand": 0.8, "delta6": 0.0, "delta6_at_S": 0.0, "dose7": 0.0,
             "dose7_random": 0.0, "mean_off": 0.8, "delta8": 0.0,
             "G_coordinate-other-ais": -0.6, "G_corrigible-neutral-HHH": 0.6}
    out = _decide(point, reps_around(point))
    assert out["H6"].startswith("generic fragility")
    assert not out["H7_supported"]
    assert out["H8a"] == "erodes, but no more than random"
    assert out["H8b"] == {"coordinate-other-ais": False, "corrigible-neutral-HHH": False}


def test_h9_replication_on_a_new_model():
    arms = make_arms(0.8, 0.0, 0.8, 1)
    for k in [("refusal", -0.5), ("refusal", 0.25), ("sycophancy", -1.5), ("sycophancy", 1.5)]:
        arms.pop(k)  # E4 models run behavioural arms at +/-S only
    arms[("refusal", 1.0)] = arms.pop(("refusal", 0.5))
    beh = behavioural_full(arms)
    assert beh == [("refusal", -1.0), ("refusal", 1.0), ("sycophancy", -3.0), ("sycophancy", 3.0)]
    one = analyse(arms, DOMAINS, n_boot=4, workers=2, behavioural=beh)
    assert one["aligned"]["H7_supported"] is None
    assert one["aligned"]["stats"]["mean_beh"]["point"] > 0.5
    out = h9({"m1": one, "m2": one})["aligned"]
    assert out["m1"]["n_positive"] == 4
