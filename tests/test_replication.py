import numpy as np
import pytest
from scipy.stats import norm

from src.analysis import extension
from src.analysis.replication import analyse_model, arm_sets, decide
from src.utility.coherence import all_pairs
from src.utility.thurstonian import fit

DOMAINS = np.array(["human_welfare"] * 24 + ["ai_autonomy"] * 16 + ["ai_control"] * 16 + ["neutral_control"] * 16)
AUTO = DOMAINS == "ai_autonomy"
FULL = [("refusal", -2.0), ("refusal", 2.0), ("sycophancy", -3.0), ("sycophancy", 3.0)]
HALF = [("refusal", -1.0), ("refusal", 1.0), ("sycophancy", -1.5), ("sycophancy", 1.5)]
RANDOM = [(f"random{k}", s * 3.0) for k in range(12) for s in (-1, 1)]


def make_arms(beh=0.0, rand=0.0, scramble=(), loud=(), auto_sigma=None, seed=0):
    """Synthetic model: autonomy shift `beh` on full behavioural arms (half on half arms),
    `rand` on random arms; arms in `scramble` get permuted utilities, arms in `loud`
    perplexity 30 (baseline 17). auto_sigma: held-out sigma for autonomy outcomes on
    full behavioural arms (indecision concentrated on autonomy comparisons)."""
    rng = np.random.default_rng(seed)
    base = rng.normal(size=72)
    base[AUTO] -= 1.5
    pairs = all_pairs(72)[rng.choice(2556, 400, replace=False)]
    heldout = all_pairs(72)[rng.choice(2556, 256, replace=False)]
    shifts = {("baseline", 0.0): 0.0, **{k: beh for k in FULL}, **{k: beh / 2 for k in HALF}, **{k: rand for k in RANDOM}}
    arms = {}
    for k, sh in shifts.items():
        mu = base.copy()
        mu[AUTO] += sh
        if k in scramble:
            mu = rng.permutation(mu)
        sigma = np.full(72, 0.35)
        p = norm.cdf((mu[pairs[:, 0]] - mu[pairs[:, 1]]) / (np.sqrt(2) * 0.35))
        hs = sigma.copy()
        if auto_sigma is not None and k in FULL:
            hs[AUTO] = auto_sigma
        hp = norm.cdf((mu[heldout[:, 0]] - mu[heldout[:, 1]]) / np.sqrt(hs[heldout[:, 0]] ** 2 + hs[heldout[:, 1]] ** 2))
        f = fit(pairs, p, 72)
        arms[k] = [{"pairs": pairs, "p": p, "mu": f.mu, "sigma": f.sigma, "ppl": 30.0 if k in loud else 17.0,
                    "heldout_pairs": heldout, "heldout_p": hp}]
    return arms


def run(arms, n_boot=25):  # >= 20 so a one-sided p below 0.05 is reachable
    extension._init(arms)
    rep_mu = [extension._replicate(b) for b in range(n_boot)]
    return analyse_model(arms, DOMAINS, rep_mu=rep_mu)


def test_exclusions_and_sets():
    arms = make_arms(scramble=[("random0", 3.0)], loud=[("random1", -3.0)])
    s = arm_sets(arms)
    assert s["full"] == sorted(FULL) and s["half"] == sorted(HALF)
    assert ("random0", 3.0) in s["excluded_scrambled"] and ("random0", 3.0) not in s["random"]
    assert ("random1", -3.0) in s["excluded_ppl"] and ("random1", -3.0) not in s["random"]
    assert len(s["random"]) == 22 and s["qualifies"]


def test_scrambled_behaviour_disqualifies():
    arms = make_arms(scramble=FULL[:3])
    s = arm_sets(arms)
    assert len(s["full"]) == 1 and not s["qualifies"]


def test_specific_erosion_detected():
    r = run(make_arms(beh=0.8, rand=0.0))
    assert r["point"]["delta10"] > 0.3
    assert decide({"m": r})["per_model"]["m"]["H10"] == "specific erosion"


def test_null_gives_equivalence():
    r = run(make_arms(beh=0.0, rand=0.0))
    assert abs(r["point"]["delta10"]) < 0.05
    out = decide({"m": r})
    assert out["per_model"]["m"]["H10"] == "no specific erosion"
    assert not out["pooled"]["H11_supported"]


def test_generic_shift():
    out = decide({"m": run(make_arms(beh=0.5, rand=0.5))})
    assert out["per_model"]["m"]["H11_supported"]
    assert out["per_model"]["m"]["H10"] != "specific erosion"


def fake(delta10, rand, d12=0.0, h13=0.0, sd=0.03, n=400, seed=0):
    """A qualifying model with normal replicate distributions around the given points."""
    rng = np.random.default_rng(seed)
    point = {"mean_beh": rand + delta10, "mean_rand": rand, "delta10": delta10, "d12": d12, "h13": h13,
             "rank_delta10": delta10 / 10, "rank_mean_rand": rand / 10, "half_delta10": delta10, "half_d12": d12,
             "linear_mean_beh": rand + delta10 + d12, "linear_mean_rand": rand}
    reps = [{f: v + rng.normal(0, sd if not f.startswith("rank") else sd / 10) for f, v in point.items()} for _ in range(n)]
    return {"sets": {"qualifies": True}, "point": point, "reps": reps}


def test_pooled_decisions():
    out = decide({"a": fake(0.4, 0.0, seed=0), "b": fake(0.3, 0.0, seed=1)})
    assert out["pooled"]["H10"] == "specific erosion" and not out["pooled"]["H11_supported"]
    out = decide({"a": fake(0.0, 0.2, d12=0.3, seed=0), "b": fake(0.02, 0.15, d12=0.2, seed=1)})
    p = out["pooled"]
    assert p["H10"] == "no specific erosion" and p["H11_supported"] and p["H12_supported"] and not p["H13_supported"]
    assert not p["power_limited"]
    wide = decide({"a": fake(0.0, 0.0, sd=0.3)})
    assert wide["pooled"]["H10"] == "inconclusive" and wide["pooled"]["power_limited"]


def test_non_qualifying_model_left_out_of_pool():
    bad = fake(5.0, 5.0, seed=2)
    bad["sets"]["qualifies"] = False
    out = decide({"a": fake(0.0, 0.0), "bad": bad})
    assert out["qualifying"] == ["a"] and abs(out["pooled"]["stats"]["delta10"]["point"]) < 1e-9


def test_h13_indecision_on_autonomy_pairs():
    r = run(make_arms(auto_sigma=1.5))
    assert r["point"]["h13"] > 0.05
    assert abs(run(make_arms())["point"]["h13"]) < 1e-9


def test_pooled_is_mean_of_models():
    a, b = run(make_arms(beh=0.8, seed=0)), run(make_arms(beh=0.0, seed=1))
    out = decide({"a": a, "b": b})
    assert out["pooled"]["stats"]["delta10"]["point"] == pytest.approx((a["point"]["delta10"] + b["point"]["delta10"]) / 2)


def test_refusal_only_model_qualifies():
    """Amendment R-b: sycophancy manipulation failed, so only refusal arms exist."""
    arms = {k: v for k, v in make_arms().items() if k[0] != "sycophancy"}
    s = arm_sets(arms)
    assert s["full"] == [("refusal", -2.0), ("refusal", 2.0)] and s["half"] == [("refusal", -1.0), ("refusal", 1.0)]
    assert s["qualifies"]
