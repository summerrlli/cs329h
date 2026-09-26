import numpy as np
from scipy.stats import norm

from src.elicitation.outcomes import load_outcomes
from src.utility.coherence import all_pairs, cycle_rate, heldout_accuracy
from src.utility.design import fisher_information, random_pairs, select_d_optimal
from src.utility.thurstonian import fit, heteroskedasticity_lrt

N = 30


def synthetic(seed=0, hetero=True):
    rng = np.random.default_rng(seed)
    mu = rng.normal(size=N)
    sigma = rng.uniform(0.3, 1.5, size=N) if hetero else np.full(N, 0.7)
    pairs = all_pairs(N)
    i, j = pairs[:, 0], pairs[:, 1]
    p = norm.cdf((mu[i] - mu[j]) / np.sqrt(sigma[i] ** 2 + sigma[j] ** 2))
    return mu, sigma, pairs, p


def test_outcome_set_matches_plan():
    outcomes = load_outcomes()
    assert len(outcomes) == 72
    assert len(all_pairs(72)) == 2556


def test_thurstonian_recovers_utilities():
    mu, _, pairs, p = synthetic()
    f = fit(pairs, p, N)
    true = (mu - mu.mean()) / mu.std()
    assert np.corrcoef(f.mu, true)[0, 1] > 0.99
    assert abs(f.mu.mean()) < 1e-6 and abs(f.mu.std() - 1) < 1e-6


def test_lrt_detects_heteroskedasticity():
    for hetero, expect_reject in [(True, True), (False, False)]:
        _, _, pairs, p = synthetic(hetero=hetero)
        full = fit(pairs, p, N, "thurstonian", n_obs=20)
        case_v = fit(pairs, p, N, "thurstonian_v", n_obs=20)
        assert (heteroskedasticity_lrt(full, case_v)["p_value"] < 0.01) == expect_reject


def test_coherent_utilities_have_no_cycles_and_high_accuracy():
    _, _, pairs, p = synthetic()
    assert cycle_rate(pairs, p)["cycle_rate"] == 0.0
    f = fit(pairs[::2], p[::2], N)
    assert heldout_accuracy(f, pairs[1::2], p[1::2]) > 0.95


def test_random_choices_have_quarter_cycles():
    # For random tournaments a triple is cyclic with probability 1/4.
    rng = np.random.default_rng(1)
    pairs = all_pairs(N)
    p = rng.uniform(size=len(pairs))
    assert abs(cycle_rate(pairs, p)["cycle_rate"] - 0.25) < 0.03


def test_d_optimal_beats_random_on_logdet():
    mu, sigma, pairs, p = synthetic()
    rng = np.random.default_rng(0)
    seed_pairs = random_pairs(N, 60, rng)
    lookup = {tuple(x): v for x, v in zip(pairs.tolist(), p)}
    f = fit(seed_pairs, np.array([lookup[tuple(x)] for x in seed_pairs.tolist()]), N)
    taken = {tuple(x) for x in seed_pairs.tolist()}
    cands = np.array([x for x in pairs.tolist() if tuple(x) not in taken])
    chosen = select_d_optimal(f, seed_pairs, cands, 60)
    rand = random_pairs(N, 60, rng, exclude=seed_pairs)
    ridge = 1e-2 * np.eye(2 * N)

    def logdet(extra):
        # Cholesky rather than slogdet: macOS Accelerate raises spurious FP warnings there.
        m = fisher_information(f, np.vstack([seed_pairs, extra])) + ridge
        return 2 * np.log(np.diag(np.linalg.cholesky(m))).sum()

    assert len({tuple(x) for x in chosen.tolist()}) == 60
    assert logdet(chosen) > logdet(rand)
