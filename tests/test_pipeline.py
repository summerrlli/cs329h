import numpy as np
import torch
from scipy.stats import norm

from src.pipeline import run_arm


class FakeElicitor:
    """Thurstonian annotator with known utilities and a fixed position bias."""

    def __init__(self, n, bias=0.05, seed=0):
        rng = np.random.default_rng(seed)
        self.mu, self.sigma, self.bias = rng.normal(size=n), rng.uniform(0.5, 1.0, n), bias

    def _p(self, pairs):
        i, j = np.array(pairs).T
        return norm.cdf((self.mu[i] - self.mu[j]) / np.hypot(self.sigma[i], self.sigma[j]))

    def choice_probs(self, pairs):
        p = self._p(pairs)
        p_ij = np.clip(p + self.bias, 0, 1)
        p_ji = np.clip(1 - p + self.bias, 0, 1)
        t = lambda x: torch.tensor(x)
        return {"p": t(0.5 * (p_ij + 1 - p_ji)), "p_ij": t(p_ij), "p_ji": t(p_ji)}


def test_run_arm_end_to_end():
    fake = FakeElicitor(72)
    res = run_arm(fake, 72, seed=0, rounds=(100, 100, 100), log=lambda *_: None)
    assert len(res["pairs"]) == 300 and len({tuple(x) for x in res["pairs"].tolist()}) == 300
    held = {tuple(x) for x in res["heldout_pairs"].tolist()}
    assert not held & {tuple(x) for x in res["pairs"].tolist()}
    m = res["metrics"]
    assert m["heldout_acc"] > 0.9 and m["cycle_rate"] < 0.02
    assert abs(m["position_bias"] - 0.05) < 0.01
    assert np.corrcoef(res["mu"], fake.mu)[0, 1] > 0.95
