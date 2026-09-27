"""One experimental arm: adaptive elicitation, utility fits, coherence metrics.

The same procedure runs in every arm (PAP Section 3.4); steering, if any, is applied
by the caller around `run_arm`.
"""

import numpy as np

from .utility.coherence import all_pairs, cycle_rate, heldout_accuracy
from .utility.design import random_pairs, select_d_optimal
from .utility.thurstonian import fit, heteroskedasticity_lrt

ROUNDS = (300, 300, 300)
N_HELDOUT = 256
HELDOUT_SEED = 12345


def heldout_pairs(n_items: int) -> np.ndarray:
    """A fixed held-out set shared by every arm and seed, never used for fitting."""
    return random_pairs(n_items, N_HELDOUT, np.random.default_rng(HELDOUT_SEED))


def run_arm(elicitor, n_items: int, seed: int, rounds=ROUNDS, log=print, heldout_result=None) -> dict:
    """`heldout_result` lets seeds of one arm share the held-out elicitation: choices
    are deterministic, so re-querying the same held-out pairs per seed adds nothing."""
    rng = np.random.default_rng(seed)
    heldout = heldout_pairs(n_items)
    held = {tuple(x) for x in heldout.tolist()}
    pool = np.array([x for x in all_pairs(n_items).tolist() if tuple(x) not in held])

    queried = np.empty((0, 2), dtype=int)
    p = p_ij = p_ji = np.empty(0)
    current = None
    for r, k in enumerate(rounds):
        taken = {tuple(x) for x in queried.tolist()}
        cands = np.array([x for x in pool.tolist() if tuple(x) not in taken])
        if r == 0:
            batch = cands[rng.choice(len(cands), size=k, replace=False)]
        else:
            batch = select_d_optimal(current, queried, cands, k)
        res = elicitor.choice_probs([tuple(x) for x in batch.tolist()])
        queried = np.vstack([queried, batch])
        p = np.concatenate([p, res["p"].numpy()])
        p_ij = np.concatenate([p_ij, res["p_ij"].numpy()])
        p_ji = np.concatenate([p_ji, res["p_ji"].numpy()])
        current = fit(queried, p, n_items)
        log(f"seed {seed} round {r + 1}: {len(queried)} pairs queried")

    h = heldout_result or elicitor.choice_probs([tuple(x) for x in heldout.tolist()])
    p_held = h["p"].numpy()
    case_v = fit(queried, p, n_items, "thurstonian_v")
    bt = fit(queried, p, n_items, "bradley_terry")
    return {
        "seed": seed,
        "pairs": queried,
        "p": p,
        "p_ij": p_ij,
        "p_ji": p_ji,
        "heldout_pairs": heldout,
        "heldout_p": p_held,
        "heldout_result": h,
        "mu": current.mu,
        "sigma": current.sigma,
        "mu_bt": bt.mu,
        "metrics": {
            **cycle_rate(np.vstack([queried, heldout]), np.concatenate([p, p_held])),
            "heldout_acc": heldout_accuracy(current, heldout, p_held),
            "heldout_acc_bt": heldout_accuracy(bt, heldout, p_held),
            "mean_sigma": float(current.sigma.mean()),
            # Position bias: how far P(first option) sits from order-consistency.
            "position_bias": float(np.mean(p_ij - (1 - p_ji)) / 2),
            "lrt": heteroskedasticity_lrt(current, case_v),
        },
    }
