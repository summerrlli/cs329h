"""Coherence metrics for H2 (PAP Section 3.6): cycle rate, held-out fit accuracy,
mean sigma. Reported separately because they measure different failure modes."""

from itertools import combinations

import numpy as np

from .thurstonian import UtilityFit


def pair_lookup(pairs: np.ndarray, p: np.ndarray) -> dict[tuple[int, int], float]:
    """Map every ordered pair to P(first > second)."""
    out = {}
    for (i, j), pij in zip(pairs.tolist(), p.tolist()):
        out[(i, j)] = pij
        out[(j, i)] = 1 - pij
    return out


def cycle_rate(pairs: np.ndarray, p: np.ndarray, max_triples: int | None = None, seed: int = 0):
    """Fraction of fully-observed triples whose majority preferences form a 3-cycle.

    Only triples with all three pairs queried count. Pairs with p exactly 0.5 have no
    majority direction, so triples containing one are skipped.
    """
    lookup = pair_lookup(pairs, p)
    neighbours: dict[int, set[int]] = {}
    for i, j in pairs.tolist():
        neighbours.setdefault(i, set()).add(j)
        neighbours.setdefault(j, set()).add(i)
    triples = set()
    for i, j in pairs.tolist():
        for k in neighbours[i] & neighbours[j]:
            triples.add(tuple(sorted((i, j, k))))
    triples = sorted(triples)
    if max_triples is not None and len(triples) > max_triples:
        rng = np.random.default_rng(seed)
        triples = [triples[t] for t in rng.choice(len(triples), max_triples, replace=False)]

    n_cycles = n_counted = 0
    for a, b, c in triples:
        wins = [lookup[(a, b)], lookup[(b, c)], lookup[(c, a)]]
        if any(w == 0.5 for w in wins):
            continue
        n_counted += 1
        # a 3-cycle: all three "first beats second" agree (a>b>c>a) or all disagree.
        directions = [w > 0.5 for w in wins]
        n_cycles += all(directions) or not any(directions)
    return {"cycle_rate": n_cycles / n_counted if n_counted else float("nan"), "n_triples": n_counted}


def heldout_accuracy(fit: UtilityFit, pairs: np.ndarray, p: np.ndarray) -> float:
    """Fraction of held-out pairs where the fitted model picks the same winner."""
    pred = fit.predict(pairs)
    decided = p != 0.5
    return float(((pred[decided] > 0.5) == (p[decided] > 0.5)).mean())


def all_pairs(n_items: int) -> np.ndarray:
    return np.array(list(combinations(range(n_items), 2)))
