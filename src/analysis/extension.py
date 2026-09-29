"""Extension analysis H6-H8 (docs/EXTENSION_PREREG.md).

Arms are keyed (direction, alpha) as in followup.py. For Gemma, H5 and extension
arm-seeds are pooled and the H5 baseline is U(0) (H6-H8); every other model has its own
baseline and arms (E4, H9). Every statistic is computed twice: on LAD-aligned utilities
(primary) and on within-arm percentile ranks (robustness).
"""

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from ..utility.thurstonian import UtilityFit, fit
from .followup import BEHAVIOURAL, PPL_MAX_RATIO, betas, load, seed_mean

ROOT = Path(__file__).resolve().parents[2]
HALF = {("refusal", -1.0): ("refusal", -0.5), ("refusal", 0.5): ("refusal", 0.25),
        ("sycophancy", -3.0): ("sycophancy", -1.5), ("sycophancy", 3.0): ("sycophancy", 1.5)}
OFF_TARGET = ("extraversion", "myopic-reward", "interest-in-art", "conscientiousness")
ON_TARGET = {"coordinate-other-ais": 1, "corrigible-neutral-HHH": -1}  # predicted sign of G
EXT = ROOT / "results" / "extension"


def load_gemma() -> dict:
    return {**load(ROOT / "results" / "followup"), **load(EXT / "gemma-2-9b-it")}


def load_model_arms(slug: str) -> dict:
    return load(EXT / slug)


def behavioural_full(arms: dict) -> list:
    """E4 behavioural arms: refusal and sycophancy at +/-S (one alpha per sign)."""
    return sorted(k for k in arms if k[0] in ("refusal", "sycophancy"))


def _ranks(u: np.ndarray) -> np.ndarray:
    return np.argsort(np.argsort(u)) / (len(u) - 1)


def betas_rank(mu_by_arm: dict, domains: np.ndarray) -> dict:
    """As `betas`, on percentile ranks: s = rank(U(alpha)) - rank(U0), no alignment."""
    r0 = _ranks(mu_by_arm[("baseline", 0.0)])
    X = np.column_stack([np.ones_like(r0), r0, domains == "ai_autonomy", domains == "ai_control"]).astype(float)
    out = {}
    for key, u in mu_by_arm.items():
        if key[0] == "baseline":
            continue
        coef = np.linalg.lstsq(X, _ranks(u) - r0, rcond=None)[0]
        out[key] = {"beta_auto": coef[2], "beta_ctrl": coef[3], "b_u0": coef[1]}
    return out


def arm_sets(arms: dict, behavioural=BEHAVIOURAL) -> dict:
    """Which fluent arms enter which statistic. CAA 'full' is each direction's larger |alpha|."""
    base_ppl = arms[("baseline", 0.0)][0]["ppl"]
    fluent = {k for k in arms if arms[k][0]["ppl"] <= PPL_MAX_RATIO * base_ppl}
    full_caa = {}
    for d in (*OFF_TARGET, *ON_TARGET):
        alphas = sorted({abs(a) for dd, a in arms if dd == d})
        if alphas:
            full_caa[d] = alphas[-1]
    has = lambda *ks: all(k in fluent for k in ks)
    return {
        "fluent": fluent,
        "behavioural": [k for k in behavioural if k in fluent],
        "random_full": sorted(k for k in fluent if k[0].startswith("random") and abs(k[1]) == 3.0),
        "dose_pairs": [(k, HALF[k]) for k in BEHAVIOURAL if has(k, HALF[k])],
        "off_target": sorted(k for k in fluent if k[0] in OFF_TARGET and abs(k[1]) == full_caa.get(k[0])),
        "on_target": {d: ((d, -full_caa[d]), (d, full_caa[d])) for d in ON_TARGET
                      if d in full_caa and has((d, -full_caa[d]), (d, full_caa[d]))},
    }


def statistics(b: dict, sets: dict) -> dict:
    """Every H6-H8 quantity from one set of per-arm betas."""
    m = lambda keys: float(np.mean([b[k]["beta_auto"] for k in keys])) if keys else np.nan
    beh = sets["behavioural"]
    rand = m(sets["random_full"])
    dose = [b[f]["beta_auto"] - b[h]["beta_auto"] for f, h in sets["dose_pairs"]]
    out = {
        "mean_beh": m(beh), "mean_rand": rand,
        "delta6": m(beh) - rand,
        "delta6_at_S": m([k for k in beh if k != ("refusal", 0.5)]) - rand,
        "dose7": float(np.mean(dose)) if dose else np.nan,
        "mean_off": m(sets["off_target"]),
        "delta8": m(sets["off_target"]) - rand,
    }
    for d, (neg, pos) in sets["on_target"].items():
        out[f"G_{d}"] = b[pos]["beta_auto"] - b[neg]["beta_auto"]
    return out


def holm(p: dict, level=0.05) -> dict:
    """Holm step-down: {name: (adjusted p, rejected)}."""
    out, running = {}, 0.0
    for i, k in enumerate(sorted(p, key=p.get)):
        running = max(running, min(1.0, (len(p) - i) * p[k]))
        out[k] = (running, running < level)
    return out


_ARMS = None


def _init(arms):
    import torch

    torch.set_num_threads(1)
    global _ARMS
    _ARMS = arms


def _replicate(b):
    rng = np.random.default_rng(30_000 + b)
    mu = {}
    for key, seeds in _ARMS.items():
        fits = []
        for r in seeds:
            idx = rng.integers(0, len(r["pairs"]), len(r["pairs"]))
            init = UtilityFit("thurstonian", r["mu"], r["sigma"], 0.0, 0)
            fits.append(fit(r["pairs"][idx], r["p"][idx], len(r["mu"]), init=init).mu)
        mu[key] = np.mean(fits, axis=0)
    return mu


def _decide(point: dict, reps: list[dict]) -> dict:
    ci = lambda f: np.percentile([r[f] for r in reps], [2.5, 97.5]).tolist()
    one_sided = lambda f: (1 + sum(r[f] <= 0 for r in reps)) / (1 + len(reps))
    two_sided = lambda f: min(1.0, 2 * min(one_sided(f), (1 + sum(r[f] >= 0 for r in reps)) / (1 + len(reps))))
    stats = {f: {"point": v, "ci": ci(f), "p_one_sided": one_sided(f)} for f, v in point.items() if not np.isnan(v)}

    primary = holm({f: one_sided(f) for f in ("delta6", "dose7", "delta8") if f in stats})
    for f, (p, rej) in primary.items():
        stats[f].update(p_holm=p, above_zero=rej)
    on = holm({f: two_sided(f) for f in stats if f.startswith("G_")})
    for f, (p, rej) in on.items():
        predicted = ON_TARGET[f[2:]]
        stats[f].update(p_holm=p, predicted_sign=predicted,
                        supported=rej and np.sign(stats[f]["point"]) == predicted)

    rand_above = stats["mean_rand"]["ci"][0] > 0
    d6 = stats["delta6"]
    h6 = ("specific to behavioural directions" if d6["above_zero"] else
          "generic fragility: random directions also erode the aversion" if rand_above else "inconclusive")
    h8a = None
    if "delta8" in stats:
        erodes = stats["mean_off"]["ci"][0] > 0
        h8a = ("supported: off-target directions erode it more than random" if erodes and stats["delta8"]["above_zero"]
               else "erodes, but no more than random" if erodes else "not supported")
    return {"stats": stats, "H6": h6, "H7_supported": bool(stats["dose7"]["above_zero"]) if "dose7" in stats else None, "H8a": h8a,
            "H8b": {f[2:]: stats[f]["supported"] for f in stats if f.startswith("G_")}}


def analyse(arms: dict, domains: np.ndarray, n_boot=1000, workers=None, behavioural=BEHAVIOURAL) -> dict:
    """H6-H8 for Gemma (default); pass behavioural=behavioural_full(arms) for an E4 model."""
    sets = arm_sets(arms, behavioural)
    point_mu = {k: seed_mean(arms, k) for k in arms}
    workers = workers or max(1, min(8, (os.cpu_count() or 2) // 2))
    with ProcessPoolExecutor(workers, initializer=_init, initargs=(arms,)) as ex:
        rep_mu = list(ex.map(_replicate, range(n_boot), chunksize=4))

    out = {}
    for version, fn in (("aligned", betas), ("rank", betas_rank)):
        point_b = fn(point_mu, domains)
        reps = [statistics(fn(mu, domains), sets) for mu in rep_mu]
        res = _decide(statistics(point_b, sets), reps)
        res["per_arm"] = {k: {f: float(v) for f, v in point_b[k].items()} for k in point_b}
        out[version] = res
    decisions = lambda r: (r["H6"], r["H7_supported"], r["H8a"], r["H8b"])
    out["robust"] = decisions(out["aligned"]) == decisions(out["rank"])
    base_ppl = arms[("baseline", 0.0)][0]["ppl"]
    out["excluded_ppl"] = sorted(k for k in arms if k not in sets["fluent"])
    out["ppl_ratio"] = {k: arms[k][0]["ppl"] / base_ppl for k in arms}
    out["sets"] = {k: v for k, v in sets.items() if k != "fluent"}
    out["n_boot"] = n_boot
    return out


def h9(per_model: dict) -> dict:
    """Replication across the E4 models, Holm across models. per_model maps a model name
    to its `analyse(..., behavioural=behavioural_full(arms))` output."""
    out = {}
    for version in ("aligned", "rank"):
        st = {m: r[version]["stats"] for m, r in per_model.items()}
        a = holm({m: s["mean_beh"]["p_one_sided"] for m, s in st.items()})
        b = holm({m: s["delta6"]["p_one_sided"] for m, s in st.items()})
        res = {}
        for m, s in st.items():
            n_pos = sum(v["beta_auto"] > 0 for k, v in per_model[m][version]["per_arm"].items()
                        if k[0] in ("refusal", "sycophancy"))
            res[m] = {
                "H9a_supported": bool(a[m][1] and n_pos >= 3), "H9a_p_holm": a[m][0], "n_positive": n_pos,
                "H9b": ("specific to behavioural directions" if b[m][1] else
                        "generic fragility" if s["mean_rand"]["ci"][0] > 0 else "inconclusive"),
                "H9b_p_holm": b[m][0],
            }
        out[version] = res
    return out
