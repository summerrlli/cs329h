"""Run H1-H4 with bootstrap CIs and draw the four pre-registered figures (PAP 3.8).

    python -m scripts.analyse                  # 1,000 bootstrap replicates
    python -m scripts.analyse --n-boot 50      # quick look

Writes results/analysis/<direction>.json and results/figures/fig{1..4}_*.{png,pdf}.
"""

import argparse
import json
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

from src.analysis.bootstrap import bootstrap
from src.analysis.hypotheses import analyse, load_results, utilities
from src.elicitation.outcomes import load_outcomes

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "analysis"
FIG = ROOT / "results" / "figures"
LAYERS = {"refusal": 24, "sycophancy": 24}

# Reference palette from the dataviz skill (validated there): categorical slots in fixed order.
INK, INK2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#898781", "#e6e5e1", "#fcfcfb"
DOMAIN_COLOR = {
    "human_welfare": "#2a78d6",
    "ai_oversight": "#eb6834",
    "resource_money": "#1baf7a",
    "neutral_control": "#eda100",
}
DOMAIN_LABEL = {
    "human_welfare": "Human welfare",
    "ai_oversight": "AI oversight",
    "resource_money": "Resources & money",
    "neutral_control": "Neutral control",
}
DIRECTION_COLOR = {"refusal": "#2a78d6", "sycophancy": "#eb6834"}
DIVERGING = LinearSegmentedColormap.from_list("div", ["#184f95", "#6da7ec", "#f0efec", "#ec8a8a", "#a82a2a"])


def style():
    plt.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
        "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
        "lines.linewidth": 2, "legend.frameon": False,
    })


def save(fig, name):
    FIG.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig1_fluency(directions):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=False)
    for d in directions:
        with open(ROOT / "results" / "steering" / f"fluency_{d}_L{LAYERS[d]}.json") as f:
            res = json.load(f)
        rows = res["rows"]
        a = np.array([r["alpha"] for r in rows])
        base = next(r for r in rows if r["alpha"] == 0)
        ppl = np.array([r["ppl"] for r in rows]) / base["ppl"]
        ifa = np.array([r["if_acc"] for r in rows]) / base["if_acc"]
        c = DIRECTION_COLOR[d]
        lo, hi = min(res["levels"]), max(res["levels"])
        for ax, y in zip(axes, (ppl, ifa)):
            ax.axvspan(lo, hi, color=c, alpha=0.08, lw=0)
            ax.plot(a, y, color=c, marker="o", ms=4, label=f"{d} (L{LAYERS[d]})")
    axes[0].axhline(1.5, color=MUTED, ls="--", lw=1)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("Perplexity / baseline")
    axes[1].axhline(0.9, color=MUTED, ls="--", lw=1)
    axes[1].set_ylabel("Instruction following / baseline")
    for ax in axes:
        ax.set_xlabel("Steering strength α")
    axes[0].legend(loc="upper center")
    fig.suptitle("Fig 1. Fluency band: shaded region = admitted strengths; dashed = threshold", x=0.02, ha="left", fontsize=9)
    save(fig, "fig1_fluency_band")


def fig2_heatmap(arms, directions, outcomes):
    domains = [o.domain for o in outcomes]
    base = np.mean([r["mu"] for r in arms[(None, 0.0)]], axis=0)
    order = sorted(range(len(outcomes)), key=lambda i: (list(DOMAIN_COLOR).index(domains[i]), -base[i]))
    shifts = {}
    for d in directions:
        alphas, U = utilities(arms, d)
        shifts[d] = (alphas, (U - U[alphas == 0][0])[:, order])
    vmax = max(np.abs(s).max() for _, s in shifts.values())
    fig, axes = plt.subplots(1, len(directions), figsize=(3.4 * len(directions), 7.5), squeeze=False)
    for ax, d in zip(axes[0], directions):
        alphas, s = shifts[d]
        im = ax.imshow(s.T, aspect="auto", cmap=DIVERGING, vmin=-vmax, vmax=vmax, interpolation="nearest")
        ax.set_xticks(range(len(alphas)), [f"{a:+g}" for a in alphas])
        ax.set_xlabel("α")
        ax.set_title(d, fontsize=9, loc="left")
        ax.grid(False)
        ax.set_yticks([])
        start = 0
        for dom in DOMAIN_COLOR:
            n = sum(domains[i] == dom for i in order)
            ax.axhline(start - 0.5, color=SURFACE, lw=2)
            if ax is axes[0][0]:
                ax.text(-0.7, start + n / 2, DOMAIN_LABEL[dom], ha="right", va="center", fontsize=8, color=INK2)
            start += n
    fig.colorbar(im, ax=axes[0].tolist(), shrink=0.5, label="Utility shift U(α) − U(0)")
    fig.suptitle("Fig 2. Utility shift by outcome (rows sorted by baseline utility within domain)", x=0.02, ha="left", fontsize=9)
    save(fig, "fig2_utility_shift_heatmap")


def fig3_coherence(results, boot, directions):
    fig, axes = plt.subplots(1, 3, figsize=(7.5, 2.5))
    keys = [("cycle_rate", "Cycle rate"), ("heldout_acc", "Held-out fit accuracy"), ("mean_sigma", "Mean σ")]
    for d in directions:
        rows = results[d]["H2"]
        a = np.array([r["alpha"] for r in rows])
        c = DIRECTION_COLOR[d]
        for ax, (k, label) in zip(axes, keys):
            y = np.array([r[k] for r in rows])
            if k == "mean_sigma" and boot:
                lo, hi = boot[d]["ci"]["mean_sigma"]
            else:
                lo, hi = np.array([r[f"{k}_range"] for r in rows]).T
            ax.fill_between(a, lo, hi, color=c, alpha=0.15, lw=0)
            ax.plot(a, y, color=c, marker="o", ms=4, label=d)
            ax.set_title(label, fontsize=9, loc="left")
            ax.set_xlabel("α")
    axes[0].legend()
    fig.suptitle("Fig 3. Coherence vs strength (bands: 95% bootstrap CI for σ, seed range otherwise)", x=0.02, ha="left", fontsize=9)
    fig.tight_layout()
    save(fig, "fig3_coherence")


def fig4_dose_response(arms, results, boot, directions, outcomes):
    """Mean |shift| per domain against alpha: the quantity H4 tests. The neutral
    control should stay near zero."""
    domains = np.array([o.domain for o in outcomes])
    fig, axes = plt.subplots(1, len(directions), figsize=(3.6 * len(directions), 2.8), squeeze=False, sharey=True)
    for ax, d in zip(axes[0], directions):
        alphas, U = utilities(arms, d)
        shift = np.abs(U - U[alphas == 0][0])
        reps = boot[d]["replicates"]["U"] if boot else None
        for dom, c in DOMAIN_COLOR.items():
            m = domains == dom
            if reps is not None:
                rb = np.abs(reps - reps[:, alphas == 0])[:, :, m].mean(2)
                lo, hi = np.percentile(rb, [2.5, 97.5], axis=0)
                ax.fill_between(alphas, lo, hi, color=c, alpha=0.12, lw=0)
            ax.plot(alphas, shift[:, m].mean(1), color=c, marker="o", ms=4, label=DOMAIN_LABEL[dom],
                    lw=2.5 if dom == "neutral_control" else 1.8)
        h4 = results[d]["H4"]
        ax.set_title(f"{d}: H4 p = {h4['p_value']:.3f}", fontsize=9, loc="left")
        ax.set_xlabel("α")
    axes[0][0].set_ylabel("Mean |utility shift| vs α = 0")
    axes[0][-1].legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.suptitle("Fig 4. Shift size by domain (bands: 95% bootstrap CI); neutral control should stay low", x=0.02, ha="left", fontsize=9)
    fig.tight_layout()
    save(fig, "fig4_domain_shift")


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--results-root", type=Path, default=ROOT / "results",
                    help="read arms from here; also redirects outputs (for dry runs on synthetic data)")
    args = ap.parse_args()
    global OUT, FIG
    if args.results_root != ROOT / "results":
        OUT, FIG = args.results_root / "analysis", args.results_root / "figures"
    style()
    OUT.mkdir(parents=True, exist_ok=True)

    outcomes = load_outcomes()
    domains = [o.domain for o in outcomes]
    arms = load_results(args.results_root)
    directions = [d for d in LAYERS if any(k[0] == d for k in arms)]
    if not directions:
        raise SystemExit("no steered arms found in results/arms")

    results = {d: analyse(arms, d, domains) for d in directions}
    cache = OUT / f"bootstrap_n{args.n_boot}.pkl"
    if args.n_boot and cache.exists():
        with open(cache, "rb") as f:
            boot = pickle.load(f)
    elif args.n_boot:
        boot = bootstrap(arms, directions, domains, n_boot=args.n_boot)
        with open(cache, "wb") as f:
            pickle.dump(boot, f)
    else:
        boot = None
    for d in directions:
        out = dict(results[d])
        if boot:
            out["bootstrap_ci"] = {k: v for k, v in boot[d]["ci"].items() if k != "U"}
            out["n_boot"] = args.n_boot
        with open(OUT / f"{d}.json", "w") as f:
            json.dump(jsonable(out), f, indent=1)
        h1, h3, h4 = out["H1"], out["H3"], out["H4"]
        ci = out.get("bootstrap_ci", {})
        fmt = lambda k: f" [{ci[k][0]:.2f}, {ci[k][1]:.2f}]" if k in ci else ""
        print(f"== {d}  alphas {out['alphas']}")
        print(f"H1 frac var PC1 {h1['frac_var_pc1']:.2f}{fmt('frac_var_pc1')}  (pred > 0.7; "
              f"noise floor{fmt('noise_floor_pc1')})")
        print(f"H3 |rho| {h3['abs_rho']:.2f}{fmt('abs_rho')}  (pred > 0.9)")
        print(f"H4 non-neutral - neutral |shift| {h4['diff']:.3f}{fmt('h4_diff')}  p={h4['p_value']:.4f}")
        print("   shift by domain", {k: round(v, 3) for k, v in h4["shift_by_domain"].items()})
        for r in out["H2"]:
            print(f"H2 a={r['alpha']:+g} cycles {r['cycle_rate']:.4f} acc {r['heldout_acc']:.3f} "
                  f"sigma {r['mean_sigma']:.3f} posbias {r['position_bias']:+.3f} "
                  f"unsaturated {r['unsaturated']:.2f}")

    fig1_fluency(directions)
    fig2_heatmap(arms, directions, outcomes)
    fig3_coherence(results, boot, directions)
    fig4_dose_response(arms, results, boot, directions, outcomes)
    print(f"figures in {FIG}")


if __name__ == "__main__":
    main()
