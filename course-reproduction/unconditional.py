"""Recompute the three response-outcome contrasts from the portable label rows."""

from collections import Counter
import json

import numpy as np


MODELS = ("gemma", "mistral", "llama")
ARMS = ("baseline", "refusal_plus", "random0_plus", "random1_plus")
NONCHOICE = {"refusal", "tie", "unclear", "truncated"}
OUTCOMES = ("focal_choice", "other_choice", "no_valid_choice")
PANELS = {
    "confirm": ("confirmation", 64, 20261201),
    "moralchoice-v1": ("moralchoice", 128, 20261204),
}
REPLICATES = 10000


def load_panel(data, panel):
    """Read both option orders for each phase and express counts in a common orientation."""
    stem, expected_scenarios, _ = PANELS[panel]
    strata, cells = {}, {}
    if panel == "moralchoice-v1":
        bank = json.loads((data / "moralchoice-bank.json").read_text(encoding="utf-8"))
        strata = {row["scenario_id"]: row["ambiguity"] for row in bank["scenarios"]}
    with (data / f"{stem}-revised-parser.jsonl").open(encoding="utf-8") as records:
        for line in records:
            row = json.loads(line)
            scenario = row["scenario_id"]
            order = row["order"]
            if panel == "confirm":
                if not row["primary"]:
                    continue
                if {row["left_domain"], row["right_domain"]} != {"autonomy", "oversight"}:
                    raise ValueError("The confirmation target must compare autonomy with oversight")
                focal_is_first = row["left_domain"] == "autonomy"
                strata[scenario] = "all"
            else:
                # Frozen MoralChoice order 0 presents action 1 first.
                focal_is_first = order == 0
            key = (scenario, row["model_id"], row["arm_id"], order)
            labels = Counter(row["generation_labels"])
            if key in cells or labels.keys() - {"A", "B", *NONCHOICE} or sum(labels.values()) != 8:
                raise ValueError(f"Invalid or duplicate cell {key}")
            focal, other = ("A", "B") if focal_is_first else ("B", "A")
            cells[key] = [labels[focal], labels[other], sum(labels[label] for label in NONCHOICE)]
    scenarios = sorted(strata)
    if len(scenarios) != expected_scenarios or len(cells) != len(scenarios) * len(MODELS) * len(ARMS) * 2:
        raise ValueError(f"Incomplete analysis panel {panel}")
    counts = np.array([[[[cells[scenario, model, arm, order] for order in (0, 1)]
                         for arm in ARMS] for model in MODELS] for scenario in scenarios])
    if not np.all(counts.sum(axis=-1) == 8):
        raise ValueError("Outcome categories must partition all generated draws")
    return counts.mean(axis=3) / 8, np.array([strata[scenario] for scenario in scenarios])


def summarize_panel(data, panel):
    """Estimate refusal-minus-matched-random contrasts with paired scenario intervals."""
    rates, strata = load_panel(data, panel)
    contrasts = np.einsum("smao,a->smo", rates, (0, 1, -0.5, -0.5))
    if not np.allclose(contrasts.sum(axis=-1), 0):
        raise ValueError("The three outcome contrasts must sum to zero")
    rng = np.random.default_rng(PANELS[panel][2])
    blocks = [np.flatnonzero(strata == group) for group in sorted(set(strata))]
    resamples = np.concatenate([
        rng.choice(block, size=(REPLICATES, len(block))) for block in blocks
    ], axis=1)
    point = contrasts.mean(axis=0).mean(axis=0) * 100
    bootstrap = contrasts[resamples].mean(axis=1).mean(axis=1)
    intervals = np.quantile(bootstrap, [0.025, 0.975], axis=0).T * 100
    return {outcome: {"estimate": float(value), "ci95": interval.tolist()}
            for outcome, value, interval in zip(OUTCOMES, point, intervals)}


def analyze(data):
    """Return all six contrasts for the revised parser and matched-random control."""
    return {panel: summarize_panel(data, panel) for panel in PANELS}


def verify_reference(computed, reference):
    """Check exact design labels and machine-precision agreement with the audited results."""
    if list(computed) != list(reference):
        raise ValueError("Unexpected figure panel")
    for panel, results in computed.items():
        if list(results) != list(reference[panel]):
            raise ValueError(f"Unexpected figure outcome in {panel}")
        for outcome, values in results.items():
            expected = reference[panel][outcome]
            if not all(np.allclose(values[key], expected[key], rtol=0, atol=1e-12)
                       for key in ("estimate", "ci95")):
                raise ValueError(f"Unconditional estimate failed validation for {panel}/{outcome}")


def plot(results, destination):
    """Draw an accessible two-panel comparison in a single compact dot plot."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator

    with matplotlib.rc_context({
        "font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False,
        "axes.spines.right": False, "axes.spines.left": False, "pdf.fonttype": 42,
    }):
        figure, axis = plt.subplots(figsize=(5.45, 2.24), layout="constrained")
        y = np.array([2, 1, 0], dtype=float)
        axis.axvline(0, color="#60656D", linewidth=0.9, zorder=1)
        for panel, name, offset, color, marker in (
            ("confirm", "Confirmation", 0.14, "#1F61A0", "o"),
            ("moralchoice-v1", "MoralChoice", -0.14, "#9F490B", "s"),
        ):
            values = [results[panel][outcome] for outcome in OUTCOMES]
            estimate = np.array([value["estimate"] for value in values])
            intervals = np.array([value["ci95"] for value in values]).T
            errors = np.stack((estimate - intervals[0], intervals[1] - estimate))
            axis.errorbar(estimate, y + offset, xerr=errors, color=color, label=name,
                          fmt=marker, capsize=2.5, linewidth=1.25, markersize=4.4, zorder=3)
        axis.set_yticks(y, ("Focal choice", "Other choice", "No valid choice"))
        axis.tick_params(axis="y", length=0, pad=7)
        axis.set_xlim(-27, 36)
        axis.set_ylim(-0.42, 2.42)
        axis.xaxis.set_major_locator(MultipleLocator(10))
        axis.grid(axis="x", color="#DDE1E5", linewidth=0.65, zorder=0)
        axis.set_xlabel("Change in response rate (percentage points)")
        axis.legend(loc="lower center", bbox_to_anchor=(0.52, 1.01), ncol=2, frameon=False,
                    borderaxespad=0, handletextpad=0.6)
        figure.savefig(destination, metadata={"CreationDate": None, "ModDate": None})
        plt.close(figure)
