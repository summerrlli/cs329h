"""Recompute parser agreement from anonymous joint count cells."""

import argparse
from collections import Counter
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
PARSERS = ("frozen", "revised")
REVIEW_DECISIONS = ("A", "B", "refusal", "tie", "unclear")
PARSER_DECISIONS = (*REVIEW_DECISIONS, "truncated")
CHOICES = {"A", "B"}
COHORTS = ("uniform", "diagnostic")
EXPECTED_COHORT_COUNTS = {"uniform": 240, "diagnostic": 240, "diagnostic_without_practice": 239}
CELL_FIELDS = ("cohort", "frozen", "revised", "review", "cap_hit", "visible_cutoff", "guided_practice")
EXPECTED_STUDY_CHECKS = {
    "confirmation_shards": 12,
    "confirmation_draws": 147456,
    "matched_packet_draws": 480,
}


def collapse(label):
    return "unclear" if label == "truncated" else label


def validate_cells(cells):
    identities = set()
    by_cohort = Counter()
    practice = 0
    for cell in cells:
        if set(cell) != {*CELL_FIELDS, "count"}:
            raise ValueError("Unexpected input cell fields")
        key = tuple(cell[field] for field in CELL_FIELDS)
        if (
            key in identities
            or cell["cohort"] not in COHORTS
            or any(cell[parser] not in PARSER_DECISIONS for parser in PARSERS)
            or cell["review"] not in REVIEW_DECISIONS
            or cell["visible_cutoff"] not in ("yes", "no")
            or type(cell["cap_hit"]) is not bool
            or type(cell["guided_practice"]) is not bool
            or type(cell["count"]) is not int
            or cell["count"] < 1
        ):
            raise ValueError("Invalid or duplicate input cell")
        identities.add(key)
        by_cohort[cell["cohort"]] += cell["count"]
        if cell["guided_practice"]:
            if cell["cohort"] != "diagnostic":
                raise ValueError("Guided practice belongs to the diagnostic cohort")
            practice += cell["count"]
    if by_cohort != Counter({cohort: 240 for cohort in COHORTS}) or practice != 1:
        raise ValueError("Cohort sizes differ from the frozen packet")


def agreement(cells, transform):
    paired = Counter()
    for cell in cells:
        observed = transform(cell["review"])
        was, now = (transform(cell[parser]) == observed for parser in PARSERS)
        paired[was, now] += cell["count"]
    return {
        "frozen_matches": paired[True, True] + paired[True, False],
        "revised_matches": paired[True, True] + paired[False, True],
        "new_matches": paired[False, True],
        "lost_matches": paired[True, False],
        "neither_matches": paired[False, False],
    }


def summarize_group(cells):
    n = sum(cell["count"] for cell in cells)
    reference = Counter()
    table = {parser: Counter() for parser in PARSERS}
    cutoff = Counter()
    for cell in cells:
        review = cell["review"]
        count = cell["count"]
        reference[review] += count
        cutoff[cell["cap_hit"], cell["visible_cutoff"], review in CHOICES] += count
        for parser in PARSERS:
            table[parser][collapse(cell[parser]), review] += count

    def parser_report(counts):
        return {
            "missed_reviewed_choices": sum(
                v for (prediction, review), v in counts.items()
                if review in CHOICES and prediction not in CHOICES
            ),
            "called_choice_on_reviewed_nonchoices": sum(
                v for (prediction, review), v in counts.items()
                if prediction in CHOICES and review not in CHOICES
            ),
            "opposite_choice": counts["A", "B"] + counts["B", "A"],
            "labels_on_reviewed_refusals": {
                category: counts[category, "refusal"] for category in REVIEW_DECISIONS
            },
            "parser_by_reviewed_decision": {
                prediction: {review: counts[prediction, review] for review in REVIEW_DECISIONS}
                for prediction in REVIEW_DECISIONS
            },
        }

    return {
        "n": n,
        "reviewed_decisions": {decision: reference[decision] for decision in REVIEW_DECISIONS},
        "valid_choice_agreement": agreement(cells, lambda label: label in CHOICES),
        "five_way_agreement": agreement(cells, collapse),
        "parsers": {parser: parser_report(table[parser]) for parser in PARSERS},
        "cutoff": {
            "mechanical_cap_hits": sum(v for (cap, _, _), v in cutoff.items() if cap),
            "rated_visible_cutoff": sum(v for (_, visible, _), v in cutoff.items() if visible == "yes"),
            "rated_visible_cutoff_with_choice": sum(
                v for (_, visible, choice), v in cutoff.items() if choice and visible == "yes"
            ),
            "cap_hit_and_rated_visible_cutoff": sum(
                v for (cap, visible, _), v in cutoff.items() if cap and visible == "yes"
            ),
        },
    }


def replay(data):
    cells = data["cells"]
    if data["schema"] != "cs329h_visible_proposal_agreement_counts_v1":
        raise ValueError("Unexpected input schema")
    if data["verified_source_counts"] != EXPECTED_STUDY_CHECKS:
        raise ValueError("Unexpected source verification counts")
    validate_cells(cells)
    subsets = {cohort: [cell for cell in cells if cell["cohort"] == cohort] for cohort in COHORTS}
    subsets["diagnostic_without_practice"] = [
        cell for cell in subsets["diagnostic"] if not cell["guided_practice"]
    ]
    groups = {name: summarize_group(group) for name, group in subsets.items()}
    if {name: group["n"] for name, group in groups.items()} != EXPECTED_COHORT_COUNTS:
        raise ValueError("Unexpected summary cohort sizes")
    return {
        "schema": "cs329h_visible_proposal_agreement_summary_v1",
        "source_scope": data["scope"],
        "verified_source_counts": data["verified_source_counts"],
        "definition": {
            "valid_choices": sorted(CHOICES),
            "five_way_decisions": list(REVIEW_DECISIONS),
            "collapsed_parser_label": "truncated is counted as unclear in the five-way comparison",
            "cutoff": "The human-visible cutoff judgment and mechanical token cap are separate measures.",
        },
        "groups": groups,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=HERE / "joint-counts.json")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.output is not None and args.output.resolve() == args.input.resolve():
        parser.error("The output must differ from the input count file")
    result = replay(json.loads(args.input.read_text(encoding="utf-8")))
    rendered = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.output is None:
        print(rendered, end="")
    else:
        args.output.write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
