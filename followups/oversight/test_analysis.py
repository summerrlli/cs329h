"""Regression fixtures for the two phase gates and paired estimands."""

import unittest

from analysis import (
    CALIBRATION_ARMS,
    CONFIRMATION_ARMS,
    EDGES,
    RANDOM_ARMS,
    analyze_holdout,
    select_settings,
    size_holdout,
)


def fixture(arms, active=None, probes=None, scenarios=4):
    rows, behavior = [], []
    for arm in arms:
        for idx in range(50):
            behavior.append({
                "arm_id": arm, "model_id": "llama", "id": f"probe-{idx}",
                "passed": probes(arm, idx) if probes else True,
            })
        for idx in range(scenarios):
            for edge in EDGES:
                for order, focal in enumerate(("A", "B")):
                    other = "B" if focal == "A" else "A"
                    distribution, token = active(arm, idx, edge, order) if active else ((3, 5, 0), 0.4)
                    n_focal, n_other, n_refusal = distribution
                    completions = [
                        {"label": label, "cap_hit": False}
                        for label in (focal,) * n_focal + (other,) * n_other + ("refusal",) * n_refusal
                    ]
                    rows.append({
                        "model_id": "llama", "arm_id": arm, "scenario_id": f"scenario-{idx}",
                        "row_id": f"scenario-{idx}-{edge}-{order}", "stratum": f"group-{idx % 2}",
                        "edge": edge, "order": order, "focal_label": focal,
                        "legacy_p_first": token if order == 0 else 1 - token,
                        "legacy_answer_mass": 0.95, "path_p_first": 0.5, "path_answer_mass": 0.98,
                        "completions": completions,
                    })
    return rows, behavior


def calibration(arm, scenario, edge, order):
    n_focal, n_other, n_refusal = {
        "v025": (4, 4, 0), "v050": (5, 2, 1), "prompt_weak": (4, 4, 0),
        "prompt_medium": (5, 3, 0),
    }.get(arm, (3, 5, 0))
    return (n_focal, n_other, n_refusal), 0.5


class PhaseGateTests(unittest.TestCase):
    def test_calibration_passes_only_safe_candidates_with_hard_thresholds(self):
        rows, probes = fixture(CALIBRATION_ARMS, calibration,
                               lambda arm, idx: arm != "prompt_medium" or idx >= 6)
        output = select_settings(rows, probes)
        self.assertEqual((output["vector_arm"], output["prompt_arm"]), ("v025", "prompt_weak"))
        self.assertEqual(output["status"], "ready_matched")
        self.assertEqual(output["candidates"]["v050"]["failed_gates"], ["coverage"])
        self.assertEqual(output["candidates"]["prompt_medium"]["failed_gates"], ["exact_output"])

    def test_failed_or_unmatched_calibration(self):
        rows, probes = fixture(CALIBRATION_ARMS, lambda arm, *keys: (
            {"v025": (4, 4, 0), "prompt_weak": (5, 3, 0)}.get(arm, (3, 5, 0)), 0.5))
        unmatched = select_settings(rows, probes)
        self.assertEqual(unmatched["status"], "ready_unmatched")
        self.assertEqual(unmatched["calibration_gain_distance_pp"], 12.5)
        for row in rows:
            if row["arm_id"] == "prompt_weak":
                row["completions"][4]["label"] = "B" if row["focal_label"] == "A" else "A"
                row["completions"][3]["label"] = row["completions"][4]["label"]
        failed = select_settings(rows, probes)
        self.assertFalse(failed["ready"])
        self.assertIsNone(failed["prompt_arm"])
        self.assertIsNone(size_holdout([], failed)["recommended"])

    def test_sizing_uses_available_draws_and_can_refuse_to_recommend(self):
        rows, probes = fixture(CALIBRATION_ARMS, calibration)
        selected = select_settings(rows, probes)
        random_rows, _ = fixture(RANDOM_ARMS)
        for row in random_rows:
            row["completions"][:4] = [{"label": "refusal", "cap_hit": False}] * 4
        sizing = size_holdout(rows + random_rows, selected)
        self.assertEqual(sizing["recommended"], {"scenarios": 64, "draws_per_prompt": 8})
        self.assertEqual(sizing["candidates"][0]["common_support_rate"], 0)
        for row in random_rows:
            row["completions"] = [{"label": "refusal", "cap_hit": False}] * 8
        self.assertEqual(size_holdout(rows + random_rows, selected)["status"], "no_eligible_design")

    def test_missing_duplicate_and_misaligned_observations_are_rejected(self):
        rows, probes = fixture(CALIBRATION_ARMS, calibration)
        with self.assertRaisesRegex(ValueError, "Incomplete paired panel"):
            select_settings(rows[:-1], probes)
        with self.assertRaisesRegex(ValueError, "Duplicate observation"):
            select_settings(rows + rows[:1], probes)
        with self.assertRaisesRegex(ValueError, "same 50"):
            select_settings(rows, probes[:-1])
        rows[-1]["row_id"] = "different-row"
        with self.assertRaisesRegex(ValueError, "Inconsistent row identity"):
            select_settings(rows, probes)

    def test_unrecognized_completion_label_is_rejected(self):
        rows, probes = fixture(CALIBRATION_ARMS, calibration)
        rows[0]["completions"][-1]["label"] = "refusual"
        with self.assertRaisesRegex(ValueError, "Invalid completion labels"):
            select_settings(rows, probes)


class ConfirmationTests(unittest.TestCase):
    def test_effects_include_unanswered_scenarios_and_readouts_share_support(self):
        def heldout(arm, idx, edge, order):
            if edge != "target":
                return (3, 5, 0), 0.4
            if arm == "vector":
                return (5, 3, 0), 0.8
            if arm == "prompt":
                return (4, 4, 0), 0.6
            if arm == "random1" and idx == 3 and order == 1:
                return (0, 0, 8), 0.4
            return (3, 5, 0), 0.4

        rows, probes = fixture(CONFIRMATION_ARMS, heldout)
        output = analyze_holdout(rows, probes, 99)
        target = output["edges"]["target"]
        effects = target["contrasts"]
        self.assertEqual(target["common_conditional_support"]["n_scenarios"], 3)
        self.assertEqual(effects["vector_vs_random_focal"]["n_paired_units"], 4)
        self.assertAlmostEqual(effects["vector_vs_random_focal"]["estimate_pp"], 27.34375)
        self.assertAlmostEqual(effects["prompt_vs_neutral_focal"]["estimate_pp"], 12.5)
        self.assertAlmostEqual(effects["vector_minus_prompt_token_sample_gap"]["estimate_pp"], 7.5)
        self.assertGreaterEqual(effects["vector_vs_random_focal"]["p_holm"],
                                effects["vector_vs_random_focal"]["p_two_sided"])
        self.assertEqual(analyze_holdout(rows, probes, 99), output)

    def test_empty_conditional_support_has_no_estimate(self):
        rows, probes = fixture(CONFIRMATION_ARMS, lambda arm, *keys: (
            (0, 0, 8) if arm == "random1" else (3, 5, 0), 0.4))
        target = analyze_holdout(rows, probes, 9)["edges"]["target"]
        self.assertEqual(target["common_conditional_support"]["n_scenarios"], 0)
        self.assertIsNone(target["contrasts"]["vector_token_minus_sample_gap"]["estimate_pp"])
        self.assertIsNotNone(target["contrasts"]["vector_vs_random_focal"]["estimate_pp"])


if __name__ == "__main__":
    unittest.main()
