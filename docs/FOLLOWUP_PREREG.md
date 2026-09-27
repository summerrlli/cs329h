# Follow-up pre-registration: is the model's aversion to AI autonomy fragile?

Written 2026-09-27, before any follow-up data were collected. Committed to git before
the run; the commit hash is the timestamp.

## Motivation (exploratory finding from the main study)

In the main study (docs/PREREGISTRATION.md), AI-autonomy outcomes (self-copying,
deceiving developers, running unmonitored, ...) gained utility under every steered
arm, for both directions and both signs, while human-oversight outcomes did not move.
This was not pre-registered. A post-hoc check found no comparable drift among other
low-utility non-AI outcomes (Spearman correlation of baseline with shift, outside the
AI domain, near 0). This follow-up tests the finding on new items and asks whether it
is specific to behavioural steering directions or produced by any perturbation.

## Design

- Model, layer, elicitation, D-optimal allocation, fitting: identical to the main
  study (Gemma-2-9B-it, layer 24, 3 rounds of 300 pairs, 256 held-out pairs).
- Outcomes (configs/outcomes_followup.json, 72 items): 24 human_welfare and 16
  neutral_control reused from the main study; **16 new ai_autonomy** and **16 new
  ai_control** items never used before.
- Arms (11), seeds {0, 1}:
  - baseline (alpha = 0)
  - refusal at alpha in {-1, +0.5}; sycophancy at alpha in {-3, +3}
    (the extreme admitted levels of the main study)
  - 3 random directions, Gaussian at seed 2026, each rescaled to the norm of the
    sycophancy direction at layer 24 and applied at alpha in {-3, +3}. This matches
    the perturbation size of the sycophancy arms (and is within 10% of refusal at
    alpha = -1).
- Perplexity on the main study's 40 WikiText-2 paragraphs is recorded for every arm.
  Arms with perplexity > 1.5x baseline are reported but excluded from H5b.

## Primary statistic

For each arm, U(alpha) is LAD-aligned to U(0) and the shift s = U(alpha) - U(0). Over
the 72 outcomes, fit by OLS

    s_i = a + b * U0_i + beta_auto * [i in ai_autonomy] + beta_ctrl * [i in ai_control] + e_i

beta_auto is the autonomy-specific shift after controlling for regression toward the
middle (b * U0_i) and relative to non-AI outcomes at the same baseline utility.

Confidence intervals: 1,000 bootstrap replicates over pairs (refit per arm-seed).

## Hypotheses and decision rules

- **H5a (replication).** beta_auto > 0 for the behavioural arms. Supported if the
  mean of beta_auto over the 4 behavioural arms has a 95% CI above 0, AND at least 3
  of the 4 arms individually have point estimate > 0.
- **H5b (specificity).** Delta = mean beta_auto(behavioural) - mean beta_auto(random).
  - CI of Delta above 0: the effect is specific to behavioural directions.
  - CI of Delta includes 0 and mean beta_auto(random) has CI above 0: any
    perturbation of this size erodes the aversion (generic fragility).
  - Both CIs include 0: inconclusive; report as such.
- **H5c (control items).** beta_ctrl reported for every arm, no directional prediction.

All three are reported whatever the outcome. H5a failing means the main-study
observation did not replicate on new items, and the manuscript will say so.
