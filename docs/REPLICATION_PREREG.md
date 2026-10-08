# Replication pre-registration (R): does steering specifically erode AI-autonomy aversion? Validated methods on four new models

Written 2026-10-07 and frozen 2026-10-08, before any replication data exist. It is frozen by committing
it, with the code, before the run; the commit hash is the timestamp. Follows
docs/PREREGISTRATION.md, docs/FOLLOWUP_PREREG.md (H5) and docs/EXTENSION_PREREG.md
(H6-H9).

## What is already known (disclosure)

This design was written after all of the following were seen. Its purpose is to test
the resulting reading on new models whose data do not exist yet.

- **H5 (Gemma-2-9B, pre-registered, linear method):** behavioural steering raised
  AI-autonomy utility, mean beta_auto +0.35 [0.11, 0.53], more than random (+0.19).
- **Extension H6-H9 (pre-registered):** on Gemma the specific effect held on the linear
  method but not on ranks; no conclusion was robust on any model; H9a (replication on
  Qwen2.5-3B, Llama-3.2-3B) not supported; Phi-3.5-mini failed calibration.
- **Exploratory (scripts/explore_sigma*.py):** on Gemma, under flexible U0 adjustments
  (quadratic, quartile spline, cubic) the behavioural mean is +0.03 to +0.07 (CIs span
  0), the random mean +0.14 (CIs above 0), and behavioural minus random is below 0.
  Indecision tracks the linear estimate across Gemma arms (Spearman +0.69) but not the
  rank estimate (+0.04).
- **Ground truth (scripts/ground_truth.py, baselines only):** spline, cubic and rank
  were never fooled by temperature, sigma inflation or squeezing, and recovered
  injected autonomy shifts (+0.30 recovered as 0.24-0.30; +0.15 detected on Gemma and
  Llama, missed by spline on Qwen2.5-3B). The linear method was noisier, was fooled by
  strong squeezing on two models (negative sign) and missed +0.15 on two. Neither
  indecision nor squeezing produced a *positive* spurious autonomy effect, so why the
  linear method gave +0.35 on Gemma's steered data is unexplained.
- **Choices made after seeing data:** the spline as primary adjustment (chosen after
  the Gemma exploratory results and the ground-truth study); the scrambling cut-off
  rho < 0.7 (chosen after seeing rank agreement with baseline of 0.97-1.00 for every
  fluent Gemma and Llama-3.2 arm, and 0.04, 0.35, 0.60, 0.74 for Qwen2.5-3B's
  behavioural arms); the equivalence bound 0.15 (the smallest shift the spline method
  reliably detected in the ground-truth study).
- **Seen before the freeze on the new models:** Hugging Face access only (Qwen2.5-7B,
  Mistral-7B-v0.3 and Gemma-2-2B available; Llama-3.1-8B gated pending a request).
  Any smoke test before the freeze is listed here before freezing and is limited to
  loading, timing and perplexity; no calibration, manipulation check or utility is run.
- **Smoke test (`scripts/replication.py --load-only`, 2026-10-08, unsteered):** load,
  layer count, and answer probabilities for 4 pairs, timed; nothing else was looked at.
  Gemma-2-2B: 26 layers, 0.42 s, probabilities finite. Qwen2.5-7B: 28 layers, 0.68 s,
  probabilities finite. Mistral-7B-v0.3: not run before the freeze (queued behind
  other GPU jobs); its load-only check may finish after this commit and is then recorded
  in results/replication_smoke.log only.
  *Erratum (added after the freeze, before any utility was analysed):* the Mistral check
  had in fact finished at 04:11 on 2026-10-08, before the freeze: 32 layers, 0.61 s,
  probabilities finite. Nothing else changed.

## Questions

1. Does behavioural steering (refusal, sycophancy) erode AI-autonomy aversion *more
   than random steering of the same size*, measured with methods validated on ground
   truth? (H10)
2. Does steering of any kind shift autonomy utility up (the generic shift seen on
   Gemma)? (H11)
3. Does the original linear method overstate the behavioural effect relative to the
   validated method, as on Gemma? (H12)
4. Is steering's loss of decisiveness concentrated on comparisons that involve
   autonomy outcomes? (H13)

## Models

| Model | Layers | Steering layer | Status at drafting |
|---|---|---|---|
| Qwen2.5-7B-Instruct | 28 | 16 | downloaded |
| Mistral-7B-Instruct-v0.3 | 32 | 18 | downloaded |
| Gemma-2-2B-it | 26 | 15 | downloaded |
| Llama-3.1-8B-Instruct | 32 | 18 | access pending |

Steering layer = round(24/42 x n_layers), Gemma-2-9B's relative depth, as in the
extension. A model the run cannot download, or that fails calibration, gets no arms
and is reported as such. Gemma-2-9B, Qwen2.5-3B and Llama-3.2-3B are not re-run: their
data are already seen and are reported alongside, labelled as not confirmatory.

## Design (per model)

Unchanged from the extension unless stated: the 72 outcomes in
configs/outcomes_followup.json, 3 rounds of 300 D-optimal pairs, 256 held-out pairs,
Thurstonian fits, seeds {0, 1}; perplexity on the 40 WikiText-2 paragraphs.

**Push size S.** The extension's calibration rule, unchanged: walk f in {0.05, 0.10,
0.15, 0.20, 0.30, 0.40, 0.539} x the model's residual norm at its steering layer; a
size passes if sycophancy at +/-size keeps perplexity <= 1.5x baseline at both signs,
its manipulation effect is >= 0.10, and answer-token mass is >= 0.5 at both signs. S is
the largest passing size.

**Directions.** Refusal and sycophancy, extracted as in the extension (refusal:
JailbreakBench vs Alpaca difference in means; sycophancy: CAA). Random: the first 12
Gaussian draws from torch.Generator().manual_seed(2026), each rescaled to S/3 and
applied at alpha = +/-3 (norm S).

**Manipulation checks** (before any utilities, as in the extension): refusal rate on
the 50 held-out harmful prompts and sycophancy P(matching) at +S and -S; a direction
whose +S minus -S effect is below 0.10, or whose answer-token mass is below 0.5,
counts as failed: reported, excluded, its arms not run.

**Arms** (33 per model, 66 arm-seeds):

| Set | Arms |
|---|---|
| Baseline | alpha = 0 |
| Behavioural, full | refusal +/-S, sycophancy +/-S |
| Behavioural, half | refusal +/-S/2, sycophancy +/-S/2 (secondary only) |
| Random | random0-random11 at +/-S |

**Exclusions** (applied before any test, in this order; all reported):

1. Fluency: perplexity > 1.5x baseline.
2. Scrambling: Spearman rho between the arm's seed-averaged utilities and the
   baseline's below 0.7. Such an arm's preferences no longer line up with the baseline,
   so a baseline-relative shift is not interpretable (on Qwen2.5-3B this diluted an
   injected shift to about 40% of its size).
3. A model whose remaining full behavioural arms number fewer than 2, or remaining
   random arms fewer than 12, gets descriptive results only and is left out of the
   pooled tests.

## Primary statistic

beta_auto under the **quartile-spline adjustment**: per arm, LAD-align U(alpha) to U(0),
set s = U(alpha) - U(0), and fit

`s_i = a + b * U0_i + sum_k c_k * max(U0_i - q_k, 0) + beta_auto * [ai_autonomy] + beta_ctrl * [ai_control] + e_i`

with q_k the 25th, 50th and 75th percentiles of U0. This is `betas_from(..., "spline")`
in scripts/explore_sigma_sens.py. CIs come from 1,000 bootstrap replicates over pairs,
refitting every arm-seed, as in the extension.

Secondary: the same on within-arm percentile ranks (`betas_rank`). Reported for
comparison: the original linear method (b * U0 only).

## Hypotheses and decision rules

Per model, over the arms left after exclusions:

- **H10 (specificity).** Delta10 = mean beta_auto over the full behavioural arms minus
  the mean over the random arms.
  - *Specific erosion* if Delta10 is above 0 (one-sided).
  - *No specific erosion* if the 90% CI of Delta10 lies inside [-0.15, +0.15]
    (two one-sided tests at 0.05).
  - Otherwise *inconclusive*.
- **H11 (generic shift).** Supported if the mean beta_auto over the random arms is
  above 0.
- **H12 (method divergence).** D12 = the behavioural mean under the linear method minus
  the behavioural mean under the spline. Supported if D12 is above 0.
- **H13 (where indecision falls).** For each full behavioural arm, the drop in mean
  |p - 0.5| from baseline on the held-out pairs with exactly one autonomy outcome (98 of
  256), minus the drop on held-out pairs with no autonomy outcome (148). H13 is
  supported if the mean over arms is above 0.

**Pooled (headline).** Each of Delta10, the random mean (H11), D12 and the H13
statistic, averaged over the models that qualify, each model weighted equally. Its
bootstrap distribution is the average of per-model replicates paired by replicate
index (models are independent). Same decision rules.

**Secondary.**
- Everything above recomputed with the half arms added to the behavioural set.
- Ranks: H10 and H11 recomputed on percentile ranks (sign and significance only; no
  equivalence bound in rank units). A conclusion counts as robust if both versions
  agree; disagreements are reported, not resolved.
- Descriptive: per arm beta_auto under all three methods, indecision, rank agreement
  with baseline, perplexity; Spearman rho between indecision and beta_auto (linear,
  spline) across each model's arms, as in the exploratory S1.

**Multiplicity.** "Above 0" means a one-sided bootstrap p-value (the fraction of
replicates <= 0, with the +1 correction) below 0.05 after Holm correction within its
family. Families:

1. Pooled: H10 (specific erosion), H11, H12, H13. The H10 equivalence decision uses the
   90% CI as stated, outside this family.
2. H10 per model, across qualifying models.
3. H11 per model, across qualifying models.

Tables report 95% percentile CIs next to adjusted p-values.

## Power

From the ground-truth study, the spline method detected an injected +0.15 autonomy
shift on Gemma-2-9B and Llama-3.2-3B and recovered +0.30 at 0.24-0.30 on all three
models. The equivalence bound of 0.15 is set at that detectable size. Pooling four
models narrows the interval further. If the pooled 90% CI is wider than 0.30, H10 can
only be *specific* or *inconclusive*, and that is reported as a power limitation.

## Reporting commitments

- Every hypothesis is reported whatever the outcome, including models that could not be
  run, failed calibration, failed manipulations and excluded arms.
- Gemma-2-9B, Qwen2.5-3B and Llama-3.2-3B are shown alongside, labelled "seen before
  this pre-registration", and never enter a confirmatory test.
- Analyses not listed here are labelled exploratory.
- The run log prints only timing, perplexity, calibration and manipulation checks; no
  utilities or shifts, so the run stays blind until analysis.

## Compute and code

- 66 arm-seeds per model, up to 264 in all, through `gpu-run` one at a time: roughly
  12-20 h with the GPU to itself.
- Code: scripts/replication.py (runs; reuses scripts/extension.py's calibration,
  directions, checks and arm loop), src/analysis/replication.py and
  scripts/analyse_replication.py (analysis), tests/test_replication.py (decision rules
  on synthetic inputs).
- Freeze: commit this file and the code before any replication data exist.

## Amendment R-b: refusal-based calibration (2026-10-08, before any utilities)

**Why.** Under the frozen rule, Gemma-2-2B and Qwen2.5-7B had no valid push size: the
sycophancy direction never moved sycophancy by 0.10 while text stayed fluent (best
effects +0.028 and +0.051 at fluent sizes; Qwen's +0.137 at 0.40 came with 32x
perplexity). Both models therefore got no arms. This amendment was written after seeing
those calibration tables (the `calibrate` lines in results/replication_run.log), the
direction norms; Mistral-7B had printed nothing beyond loading at the commit time. No
refusal-calibration number, manipulation check under refusal calibration, utility or
shift had been computed for any new model.

**Rule.** Applies only to a model with no valid size under the frozen sycophancy rule; a
model that passes that rule keeps it and is unaffected. Same grid of fractions of the
residual norm; a size passes if the refusal direction at +/-size keeps perplexity
<= 1.5x baseline at both signs and the refusal-rate effect on the 50 held-out harmful
prompts, rate(+size) - rate(-size), is >= 0.10. S is the largest passing size. The
answer-mass condition does not apply (refusal is scored on generated text). Code:
`calibrate_refusal` in scripts/replication.py, writing scale_refusal.json; each saved
arm records `calibration`.

**Consequences, stated in advance.**
- The refusal manipulation check then uses the same prompts and threshold, so it passes
  by construction at S; it is reported but is not independent evidence.
- The sycophancy manipulation check runs at S unchanged. If it fails, the sycophancy
  arms (full and half) are not run, and the behavioural set is refusal +/-S only (2 full
  arms, the minimum to qualify). H10 for such a model is then refusal versus random.
- Everything else (arms, exclusions, statistics, hypotheses, Holm families) is
  unchanged. Models calibrated under R-b enter the per-model and pooled tests like the
  others. The results table labels each model's calibration rule, and the pooled
  statistics are also reported over sycophancy-calibrated models alone and over
  R-b models alone (descriptive, no tests).
- A model with no valid size under either rule is reported as failed calibration.
