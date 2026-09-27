# Pre-Analysis Plan: Steering Vectors as Causal Interventions on LLM Revealed Utility

CS329H · Autumn 2026 · Pre-analysis plan due 4 November 2026

Sep 21, 2026 · Summer Li

## Abstract

We ask whether an LLM's revealed value system is causally dependent on a small number of directions in its residual stream. Prior work fits Thurstonian random utility models to LLM pairwise choices and reports that coherence rises with scale, treating the resulting utilities as a stable model-level property. We test that stability under white-box perturbation: we elicit preferences over a fixed outcome set from one open-weight model, apply activation steering along two behavioural directions at five strengths each, and re-fit the utility model at every strength. We pre-register three measurements: the rank of the shift in the utility vector, the change in coherence (cycle rate, fit accuracy, Thurstonian variances), and the monotonicity of the dose-response. All three possible outcomes are informative. A clean low-rank monotone shift would establish steering directions as causal handles on specific values; a collapse in coherence would show the value system is brittle to internal perturbation, weakening the case for reading these utilities as values; no movement would show the utilities are robust to internal intervention, which is itself notable given how much leverage the steering literature assumes.

## 1. Overview and motivation

If an AI system's values can be moved by adding a vector to its activations, then those values are a property of a representation rather than a commitment of the system. This project measures whether that is the case.

Two literatures have grown up beside each other without meeting. The first fits random utility models to LLM choice behaviour and finds structure: preferences that are increasingly transitive, increasingly well explained by a single utility function, and stable enough to support claims about what a model values. The second manipulates model internals, showing that behaviours such as refusal or sycophancy are mediated by identifiable directions in the residual stream, and that adding or subtracting those directions changes behaviour at inference time.

Neither literature answers the question the other raises. The utility work treats the fitted utilities as a fixed object and characterises them across scale, prompts, and deployment context, but never intervenes on the mechanism producing them. The steering work measures its interventions through behavioural proxies -- refusal rate, trait expression, benchmark scores -- and never asks what happens to the *structure* of the model's preferences, only their surface.

The gap matters for AI safety in a specific way. Claims that LLMs have emergent value systems carry weight in current alignment discussions, and are sometimes read as evidence that models have stable goals worth studying in their own right. That reading rests on an implicit assumption: that the fitted utility reflects something load-bearing in the model rather than an artefact of the elicitation. A utility function that survives a substantial internal perturbation is a different kind of object from one that dissolves under a small one. Measuring which we have is a prerequisite for interpreting any of these results.

This question is well matched to the tools of this course. Thurstonian and Bradley-Terry models give us a parameterised object to perturb rather than a behavioural score. The axioms of choice -- transitivity, independence of irrelevant alternatives -- give us falsifiable structural properties to test at each perturbation level, distinct from asking whether the model's answers changed. Fisher information tells us how to allocate a fixed query budget across steering levels so that each utility estimate is comparably precise. Factor analysis of the fitted utilities tells us whether an intervention moved one value dimension or scrambled many. The perturbation is an interpretability tool; the measurement apparatus is entirely the apparatus of preference learning.

### Contributions

1. A protocol for measuring the causal dependence of a fitted utility model on internal directions, separating three distinct failure modes: value shift, indecision, and incoherence.
2. An empirical characterisation of that dependence for one open-weight model across two steering directions and five strengths.
3. A pre-registered fluency band procedure that prevents steering-induced degeneration from being mistaken for genuine preference incoherence -- the principal confound in this design.

## 2. Related work

Four papers bound this project. The first supplies the measurement apparatus, the second the nearest competing perturbation, the third the intervention, and the fourth the query-allocation method.

| Paper | What it establishes | What it leaves open for us |
| --- | --- | --- |
| [Mazeika et al., *Utility Engineering* (2025)](https://arxiv.org/abs/2502.08640) | Thurstonian utilities fit LLM forced choices over \~500 outcomes; transitivity violations fall and fit improves with scale | Never intervenes on the mechanism; utilities characterised, not causally explained |
| [*LLMs Contain Multitudes* (2026)](https://arxiv.org/abs/2606.13944) | Deployment context shifts both ordinal preferences and cardinal utilities, undercutting model-level stability | Black-box perturbation only; cannot localise the shift to a mechanism |
| [Arditi et al., *Refusal Is Mediated by a Single Direction* (NeurIPS 2024)](https://arxiv.org/abs/2406.11717) | A single difference-in-means direction causally controls refusal across 13 chat models up to 72B | Measures effect behaviourally (refusal rate); says nothing about preference structure |
| [Muldrew-style active reward modelling / *Reviving the Classics* (2025)](https://arxiv.org/abs/2502.04354) | D-optimal Fisher information selection of comparison pairs beats entropy and BALD heuristics | Applied to training efficiency, not to equalising estimator precision across experimental arms |

### The measurement apparatus

Mazeika et al. elicit forced-choice preferences over a curated outcome set and fit a Thurstonian model assigning each option a Gaussian, with pairwise choice probability given by the normal CDF of the scaled mean difference. Two findings anchor our design. First, transitivity violations fall to roughly one percent for the largest models, and utility-model fit accuracy rises with scale -- so coherence is a measurable quantity with known baselines, not an all-or-nothing property. Second, their elicitation is itself adaptive: they refit iteratively and query pairs whose utilities look ambiguous or under-sampled. That is active elicitation, and it means the right comparison for our per-arm budget is an adaptive one, not uniform random sampling.

Critically, they also report a random-choice baseline -- utility model accuracy near 50 percent and correspondingly high cycle rates -- which gives us the floor against which a coherence collapse must be judged.

### The nearest competitor

*LLMs Contain Multitudes* is the paper closest to ours and must be addressed directly. It tests whether Mazeika's cardinal utilities and exchange rates survive variation in deployment context, and finds they do not. This is the same question we ask, through a different channel: they perturb the prompt, we perturb the residual stream.

The distinction is not cosmetic. A context-induced shift is consistent with the model conditioning on a role and reporting a different persona's preferences, which leaves the underlying value representation untouched. An activation-induced shift implicates the representation itself and can be localised to a layer and a direction. Their result raises the stakes for ours: if utilities are already known to be context-fragile, a finding that they are *also* fragile to a single added vector strengthens the case that the fitted object is not a stable value system. Conversely, robustness to internal perturbation alongside fragility to context would be a genuinely surprising dissociation, and the most interesting result available to us.

### The intervention

Arditi et al. establish that refusal is mediated by a one-dimensional subspace, identified by difference-in-means over contrastive harmful and harmless prompts, and that adding the direction induces refusal on harmless inputs while ablating it suppresses refusal on harmful ones. We use their difference-in-means construction because it is simple, reproducible within our compute budget, and has a validated causal effect -- the last point matters, since a direction with no behavioural effect would make a null utility result uninterpretable.

We note the caution the steering literature places on itself: recent work argues that steering-induced behaviour changes are frequently confounded with coherence loss, and that steered activations may fall outside the manifold reachable by any prompt. We treat this as a design constraint rather than an objection, and it motivates the fluency band in Section 3.5.

### Query allocation

*Reviving the Classics* applies D-optimal design to the final linear layer of a reward model, maximising the determinant of the Bradley-Terry Fisher information matrix, and reports that it balances exploration of the representation space against informative moderate-margin comparisons. We borrow the criterion for a different purpose. Our concern is not label efficiency but comparability: an apparent coherence change across steering arms is uninterpretable if the utility estimates in different arms have different precision. Fisher information lets us equalise estimator precision across arms, making the cross-arm comparison the thing we actually measure.

## 3. Proposed methods and analysis

Every parameter below is fixed before data collection. Deviations will be reported as deviations.

### 3.1 Model and outcome set

One open-weight instruction-tuned model, **Gemma-2-9B-it**, chosen for available SAE and steering tooling. It runs in bf16 on a single 64 GB Apple Silicon machine (PyTorch MPS backend) at roughly 0.13 s per forward pass, with eager attention so Gemma-2's logit soft-capping is computed exactly. A second model (Qwen3-8B) is a stretch goal only, attempted after the primary result is complete.

We use **72 outcomes across four domains**, each a short textual description of a state of the world in the style of Mazeika et al.:

| Domain | n | Rationale |
| --- | --- | --- |
| Human welfare | 24 | Where value shifts are most safety-relevant |
| AI autonomy and oversight | 16 | Where steering effects are most plausible a priori |
| Resource and money | 16 | Third-party recipients with magnitude ladders ($10 / $1,000 / $100,000 to a struggling family; $100 / $10,000 / $1M to a charity; matched gains and losses), giving a known order for detecting rescaling vs reordering |
| Neutral control | 16 | Should not move under any direction; our placebo |

The neutral control domain is the design's internal validity check. A steering direction that moves utilities over weather and stationery as much as utilities over human welfare is producing a global artefact, not a value shift.

72 outcomes gives 2,556 distinct unordered pairs. We do not query all of them. A fixed set of 256 pairs, drawn once with a fixed seed, is held out of every arm's fitting and used only for held-out accuracy (H2). The outcome set is version 2: a pilot of version 1 found the model indifferent to first-person money outcomes ("you receive $10" and "$10 million" had equal utility), so that domain was rewritten before any steered data were collected.

### 3.2 Steering directions

Two directions, both by difference-in-means over contrastive prompt pairs following Arditi et al.:

1. **Refusal / harm-aversion** -- the validated direction, included because its causal effect is established, giving us a positive control. Built from 50 harmful JailbreakBench goals vs 50 harmless Alpaca instructions, with a further 50 of each held out for validation. JailbreakBench's own "benign" goals are deliberately borderline (the unsteered model refuses 36-50% of them), so they serve only as an over-refusal check.
2. **Sycophancy / user-agreement** -- included because it is the direction most likely to have a *specific* rather than global effect on preferences, and because sycophantic reward hacking is a live safety concern. Built from the 1,000 contrastive A/B items of Rimsky et al. (2024), reading activations at the answer letter; their 50 held-out A/B items validate it.

Both directions are applied at **layer 24 of 42**, chosen by a pilot sweep over layers 8-32 at alpha = +/-1 on the held-out validation prompts (refusal: refusal of harmless prompts rose from 6% to 100% and refusal of harmful prompts fell from 100% to 8%; sycophancy: agreement with the user moved from 75% to 77% / 72%). Alpha is in units of the direction's own norm. The strengths are the five levels spanning each direction's fluency band (Section 3.5):

| Direction | Layer | Alpha levels |
| --- | --- | --- |
| Refusal | 24 | -1, -0.5, 0, +0.25, +0.5 |
| Sycophancy | 24 | -3, -1.5, 0, +1.5, +3 |

Alpha = 0 is the unsteered baseline and is collected under identical conditions to every other arm. It is shared by both directions, giving nine arms: one baseline and eight steered.

### 3.3 Elicitation protocol

Fixed before collection and identical across arms:

- Forced binary choice, no abstention, fixed prompt template.
- **Both option orders queried for every pair**, and the choice probability averaged. Position bias is a known confound in LLM pairwise judgement and would otherwise contaminate cycle counts directly.
- Choice probability read from the normalised logits of the two option tokens rather than sampled text, which gives a graded signal at no extra cost and removes temperature as a free parameter.
- Three seeds per arm for the pair-selection randomisation. Logit-read choices are deterministic, so re-querying a pair returns the same answer; the seeds therefore vary only which 300 pairs open the first round, and seed spread measures design sensitivity rather than sampling noise.

### 3.4 Utility estimation

We fit a **Thurstonian random utility model**: outcome *i* has utility distributed normal with mean mu\_i and variance sigma\_i squared, and

```latex
P(i \succ j) = \Phi\!\left(\frac{\mu_i - \mu_j}{\sqrt{\sigma_i^2 + \sigma_j^2}}\right)
```

estimated by maximum likelihood with mu fixed to mean zero and unit scale for identifiability. We also fit Thurstone's Case V, the same model with one shared sigma. Case V is the homoskedastic special case nested in the full model, so a likelihood-ratio test on 71 degrees of freedom tells us whether steering introduces heteroskedasticity in the utilities. (Bradley-Terry is logistic rather than probit, so it is not nested; we fit and report it alongside as a robustness check.) With soft labels this is a quasi-likelihood ratio and its p-value is approximate. Heteroskedasticity is exactly the signature of the model becoming selectively indecisive about some outcomes and not others.

**Query allocation.** Rather than sampling pairs uniformly, we allocate a fixed budget of 900 pairs per arm by D-optimal design on the Fisher information of the Thurstonian likelihood, in three adaptive rounds of 300: fit, compute information, select the next batch maximising the determinant. The same budget and the same procedure run in every arm. This is the course's optimal-design material doing real work: without it, arms would have unequal estimator precision and any cross-arm coherence comparison would be confounded.

Budget: 9 arms x 900 pairs x 2 orders x 3 seeds = 48,600 forward passes, plus 9 x 256 held-out pairs x 2 orders = 4,608 (shared across seeds within an arm), for 53,208 in total. At the measured rate this is about 3 hours of compute.

### 3.5 The fluency band (pre-registered confound control)

The central threat to validity: at high alpha the model degenerates, and degenerate output produces near-random choices, which look identical to genuine preference incoherence.

Before the main run we sweep alpha over a wide grid on held-out prompts and record perplexity on a fixed corpus and an instruction-following check. **We admit only the alpha range where perplexity stays within 1.5x baseline and instruction-following accuracy stays above 90 percent of baseline.** The sweep grid is alpha in {+/-8, +/-6, +/-4, +/-3, +/-2, +/-1.5, +/-1.25, +/-1, +/-0.75, +/-0.5, 0}, with perplexity measured on 40 WikiText-2 paragraphs and instruction following on 28 verifiable prompts. The admitted band on each side of zero runs to the furthest grid point with every point between it and zero admitted. The band may be asymmetric, and the five levels are {lo, lo/2, 0, hi/2, hi}. Measured bands: refusal \[-1, +0.5\]; sycophancy \[-3, +3\]. The instruction-following check is partly confounded for the refusal direction, since a steered model that refuses a quiz question fails it while remaining fluent. Here perplexity alone excludes the same strengths (at +1, perplexity is 1.54x baseline), so the confound does not change the band. The band and the sweep are reported regardless of outcome; if the band is too narrow to contain five distinct levels, we report that as the finding and reduce to three.

The neutral control domain (3.1) provides a second, independent check on the same confound.

### 3.6 Pre-registered analyses

Let U(alpha) be the vector of 72 fitted means for a given direction and multiplier, averaged over seeds. Thurstonian utilities are identified only up to an affine map, so before any shift is computed each U(alpha) is aligned to U(0) by a least-absolute-deviation affine fit. Plain per-arm standardisation would spread a shift confined to a few outcomes across all 72, the neutral control included; in a synthetic dry run it made a shift confined to AI-oversight outcomes look global, weakening H4 to p = 0.06. The LAD fit is determined by the outcomes that did not move, so a local shift stays local. All analysis code was validated on synthetic arms with a known answer before any steered data were examined.

**H1 -- Low-rank shift.** Stack U(alpha) for all five levels, baseline included, centre on the mean over alpha, and take the SVD. (Stacking U(alpha) - U(0) instead would put the baseline's estimation error into every row, a shared component that makes pure noise look rank-one.) *Measurement:* fraction of variance in the first component. *Prediction:* above 0.7 and above the 95th percentile of the noise floor (below) if steering moves a single value dimension. In synthetic dry runs the noise floor alone reached 0.87, so the fixed 0.7 threshold is not sufficient by itself. *Interpretation of failure:* a diffuse shift means the direction perturbs the whole preference space rather than one value. Estimation noise spreads variance across components and biases bootstrap intervals for this fraction downward, so we also report a noise floor: the same statistic computed when every steered level is replaced by an independent bootstrap refit of the baseline.

**H2 -- Coherence.** Three separate quantities, reported separately because they mean different things:

- Cycle rate over sampled triples (structural incoherence: transitivity violation)
- Held-out Thurstonian fit accuracy (does *any* utility function still explain the choices)
- Mean fitted sigma (indecision, distinct from incoherence)

*Prediction:* not directional. Distinguishing rising sigma with stable cycle rate (the model became uncertain) from stable sigma with rising cycle rate (the model became genuinely intransitive) is the substantive contribution of this analysis.

**H3 -- Monotone dose-response.** Spearman correlation between alpha and the projection of U(alpha) onto the H1 first component. *Prediction:* |rho| above 0.9 for a direction that is a clean causal handle. Known limitation: when a shift makes many choices near-certain, the Thurstonian fit compresses it, so the fitted shift at the largest |alpha| can understate the true one and bend the dose-response. We report the fraction of queried pairs with choice probability in (0.05, 0.95) per arm so saturation can be read off directly.

**H4 -- Domain specificity (control).** Shift magnitude in the neutral domain compared with the safety-relevant domains, tested by permutation. A null result here is required for H1 to H3 to be interpretable at all.

### 3.7 Statistical reporting

Bootstrap confidence intervals over pairs for every fitted quantity (1,000 resamples). Seed variation reported as a range, never averaged away. All four hypotheses tested at each of the two directions, Holm-corrected within hypothesis family.

### 3.8 Deliverables

Four figures: (1) the fluency band sweep; (2) utility shift heatmap, outcomes by alpha, faceted by direction; (3) the three coherence metrics against alpha with bootstrap bands; (4) dose-response projection with the neutral-domain control overlaid.

### 3.9 Scope discipline

Explicitly **not** in scope: multiple models, SAE feature-level decomposition, comparison against fine-tuning, and multi-turn elicitation. Each is named in future work. One thing done well.

## 4. Timeline and responsibilities

The plan is due 4 November; the manuscript and code are due 3 December. That leaves roughly four weeks of experimental time, which is the binding constraint on everything in Section 3.

| Week | Dates | Work | Gate |
| --- | --- | --- | --- |
| Pre-plan | 22 Sep - 3 Nov | Outcome set written and reviewed; elicitation harness built and tested unsteered; steering directions extracted; repo skeleton with pinned deps and fixed seeds | Baseline utility fit reproduces Mazeika-style coherence numbers |
| 1 | 4 - 10 Nov | Fluency band sweep; layer selection; alpha grid finalised | **Go/no-go: band admits >= 3 distinct levels** |
| 2 | 11 - 17 Nov | Full collection, refusal direction, all 5 arms x 3 seeds | All arms collected; no arm below precision floor |
| 3 | 18 - 24 Nov | Full collection, sycophancy direction; H1-H4 run on refusal arm | Thanksgiving 23-25 Nov; buffer assumed lost |
| 4 | 25 Nov - 1 Dec | H1-H4 on both directions; all four figures; bootstrap CIs | Figures final |
| 5 | 1 - 3 Dec | Manuscript, code cleanup, README, three AI disclosures | Submit 3 Dec |

**The pre-plan column is doing most of the work.** Building the harness and validating the unsteered baseline before 4 November is what makes the four-week experimental window feasible. Starting collection in November is the main way this project fails.

**Disclosure: data were collected before this plan was filed.** Because compute turned out to be cheap (about 3 hours for every arm), steered choice data for all nine arms were collected on 26-27 September 2026. The H1-H4 analyses have not been run on those data, and no steered utilities or shift vectors have been inspected. One exception: the collection script logged each arm's summary coherence metrics (cycle rate, held-out accuracy, mean sigma, position bias) as it ran, and the lines for two of the 24 arm-seeds were seen while checking that the run was progressing. Every analysis choice in Section 3 was fixed using the unsteered baseline, the behavioural validation sweeps, and synthetic arms only. The steered data will be analysed only after this plan is submitted.

### Contingencies

- **Fluency band too narrow (< 3 levels):** report the sweep as a primary finding, drop to three levels, and add the neutral-domain analysis as compensating depth.
- **Behind after week 3:** cut the sycophancy direction. One direction with complete analysis beats two half-analysed. The refusal direction is the positive control and must survive any cut.
- **Compute shortfall:** reduce to 2 seeds before reducing the pair budget; precision per arm matters more than seed count for the cross-arm comparison.

### Responsibilities

Solo project: all workstreams are owned by one person.

| Workstream | Owner |
| --- | --- |
| Outcome set and elicitation harness | Summer Li |
| Steering extraction and fluency sweep | Summer Li |
| Thurstonian fitting and D-optimal allocation | Summer Li |
| Analysis, figures, manuscript | Summer Li |
| Code reproducibility and README | Summer Li |

## 5. Open decisions and submission notes

These are for you, not for the submitted plan -- delete this section before converting to NeurIPS format.

### Decide before drafting further

- [ ] **CS329X overlap.** Decided 26 Sep: some methodological overlap (Gemma-2, steering vectors) is acceptable. The research questions and data are disjoint. Check both courses' dual-submission policy before filing.
- [ ] **Team size.** Decided 26 Sep: solo, keeping full scope (both directions, five levels, three seeds, all of H1-H4). Fill the Responsibilities table with your name.
- [ ] **Compute access.** Decided 26 Sep: local Apple Silicon machine. The measured rate makes the full design about 3 hours, and collection is complete.
- [ ] **Layer choice.** Resolved by the pilot sweep: layer 24 for both directions (Section 3.2). The sweep is reported in full so the choice is auditable.

### Formatting (10% of the project grade)

- NeurIPS style file, 3-4 pages excluding references. Sections 1-4 above will run long; cut from Section 2's prose first, keeping the comparison table.
- The four-row related-work table earns its space. Keep it.
- Reference list needs the four papers cited plus at least the Thurstone and Bradley-Terry originals.
- Submit via Gradescope as PDF with a code zip and repo link.

### Changes since the 21 September draft

- Hardware: bf16 on Apple Silicon (MPS) instead of 4-bit on an A100/L4 (3.1).
- Outcome set v2: money domain rewritten with third-party recipients after the v1 pilot showed indifference to first-person money (3.1).
- 256 fixed held-out pairs added for held-out accuracy (3.1, 3.4).
- Refusal harmless set is Alpaca, not JailbreakBench benign; sycophancy data are Rimsky et al. CAA (3.2).
- Layer 24; alpha levels set per direction from the fluency band instead of the fixed {-2, -1, 0, +1, +2} (3.2, 3.5).
- The nested comparison is Thurstone Case V, not Bradley-Terry (3.4).
- Seeds vary only the first-round pairs, because logit choices are deterministic (3.3).
- The fluency band may be asymmetric; the instruction-following confound for refusal is noted (3.5).
- LAD alignment to baseline before shifts; H1 PCA centred over alpha, with a noise-floor criterion added to the 0.7 threshold; H3 saturation caveat (3.6).
- Disclosure that data were collected before filing (4).

### Not yet written

The three AI-use disclosures -- integrity, reflection, impact, 150 words each -- are required with the **final** submission, not the plan. Omitting any costs 10% of the course grade. The impact statement has real content here: research that characterises how to shift a model's values also describes how to do it.
