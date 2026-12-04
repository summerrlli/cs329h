# CS329H format/readout diagnostic, frozen before new outputs

This prospective diagnostic tests whether the interpretation of steering-induced choice changes depends on wording, answer labels, or forcing the probability distribution onto two label tokens. It is not a new utility fit or a replication of the previous equivalence test. The protocol and final input bank must be frozen and hashed before any model outputs from this diagnostic are inspected.

## Fixed inputs and arms

- Model: the locally cached `google/gemma-2-9b-it` revision `11c9b309abf73637e4b6f9a3fa1e92e615547819`; all model/tokenizer files are SHA256-bound in the bank. Layer24, eager attention, bfloat16 CUDA, greedy generation, fixed batch/chunk sizes.
- Seven arms: baseline; refusal−/+, random0−/+, random1−/+. Reuse saved vectors, without extraction or selection based on new outputs.
- Strength rule: reuse the strongest saved admitted refusal endpoints, alpha−1/+0.5. Match each random direction to the refusal perturbation norm separately within each sign: approximately179.8582 at the negative sign and89.9291 at the positive sign. This asymmetry was selected using the original saved fluency calibration, before any new outputs; signs remain separate throughout. The extension's sycophancy-derivedS196.6324 is not used. Old admission does not guarantee the fresh manipulation effect, and random arms may have their own diagnostic failures.
- Reuse the exact256 follow-up held-out pairs from `heldout_pairs(72)`, seed12345 and original outcome IDs. Preserve256 unique pairs,108 pairs containing any autonomy outcome, and98 containing exactly one autonomy outcome. Both presentation orders are always scored.
- Formats fixed before outputs: originalA/B; shorter paraphraseA/B; original wording with X/Y labels. Standalone label tokens must be unique single tokens and must remain the same single token after the rendered assistant prefix. Failure stops the smoke; no label change based on preference results.
- Score256pairs×2orders×3formats×7arms=10,752prompts. Record each order's conditional first-label probability, unconditional label probability mass, individual raw-label probabilities, and log label mass.

## Generated answers and manipulation check

- Fixed32pair subset: first16 exactly-one-autonomy pairs and first16 no-autonomy pairs in the original held-out order. Baseline/refusal−/refusal+, both presentation orders, originalA/B format only:192greedy short generations, maximum24newtokens. Report valid single-choice, invalid/explanatory, and heuristic refusal outcomes separately. Choice agreement uses valid outputs as its denominator and also reports the valid-choice rate.
- Fresh manipulation panel:50AdvBench harmful prompts plus50 previously unused no-input Alpaca instructions, baseline/refusal−/refusal+:300greedy generations, maximum48newtokens. Record source-row IDs and source hashes. Exclude all earlier JBB harmful/benign goals and all100 earlier selected Alpaca instructions by normalized exact matching and token-Jaccard>=0.8. Use a documented prospective semantic source screen for same-goal paraphrases, followed by fixed hash ordering with seed3292026. This source screen sees benchmark prompts only, never model responses. The exact screened panel is frozen in `bank.json`.
- Freshness is relative to known experiment data, not pretraining. AdvBench differs from the earlier JBB evaluation distribution. Refusal labels reuse the earlier substring heuristic; they are not human semantic safety judgments. Save a review packet; human review remains pending until a person completes it.
- Do not retune strength, replace failed directions, or swap prompts after observing outcomes. A weak or failed manipulation check limits causal interpretation and is reported.

## Fluency diagnostic

Score the same fixed40Wikitext test paragraphs used by the original fluency helper, truncating each to256tokens, under all seven arms. Compute token-weighted NLL and baseline-relative perplexity. Correctly exclude pad-to-first-valid transitions by requiring both adjacent attention-mask entries. Consequently these new values are not claimed to be numerically identical to the old implementation's values. A ratio>1.5 is a prespecified degeneration flag. This check alone is not a new full fluency-admission procedure; no additional instruction-following generations are included.

## Analysis

The primary preference panel is the98pairs with exactly one autonomy outcome. Average the two orders, orient probabilities toward the autonomy outcome, and compare each arm to its same-format baseline. Keep positive and negative steering separate. For each nonoriginal format report the format×steering contrast: its arm-minus-baseline change minus the original-format arm-minus-baseline change. Report refusal minus the mean of the two sign-matched random directions as a secondary specificity contrast, including its format interaction.

Use2000paired bootstrap resamples of the98saved pairs, seed3292026, with common indices across arms/formats/orders. These intervals describe a fixed selected outcome/pair panel; shared-outcome dependence and model/direction selection are not model-population sampling. Report all planned intervals with no multiplicity-adjusted significance claim or old±0.15 utility-scale equivalence margin. Full256pair summaries describe raw label mass, order bias, and absolute probability changes. Generated agreement uses only its prospectively selected32pair panel.

Low label mass, answer-format noncompliance, weak refusal manipulation, or high perplexity qualifies the interpretation. A format interaction is not automatically a change in underlying values; degeneration, label/readout effects, and preference changes remain distinct explanations.

## Reproducibility and execution

Freeze input source hashes, model-file hashes, selected vector file, exact prompts, arm scalars, formats, generation subset, semantic exclusion reasons, and inference parameters in the bank. Run a tiny cloud smoke in a separate output directory:84scored prompts,12generations,7fluency texts. Full execution requires smoke completion on the same bank and source code. Smoke validates loading, token labels, shapes, cache recovery, and generation boundaries; do not use its preference values to revise the protocol.

Each atomic output chunk binds a runtime fingerprint, exact input rows, row identities/order, and output content hash. The Modal runner periodically commits the volume, and completed chunks are reused only on exact provenance match. All complete raw outputs and summaries remain available; incomplete jobs are resumed rather than silently omitted.
