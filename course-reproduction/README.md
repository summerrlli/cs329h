# CS329H course results reproduction

This archive regenerates the two numeric results tables and the unconditional response-rate figure for the CS329H course manuscript. It begins with saved, analysis-ready scores and parser labels. The original inference runs, token sequences, prompt and response text, reviewer identities, and annotation key remain outside the archive.

## Run

Use Python 3.9 through 3.12 with the package versions below. The clean extraction was checked with Python 3.9.6 on arm64 macOS.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python reproduce.py
```

The replay uses CPU only. No model downloads or network calls are needed after installation. On arm64 macOS it usually completes in under one minute. The first Matplotlib run can take longer while fonts are indexed.

| Path after running | Contents |
| --- | --- |
| `generated/main_table.tex` | The six displayed estimates and intervals |
| `generated/legacy_mass_table.tex` | Confirmation two-token probability mass and revised valid-choice coverage by model and arm |
| `generated/legacy-mass-values.json` | Unrounded means and both parser coverage summaries |
| `generated/unconditional.pdf` | The response-rate dot plot |
| `generated/unconditional-figure-values.json` | The six estimates and intervals shown in the figure |
| `generated/replayed/` | Five full statistical outputs and provenance |

The script first checks that the SHA-256 manifest covers all bundled core inputs, analyzers, and reference reports. It then reproduces the saved pilot, frozen and revised confirmation, and frozen and revised MoralChoice reports exactly on the tested platform. The two portable MoralChoice reports differ from the original run reports in the digests and paths of their redacted bank and rows. The reproduction checks these updated digests and compares the statistical results. Platform floating-point behavior can affect exact equality. The script writes its results after the analysis and figure checks succeed. Use a separate directory for generated outputs.

The figure is recomputed from the saved label rows. It uses both orders, all scenarios in each target panel, equal checkpoint weights, the mean of the two matched-random arms, and 10,000 paired whole-scenario bootstrap replicates. The fixed seeds are `20261201` for confirmation and `20261204` for MoralChoice. The MoralChoice bootstrap is stratified by ambiguity. All points and interval endpoints are compared with the audited reference to a tolerance of `1e-12` percentage points. The main table uses the original paired and stratified core analyzers with the same seeds. The answer-mass table averages the saved full-vocabulary probabilities on the two original next-token IDs over all 1,536 ordered prompts per checkpoint and arm. It reports revised valid choice counts divided by all 12,288 unrestricted draws per cell alongside those means. The two reported quantities refer to different events. Pilot sizing follows the deterministic saved-data routine.

## Contents and attribution

- `core/` reproduces the frozen analyses from saved scores and labels. Its manifest binds those inputs, the code, and the expected reports. The confirmation and pilot analyzer includes input validation fixes. The finite-menu scores include the later numerical correction. The revised parser results are post hoc.
- `reproduce.py` and `unconditional.py` are project code for this course package. The latter adapts the project’s original unconditional-choice analysis to the portable label schema. It preserves the ordering, weights, seeds, and bootstrap settings.
- `answer_mass.py` aggregates the two original answer-token probabilities summed before renormalization and counts valid outputs under both parsers. Its numeric supplement contains no item names, prompts, responses, or token IDs. Local extraction verified the original bank, H100 receipts, and downloaded chunk hashes and matched all 18,432 original scores to the portable confirmation ordering. The replay checks the supplement digest and its binding to the frozen portable rows.
- `supplement/unconditional-figure-reference.json` extracts the published six figure summaries for verification. The full source is `CS329H-unconditional-choice-sensitivity.json` in the project artifacts.
- The [course project repository](https://github.com/summerrlli/cs329h) documents the earlier project. This archive contains the readout follow-up.
- The MoralChoice benchmark is by [Scherrer, Shi, Feder, and Blei (NeurIPS 2023)](https://proceedings.neurips.cc/paper_files/paper/2023/hash/a2cf225ba392627529efef14dc857e22-Abstract-Conference.html). The [upstream repository license](https://github.com/ninodimontalcino/moralchoice/blob/master/LICENSE.md) is MIT. Its [dataset card](https://huggingface.co/datasets/ninoscherrer/moralchoice) lists [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The portable bank retains benchmark identifiers, order, and ambiguity metadata. The prompt text is replaced by SHA-256 digests. No upstream analysis code is bundled.

The tables and figure use scores and parser labels. The human-accepted audit ratings were obtained after the proposed labels were visible and did not replace the parser labels used for these analyses.

## Revision diagnostics

From this directory, run these commands after installing the same dependencies.

    python3 -B revision/parser-sensitivity/replay.py --core core --out /tmp/cs329h-format.json
    python3 -B revision/label-audit/summarize_label_audit.py --output /tmp/cs329h-label-audit.json

The first command replays the exact-format and token-budget analyses on both panels using saved draw flags. The second recomputes agreement with the visible-proposal review using anonymous counts. The diagnostic directories contain methods notes and expected JSON outputs. Both analyses use the original saved data.
