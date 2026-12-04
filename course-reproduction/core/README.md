# CS329H core results replay

This companion uses saved scores and labels to reproduce the five core statistical reports.
The bundled analyzers reproduce the frozen statistical analyses. The confirmation
analyzer validates JSON input types and rejects incomplete pilot draw counts.
The scores for the finite-answer comparator include the numerical correction.
The revised parser results are post hoc sensitivity analyses.

| Report | Prompt cells | Label source |
| --- | ---: | --- |
| Pilot sizing | 1,728 | Frozen parser |
| Confirmation | 18,432 | Frozen parser |
| Confirmation sensitivity | 18,432 | Revised parser |
| MoralChoice replication | 3,072 | Frozen parser |
| MoralChoice sensitivity | 3,072 | Revised parser |

## Replay

Unzip the archive, create an environment with NumPy and SciPy as listed in
`requirements.txt`, and run the following commands from the extracted directory.

```sh
python3 -m pip install -r requirements.txt
python3 replay.py
```

The script checks that the bundled SHA-256 manifest covers every expected file,
verifies the checksums, runs each analysis using
the same Python interpreter, writes fresh JSON to `replayed/`, and verifies
an exact structural match to each expected statistical report. For MoralChoice,
the matched comparison omits the original bank and run-file digests and their
paths. It retains the analyzer digest and verifies the new input digests
separately. The clean-extraction test used Python 3.9.6, NumPy 2.0.2, and
SciPy 1.13.1 on macOS ARM64. Exact floating-point equality can depend on
the platform's numerical libraries.

## Scope

The JSONL contains only the scores, labels, ordering and graph metadata, and
MoralChoice cap indicators required by the frozen analyses. Both MoralChoice
inputs carry the same SHA-256 digest in place of each prompt so that the
unmodified bank consistency check still runs. The pilot and confirmation inputs
carry no prompt field.

The archive starts at analysis-ready scores and labels. It contains no
prompt text, generated responses, token sequences, checkpoints, or annotation
keys. It does not regenerate model outputs, reproduce inference-time
rescoring or response parsing, or supply independent human annotations.
