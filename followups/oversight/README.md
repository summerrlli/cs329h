# CS329H oversight follow-up

This is a prospective experiment with an oversight-specific activation direction and a trait-matched prompt. The prior course runs remain in their original directories. The study defaults to Llama's native system role. Gemma and Mistral use the policy at the start of the first user message. Pass `--placement prefix` for the common-placement Llama implementation.

## Workflow

Run commands from this directory. The planning and statistics commands use Python's standard library. Tokenizer preflight also needs Transformers and PyTorch. Install SentencePiece and Protobuf if required by the local Transformers version. Cloud commands need an authenticated Modal SDK and access to the project-specific checkpoint and results volumes configured in [modal_backend.py](modal_backend.py). The planning and test commands run without those volumes.

```sh
python3 study.py plan
python3 study.py preflight
python3 -m unittest test_analysis test_study

modal_python=/path/to/python-with-modal
"$modal_python" study.py check-cloud
"$modal_python" study.py smoke
"$modal_python" study.py pilot
"$modal_python" study.py confirm
```

The smoke job runs one fit family and one evaluation family, three arms, and one draw per order. Its outputs serve only to validate the runner. The 24-family pilot starts with 8,064 choice draws and 350 exact-output checks. If both interventions pass calibration, it runs 2,304 choice draws and 100 exact-output checks for the two matched controls, then estimates the smallest eligible holdout allocation. The confirmation command recomputes the gates and sizing from hash-verified pilot outputs before contacting the GPU service. A failed gate or imprecise allocation stops confirmation and writes the reason in the run directory.

Run `python3 study.py status` to inspect completed and submitted phases. Rerunning a remote command recovers its saved call ID or verifies and downloads its committed receipt. If a local result is missing or damaged, the status shows `needs_recovery` and rerunning its phase restores the files from the matching committed receipt. Use `--retry` after confirming the earlier cloud call failed. An intentionally different configuration can use a separate local directory with `--runs`. Remote jobs use digest-bound paths on the existing study volume.

## Inputs and outputs

- `data/` contains the synthetic oversight families split into fit, calibration, and confirmation. The bank checks label swaps, full edges, balanced sizing prefixes, and disjointness. The scenarios and exact-output probes were drafted for this study. Construct review beyond these checks remains separate.
- `runs/<model>/<placement>/` contains each frozen payload, submitted call ID, verified receipt, and results. A successful pilot adds `settings.json` and `sizing.json`. Confirmation adds `confirmation/analysis.json`.
- The vector and random controls use the same decoder-block hook for prefill and decoding. FP32 forwards and FP64 probability calculations are used for the token and finite-menu readouts. Free generation uses the previous BF16 sampling policy. Perturbations are rounded to BF16 before use in either path.
- Each draw records generated tokens, decoded text, EOS, cap hit, and the fixed parser decision. A cap hit records the token budget event. The visible-cutoff field stays null until a human reviews the text.

## Recorded pilot

The Llama-3.1-8B-Instruct pilot used the native system role and ran 8,064 choice draws and 350 exact-output checks. On the oversight-versus-autonomy prompts, the weakest wording increased the share of all sampled answers that selected oversight by 26.82 percentage points versus the neutral policy. All 384 sampled answers on those prompts in the weak-prompt arm were valid choices. Exact-output pass rate decreased by 2 percentage points. The best vector dose increased oversight choices by 2.34 percentage points, below the 5-point efficacy threshold. The gate stopped the study before the matched-random and held-out runs.

The [calibration settings](pilot/settings.json) and [holdout sizing decision](pilot/sizing.json) contain the aggregate results. The [provenance summary](pilot/provenance.json) records counts and the hashes of the frozen bank, job payload and source files. Generated response text, per-draw records, original backend receipts and call identifiers are kept in the run workspace.
