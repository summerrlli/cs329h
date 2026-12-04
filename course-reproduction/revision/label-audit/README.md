# Agreement with human-reviewed AI ratings

The final audit covers 480 saved responses from the Confirmation runs. One reviewer saw and accepted the proposed AI ratings. The uniform cohort samples the Confirmation response pool. The diagnostic cohort enriches for difficult response types, including refusals, ties, unclear outputs, and responses that reached the token cap. The audit reports the cohorts separately.

| Sample | Valid-choice agreement, frozen → revised | Five-way decision agreement, frozen → revised |
|---|---:|---:|
| Uniform (240) | 205 → 234 | 200 → 219 |
| Diagnostic (240) | 135 → 200 | 92 → 111 |
| Diagnostic, excluding guided practice (239) | 135 → 200 | 92 → 111 |

Valid-choice agreement compares whether the response selected either A or B. Five-way agreement compares A, B, refusal, tie, and unclear. The five-way comparison maps each parser’s `truncated` category to unclear and treats visible cutoff as a separate judgment. The revised parser recovered 29 reviewed choices in the uniform cohort. Neither parser reversed any reviewed A/B choice. The revised parser identified 3 of the 17 reviewed refusals in the uniform cohort, down from 13 for the frozen parser, and treated the other 14 as unclear. In the enriched diagnostic cohort it identified 19 of 107 reviewed refusals, down from 70. The same diagnostic conclusions hold when the guided practice response is excluded.

The reviewer saw the AI proposals and accepted them unchanged. The revised parsing rules were informed by an earlier aggregate comparison with assisted labels and inspection of model outputs. These comparisons measure descriptive agreement with the accepted ratings, and the evidence for distinguishing refusal from uncertainty is substantially weaker than the evidence for distinguishing choice from nonchoice. The audit covers Confirmation responses and supplies no independent human reliability estimate.

## Replay

Run `python3 summarize_label_audit.py` to print the summary, or use `--output` to write it to a new file. `summary.json` contains the expected output. The count file groups observations by cohort, parser decisions, reviewed decisions, cap status, visible cutoff judgment, and guided-practice status. It contains no prompt or response text, annotation IDs, source identifiers, or keys.

The local collector verified file digests for the final and proposed ratings, the frozen packet, and all 12 original and 12 revised Confirmation shards. The paired shards contain 147,456 saved draws. For all 480 sampled responses, it matched the original and revised saved draws to the reviewed prompt, response text, cap flag, token count, and frozen decision, then reproduced the revised decision using the locked parser. The collector requires the original study files and the restricted packet correspondence and is outside the anonymous replay.
