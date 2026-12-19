# C042 independent review and next-experiment decision

17 December 2026 • Internal paper review

**Recommendation.** Keep writing. Lead with how supervision placement changes the answers a student gains and loses. Treat Notch as an exploratory design with benchmark-dependent performance. Reject numerical acceptance predictions. No additional GPU work has been launched.

## Which conclusions survived?

| Comparison | GSM8K first evaluation | GSM8K at 4,096 | MATH L1–3 at 4,096 | GSM-Plus | Non-GSM pooled | Non-GSM equal benchmark weight |
|---|---:|---:|---:|---:|---:|---:|
| C026 eight strong vs zero | +3.18 | +3.08 | −1.12 | +4.83 | +2.17 | +1.51 [−1.17, 4.28] |
| C028 Notch vs retain | +1.44 | +1.26 | −0.70 | −0.22 | +1.47 | +1.73 [−0.56, 3.88] |
| E5 proportional spans vs global surprise | +17.21 | +20.55* | +9.24* | +17.56 | +9.11 | +7.04 [4.69, 9.38] |

All effects in percentage points. *E5 long decoding uses C029 seed zero. The other long-decoding rows use three C037 seeds. The separate C037 1,024-token replay yielded +3.01 and +1.59 on GSM8K. Use those values for differences across decoding caps.

The December 17 preregistration specifies the independent macro-average and/or related shift suite with consistent seed signs. The C036 verification script reports Holm results for pooled items instead. The pooled estimand weights the two 500-item sets far more heavily than the 43-item AMC set. Report both. My unadjusted equal-benchmark paired bootstrap intervals already include zero for both primary non-GSM contrasts. C026 macro differences by seed were +3.02, +1.65, −0.13. Notch gave +1.86, +2.07, +1.27. On GSM-Plus, C026 gained +4.33, +5.00, +5.17. Notch gave −0.67, +0.83, −0.83. Keep the positive pooled evidence as secondary. The AQuA substitution for MathQA and the 43 remaining AMC questions also need disclosure.

C038 on Qwen3-1.7B gave +0.40 GSM8K, +0.70 MATH and −0.22 SVAMP. Each reported interval includes zero. No equivalence margin was established. C033 continuation still trails the parent. E22 target-source comparisons and gradient projection did not supply convincing improvements. C025 constrains spacing under one mask regime. Avoid expanding those branches without a more specific question.

## A stronger exploratory result

Define the repair effect as the change in accuracy among questions the base student missed. Define the retention effect analogously on initially correct questions. Subtract retention from repair within each comparison.

| Suite | Eight strong versus zero | Proportional spans versus global surprise | Difference of the two contrasts |
|---|---:|---:|---:|
| 1,043 non-GSM rows | +2.16 [−1.03, 5.35] | −12.30 [−16.23, −8.44] | +14.45 [9.32, 19.61] |
| 600 GSM-Plus rows | +7.19 [2.18, 12.36] | −9.89 [−16.04, −3.71] | +17.09 [9.05, 25.38] |

On non-GSM rows the span change improves repair by 3.56 and retention by 15.85. The eight-label change improves repair by 3.15 and retention by 0.99. The latter gap alone remains uncertain. The difference between the two gaps stays positive in every seed. This is an exploratory comparison of distinct training recipes. Global selection alters exposure across problems and the two cohorts differ. It cannot establish a token-level causal mechanism. Confirm the interaction prospectively before using it as a headline.

## Data and reporting corrections

- C036 contains 1,643 rows and 1,642 distinct lowercased, whitespace-normalized prompts. Orca IDs 1927 and 4952 duplicate one prompt. Removing the second leaves the rounded conclusions essentially unchanged.
- Of 500 AQuA numeric questions, 442 are from train, 31 validation and 27 test. These can be fresh to this project. Their provenance precludes treating all as official test data. Removing the duplicate and AQuA training items leaves 600 rows, changing pooled effects to +2.11 and +0.50. This is a composition sensitivity analysis. Orca itself is sampled from train. Inspect its last-number gold extraction and AQuA option removal on discordant cases. The prior index omits ASDiv despite the preregistration.
- C040 assigns correct use partly from a correct final answer and mention of the supplied value. This is circular for explaining accuracy. Blind reviewers to model and automatic labels, grade use independently of final correctness, permit ambiguous labels and record actual agreement on a common sample. All 60 cases were selected for disagreement. The three flags in 120 outputs equal 2.5%. Audit the scorer because trimming trailing zeros from integer strings can conflate 10 and 1.
- The C042 builder copies files 10–13 and 15–17 from C034. Regenerate those seven files and revise the matrix verdicts before manuscript use. Separate label counts from compute and reported job runtime from audited cost.

## Prioritized next experiments

1. For a mechanism paper, replicate eight versus zero strong labels on Llama with identical 56 aligned anchors, paired orders and three seeds. Include random eight if affordable. Freeze eligible traces, mask definitions, overlap rules, scoring and a genuinely held-out set before generation. Report eligible fractions, realized counts, base-stratified effects, overall accuracy and family-weighted estimates. If evaluating Notch, include matched retain on the same cohort. Do not compare against zero strong as its only control.
2. For a new selection-method claim, prioritize a matched selector comparison. Use a uniform random 64 baseline, an entropy selector and one verified literature criterion, with and without an aligned quota where feasible. Hold windows, cohorts, labels, target distribution and updates fixed. Specify teacher support and direction of divergence. Top-five renormalized KL differs from full-vocabulary KL. Describe archived adaptations separately from online algorithms.
3. If the goal is absolute performance, test a paired hybrid on validation first. Fix eight strong slots and 48 aligned anchors. Allocate the last eight to additional strong versus aligned labels, measuring actual shortages. Compare against existing baselines on the same feasible cohort. Select on held-out validation with a prespecified retention bound. Freeze one candidate before fresh evaluation. Skip this branch if the paper focuses on diagnosis.
4. Timing and target-source tests are lower priority. A 25/142-step reversal changes exposure. Instead exchange equal early and late blocks with identical intermediate training, total targets and matched learning-rate exposure. For target source use the identical mask with soft versus hard aligned targets only. Neither test alone establishes a particular optimization mechanism.

## Reproduction

Run python recount.py from the research repository root with NumPy and the saved v3/v4 results. The package contains code and output, without private model weights or raw generations. Statistics use saved grades. The new macro intervals use 10,000 paired draws within each fixed benchmark, average over matched seeds and give each benchmark equal weight. GSM-Plus uses 490 source clusters. Intervals are unadjusted and conditional on trained checkpoints. Do not infer subgroup effects from the very small AMC sample. These are independent reanalyses of stored outcomes, not training reruns or a full manual regrade.
