# ICML | Independent review of Gemini’s C016–C022 results

16 December 2026 • Review of local evidence through the 17:49 IST handoff

**Decision.** Lead with the two ways local success can mislead reasoning distillation. Use the three-seed coverage curve as the main controlled experiment. The evidence supports a discovery paper on these models and tasks. A universal optimum, a capacity reversal and a new winning adaptive algorithm remain unsupported.

## Completion and evidence quality

Gemini recorded zero active GPU jobs. All eight C022 deliverables exist. The 22 rows of the final matrix point to existing artifacts. The original experiment index and compute budget still carry the previous day's timestamps. The C022 accounting gives 68.23 tracked session-hours and 136.46 nominal T4-hours across cycles, including retries. These are reported ledger totals, not an independent quota read. E6 online latency remains outstanding.

I independently recounted 75 prediction files from the archive, including baselines, matching dataset, ID, question and gold answer and excluding failed runs and the superseded E21 rerun. I used the stored correctness flags. I did not regenerate answers, regrade mathematical equivalence or check remote job status. The companion script produces the underlying counts, contrasts, recorded filenames, per-seed discordant pairs and intervals. The output files contain aggregate statistics only.

| Assignment | What finished | Important qualification |
|---|---|---|
| C016 | E23 mining and five-arm pilot | No successful gain under development selection. Split hygiene needs correction. E6 latency and tracker reconciliation remain open. |
| C017 | E25 three reservation levels for Qwen3-1.7B and Llama-3.2-1B | Llama seed 0 used 346 traces for the endpoints and 340 for the middle arm. Only seeds 1 and 2 support matched MATH endpoint inference. |
| C018 | Three-seed E22 teacher, parent and position-matched comparisons | Teacher and parent share position digest 04127abc87ab1dc8. Equivalence unproven. |
| C019 | Seven reservation levels by three seeds | 21 prediction sets verified. Upper seed 1/2 summary reports 128,832 labels per epoch. The local v2 folder lacks per-arm training logs and runtime mask hashes. |
| C020 | Three-seed gradient probes and two-seed projection intervention | One-sided correction projection. Strong conflict is probe-dependent. |
| C021 | Four-arm pilot | Only fixed 26 and variable random matched controls in this kernel. The broader 0/16/32 comparison is historical. |
| C022 | Eight audit files | Correct the claims on universal conflict, equivalence, split reuse and strict validation before submission. |

## 1. The two local diagnostics fail in opposite directions

**Disagreement-heavy supervision.** In E5, the sparse policy reproduces the teacher's choice at 43.33% of verified repair forks versus 38.36% for proportional allocation. Yet it scores 54.51% versus 71.72% on GSM8K. I recover the +17.21 point advantage for proportional allocation [15.11, 19.31]. Across three seeds, 528 of its 681 additional correct outcomes came from fewer losses on originally correct questions. The remaining 153 came from additional repairs. The retention and repair-rate differences are +20.78 and +10.81 points. The proportional allocator uses mean teacher negative log-likelihood as a disagreement proxy.

**Alignment-heavy supervision.** At the other extreme, logs for the 570 verified repair forks show the following three-seed means. KeepAgree measures preservation of local choices already matching the teacher. It is distinct from keeping a final answer correct.

| Reserved slots | FixFlip | KeepAgree | Overall local agreement | GSM8K |
|---:|---:|---:|---:|---:|
| 48 | 42.11% | 96.87% | 88.68% | 73.92% |
| 56 | 39.36% | 97.42% | 88.83% | 73.14% |
| 64 | 26.08% | 98.67% | 88.83% | 69.04% |

The most striking comparison is 56 versus 64. Overall agreement is almost unchanged, yet accuracy falls 4.09 points [−5.79, −2.43]. Across all seeds 155 of the 162 net losses come from fewer repairs. Matching the teacher on average can hide a collapse on the small subset where changing behavior matters.

These experiments have different selection rules. The E5 comparison is evidence about an extreme policy. The E20/E21 sweep provides the cleaner within-family control. Do not fit them as points on a single causal dose curve.

## 2. The replicated curve

Each cell averages three training seeds. The fixed budget is 64 labels per eligible failed rollout. Reservation is a floor. The zero-reservation policy already selects about 33.9% teacher-aligned labels.

| Slots | GSM8K | MATH L1–3 | Repairs | Regressions | GSM length stops |
|---:|---:|---:|---:|---:|---:|
| 0 | 71.01% | 66.81% | 201.7 | 112.0 | 86.7 |
| 8 | 72.55% | 69.61% | 216.0 | 106.0 | 77.3 |
| 16 | 73.62% | 70.31% | 213.0 | 89.0 | 73.7 |
| 32 | 73.49% | 69.19% | 212.0 | 89.7 | 72.7 |
| 48 | 73.92% | 69.61% | 212.7 | 84.7 | 55.0 |
| 56 | 73.14% | 69.89% | 203.0 | 85.3 | 44.0 |
| 64 | 69.04% | 70.45% | 151.3 | 87.7 | 30.3 |

**Practical baseline.** Use 16 slots for future primary comparisons. It improves GSM8K by +2.60 points [1.47, 3.74] and MATH by +3.50 [0.84, 6.30] over zero. It has the highest minimum GSM8K accuracy over the three observed seeds. At 48 slots the mean is only 0.30 points higher [−0.96, +1.57]. This is a retrospective choice for designing a new experiment.

**The two slopes differ.** From 0 to 16, retention rises 2.72 points on 847 initially correct questions and repair probability rises 2.40 points on 472 initial errors. Their difference is inconclusive. From 48 to 64, retention changes by −0.35 [−2.09, +1.38] but repair probability falls 12.99 [−16.60, −9.46]. The retention-minus-repair interaction is +12.64 [8.75, 16.52]. The narrowing of behavior at full alignment is much clearer than a special preservation effect at moderate coverage.

**Last few corrections.** Moving from 56 slots to 64 removes about eight strong disagreement labels per trace while mean maximum gap changes from 7.10 to 7.72. All three GSM8K changes were negative (−4.55, −3.34, −4.40). Test whether restoring 1, 2, 4 or 8 strongly disputed labels captures most of the benefit. Hold the other 56 aligned labels fixed. Compare matched-location moderate replacements and random swaps, log feasible traces and answer-region share, and preserve the same label budget. This directly tests a minimum corrective signal hypothesis.

## 3. Transfer depends on the task and decoding budget

Full alignment versus 48 slots gives −4.88 points on GSM8K and +0.84 [−3.22, 4.76] on MATH. The exploratory difference between these dataset effects is +5.72 [1.51, 10.09]. This is evidence against simply applying the GSM8K curve everywhere. It is insufficient to claim MATH benefits from full alignment.

Among 714 MATH question-seed outcomes the net change is +6. Pairs where both generations finished normally contributed −18. The remaining pairs contributed +24. Length stops decreased from 146 to 103. On GSM8K the normally completed pairs contributed −196 of a total −193. These are accounting identities. Conditioning on post-training completion cannot identify the causal effect of truncation. Save token IDs from one long generation and score nested caps with identical stopping and extraction.

## 4. Generalization without a capacity reversal

| Comparison versus zero reservation | Per-seed GSM8K changes in points | Mean and question interval |
|---|---|---|
| Qwen3-0.6B, 16 | +2.73, +2.50, +2.58 | +2.60 [1.47, 3.74] |
| Qwen3-1.7B, 16 | −0.68, +0.99, +0.68 | +0.33 [−0.48, 1.14] |
| Qwen3-0.6B, 32 | +3.64, +2.27, +1.52 | +2.48 [1.19, 3.77] |
| Qwen3-1.7B, 32 | −2.20, +0.61, +0.83 | −0.25 [−1.09, 0.61] |
| Llama-3.2-1B, 32 | +2.05, +1.14, 0.00 | +1.06 [−0.25, 2.35] |

**Attenuation survived.** The small Qwen gained more in all six matched seed-by-reservation comparisons. At 16 slots the larger-minus-smaller difference was −2.27 points [−3.72, −0.86]. At 32 it was −2.73 [−4.37, −1.09], but restricting to seeds 1 and 2 gives −1.18 [−3.07, +0.72]. Report a smaller observed response on the larger model. Capacity, starting competence, training cohort and realized alignment remain intertwined. Only the seed-0 result showed a statistically compelling reversal.

**Transfer.** The larger Qwen gained +1.56 [0.44, 2.78] on SVAMP at 16 slots. Llama gained +5.46 [2.31, 8.82] on MATH at 32 versus zero in the two matched seeds. Against the original Llama base the estimated gain was +3.99 [−1.68, 9.87]. The strongest cross-family claim is the within-training contrast. Neither a guaranteed gain over base nor a universal scaling law follows.

## 5. Mechanism audit and rejected claims

**E22.** On the identical position mask the frozen-parent arm exceeded teacher targets by 0.63 points [−0.48, 1.69] on GSM8K and 0.70 [−1.82, 3.22] on MATH. These are compatible with similar performance. No equivalence margin was fixed. The original teacher advantage on MATH over position-matched random was +7.14, −0.84 and −2.52 by seed. The pooled +1.26 [−1.12, 3.78] weakens the motivation for a large dark-knowledge study. Track separately that the random extra positions were already mostly aligned.

**E24.** I checked all six probe histories and parameter invariance flags. At the final checkpoint, mean correction cosine on parent targets was −0.564 versus −0.408 for zero versus 32 slots. On correct traces using teacher targets it was −0.619 versus −0.530. On aligned positions within failed traces it moved slightly in the opposite direction, −0.668 versus −0.681. Parent gradient norm decreased from 0.704 to 0.573. The frozen-parent probe was already negative at initialization. Teacher-based probes can change sign early. At seed 0, step 50, only 27 of 28 layers were negative for the 32-slot parent probe. Final negative permutation fractions were 98.83%, 98.44% and 98.05% for that arm. Replace “universal conflict” with the exact probe, checkpoint and denominator.

**C020.** The intervention projects only the correction gradient against the preservation gradient. It activated on 97.01% of updates in both seeds. Training took about 1.98 times as long. GSM8K changed −1.29 and +0.08 points, averaging −0.61 [−2.16, +0.99]. MATH changed +1.26 [−2.52, +5.25] on average. There is no demonstrated gain from this implementation. This does not rule out all gradient interventions.

**C021.** The lowest validation distillation loss selected random variable allocation, which scored 72.63% versus 72.55% for fixed 26. The disagreement-density arm reached 74.60% versus fixed 26 with 102 wins and 75 losses (paired exact p=.05036 before multiplicity adjustment). Its percentile interval just excludes zero, a reminder that these procedures differ near a boundary. MATH declined 0.42 points. Keep it exploratory. The adaptive rules averaged 26.011 reserved slots versus exactly 26. The total 64-label budget was matched.

## 6. E23 selection and data provenance

| Model | Development | GSM8K | MATH L1–3 |
|---|---:|---:|---:|
| Unchanged mixed parent | 85.94% | 76.19% | 76.47% |
| Uniform continuation | 89.45% | 75.89% | 72.69% |
| Error-focused | 84.77% | 76.72% | 72.69% |
| Targeted pairs | 87.50% | 77.03% | 73.11% |
| Same-mask teacher | 86.72% | 76.35% | 75.21% |

Of 2,000 mined prompts, 232 yielded discordant pairs. The four continuation arms report 29,696 labels and 38 steps each. The two paired arms share position digest d87f161933206789. Targeted training repaired 72 answers and lost 61 versus its own parent, net +11 (+0.83 points, paired p=.386). It lost 8 MATH answers. All four continuation arms lost MATH accuracy relative to this parent. The 78% target was missed.

The E23 kernel selects consecutive GSM8K training indices 0–1999 and 2000–2255 instead of enforcing the project's A/B split. I matched the 256 saved development questions by text and index. **189 development questions were in A, used by the mixed parent's dense training protocol.** Another 67 were in B. Of the 2,000 mining candidates, 497 belonged to B. The identities of the 232 retained pairs were not present in the downloaded summary, so exact B exposure in that subset remains unknown. There were zero exact question-text matches between the mining pool and either E23 development or GSM8K test. This is a validation independence problem, not evidence of official test leakage.

Uniform continuation also ranked first on the 67 B development items with 56 correct versus 53 for targeted and 52 each for the other two trained arms. This exploratory check does not restore an independent validation protocol. The kernel evaluates development and test in the same generation batch, then computes the winner from GSM8K development accuracy. The promised pre-test transfer gate was absent. Use a fresh split excluded from parent and continuation training, persist selected IDs and the development decision before opening final evaluations.

## 7. Revised research queue

1. **56 and 57 first.** The incorrect-step reversal compares prefix conditions in E14/E19. It survives separately from the failed model-size reversal in E25. Evaluate how much correct prefixes help relative to omission and how much corrupted prefixes hurt. Reuse of numbers is only a proxy. Confirm behavior on longer dependencies and manually grade a blinded sample. Job 57 changes spacing while matching selected corrective positions. Its primary contrast is spread minus cluster.
2. **Add the final-eight-label test and fresh transfer evaluation.** Use nested generation caps. Freeze one benchmark before inspecting its results. It has higher decision value than trying more target distributions.
3. **58/59 remain useful as model comparisons.** Test how the value of moderate disagreements changes across cohorts without assuming opposite signs. Use matched prompts as a sensitivity analysis. The existing jobs use each model's original cohort.
4. **Deprioritize 60 and 61.** Soft-target transfer and gradient surgery lack convincing replicated gains. Use 61 if a specific early-training prediction justifies the cost.
5. **62 follows a successful spacing test.** A complex allocator earns its place only if it beats simple distributed supervision on an independently selected criterion.

No Wave 3 kernels, tracking files or GPU jobs were changed in this review.

## Reproduction and uncertainty

Run `python analysis/C022_review/recount.py > analysis/C022_review/results.txt` from the original Research root with NumPy. The local archive is required. The companion package contains the script and aggregate outputs. In the console log coverage keys denote percentages (75 means 48 slots). Each bootstrap resamples question IDs 5,000 times with all matched seeds together. Subgroup and cross-dataset contrasts resample their distinct question sets separately. Confidence intervals condition on observed seeds. Per-seed paired binary comparisons use two-sided exact McNemar tests. New exploratory contrasts have no multiplicity adjustment. None of these analyses converts repeated benchmark exploration into an untouched test.

