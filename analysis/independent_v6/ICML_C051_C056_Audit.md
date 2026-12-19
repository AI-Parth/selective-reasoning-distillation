# ICML C051–C056 | Independent audit

**19 December 2026 · Decision for the manuscript**

Use the new C051 and C052 results in the main paper. The matched controls materially improve the evidence for offline token selection. The headline gains reproduce from the prediction files. Reject the blanket completion claim. Human annotation is pending, the two-round comparison missed its update-matching requirement, the thinking run is a single-seed pilot, and the external suite contains a confirmed previously evaluated problem.

The strongest defensible finding is that **where the selection budget can be spent and how it is allocated across traces matter more for GSM8K accuracy than ranking versus contiguity within a fixed quota**. Strong disagreements outperform position-matched random replacements on the same benchmark across three rollout archives. General transfer and a specific optimization mechanism remain open.

## 1. What was independently checked

| Evidence | Result | Boundary |
|---|---|---|
| Inventory and identity | 152 files fingerprinted. All 39 listed SHA-256 prefixes matched. Five ZIPs passed CRC checks and contain 41 distinct named C051/C052 adapters. | Checksums establish consistency with the local manifest. They cannot establish when the plan was frozen or which weights ran remotely. |
| Prediction files | 90 unique evaluations with 121,933 question-model rows. Three byte-identical C055 timeout mirrors were excluded. Exactly 59 × 1,557 in-domain and 31 × 970 external rows. | The original non-thinking baseline came from the earlier baseline file. |
| Row validation | No duplicate model-question keys, missing expected IDs, reference mismatches, length-cap violations or generated-token count mismatches. All 87 available model summaries agreed on counts, accuracy to recorded precision and truncations. The three C055 files were recounted separately. | No inference or GPU training was rerun. |
| Regrading | All 21,700 multiple-choice outputs were reparsed with zero disagreements. All 700 questions, options and labels agreed with the local MMLU-Pro source. A seeded sample of 4,768 open responses agreed with Math-Verify 0.9.0 on every grade. | The remaining open responses use stored correctness. Agreement with a grader does not validate every mathematical answer. |
| Protocol | Read the execution brief, internal plan, experiment index, source trainers and saved summaries. Rebuilt all five C051 masks and the C053 sample from original rollouts. | Missing intermediate archives prevent a complete retraining audit. No independent verification of live Kaggle status, billing or private storage. |

The full primary analysis uses 12,000 paired question bootstrap draws and 200,000 two-sided sign randomizations. Small differences from Gemini’s intervals and p-values follow from independent random draws. For multi-seed comparisons, the score difference is averaged within each question before resampling. The sign test assumes exchangeability of paired differences under the null. Holm correction covers the three C051 primary accuracy tests and the two C052 primary endpoints in separate families. These intervals condition on fitted models. They do not represent arbitrary future training runs.

## 2. C051 | The matched allocation controls work

All five reconstructed mask hashes match the corresponding run records across 23 fits. The four core arms share 2,013 failed traces from 1,420 problems, 128,832 selected tokens per epoch, 167 recorded optimizer steps and the cosine training recipe. The base solved 847 of 1,319 GSM8K problems (64.22%).

| Selection policy | Seeds | GSM8K | MATH levels 1–3 | Repair | Retention |
|---|---:|---:|---:|---:|---:|
| A · Global across complete traces | 5 | 57.44% | 62.61% | 30.81% | 72.28% |
| B · Global inside 256-token windows | 5 | 66.90% | 65.55% | 40.38% | 81.68% |
| C · Top 64 per window | 5 | 70.80% | 67.98% | 41.69% | 87.01% |
| D · First 64 per window | 5 | 70.48% | 69.50% | 38.14% | 88.50% |
| E · Variable contiguous spans | 3 | 70.89% | 69.19% | 39.48% | 88.39% |

Repair and retention in this table use GSM8K base-wrong and base-right groups. All differences below are percentage points.

| GSM8K contrast | Difference and 95% interval | Holm p | Interpretation |
|---|---:|---:|---|
| B − A | +9.46 [7.96, 11.01] | <0.0001 | Window restriction helps on all five seeds. Repair and retention both rise by about 9.5 points. |
| C − B | +3.90 [2.78, 5.02] | <0.0001 | Per-trace quotas help on all five seeds. Retention rises 5.34 points and repair 1.31. |
| C − D | +0.32 [−1.09, 1.74] | 0.673 | No clear net advantage. Repair rises 3.56 and retention falls 1.49. |
| E − C, paired seeds 0–2 | +0.08 [−1.52, 1.67] | Secondary | The data allow small benefits or costs. Equivalence has not been established. |

**What aggregate accuracy hides.** C versus D produced 608 wins and 587 losses over 6,595 paired question-seed comparisons. The net gain was 21 outcomes amid 1,195 correctness switches. Same-policy seed churn was also substantial (15.31% for C and 13.72% for D versus 18.12% across policies). Only the directional net differences have a clean paired interpretation.

**Corrections.** Promoting stored half-precision scores before thresholding changes one anchor relative to the CPU preflight. The training masks yield 38,322 A labels outside windows and 112,997 B/C shared labels. Replace the preflight counts of 38,320 and 112,998. The shared trainer addresses an important schedule confound. The A–B and B–C contrasts share B and change the distribution of selected labels. Comparing extreme microbatch weight ratios cannot exclude weighting effects. Describe sequential policy contrasts and avoid calling them statistically independent mechanisms.

Gemini’s main table labels imitation as seeds 0–2. For all five seeds, averages of the rounded run summaries for successful versus unsuccessful substitutions are A 43.58/43.19%, B 42.10/41.47%, C 41.68/41.15%, D 38.87/39.97%. Global imitation rises broadly. Per-site predictions were unavailable for paired inference. A local imitation ranking can disagree with answer accuracy without demonstrating selective imitation of helpful repairs.

## 3. C052 | Fresh-trajectory replication survives

Three sampled-only archives use the same training prompts and two optimizer seeds each. Across the 18 fits the recorded anchor hashes match within archives, masks are distinct across arms, and budgets and steps match within each archive. The respective trace counts are 2,033, 1,977 and 1,995. The optimizer step counts are 167, 162 and 165. Archive sampling and random-control masks both vary.

| GSM8K comparison | Estimate | 95% paired question interval |
|---|---:|---:|
| Strong8 accuracy minus Random8 | +3.13 | [2.05, 4.26] |
| Repair difference | +6.36 | [4.12, 8.62] |
| Retention difference | +1.34 | [0.20, 2.50] |
| D, repair difference minus retention difference | +5.02 | [2.56, 7.52] |
| D using cached 16-draw base success weights | +4.50 | [2.88, 6.09] |
| Strong8 minus Aligned8 accuracy, secondary | +4.14 | [2.92, 5.37] |

Strong8 averaged 72.92%, Random8 69.79% and Aligned8 68.78%. Both primary Holm-adjusted tests give p < 0.001. Gains by archive were +3.79, +1.74 and +3.87. All six paired estimates were positive, ranging from +1.67 to +5.23. Omitting each archive in turn left +2.81, +3.83 and +2.77. MATH accuracy changed by +0.63 [−1.54, 2.87].

**Training variation.** An exploratory bootstrap resampled archives, shared optimizer-seed labels and questions along separate dimensions. The accuracy interval widened to [0.99, 5.21] and D to [1.14, 8.76]. With three archives and two seed labels these empirical intervals offer a sensitivity check only. The corresponding five-seed C051 intervals were B−A [7.42, 11.49], C−B [2.14, 5.64] and C−D [−1.40, 2.03].

**Provenance gap.** The trainer writes fresh failed sequences, offsets and teacher log probabilities to temporary Kaggle storage. The local archive retains summaries, mask digests and adapters. The duplicate check compares each archive internally and against the historical archive. It does not compare the three fresh archives to one another. I could verify prediction-level replication and inspect the Reserve56 assertion, but could not independently reconstruct fresh masks or verify zero cross-archive overlap. Remove the latter claim. Preserve the original rollout and scoring files if recoverable.

### A useful negative control

Three norm-matched random adapters changed accuracy by −0.05 [−1.39, 1.24] and switched correctness on 9.60% of questions. Compared with the same greedy base used to define the strata, they give D = +20.86. That comparison mechanically permits only gains on base-wrong questions and losses on base-right questions. With 16-draw base weights, the corresponding D falls to −0.04 [−1.76, 1.66]. The Strong8–Random8 contrast remains +4.50 under those weights.

This is a reason to show **both** reference definitions and prioritize policy-to-policy differences. The random-control comparison has a different reference from Strong8–Random8. Its raw D cannot be subtracted as a noise correction. The control uses one trained adapter’s layer norms and cannot identify a specific causal mechanism.

## 4. C053 | The annotation kit is ready for humans

The offline kit reproduces from the historical C026 cohort. I recovered all 300 sampled sites on 150 problems, including one shared site, with zero sampling or token-ID discrepancies. All 299 unique IDs occur in the HTML. The source key gives 1,386 eligible problems across 1,950 traces. Its narrative says 1,379 and should be corrected. Student and teacher top choices coincide at 0/150 Strong8 sites and 114/150 Random8 sites. This cue may reveal the policy to an informed rater.

No completed independent human ratings were available. Top-token disagreement does not establish mathematical error. The supplied agreement code computes kappa and first-rater student prevalence, omits its advertised cluster intervals and weights problems by inverse site probability. For a problem-weighted comparison of one sampled site per arm per uniformly sampled problem, give each problem equal weight. Validate complete unique exports from both raters, report both choices and ambiguity, and bootstrap paired problems while retaining the shared site.

## 5. C054 | A negative result with an unmatched training schedule

| GSM8K contrast | Accuracy difference and 95% interval |
|---|---:|
| Strong8 minus Random8, static | +2.15 [0.71, 3.61] |
| Strong8 minus Random8, refreshed | +0.73 [−0.51, 2.00] |
| Refresh minus static, Strong8 | −2.30 [−3.56, −1.04] |
| Refresh minus static, Random8 | −0.88 [−1.97, 0.20] |
| Change in the Strong8 advantage after refresh | **−1.42 [−3.08, 0.20], p = 0.097** |

The direct interaction is inconclusive. Two different significance outcomes in separate arms do not establish an interaction. The code branches from the same round-one checkpoint within selector and seed. Logged round-one hashes cover selected positions. The intermediate checkpoints were unavailable for an independent weight comparison.

All branches have 1,500 round-two traces and 96,000 nominal labels. Static branches log 62/63/63 round-two steps. Strong8 refresh logs 79/77/79 and Random8 refresh 72/72/75. The trainer estimates the cosine horizon from 81 first-round steps and 1,950 traces, allowing about 62 further schedule advances. It stops advancing at the horizon. With the configured zero minimum, later optimizer calls can run at zero learning rate. The extra calls are not evidence of extra effective optimization. Different fractions of the selected labels may have influenced training. The trainer also resamples Random8 positions in the static branch.

**Decision.** Report this as the behavior of this two-round implementation. A claim that refreshing itself harms training requires a corrected comparison. Reuse the first-round states if available. Match nonzero updates, labels per update and learning-rate traces across all four branches. Save the effective number of labels at nonzero learning rate and actual optimizer updates. Use the direct interaction as the primary comparison.

## 6. C055 | One thinking-mode seed and a severe length problem

| GSM8K, 2,048-token cap | Correct | Accuracy | Hit the cap | Closed thinking |
|---|---:|---:|---:|---:|
| Frozen base | 865 | 65.58% | 351 (26.61%) | 1,010 |
| Strong8 | 414 | 31.39% | 934 (70.81%) | 462 |
| Random8 | 473 | 35.86% | 864 (65.50%) | 545 |

The paired difference was −4.47 [−6.82, −2.12]. The base already hit the cap on 24% of the development sample. Only seed 0 finished. The evaluation allows a boxed answer from an unclosed thought. Requiring a closing tag leaves 388 Strong8 and 454 Random8 correct, preserving the direction. This is evidence of poor performance under the chosen cap. Longer decodes or a termination intervention would be needed to separate failure to finish from failure to reason. The run did not test larger models.

**Figure 5 incorrectly says three seeds in its title and four arm labels.** Correct it before any reuse.

## 7. C056 | The broad transfer claim remains unproven

The frozen suite has three strata from two underlying datasets. It gives each stratum one third of the weight, so two thirds is MMLU-Pro. The 31 evaluated models are the base, twelve C051 models and eighteen C052 models. The stored suite digest matches the ordered IDs only. The audit package adds a checksum of the full benchmark file.

| Strong8 minus Random8 | Accuracy difference |
|---|---:|
| MinervaMath, 270 questions | −0.74 |
| MMLU-Pro math, 400 questions | +1.54 |
| MMLU-Pro physics, 300 questions | +1.56 |
| Primary equal-stratum mean | **+0.79 [−0.28, 1.88], p = 0.158** |
| Pooled, secondary | +0.91 [−0.17, 2.01] |

The secondary Strong8−Aligned8 effect was +1.17 with nominal p ≈ 0.049. Its percentile interval grazes zero. It is sensitive to analysis choices and does not substitute for the primary comparison. Externally, C051 B−A is +3.08 [1.59, 4.59], C−B +0.75 [−0.68, 2.16] and C−D −1.11 [−2.89, 0.70]. For C−D, the pooled D of +6.00 comprises +0.49 repair and −5.52 retention. A positive D can reflect retention loss.

### A confirmed overlap and a sensitivity check

The original screening script looks for question text in E8 predictions where the question field is missing. I used the E8 benchmark manifest, prior C027/C036/C046 manifests, the baseline and original GSM8K training prompts. Across 15,955 distinct normalized stems, the exact or high-overlap five-gram screen identified **c056-mmlupro-math-7744** as the same problem as **E8 math500_0162**. It asks for the probability that an integer from 1 to 100 is divisible by two but not three. The multiple-choice rendering differs. This is prior evaluation exposure, with no evidence from this match of training leakage.

Three physics prompts reference absent figures (9149, 9338, 9339). They may still be solvable. Another 68 Minerva prompts include a worked solution as context for a follow-up. That does not by itself mean the answer is leaked. The original estimates above remain the primary analysis.

I ran a post hoc clustered sensitivity, grouping within each stratum by shared normalized first problem, first 20 tokens or numeric template. This heuristic yields 916 groups on the complete suite. It may overgroup generic openings and miss other dependencies. Resampling and sign flips kept groups intact. Gemini’s analysis resampled individual questions.

| Sensitivity | N | Strong8−Random8 macro | B−A macro |
|---|---:|---:|---:|
| All items, clustered | 970 | +0.79 [−0.25, 1.84] | +3.08 [1.57, 4.55] |
| Remove confirmed overlap | 969 | +0.79 [−0.25, 1.85] | +3.06 [1.56, 4.56] |
| Also remove figure references | 966 | +0.81 [−0.26, 1.86] | +3.10 [1.59, 4.59] |
| Also remove worked-solution contexts | 898 | +0.76 [−0.34, 1.85] | +2.99 [1.47, 4.50] |

The conclusion survives these checks. Withdraw the zero-overlap description and report the sensitivity alongside the original suite.

## 8. Release decision

1. **Lead with C051 and C052.** Report the matched GSM8K contrasts, the C−D trade-off, same-policy churn, the softened reference and the external null. Scope claims to small offline students and these tasks.
2. **Fix the artifacts before reuse.** Figure 2 claims cross-archive deduplication, Figure 3 claims zero overlap, Figure 4 implies causation and Figure 5 overcounts seeds. The five SVGs parse as XML. Visual layout and publication readiness were outside this numerical check. Wall seconds sum to 41.47 session-hours, versus 41.44 in the handoff. Doubling the unrounded total gives 82.93 nominal T4-hours.
3. **Complete human review if claiming semantic error detection.** Otherwise keep the kit and surface counts as a pending extension. Preserve or regenerate fresh training inputs if full retraining reproducibility is claimed.
4. **Reserve follow-up GPU work for a specific claim.** Correct C054 if refresh is central. Re-evaluate C055 at a longer development-validated cap if thinking-mode generalization is central. Neither is needed to state the two offline findings.

**Bottom line.** The new results strengthen the paper’s empirical contribution. The evidence supports an offline evaluation study with a practical selection result on GSM8K. It does not establish a general-purpose selector, a unique causal mechanism or a reliable effect under online training. No manuscript, Gemini artifact, queue or remote job was changed by this audit.

