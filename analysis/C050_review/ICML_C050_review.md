# ICML research audit — C043 through C050

**Independent review • 18 December 2026 • Internal working document**

## Decision

Proceed with a paper on how selective distillation changes which problems students solve. The cleanest intervention replaces eight aligned labels with strong teacher disagreements while holding 56 aligned anchors fixed. It improves GSM8K accuracy on both Qwen and Llama. The most robust external result concerns the retention cost of globally concentrating supervision on surprising tokens. Neither Notch nor the eight-label rule has demonstrated a general accuracy advantage across the new non-GSM benchmarks.

The seven runs have local logs and summaries. A complete submission still requires corrected provenance, human review if making qualitative claims, and a revised paper. The handoff reports zero active jobs at 03:50 IST. I did not query live accounts, run training or make new submissions.

## Verification boundary

The inventory covers 167 files under results/icml_v5. I hashed them, checked structured formats and paths, inspected the implementation and compared stored grades, token lengths and termination counts with all 214 dataset summaries across 80 prediction files. The 122,273 prediction records are repeated observations across policies and seeds, not 122,273 independent questions. All reported summary counts, accuracies, mean lengths and truncations agreed at reporting precision. The Llama base appears twice and its correctness vectors agree. All seven logs were present without a Python traceback. Recorded seed identifiers, per-epoch 64-label counts and per-arm mask hashes are consistent. The Llama primary anchor hash is shared across nine runs.

I also reran the earlier C022, C034 and C042 recount scripts with their outputs redirected. The old GSM8K span advantage (+17.21), 16-slot gain (+2.60) and 64-versus-48 penalty (−4.88) reproduce. This is a stored-output audit. The archive does not contain the newly trained adapter weights, complete per-example training masks or the original live platform state. I could not independently recreate those from hashes. The original math_verify package was unavailable locally. I checked an alternate simple boxed-number grading rule on 18 Llama and position/target runs. It produced zero net change per run, but does not validate arbitrary expressions, units or gold labels.

Effects below are percentage points. Intervals use 10,000 question bootstrap draws conditional on the trained seeds. Seeds stay paired. Conditional effects resample within base correctness strata. Intervals are nominal unless specified. Exploratory analyses and benchmark reuse limit confirmatory inference.

## 1. What replicated

| GSM8K comparison | Difference | 95% interval | Per-seed differences |
|---|---:|---:|---|
| Qwen3-0.6B, eight strong vs zero | +3.18 | [1.67, 4.70] | +3.49, +1.36, +4.70 |
| Llama-3.2-1B, eight strong vs zero | +2.35 | [0.61, 4.12] | +4.62, +0.45, +1.97 |
| Llama, eight strong vs random | +2.75 | [1.16, 4.37] | +4.25, +1.82, +2.20 |
| Llama, Notch vs retain | −0.30 | [−1.72, 1.11] | −0.53, −0.91, +0.53 |

Llama eight versus zero improves the repair rate among initially wrong questions by 4.53 and changes retention among initially correct questions by −1.19. The difference is +5.73 [2.12, 9.26]. The Qwen analogue was +8.68 [5.17, 12.12]. Under a separate paired question-level randomization check with 100,000 draws, Holm-adjusted p-values for the two planned Llama accuracy contrasts are approximately 0.0091 and 0.0022. Each direction holds across all three seeds, although only seed zero clears a per-seed exact McNemar test for each contrast.

On Llama, eight versus zero gives +3.33 [0.11, 6.67] on SVAMP and +0.84 [−3.36, 4.90] on MATH. Against random replacements SVAMP is +1.00 [−2.11, 4.11]. There are 464 feasible Llama traces, below the 500 target and well below Qwen’s 1,950. This supports replication across two training configurations. It cannot isolate a capacity effect. Llama has no corresponding E5 pair, so the full four-policy interaction has not replicated across families.

The C043 raw inputs cover GSM8K train indices 0–3999. The archived Qwen split flags give 5,604 A and 1,869 B questions overall, with 1,013 B questions among the first 4,000. These are distinct split definitions. Do not describe the Qwen split as consecutive blocks or reuse its development set as certified held-out Llama data. Exposure of an eligible pool is distinct from actual inclusion among 464 traces.

## 2. Matched selectors and the factorial experiment

| Qwen3-0.6B policy | GSM8K | MATH L1–3 |
|---|---:|---:|
| Teacher margin | 69.80% | 65.55% |
| Uniform random | 72.40% | 70.03% |
| Student entropy → with 32 aligned slots | 72.48% → 71.57% | 67.37% → 70.03% |
| TIP-inspired → with 32 aligned slots | 71.80% → 72.71% | 66.53% → 71.01% |
| DIAL-inspired → with 32 aligned slots | 72.38% → 73.11% | 69.05% → 67.51% |
| Notch, earlier matched-size cohort | 74.27% | 69.33% |

The GSM8K reservation effects are −0.91 [−2.17, 0.35], +0.91 [−0.33, 2.20] and +0.73 [−0.51, 1.97]. All three include zero. TIP-inspired selection gains +4.48 [1.26, 7.84] on MATH, a secondary contrast worth reporting. Notch leads uniform by 1.87 [0.40, 3.34], but its lead over DIAL with coverage is 1.16 [−0.08, 2.40]. No general winner follows.

C044 uses ranks of entropy and teacher surprisal. The original TIP paper uses forward KL for its disagreement signal and describes batch min-max normalization (arXiv 2604.14084, sections on Q3 detection and limitations). Use the label TIP-inspired offline proxy. Verify all bibliography entries and avoid presenting archived rollouts as online reproductions.

C045 reduced the proposed grid to strong counts 4/10 and aligned counts 42/52 on 1,424 feasible traces. The four GSM8K scores are 73.09%, 72.73%, 72.88%, 72.61%. The strong-for-moderate effect is −0.16 [−1.18, 0.82], aligned-for-moderate −0.32 [−1.18, 0.54], interaction +0.08 [−1.52, 1.69]. This limits claims of a dose response within the grid. It does not establish equivalence. The zero-to-eight effect and a flat interior can coexist. A threshold is a hypothesis.

## 3. C046 external validity

The manifest has 1,184 distinct rows. Its builder checks duplicates inside the suite. It does not exclude all previous project questions. I matched 27 of 169 AQuA questions to C036 and 91 of 400 GSM-Hard questions to GSM8K test with the same answers. The latter was loaded from a train split as a related shift set. Of the remaining prompts, another 111 GSM-Hard questions had word five-gram Jaccard similarity of at least 0.8 to earlier material. Similarity does not prove duplication. The index included archived GSM8K training and test questions, E8 including ASDiv, C027, C036, MATH and SVAMP. This cannot certify absence from pretraining.

| Comparison | Original 784 non-GSM macro | After 27 exact repeats removed, 757 | GSM-Hard without 91 repeats, 309 | Stricter GSM-Hard, 198 |
|---|---:|---:|---:|---:|
| Eight strong vs zero | −0.80 | −0.68 [−2.32, 0.95] | +2.37 [−0.54, 5.39] | +2.69 [−0.84, 6.40] |
| Notch vs retain | −0.32 | −0.28 [−2.00, 1.32] | −1.83 [−4.21, 0.43] | −3.03 [−6.06, 0.00] |
| Proportional spans vs global surprise | +5.44 | +4.97 [2.75, 7.45] | +13.59 [10.14, 17.15] | +11.62 [7.58, 15.99] |

Each non-GSM benchmark receives equal weight. After dropping repeats, pooled question effects are −0.62, +0.57 and +3.57 respectively. The sign change for Notch illustrates why the declared estimand matters. The two historical C036 macro intervals also include zero. AIME has only 30 problems and the base gets two correct, so stratified interaction estimates are fragile.

TheoremQA prompts were text only. At least theoremqa-test-178 and theoremqa-test-231 require absent figures. A deliberately broad text screen flags 28 TheoremQA items, five AIME and one AQuA. The screen has false positives. After excluding repeats and flagged prompts, the macro estimates are −0.76, −0.49 and +5.17. Recheck image requirements and missing multiple-choice options item by item before certifying those benchmarks.

## 4. C047 and the theory claim

Let D be the accuracy change on base errors minus the change on base successes. The interaction I compares D for eight versus zero strong labels with D for proportional spans versus global surprise. It measures a difference between changes. A positive I alone does not prove that each intervention works selectively or that different internal mechanisms have been isolated.

The original script searches recursively by filename and overwrites duplicate IDs. I reproduced +18.34 on GSM8K and +16.26 on MATH by allowing E18 seed-zero values at 2,048 and 4,096 tokens respectively to replace E5. Restricting every run to the original 1,024-token student files gives **+18.65 [13.16, 24.11]** and **+15.65 [3.06, 28.16]**. The corrected C036 non-GSM and GSM-Plus point estimates remain +14.45 and +17.09.

On the 757 non-GSM rows after excluding repeats, the pooled interaction is +11.78 [4.75, 18.75]. The two underlying D values are −0.22 and −12.00. Proportional spans improve retention by 13.16 points and repair by 1.16. The eight-label comparison changes retention by −0.44 and repair by −0.66. The external interaction mainly reflects the retention advantage of spans. The equal-benchmark interaction is +16.67 [1.88, 31.37], highly sensitive to two base-correct AIME items. GSM-Hard yields +30.53 [19.84, 41.46] after exact exclusions and +31.04 [18.89, 43.48] after stricter filtering.

Accuracy decomposition is an accounting identity. The proposed held-out predictive test is unfinished. C047’s predictive summary has an empty correlation object and null winner and regret fields. Either complete the test using development-only estimates or remove predictive claims. The requested C027 four-arm contrast lacks the necessary C026 predictions.

## 5. C048 contains a domain reversal

| Label selection within the solution | GSM8K | MATH |
|---|---:|---:|
| Earliest eight strong positions | 70.86% | 71.99% |
| Eight highest-surprise positions | 72.86% | 69.61% |
| Latest eight strong positions | 73.64% | 67.93% |

Latest minus earliest is **+2.78 [1.21, 4.35] on GSM8K and −4.06 [−7.56, −0.56] on MATH**. Both directions hold in all seeds. The exploratory difference across tasks is +6.84 [3.00, 10.65]. Late versus highest surprise is +0.78 [−0.58, 2.12] on GSM8K. The code varies within-solution position, not the order of early and late optimizer blocks. It does not establish that alignment must come early in training.

Soft targets beat hard top-1 targets by +1.26 [0.08, 2.48] on GSM8K and change MATH by −0.70 [−3.64, 2.10]. The code hardens every selected target instead of only aligned positions. Parent and emitted-token arms are absent. The current comparison cannot attribute the gain to aligned targets specifically.

## 6. Human review, audit and publication status

All 14 numeric unit tests pass. The original C049 human file has **zero populated continuations out of 60**, all conditions unknown, and all automatic labels identical. Its key does not map models correctly. The cause is a schema mismatch between paired A/B records and the single-continuation reader. Discard that classification. The repaired tool and CSV use the actual 120 continuations from 60 discordant pairs. Before coding, avoid opening key.json or the unblinded output. Do not treat this sample as population prevalence. The six grader flags in 240 include five escaped unit/currency strings and one C026 baseline response that states 140 trees against a gold of 140. Those are review flags, not six proven model errors.

The seven recorded wall times total 18.13 session-hours, about 36.27 nominal dual-T4 hours, versus the estimated 18.40. The handoff reports an additional approved account beyond the original list. I did not independently establish account permissions or billing. There are 60 training runs, 19 external evaluations and a Llama base evaluation. The 25 numbered files exist but differ from the requested contents. Three supplement directories are empty. The original SVGs 04, 05, 08 and 13 contain raw ampersands. I supplied XML-validated working copies, a revised interaction chart, a position comparison chart and a corrected LaTeX caption. These are working materials. I did not compile the conference manuscript or validate every chart label visually.

## Submission priorities

1. Freeze the main claim around cross-family GSM8K repair and external retention. Include the factorial null and position reversal in the main text.
2. Use explicit file paths and fixed caps. Publish original and overlap-filtered estimates together. Validate image-dependent and option-dependent items. Label the follow-up contrast in line with its actual weighting.
3. Complete the blind review if claiming use or recomputation of intermediate states. Verify model and data provenance, restore reproducibility assets, and finalize the anonymous manuscript.
4. No general GPU sweep is justified. If an optimization-order claim is essential, run the actual matched-block intervention. If generality of position is essential, evaluate the two position policies at multiple decoding caps on new, fully specified tasks. Both are optional for the narrower paper.

## Reproduction

From the original Research root use Python 3 and NumPy to run analysis/C050_review/audit.py. The earlier redirected recount scripts are included for context. inventory.csv gives file hashes, output.txt gives raw estimates and near.csv lists additional similarity flags. Raw project data and model weights are not included. review/blind.csv is a fallback rating form. Export ratings.json from the offline review page, then run python agreement.py ratings.json beside key.json after coding. Kappa compares human labels to a numerical-mention heuristic, not to an independent expert. Do not release this internal package as an anonymous supplement.
