# Which tokens should a student revisit?

**Independent closeout review • 17 December 2026 • ICML working paper**

## Editorial decision

Proceed to a complete empirical manuscript. Lead with the different errors that appear at the two ends of selective supervision. Use the controlled replacement experiment to explain the recovery of repairs. Present the strong-plus-aligned policy as a practical candidate. The evidence is insufficient for a universal rule about discarding moderately surprising tokens or a claim of best accuracy.

The 13:22 IST handoff reports no active kernels. All 12 audit files exist and all 22 experiment-matrix paths resolve. C031 distance and C032 target/timing were deprioritized. The review verifies stored outcomes, without rerunning training, regrading all free-text answers or querying live Kaggle jobs. Results below are in percentage points unless marked as percentages.

## 1. The central result

The frozen 0.6B student solves 847 of 1,319 GSM8K questions. On the 472 initial errors, eight strong labels in place of eight aligned alternatives raise the conditional repair rate by **8.76 [5.86, 11.79]**. On the 847 initially correct questions retention changes by **0.08 [−1.57, 1.73]**. The difference between these effects is **8.68 [5.17, 12.12]**. This exploratory comparison accounts for the unequal sizes of the two groups.

Three seeds yield 124 additional net repairs and two additional retained successes, giving +3.18 [1.67, 4.70] overall. The comparison holds 56 anchors fixed on the same 1,950 traces. Gains over random and moderate substitutes are +2.07 and +1.64. One seed ties against moderate. Against four strong labels the gain is +0.76 [−0.48, 2.02]. A precise minimum effective dose remains unknown.

The 16-position extension changes the anchor count and realizes 14.94 strong positions on average. Relative to zero, GSM8K rises 4.40 [2.78, 6.02] while MATH falls 4.34 [−7.98, −0.70] at 1,024 tokens. This is the strongest reason to report both endpoints side by side.

## 2. What the final three seeds add

The notch rule first selects strong disagreements, then fills the remaining slots with aligned positions. It scores 74.37%, 74.15% and 74.30% on GSM8K, averaging **74.27%**. On MATH it averages **69.33%**. The comparison against retain stays positive when the pilot is excluded, +1.82 [0.42, 3.22]. The original hypothesis ledger labels notch exploratory.

| Comparator | GSM8K mean | Notch minus comparator, 95% interval | MATH difference |
|---|---:|---:|---:|
| C028 retain | 72.83% | +1.44 [0.28, 2.63] | +0.14 |
| C028 swap | 73.14% | +1.14 [−0.03, 2.27] | −1.12 |
| Original 16 reserved | 73.62% | +0.66 [−0.58, 1.95] | −0.98 |
| Original 32 reserved | 73.49% | +0.78 [−0.43, 2.00] | +0.14 |
| Original 48 reserved | 73.92% | +0.35 [−0.81, 1.57] | −0.28 |
| C026 up to 16 strong | 74.07% | +0.20 [−0.96, 1.39] | +1.96 |

The first two rows are within C028. Later rows compare separate runs on the same evaluation questions. C026 has a smaller training cohort. The nominal 32-slot control scored 0.66 points lower on replay. Keep the matched control and the original baseline visible. Across the three seeds, notch beats the 48-slot policy on 267 question–seed outcomes and loses on 253. A small mean difference conceals substantial disagreement.

Versus retain, notch adds 23 net repairs and 34 retained successes. Conditional changes are +1.62 [−0.92, 4.10] and +1.34 [0.24, 2.48]. Their difference is +0.29 [−2.41, 3.13]. The data support a gain against retain but do not resolve which group benefits more.

**The moderate-token hypothesis remains open.** Swapping roughly four moderate labels for nearby aligned labels gives +0.30 [−0.76, 1.37] on 0.6B and +0.51 [−0.35, 1.34] on 1.7B. The primary interaction is +0.20 [−1.19, 1.57]. Full notch changes average strong count from 19.38 to 19.63, moderate count from 11.15 to zero and maximum gap from 7.61 to 7.02. It also changes the selected positions and mean surprise. A positive result for this bundle cannot identify the value of every moderate target.

## 3. Evidence from the rest of the program

| Evidence | Manuscript interpretation |
|---|---|
| E1A, E2, E4B, E13B | A longer matched span gains 2.98 points and later context predicts consequences better. Capacity interaction and the prospective horizon allocation test are inconclusive. Use as motivation. |
| E5, E8, E14, E19 | Global surprise wins locally on repair forks, 43.33% vs 38.36%, but loses 17.21 points on GSM8K. Of 681 net lost successes, 528 are retention losses. Global allocation changes exposure across problems. |
| E20 and E21 | Reserving 16 aligned positions gains 2.60 over zero. Moving from 48 to 64 loses 4.88, with 184 of 193 net losses from fewer repairs. Zero reserved already includes 33.9% aligned positions. |
| E22, E24, E25 | Teacher versus parent targets remain unresolved. Gradient conflict is measurable but projection lost 0.61 at about twice the cost. The 1.7B reversal failed replication. Llama MATH gains 5.46 on two matched seeds. The C022 recount uses seeds 1 and 2, so correct the outstanding-work note about seed 2. |
| C024 and C025 | Correct-minus-corrupted interaction is +17.80. Correct-minus-omitted is −2.90 [−6.98, 1.28]. Responses to corruption complicate a simple trust interpretation. Changing maximum gap from 12.78 to 28.69 gives +0.23 [−0.81, 1.29] for spread versus cluster at one composition. |
| C029 | On one replay the 64-minus-48 MATH gap changes from +0.84 to −3.36 between 1,024 and 4,096 tokens. The change is −4.20 [−7.98, −0.84]. The long-cap ranking remains uncertain. GSM8K stays near −6. C026 and notch lack this check. |
| C021 and C030 | Validation loss ranks broad quality well but selects the winner in 5 of 18 historical runs. Avoid using retrospectively selected winners as confirmatory evidence. |
| C005 and E6 | Exact early voting matched 1,857 decisions with 22–30% fewer generated tokens. Keep separate from training efficiency. Wall-clock gains were not measured. |

## 4. External validity

Recount from all 18 archived C027 prediction files. The last column uses one seed. Other columns average three. Intervals are question-based and may be optimistic for related templates.

| Evaluation | Span minus global | 16 minus 0 reserved | 32 minus 0 reserved | 64 minus 48 reserved |
|---|---:|---:|---:|---:|
| GSM-Symbolic, 500 | +20.27 | +1.73 | +3.40 [1.00, 5.80] | −6.20 |
| MultiArith, 180 | +5.56 | +0.56 | +1.67 [−0.37, 4.07] | +1.11 |
| Calc-MAWPS, 520 | −0.38 | −0.26 | −0.90 [−2.76, 0.96] | −1.15 |
| AMC 2023, 40 | +10.83 | +4.17 | +0.83 [−5.83, 7.50] | −2.50 |

The strongest evidence beyond GSM8K concerns global concentration. The reservation effect is clearest on GSM-derived problems. Neither notch nor C026 was in this suite.

After lowercasing and collapsing whitespace, 1,240 records represent 1,234 distinct prompts. MultiArith has 178 distinct texts and shares four with Calc-MAWPS. All 100 later C033 transfer-development texts occur in MultiArith, matching 102 rows. Excluding those matches leaves 78 items. Span minus global remains +6.84 [1.71, 12.82]. This is a retrospective sensitivity check. C027 preceded C033. The reuse limits claims about fresh evaluation for subsequent selection, without changing the chronology of the earlier frozen test.

## 5. Clean continuation experiment

The 305 retained mining IDs and 256 development IDs are disjoint. The targeted arm wins development 208/256 versus 197/256 for its parent. All four arms pass the MultiArith gate, scoring 99 or 100 out of 100. The gate offers little discrimination.

| Single seed | GSM8K | MATH |
|---|---:|---:|
| Unchanged dense mixed parent | 76.04% | 74.79% |
| Targeted paired | 75.59% | 73.95% |
| Uniform continuation | 75.13% | 73.53% |
| Error focused | 74.75% | 75.21% |
| Same mask, teacher only | 74.68% | 72.27% |

Targeted training gains 71 correct answers and loses 77 against the parent, −0.45 [−2.27, 1.36]. Against the same-mask control it gains +0.91 [−0.68, 2.58]. The 78% objective remains unmet. The dense mixed parent has a different training recipe and belongs in a separate table.

## 6. Submission plan

1. Revise the seven-page draft with the conditional repair contrast, the matched and historical notch controls, C027 32-slot results, the overlap disclosure and C033. Keep nulls visible. Remove claims that moderate labels are noise, spacing never matters, or truncation fully explains the MATH effect.
2. For the highest-value additional evidence, freeze C026 eight versus zero and notch versus retain. Evaluate saved adapters on a genuinely unseen, deduplicated arithmetic set and nested short and long caps, with question-family resampling. If no compute remains, restrict the central claim to this student and archive.
3. Complete blinded grading of the 60-prefix sample before attributing behavior to recomputation. Reconcile the compute ledger, which still gives 1.40 hours for the completed 1.55-hour continuation run. Use 124,800 labels per epoch for C026 and 128,832 for small-model C028. Label fractions alone cannot establish end-to-end compute savings.
4. Render the final figures, verify references, document grading and preprocessing, and compile the anonymous conference version. The original C034 figures folder contains source data. The earlier review PDF predates these results.

## Methods and scope

The accompanying recount uses aligned question IDs, texts, stored answers and binary grades. It checks C028 seed metadata and mask hashes and verifies retained mining versus development IDs. Differences use paired question resampling with 10,000 draws over seed-averaged differences. Conditional contrasts resample within base-correctness strata. Intervals describe evaluation uncertainty conditional on these models. Multiple comparisons and test-guided development make the new analyses exploratory. Earlier studies draw on the C022 recount and C034 archive. The scripts require the original project outputs and NumPy.
