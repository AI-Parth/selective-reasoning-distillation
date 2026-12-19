# Where should a small reasoning model receive supervision?

Research synthesis • 16 December 2026 • Exploratory analysis of the local ICML archive through E25 and the E26 feasibility audit

**Working thesis.** On failed reasoning traces, a student may need both a few opportunities to change course and supervision spread across the rest of the computation. The existing experiments establish that local teacher agreement is an unreliable measure of downstream success. They now support a more specific question. Does distributing supervision across a trace improve execution when the strongest corrections are held fixed?

## 1. How the evidence changed

| Evidence | What survived | What to retire or qualify |
|---|---|---|
| Original 14,946 rollouts, 3.83M tokens, fork probes and substitution study | Strong disagreement was rare. The teacher choice often lay in the student's top three. On 556 four-candidate problems an eight-token numerical preview improved branch selection from 24.9% to 28.8%, below the 50.2% oracle. | The original claim that no information exists until 256 tokens is too strong. Locating a disagreement, predicting a repair and training a model are separate tasks. |
| E2, E3, E9, E13/B | On 4,747 pairs, reported AUROC rose from .529 at the fork to .615 at 32 and .797 at 256, falling to .720 without markers. Numbers and expressions were enriched for repairs. Verified-only training recovered 43.2% of local choices vs 45.4% for dense, yet gained only 0.5 vs 10.8 points. | Longer previews expose outcome cues. Counterfactual consequence groups failed to predict the span advantage (−1.21 points, interval −4.32 to +1.90). Treat retrospective features as diagnostics. |
| E1A/C, E4/B, E10, E11 | The 256 vs 32 error-window gain was +2.98 points across three seeds on GSM8K. | The error vs random interaction was only +0.56 [−1.29, +2.48]. Post vs random was 112 wins to 109 losses. Matched size interaction +1.21 [−0.68, +3.16]. No fixed horizon or scaling law. |
| E5, E8, E10, E14, E19 | Extreme global selection lost 17.21 points to proportional allocation across three seeds. Giving both students a verified step still left gaps of 13.09, 11.75 and 14.48 points. Neutral-prefix and transfer failures reinforce broad execution damage. | Proportional allocation itself beat fixed 64 by only 1.14 [−0.23, +2.58]. The verified-step test rules out a solely local explanation. It does not identify which training feature caused the damage. |
| E12, E15, E16, RFT and C004 | Stronger preservation regularization reduced regressions 114 to 98. Isolated high-NLL tokens reached 74.30%. Paired continuation preserved 28 more parent-correct answers than same-mask teacher continuation but repaired 12 fewer. | Fragmentation alone cannot explain collapse. Hybrid reached 73.84%. RFT lost 7 net answers. Paired continuation had 63 repairs and 60 regressions versus the mixed parent, net +3, p=.857. The parent at 75.97% remains a demanding reference with a different training budget. |
| E6, E7, E18, E26, C005 | Adaptive sampling and answer selection form a separate efficiency result. Certified stopping matched 1,857/1,857 saved E7 decisions with reported 22–30% token savings. | Fresh RankMix and top-two verification did not establish superiority. Token savings are not measured latency. Independent longer decodes changed already-finished outputs. Raw token IDs were unavailable for exact replay. |
| E20–E25 | Moderate reservation replicated on 0.6B. All-aligned supervision lost repairs. The larger Qwen reversed on GSM8K. | Neither the upper curve nor cross-family sign is replicated. E23 was deferred. No later completed experiments were present in the checked local results. |

## 2. What the masks actually changed

I reconstructed each mask from stored teacher log probabilities, original offsets and the first token with teacher probability below .1. Every row uses 64 labels within a 256-token window. Strong means p < .1 for the observed student token, moderate means .1 ≤ p < .5, aligned means p ≥ .5. High teacher surprise is a proxy, not proof of an error. Gap is the longest contiguous unlabeled segment, including window edges, averaged over rollouts.

| Reserved | Actual aligned | Strong labels | Moderate labels | Mean max gap | GSM8K seed 0 | Repairs / regressions |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 33.9% | 19.63 | 22.67 | 30.76 | 70.74% | 207 / 121 |
| 8 | 35.5% | 19.63 | 21.68 | 23.62 | 72.86% | 217 / 103 |
| 16 | 38.5% | 19.63 | 19.71 | 13.58 | 73.46% | 211 / 89 |
| 32 | 52.3% | 19.38 | 11.15 | 7.61 | 74.37% | 213 / 79 |
| 48 | 75.0% | 14.70 | 1.28 | 6.87 | 74.91% | 224 / 83 |
| 56 | 87.5% | 7.95 | 0.05 | 7.10 | 73.46% | 204 / 82 |
| 64 | 100% | 0 | 0 | 7.72 | 68.92% | 147 / 85 |

**A useful separation.** At 16 slots, all 39,509 strong labels survived. Across 1,367 of 2,013 rollouts, every displaced label was already aligned. The policy replaced 14.37 positions on average but added only 2.96 aligned labels net. Large changes in spacing accompanied a small change in composition. Other changes include NLL within each band, adjacency, end-of-window exposure and loss magnitude. The archive cannot isolate spacing.

**The other end of the curve is different.** From 48 to 64, gaps barely changed. Lost repairs accounted for 77 of 79 net lost answers. Truncations fell from 50 to 37. Agreement on already-agreed tokens rose to 98.72% while FixFlip fell to 26.14%. A model can look increasingly well preserved locally while losing the ability to correct. The highest validation agreement or lowest average loss need not select the best policy.

## 3. Three-seed question-level audit

| Contrast | GSM8K points and 95% interval | MATH L1–3 points and 95% interval |
|---|---:|---:|
| 16 minus 0 | +2.60 [1.44, 3.74] | +3.50 [0.70, 6.30] |
| 32 minus 0 | +2.48 [1.16, 3.82] | +2.38 [−0.84, 5.74] |
| 32 minus 16 | −0.13 [−1.31, 1.06] | −1.12 [−3.78, 1.68] |

**Denominators matter.** At 16 vs 0, 69 of 103 net additional correct question-seed outcomes came from retaining base-correct answers. But 847/1,319 questions were already correct. The retention gain was 2.72 points and the repair-rate gain was 2.40 points on the 472 initial errors. Their difference was +0.31 [−2.37, +2.96]. No clear preferential effect. On the fixed full denominator, 89 of the 103 net gains came from pairs where both outputs stopped normally. This is descriptive because stopping can itself be affected by training.

**Stable averages hide unstable beneficiaries.** The three seeds gained 36, 33 and 34 answers. Of 258 questions with at least one win, only six won in all three seeds. Fifty-six had both a win and a loss. Correctness in every seed rose from 782 to 818 questions. At 32 slots this rose to 834, yet never-correct questions also rose from 210 at 16 to 222 at 32. Test whether higher coverage favors consistency over breadth using more seeds and repeated decoding. A single discordant pair is a noisy training signal.

## 4. Why the larger model matters

For 32 vs 0, seed 0 on the same 1,319 questions, Qwen3-1.7B lost 29 answers while Qwen3-0.6B gained 48. The difference in treatment effects was **−5.84 points [−8.42, −3.26]**. This is a paired interaction between two specific runs. It does not quantify variation over training seeds or identify a size effect.

| Model | Strong labels before → after | Actual aligned | Gap | Change in repairs | Change in regressions |
|---|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 19.63 → 19.38 | 33.9 → 52.3% | 30.8 → 7.6 | +6 | −42 |
| Qwen3-1.7B | 10.85 → 10.85 | 48.6 → 56.9% | 32.4 → 7.2 | −12 | +17 |
| Llama-3.2-1B | unavailable here | unavailable | unavailable | +11 | −16 |

All 11,642 strong labels survived the larger Qwen intervention. It began with almost as much alignment as the smaller student's 32-slot policy. This challenges both a simple loss-of-strong-corrections account and a universal benefit from spreading labels. More likely candidates include the value of moderate disagreements, target quality at apparently easy positions, gradient magnitude, and the distribution of failures. The two Qwen cohorts contain 1,420 and 726 unique training IDs, with 515 shared IDs and identical question text. They also differ in labels per epoch (128,832 vs 68,672) and steps (167 vs 155). Pairing the 515 prompts is feasible subject to checking trace eligibility and duplicates. Restricting to shared failures changes the population, so report both cohorts.

Llama's +2.05 GSM8K and +3.00 SVAMP points have p=.077 and .150. Larger Qwen's +2.94 on MATH has p=.265. Treat all as pilots. The GSM8K decline is relative to zero reservation, and both trained Qwen-1.7B arms still exceed the 82.26% base.

## 5. Mechanism checks

**E22.** On the same mask, parent vs teacher gained 8 GSM8K answers but lost 7 MATH answers. Neither establishes equivalence. The feasibility audit estimates 94.87% of position-matched random extras were aligned, compared with 100% in the aligned arm. Both groups already concentrate on easy tokens. Only 148 of 2,013 traces had at least 32 moderate candidates left after fixing the top 32. Use feasible smaller swaps. The observed MATH difference of 17/238 (Holm p=.046 within the reported family) could reflect spacing or token content. The E22 teacher mask matched E20 at 32 on only 1,565 traces in the reconstruction. The order of selection differs. Do not pool them.

**E24.** At initialization, correction cosine was +.486 with aligned teacher probes on failures, +.179 with teacher probes on correct traces and −.495 with frozen-parent probes. The parent norm was only .0194. The frozen target renormalizes the top five against a full-vocabulary student, so even an unchanged student need not have zero loss gradient. At step 50 the 32-slot run had 96.4% negative layers for the parent probe. The blanket 100% claim is too strong. At step 167 the parent cosine improved from −.588 to −.442, but the failed-trace aligned cosine moved from −.665 to −.677. Probe choice matters.

For correction gradient c and parent gradient p, the first-order parent loss cost per unit correction improvement under a plain correction-only step is −p·c / ||c||². Reconstructing from the saved norms and cosines gives .347 vs .185 at the last checkpoint, but .002 at initialization despite negative cosine. This is a diagnostic for a hypothetical step. The actual optimizer takes a mixed, preconditioned update. Log p·Δθ, c·Δθ and measured before/after loss on held-out probes. Layer counts and permutations reuse the same probes and are not independent training replications.

## 6. Experiments that distinguish the hypotheses

1. **Spacing versus composition.** Start with the replicated 16-slot mask. Hold all selected strong and moderate positions fixed. Reassign only the aligned positions within teacher-NLL bins, token classes and coarse position bins. Compare dispersed, clustered and random assignments with equal counts. Measure the realized maximum gap and mean distance to the nearest labeled position. Include an endpoint-matched control because the original evenly spaced selector tends to include both ends. Freeze feasible matching rules on training data. Record unmatched traces and use identical fallback masks. If geometry separates but accuracy and neutral-prefix execution do not, downweight spacing.
2. **What is displaced?** At matched spacing and fixed strong positions, swap a small feasible number of moderate labels for aligned labels. Compare both Qwens on common prompts, same teacher, label count, update schedule and paired seeds. Estimate the model-by-swap interaction. A larger penalty on 1.7B would support a role for moderate examples. Also run an unchanged-mask correction downweighting control to test whether simply reducing correction pressure accounts for the gain.
3. **When to intervene.** Compare front-loaded, uniform and late reservation with the same cumulative labels of each kind, examples and steps. E24's teacher-probe sign change between steps 0 and 10 motivates early checkpoints at 1, 3, 5 and 10. If conflict emerges through drift, later protection may suffice. If early updates irreversibly damage execution, front-loading should win. Evaluate actual update effects before adding gradient surgery.
4. **Small algorithmic test.** Keep the 16-slot policy's high-surprise core. Select remaining aligned labels greedily to minimize distance from unlabeled positions to their nearest selected neighbor. Compare to uniform spacing, random, pure top surprise and a validation-selected fixed policy. If the spacing contrast fails, drop this method. If it succeeds, test a validation-calibrated maximum gap that uses leftover labels for moderate disagreements. Count scoring and selection costs.
5. **Protect against selection bias.** Replicate the 1.7B reversal and 0.6B upper curve first. Use development-only thresholds. Lock the primary interaction and one new transfer set before inspecting it. Report matched seeds individually, paired question intervals, seed variability, repairs and regressions with denominators, truncation, and matched-prefix outcomes. Existing repeatedly inspected test sets are exploratory. Avoid mining E23 examples on test outcomes. Require repeated training-only evidence of discordance and compare to a single-draw rule.

## 7. Position against prior work

[Token Teachability](https://arxiv.org/abs/2605.26844) distinguishes learnable disagreement using student support. [DIAL-OPD](https://arxiv.org/abs/2610.11659) addresses low-probability disagreements. [Extremely Sparse Supervision](https://arxiv.org/abs/2609.04565) reports success with very few tokens. These settings differ from fixed archived rollouts with renormalized top-five targets. Reimplement comparable selection scores under the same loss and data where feasible, labeling approximations. The defensible novelty target is the downstream effect of rearranging otherwise comparable supervision after fixing the strongest corrections. A targeted literature check cannot establish priority.

## Reproduction and scope

Run `node analysis/coverage_reanalysis.cjs` from D:/Research with Node 26. The script reads the original local archive, including results/scoring/rollouts, kaggle/e4b_ds/pkg, results/baselines and results/icml_v2. It needs those files. No model weights or private rollouts are bundled. Results use stored correctness flags, aligned by dataset, ID and gold answer, with question text checked where available. No fresh generation or independent mathematical rescoring. The script reconstructs masks from the selection rules rather than reading every training-time tensor. Rebuilt 0.6B means agree with the feasibility audit. Unrun 1.7B mask levels in the log are simulations only.

Intervals are exploratory percentile bootstraps with 5,000 resamples of questions, keeping matched arms and seeds together. The subgroup contrast resamples within base-correct and base-wrong strata. No multiplicity adjustment for new analyses. The historical sections draw on paper/main.tex, paper/study.tex, results/rft_comparison.json, the December 14 report, the December 15 independent audit, STATUS.md, the E20–E24 feasibility audits, verified statistics and training code. Historical numbers are summarized, not all independently recomputed.

