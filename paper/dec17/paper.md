# Which Tokens Should a Student Revisit?
## Repair and retention under a fixed distillation budget

### Abstract
A student that better imitates a teacher at known errors can still solve fewer problems. We study where to place 64 teacher targets per failed arithmetic solution in an offline archive of Qwen3-0.6B rollouts. With 56 aligned positions held fixed, replacing eight nearby aligned targets with targets at strong disagreements raises GSM8K accuracy from 69.67% to 72.86% across three seeds. Of 126 additional correct question–seed outcomes, 124 come from questions the base student missed. A separate intervention more than doubles the maximum gap between labels with little observed change in accuracy. The benefits depend on the evaluation. Increasing disagreement supervision further improves the GSM8K point estimate while reducing short-budget accuracy on a MATH subset. We report where this trade-off holds, how it changes with decoding length, and which comparisons remain unresolved.

## 1   Introduction
Consider a teacher reviewing an incorrect solution. It can spend its attention on steps it would almost never have written, or reinforce steps it agrees with. The first strategy has an obvious appeal. Yet the student must later generate a whole solution without the teacher. A policy that improves individual corrections may also disrupt steps the student already performs reliably.

We observe this tension in a preliminary comparison. Globally selecting surprising tokens improves local teacher agreement on repairable errors by 4.97 percentage points over a span policy. On complete GSM8K solutions, the ranking reverses by 17.21 points. That contrast changes both which problems receive labels and which positions are selected within each problem. We therefore narrow the unit of intervention to a single archived trace.

We ask three questions. How does performance change as we reserve more labels for aligned positions? Can a small number of strong disagreements recover lost repairs when most labels stay fixed? Can spacing alone explain the effect? We answer each with a separate intervention and track two outcomes against a common base student. A repair turns a wrong answer into a correct one. A regression loses a previously correct answer.

Our main finding is asymmetric. Concentrating labels globally on surprises can incur substantial regressions. At the opposite extreme, removing every disagreement mainly sacrifices repairs. The distinction gives a diagnostic for allocating supervision even where the best allocation remains uncertain.
---
## 2   Experimental design
### Archived trajectories and targets
We reuse failed student solutions generated on the training split of GSM8K [1]. The primary student is Qwen3-0.6B and the teacher is Qwen3-8B [2]. At position t, let p(t) be the teacher probability of the token the student actually emitted given the archived prefix. We call a position strong if p(t) < 0.1, moderate if 0.1 ≤ p(t) < 0.5 and aligned if p(t) ≥ 0.5. These categories measure disagreement with a sampled action. They do not certify mathematical correctness.

For each selected position we normalize the teacher’s five highest token probabilities to sum to one. The loss averages cross-entropy between these weights and the student probabilities from a full-vocabulary softmax. All preceding tokens supply context, including unlabelled positions. A high value of −log p(t) is a selection score. It differs from a KL divergence between the two predictive distributions.

### Three interventions
The reservation sweep uses 2,013 failed trajectories from 1,420 problems. Each window covers 256 tokens beginning at the first strong disagreement. We reserve k evenly distributed aligned positions and fill the remaining 64 − k slots in descending order of surprise among available positions. Because the fill can reach aligned tokens, the assigned reservation is a lower bound on realized alignment.

The replacement study restricts the archive to 1,950 trajectories with at least eight strong, eight moderate and 64 aligned positions in the window. We hold 56 aligned positions fixed. The other eight slots target the eight strongest disagreements or use nearby alternatives. Partial doses keep the strongest selected positions and fill unused slots with aligned alternatives. The spacing study instead fixes the strong and moderate labels of the 16-slot reservation policy and redistributes aligned labels within coarse position and surprise strata.

### Training and evaluation
We train rank-8 LoRA adapters [3] with scaling parameter 16 for two epochs using AdamW, a peak learning rate of 0.0002 and cosine decay. Batches use a 6,144-token budget with two-step accumulation. Each replacement arm uses 124,800 supervised positions per epoch and 162 updates. This accounting concerns labels. Dense context processing and teacher scoring still incur costs.

We score greedy answers with thinking disabled on 1,319 GSM8K test items and 238 MATH-500 level 1–3 items [4], ordinarily at 1,024 generated tokens. For paired contrasts we average the correctness difference over seeds for each question, then bootstrap questions with replacement. Intervals are central 95% ranges conditional on the trained adapters. Repeated use of these benchmarks, exploratory contrasts and three training seeds limit inference.
---
## 3   Two ways to lose accuracy
### Local correction and full solutions
The motivating comparison allocates the same aggregate label budget across eligible rollouts. A global policy chooses the least probable observed tokens across entire trajectories. A span policy allocates contiguous spans using mean teacher surprise in the 256-token window. On 570 held-out repair forks, the global policy matches the teacher’s top choice 43.33% of the time versus 38.36% for spans. On GSM8K it scores 54.51% versus 71.72%. The paired advantage for spans is 17.21 points [15.11, 19.31].

Of the 681 net additional correct outcomes with spans across three seeds, 528 come from questions the base student solved and 153 from those it missed. This decomposition locates most of the difference in retention. It leaves open whether the cause is concentration across problems, token selection within problems, or their combination.

### Reserving aligned labels within every trace
|Reserved / 64|Aligned %|GSM8K %|MATH %|Repairs|Regressions|
|0|33.9|71.01|66.81|201.7|112.0|
|8|35.5|72.55|69.61|216.0|106.0|
|16|38.5|73.62|70.31|213.0|89.0|
|32|52.3|73.49|69.19|212.0|89.7|
|48|75.0|73.92|69.61|212.7|84.7|
|56|87.5|73.14|69.89|203.0|84.7|
|64|100.0|69.04|70.45|151.3|87.7|
>Table 1. Reservation sweep over three seeds. Aligned % is the realized share. Repairs and regressions are mean GSM8K counts per seed relative to the same frozen base.

Reserving 16 slots instead of zero adds 2.60 points [1.47, 3.74]. A comparison of 48 against 16 yields only 0.30 points [−0.96, 1.57]. The evidence supports a range of useful mixtures and leaves the best interior setting unresolved.

Moving from 48 to 64 reserved labels costs 4.88 points [−6.60, −3.13]. The student makes 184 fewer repairs and nine additional regressions across seeds. Even the last eight slots matter in this sweep. From 56 to 64, overall local agreement stays at 88.83% to two decimals while agreement on repair forks falls from 39.36% to 26.08%.

The endpoint loss suggests a direct test. If the missing labels carry information needed for repair, putting a few back should selectively restore success on previously missed problems. A fixed set of aligned anchors makes that prediction testable.
---
## 4   Restoring strong disagreements
We compare policies on the same feasible cohort, holding the training order fixed within each seed. For each high-surprise location, the aligned and moderate controls seek a nearby unused position in the specified band. The random control samples within 32-token position bins and includes 1.24 strong positions on average. It tests the value of explicitly choosing strong disagreements over coarse location matching.

|Additional labels|Seed 0|Seed 1|Seed 2|GSM8K|MATH|Repairs|Losses|
|8 aligned|69.83|70.89|68.31|69.67|71.71|160.7|88.7|
|4 strong + 4 aligned|72.40|72.02|71.87|72.10|69.33|192.0|88.0|
|8 strong|73.31|72.25|73.01|72.86|69.61|202.0|88.0|
|8 moderate|71.11|72.25|70.28|71.22|70.87|174.3|82.0|
|8 random|70.89|70.74|70.74|70.79|69.75|175.0|88.3|
|Up to 16 strong*|74.22|74.30|73.69|74.07|67.37|212.7|82.7|
>Table 2. Seed columns give GSM8K accuracy in percent. The last two columns give mean counts on GSM8K. *This extension keeps 48 aligned anchors and realizes 14.94 strong positions on average.

### Where the gain comes from
Eight strong positions improve accuracy by 3.18 points [1.67, 4.70] over eight aligned replacements. The differences are 3.49, 1.36 and 4.70 points. Excluding the pilot seed yields 3.03 [1.36, 4.78]. Across the three seeds, repairs rise from 482 to 606 while regressions fall from 266 to 264. Thus 124 of the 126 net additional successes occur among base errors. This is a net count. Individual wins and losses can cancel within each group.

Eight strong positions beat random replacements by 2.07 points [0.58, 3.61]. Against moderate positions the gain is 1.64 [0.18, 3.13], with one tie. Restricting the latter contrast to replication seeds yields 1.36 [−0.30, 3.07]. Strong positions yield 83 more repairs than moderate ones at the cost of 18 more regressions, a trade-off hidden by average accuracy.

### How many are needed?
Four strong positions already improve over zero by 2.43 points [0.94, 3.92]. Eight versus four adds 0.76 [−0.48, 2.02]. The one- and two-position pilots lack replication. The larger extension gains 4.40 points [2.78, 6.02] over zero on GSM8K but loses 4.34 [−7.98, −0.70] on MATH. Both the fixed anchors and the realized dose change in this extension. A universal minimum or optimum cannot be inferred.
---
## 5   Spacing and continuation
### Does spreading labels improve performance?
The mean maximum gap between labels ranges from 6.98 to 7.69 tokens across the eight-position controls. To separate spacing from composition more directly, we move aligned labels while retaining the same strong and moderate positions. Mean teacher surprise varies from 2.12533 to 2.12537 across policies.

|Placement|Max gap|Nearest distance|GSM8K %|MATH %|
|Spread|12.78|1.58|73.49|69.19|
|Clustered|28.69|2.82|73.26|69.19|
|Random|21.70|2.16|73.59|69.61|
>Table 3. Gap and nearest-label distance are means in tokens. Accuracy averages three seeds. The random arm is a secondary reference.

The spread-minus-cluster contrast is 0.23 points [−0.81, 1.29] on GSM8K and 0.00 [−2.80, 2.94] on MATH. On GSM8K, the seeds give −0.23, 0.38 and 0.53. This experiment constrains the size of a spacing benefit under one composition. Other label densities and interactions with the type of disagreement remain open.

### Does a student use a correct intermediate step?
We replay 587 multi-step GSM8K questions with controlled prefixes on two replication seeds from the global selection and span comparison. We vary the last intermediate line while scoring the final answer. This diagnostic revisits previously inspected problems.

|Supplied intermediate line|Span %|Global %|Difference (pp)|
|Correct result|73.59|60.56|13.03|
|Corrupted result|20.61|25.38|−4.77|
|Line omitted|71.04|55.11|15.93|
|Equivalent expression|47.87|46.34|1.53|
>Table 4. Answer accuracy under prefix interventions. Equivalent expressions preserve the value while requiring additional computation.

The correct-minus-corrupted response differs by 17.80 points [13.80, 21.98] between policies. But the span advantage is already large when the line is omitted. The correct-minus-omitted interaction is −2.90 [−6.98, 1.28], whereas the omitted-minus-corrupted interaction is 20.70 [16.10, 25.30].

A policy can therefore look more responsive to a correct step because it is more vulnerable to a wrong one. The omission control rules out a simple reading of the first contrast as uniquely improved use of correct evidence. These interventions concern the original policies. They cannot establish the mechanism of the eight-position replacement effect.
---
## 6   Transfer and the decoding budget
### Nested decoding
For six seed-zero checkpoints we generate once up to 4,096 tokens and evaluate nested prefixes, respecting early termination. This removes drift between separate generations at different caps. Each column uses every question, including incomplete outputs.

|Dataset and reservation|512|1,024|2,048|4,096|
|GSM8K · 48|71.04|74.83|75.06|75.06|
|GSM8K · 64|67.40|68.92|69.07|69.07|
|MATH · 16|54.62|70.59|76.47|78.15|
|MATH · 48|55.46|69.33|73.95|76.05|
|MATH · 64|57.98|70.17|72.69|72.69|
>Table 5. Accuracy (%) by generated-token cap for selected reservation policies. This is a separate replay. Its 1,024-token scores can differ from the original evaluation.

On GSM8K, the 64-minus-48 gap moves from −5.91 to −5.99 points between 1,024 and 4,096. On MATH it changes from +0.84 to −3.36. The 48-slot policy gains 16 net correct answers with extra decoding against six for the 64-slot policy. The paired change in their gap is −4.20 points [−7.98, −0.84]. The individual 4,096-token gap has interval [−9.24, 2.52]. A detectable change in the contrast can coexist with an uncertain final ranking. The replacement study has yet to receive this longer evaluation.

### Additional evaluations
|Evaluation|Items|Span − global|16 − 0 slots|64 − 48 slots*|
|GSM-Symbolic|500|+20.27|+1.73|−6.20|
|Calc-MAWPS|520|−0.38|−0.26|−1.15|
|MultiArith|180|+5.56|+0.56|+1.11|
|AMC 2023|40|+10.83|+4.17|−2.50|
>Table 6. Differences in percentage points on additional evaluation sets. The first two contrasts average three seeds. *The last contrast uses seed zero only.

The clearest external gap occurs on GSM-derived templates, where shared structure limits independence. Calc-MAWPS shows little separation. Every 16-minus-zero interval includes zero. These evaluations test existing policies and leave the transfer of the eight-position intervention unresolved.

For 32 versus zero reserved positions, GSM8K differences are −0.25 [−1.09, 0.61] on Qwen3-1.7B and +1.06 [−0.25, 2.35] on Llama-3.2-1B. The latter also changes training cohort across seeds. The larger Qwen’s initial −2.20-point result reverses sign in both subsequent seeds.
---
## 7   Discussion
### Relation to prior work
Generalized knowledge distillation [5] trains students on their own generated sequences to address the difference between training and inference contexts. Recent work studies which disagreement tokens are teachable [6] and how few labels can sustain reasoning improvements in online distillation [7]. Our question is narrower. Given the same archived failures, how do the positions chosen for an equal number of targets change which answers are gained and lost?

The distinction matters because online training can revisit the distribution induced by a changed student. Here the prefixes remain fixed, so a selected label may describe a state that the adapted student rarely reaches. In this setting, comparing local agreement with end-to-end correctness helps expose the limits of optimizing a token-level proxy.

### Implications and limits
The counts suggest a practical diagnostic. A model with many new errors on previously solved problems warrants a check for excessive concentration of supervision. A model with preserved accuracy on those problems but few repairs warrants a check for missing disagreements. These are hypotheses for choosing a subsequent intervention. The aggregate counts do not identify which token caused an individual answer to change.

Historical checkpoint selection illustrates another limit. Across 88 checkpoints, negative validation distillation loss correlates with GSM8K accuracy at Spearman 0.88. Within 18 multi-arm runs it selects the best performer only five times, with mean regret 0.66 points. Shared checkpoints, uneven run sizes and retrospective analysis make this a diagnostic of selection risk.

The study conditions on failure and eligibility, uses related arithmetic tasks and reuses test feedback during development. Question resampling cannot capture training variability or dependence among generated templates. Changes in surprise also change token identity, target entropy and gradient magnitude. The experiments do not isolate those mechanisms or establish savings in total computation.

### Conclusion
Within a fixed archive, replacing eight aligned labels with strong disagreements recovers wrong answers with little net change in retention. Moving aligned labels at fixed composition produces a much smaller observed difference. The most informative next test is to freeze this replacement policy and measure both repairs and regressions on independently sourced problems under matched decoding budgets.

### References
> [1] Cobbe et al. Training Verifiers to Solve Math Word Problems. arXiv:2110.14168, 2021.
> [2] Qwen Team. Qwen3 Technical Report. arXiv:2505.09388, 2025.
> [3] Hu et al. LoRA: Low-Rank Adaptation of Large Language Models. ICLR, 2022.
> [4] Hendrycks et al. Measuring Mathematical Problem Solving With the MATH Dataset. NeurIPS, 2021.
> [5] Agarwal et al. On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes. ICLR, 2024.
> [6] Wang et al. Not All Disagreement Is Learnable: Token Teachability in On-Policy Distillation. arXiv:2605.26844, 2026.
> [7] Liu et al. Extremely Sparse Supervision Incentivizes Reasoning Ability. arXiv:2609.04565, 2026.
