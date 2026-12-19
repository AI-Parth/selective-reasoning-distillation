# Independent response to the two manuscript reviews

Internal planning memo. Keep separate from anonymous submission files.

## Decision

The paper is borderline. I would ask for another controlled test before recommending acceptance. The underlying question is valuable. Neither a new optimizer nor a new generally effective selector has been demonstrated. The two informal scores use different rubrics and give no calibrated acceptance probability.

## Changes made in the separate revision

The abstract and lead figure now compare Strong8 with the random-bin control, alongside an explicit negative transfer result. Both random comparisons were available before the reviews. Emphasizing them now is a framing decision. Only the Llama study has a logged advance plan for the two primary contrasts. The stricter sampled-base and seed analyses are retrospective. The appendix reports the learning-rate schedules separately, distinguishes turnover from between-seed variation, and describes the shared mask. No additional GPU fits or human annotations were used.

## What the evidence settles

1. **The 17.21-point gap is a bundled comparison.** Global assigns 15–235 labels per trace and only 4.71% of all selected targets are aligned. The reconstructed pooled window rule assigns 17–132 labels and 32.86% aligned. Enforcing exactly 64 per trace gives 33.92% aligned. These masks together separate candidate region from quotas in two steps. The middle adapter does not exist. Global improves local imitation at both successful and unsuccessful interventions. The ranking reversal is real for those two fitted policies. Its cause remains unresolved.
2. **The proposed eight-position rule is already inside the reservation family.** On all 1,950 common windows the 56 fixed anchors are identical, and the next eight highest-surprise positions are strong by eligibility. All 124,800 selected positions coincide. Strong8 scores 0.28 points below the historical Reserve56 on GSM8K, with a different cohort. The new evidence comes from changing the eight controls on a common cohort and replicating the comparison in Llama.
3. **A stronger comparison survives.** Strong versus position-binned random improves GSM8K by 2.07 and 2.75 points on Qwen and Llama. All six paired seed differences are positive. Changes in repair minus changes in retention are 5.68 and 5.52 points. The analogous accuracy effects on MATH are −0.14 and +0.70, with wide intervals. The 757-item follow-up estimates of −0.68 points macro and −0.62 pooled concern Strong versus aligned. Random was absent from that suite. This distinction matters when framing an external replication.
4. **A greedy reference exaggerates some differences.** The 16 frozen-base samples per question match all archived texts and lengths across GSM8K and MATH. The sampled-base weighted repair-minus-retention gap on Qwen GSM8K is +4.76 [2.54, 6.97] against random and +5.32 [3.10, 7.47] against aligned. Replacing greedy correctness with each of the 16 reference columns gives positive gaps in all 16 for both contrasts. These columns share the same questions, adapters and decoding run. They are not 16 independent replications. On MATH the weighted components for Strong versus random are +0.51 and −0.45, much smaller. Llama has no equivalent check here.
5. **Answer churn has a substantial background rate.** Qwen Strong and Aligned disagree on 12.44% of initially correct question–seed pairs. Different seeds of the same policy disagree 10.07% and 9.92% of the time. Llama gives 18.29% versus 12.72% under each policy. Seed comparisons are a descriptive reference. Subtraction cannot identify switches caused by selection. A random perturbation adapter was not evaluated.
6. **Three fits still limit precision.** On the fixed GSM8K test, descriptive paired seed t intervals for Strong versus random are [0.86, 3.28] on Qwen and [−0.49, 6.00] on Llama. Against aligned both seed intervals include zero. These estimates assume independent approximately normal paired seed effects. With three seeds this assumption cannot be assessed. Question intervals have a different target. Neither calculation covers a new archive.
7. **Mechanistic interpretation remains open.** A negative gradient cosine and the response to a corrupted prefix are diagnostics. The projection result is inconclusive. The 60 discordant continuation pairs were selected on model behavior and do not classify the actual Strong8 training positions. Do not use them to estimate the proportion of genuinely erroneous strong tokens.

## Proposed next experiment for Gemini

Plan only. No jobs have been launched. Freeze the plan, code revision, seed list and data manifest before training. Retain negative and failed runs.

### C051. Decompose the extreme baseline under one training recipe

Use the original Qwen3-0.6B archive, same 2,013 eligible rows, original prefixes, top-five targets, 128,832 labels per epoch and identical order, update counts, loss normalization, optimizer, learning rate, schedule and decoding. Use a shared trainer and paired seeds. Prefer five paired runs if affordable. Record masks, count distributions, band proportions, effective label weights per optimizer step, truncations, sample IDs and adapter weights. Do not substitute runs from the old cosine schedule for arms using warmup plus linear decay.

- A. Rank all eligible tokens globally by observed teacher surprise.
- B. Rank globally only inside the anchored 256-token windows, with a total budget of 128,832 and no per-trace quota.
- C. Rank inside each anchored window and select exactly 64 per trace.
- D. Select the first 64 positions in each anchored window.

Use B−A for changing candidate support under pooling, C−B for enforcing quotas inside windows, and C−D for ranking versus contiguity at equal quotas. Each comparison changes the induced target distribution. It cannot by itself isolate a pure semantic cause. A paired replication of the original variable span is useful only if directly retaining the 17.21-point headline. Report each arm versus the frozen student. An implausible baseline collapse should trigger a data and optimizer audit before interpretation.

### C052. Replicate the central contrast across new archives

Use the same frozen question split, with newly sampled failures under independent rollout RNG seeds. Report overlap of greedy rows, prompt IDs and identical continuations with the original. A repeated deterministic greedy half means partially refreshed archives. Include a sampled-only sensitivity analysis or use disjoint prompt blocks to probe independence. Aim for at least three fresh archives with at least two paired training seeds per archive. Hold all 56 anchors and eligible traces common across Strong, binned Random and Aligned. Resample random masks across archive replicates using logged mask seeds. Do not count repeated test questions as independent. If compute is tight, prioritize Strong versus Random.

Freeze contrasts before opening results. Primary outcomes are Strong−Random accuracy on GSM8K and the difference in repair and retention changes. Report per-archive and per-seed effects, between-archive dispersion, question-paired intervals and a prespecified multiplicity correction. For transfer use identical policies on a disjoint, fully specified text-only suite with options preserved and externally required images removed by source metadata before scoring. Designate equal benchmark weights in advance. A transfer null should narrow the paper's scope.

### C053. Classify the selected training sites

Draw a stratified probability sample from actual Strong8 and matched random positions before inspecting token meaning. Sample by problem first, retain inclusion probabilities, and separate fully random overlap with the strong band. Rate the student token in context and the teacher alternative independently. Use two blinded raters and categories for mathematical error, valid alternative, notation or formatting, existing upstream mistake, and insufficient evidence. Allow ambiguous cases. Use blinded order, record independent labels, report agreement and uncertainty clustered by problem, then adjudicate. For token fragments show enough neighboring text to identify the full mathematical unit. Report both weighted prevalence and raw counts. This can establish enrichment. It cannot establish that those exact errors explain downstream gains.

### Optional scope extensions

Only after the controlled comparison, test a second round of rollout refresh under the same cumulative teacher budget. Report that as a multi-round check. A genuinely online comparison would also require matched data generation and online baselines. Thinking mode or a larger family tests a different question. Avoid changing the archive, rollout mode and model scale in a single comparison.

## Decision rule

If B recovers most of the deficit, lead with support restriction. If C adds most of the recovery, lead with quotas. If neither isolates a robust effect, retire the allocation headline. If Strong versus Random survives new archives but not transfer, frame the finding as domain-specific. If it fails across archives, report the failure and reassess whether the evaluation protocol alone warrants submission.
