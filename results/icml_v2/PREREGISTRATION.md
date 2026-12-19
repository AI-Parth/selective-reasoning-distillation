# ICML v2 Experiment Preregistration

**Date:** 2026-12-13  
**Project:** Separation of Detection, Consequence, and Learning Horizons in Small LM Reasoning  
**Primary Student / Teacher:** Qwen3-0.6B / Qwen3-8B (cross-family: Qwen3-1.7B, SmolLM2-360M/135M -> SmolLM2-1.7B)  
**Primary Benchmarks:** GSM8K test (n=1,319), MATH-500 levels 1–3 (n=238)  
**Splits:** Problem-level split A (train) vs. split B (dev/val) on GSM8K train; official test sets never used for training or tuning.

## Primary Hypotheses & Falsification Criteria

1. **H1 (Controlled Learning Horizon — E1A/E1B/E1C):**
   - *Hypothesis:* At strictly matched eligible failed rollouts (n=2,013, 1,420 problems), supervised token count (32 positions/rollout, 64,416 tokens/epoch), optimizer steps, LoRA config (rank 8, 2 epochs), and seed, error-anchored supervision spanning 256 tokens (`error_256`) achieves higher end-to-end GSM8K accuracy than error-anchored supervision spanning 32 tokens (`error_32`), and outperforms same-rollout random-anchored supervision (`random_256`).
   - *Falsification:* If `error_256 <= error_32` or `error_256 <= random_256` on paired McNemar test ($p \ge 0.05$ or negative point difference across seeds), the learning-horizon advantage is falsified for fixed sparse budgets.
   - *Primary metric:* GSM8K test greedy accuracy (paired exact McNemar test; 5,000-resample problem-clustered bootstrap 95% CI). Secondary: MATH-500 L1–3 greedy accuracy, local fork repair rate, val top-1 agreement.

2. **H2 (Clean Consequence Horizon — E2):**
   - *Hypothesis:* Without any future-token or answer-marker leakage, predicting whether replacing a strong disagreement with the teacher's top-1 token flips final-answer correctness is near chance at $k=0$ and rises monotonically with preview offset $k \in \{0,1,2,4,8,16,32,64,128,256,512,\text{end}\}$, including on common surviving cohorts and answer-marker-free prefixes.
   - *Falsification:* If AUROC stays $\le 0.55$ on answer-marker-free prefixes across all $k$, or if length/termination controls explain all gain, then no genuine semantic consequence horizon exists prior to answer emission.
   - *Primary metric:* Strict-leakage-free AUROC and within-problem AUROC at each offset $k$; top-1 repair success vs. random and earliest-disagreement baselines.

3. **H3 (Local Repair Paradox — E3):**
   - *Hypothesis:* Adapters trained on localized fork/short-window supervision can achieve high local fork repair while failing to improve (or hurting) end-to-end accuracy, partially explained by collateral regressions (`correct -> incorrect` transitions) and downstream error cascades.
   - *Primary metric:* Local fork repair rate vs. end-to-end accuracy, per-problem transition matrix (`C->C`, `C->I`, `I->C`, `I->I`), and teacher-agreement preservation (`keep_agree`).

4. **H4 (Capacity & Cross-Family Generalization — E4):**
   - *Hypothesis:* Smaller students require longer downstream supervision spans than larger students ($\partial H_L / \partial C < 0$), and the horizon separation replicates outside the Qwen family (SmolLM2).
   - *Falsification:* If Qwen3-1.7B requires the same or longer span than 0.6B, or if SmolLM2 shows no gap between short and long error-anchored spans.

5. **H5 (Consequence-Guided Distillation — E5):**
   - *Hypothesis:* Allocating supervision spans using training-only predicted consequence / uncertainty-reduction signals improves the accuracy-compute frontier over fixed-width windows, random windows, and selective-distillation baselines at matched total supervision budget.

6. **H6 (Adaptive Teacher-Free Inference — E6):**
   - *Hypothesis:* Student-only short preview branching with a training-only learned scorer improves accuracy at matched total generated tokens (counting previews + discarded tokens) over greedy, entropy-gated, and fixed self-consistency baselines.

## Statistical Protocol
- **Paired comparisons:** Exact two-sided McNemar test on identical problem IDs.
- **Confidence intervals:** Problem-clustered bootstrap with 5,000 resamples.
- **Multiple comparisons:** Holm-Bonferroni correction within each experiment family.
- **Exploratory vs. Confirmatory:** Single-seed pilots (seed 0) are marked `exploratory`; 3-seed replications (seeds 0, 1, 2) on locked configs are marked `confirmatory`.
- **Exclusions:** None on test benchmarks; on E1A training, rollouts are restricted *a priori* to split-A failed rollouts with at least one strong disagreement ($p_T < 0.1$) and $\ge 256$ tokens remaining after that disagreement (n=2,013 rollouts, 1,420 problems).

## Amendment — 2026-12-13 14:22 IST (Position Confound Audit & E11–E13)
An independent statistical audit of E1A revealed that the first strong disagreement occurs at mean position `12.39`, whereas unrestricted same-rollout random anchors occur at mean position `62.92` (`80.38%` later). To address this confound and directly test the central hypothesis:

7. **H7 (Direct Consequence-Learning Relationship — E13, HIGHEST PRIORITY):**
   - *Hypothesis:* When failed split-A problems are partitioned into Low / Medium / High cross-fitted, confound-residualized $\hat{H}_C$ tertiles (balanced on rollout length, initial disagreement position `p0`, disagreement magnitude, prompt length, and problem difficulty; `654` rollouts / `20,928` supervised tokens per tertile), the learning benefit of extending supervision (`span=256` minus `span=32`) increases monotonically with $\hat{H}_C$ tertile.
   - *Falsification:* If `delta(high H_C) <= delta(low H_C)` across GSM8K test and held-out split-B tertiles, the direct $H_C \to H_L$ link is falsified.
8. **H8 (Position-Controlled Supervision — E11):**
   - *Hypothesis:* Matching the anchor position distribution (`pos_matched_random` vs `off_0`, plus offsets `0, +8, +16, +32, +64, +128` and semantic anchors `first_arith_op`, `first_num_comp`, `max_divergence`, `max_consequence`, `uniform`) separates the effect of *anchor timing* from *disagreement targeting* at both 32-token and 256-token spans.
9. **H9 (Preservation Regularization — E12):**
   - *Hypothesis:* Adding $\lambda L_{\text{preservation}}$ ($\lambda \in \{0.0, 0.1, 0.3, 1.0\}$) on teacher-aligned tokens ($p_T \ge 0.5$) reduces `C->I` collateral regressions while preserving `I->C` repairs under localized 32-token error supervision.

## Amendment 2 — 2026-12-13 15:52 IST (Independent Research Audit Corrections)
1. **E13 Relabeled:** `small-model-e13-hc-hl` (currently running) is explicitly labeled **E13 — Disagreement-Persistence Proxy** (`0.5 * H_NLL75 + 0.5 * H_COM`, residualized against confounds via cross-fitted OLS). It is NOT a learned counterfactual consequence predictor.
2. **E13B Added (Counterfactual Consequence vs. Learning Horizon):** Uses E2's 4,747 clean counterfactual pairs with strict problem-grouped 5-fold cross-fitting to construct 5 empirical horizon estimators (A: earliest stable calibrated prediction; B: AUC of prediction uncertainty; C: marginal loss reduction; D: time to informative divergence; E: disagreement-persistence proxy), explicitly separating retrospective measurement from prospective prediction (prefix + $k \le 8$ features only, zero future/target leakage).
3. **E4B Added (Matched Capacity Comparison):** Restricts Qwen3-0.6B and Qwen3-1.7B to the exact common eligible `(problem_id, sample)` cohort (640 rollouts across 515 common problems), matching problem IDs, sampling modes, supervised token count, optimizer updates, epochs, LoRA rank, and seeds (0, 1, 2) to test the **capacity × span interaction** directly with bootstrap CIs.
4. **E5 Relabeled & Upgraded:** Hand-designed persistence score in `e5_cgd.py` is explicitly labeled a heuristic baseline; the primary E5 method uses E13B-derived cross-fitted counterfactual consequence predictions.
5. **Revised Priority Order (after active E12/E13 finish):** E11 position controls → E13B counterfactual relationship → E4B matched capacity comparison → E10 replication → E5 learned adaptive method → E6 inference improvements.
