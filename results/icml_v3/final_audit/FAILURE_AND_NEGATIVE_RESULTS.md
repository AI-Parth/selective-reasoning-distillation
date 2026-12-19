# Failure, Null, and Contradictory Results Registry (C001–C033)

Per project integrity rules, every negative, null, non-replicated, and failed engineering result is preserved transparently.

## 1. Scientific Hypotheses Rejected or Unsupported
1. **Consequence-Guided Learning Horizon (`E13B`, `E5`):** Counterfactual consequence predictors achieved high retrospective AUROC (`0.797` at 256 tokens in `E2`), but failed to predict optimal learning span (`−1.21 pp [−4.32, +1.97]` high-vs-low interaction) and lost to simpler allocation in `E5` (`69.80%` vs `71.72%`).
2. **Pure Spatial Spacing (`C025`, 3 seeds):** Changing max unlabeled gap `2.25×` (`12.78` vs `28.69`) at fixed band composition yielded `+0.23 pp [−0.83, +1.29]` on GSM8K and `0.00 pp [−2.80, +2.80]` on MATH L1–3. Pure spacing is **explicitly rejected**.
3. **Capacity-Dependent Reversal (`E25`, 3 seeds):** `Qwen3-1.7B` Seed-0 `−2.20 pp` reversal did **not** replicate in Seeds 1 (`+0.61 pp`) or 2 (`+0.83 pp`), averaging `−0.25 pp [−1.09, +0.61]`. Attenuation survived (`0.6B` gained more in 6/6 matched cells), explained by `1.7B` already having `48.62%` realized aligned tokens at `0/64`.
4. **Moderate-Disagreement Capacity Interaction (`C028`, 3 seeds):** `(1.7B_swap − 1.7B_retain) − (0.6B_swap − 0.6B_retain) = +0.20 pp [−1.14, +1.57]` GSM8K, `−0.56 pp [−3.78, +2.66]` MATH — clean null.
5. **E22 Seed-0 MATH Transfer Jump (`C018`, 3 seeds):** `+7.14 pp` in Seed 0 washed out in Seeds 1 (`−0.84 pp`) and 2 (`−2.52 pp`) to `+1.26 pp` (SD `5.16`).
6. **Causal PCGrad Gradient Surgery (`C020`, 2 seeds):** Despite `97.01%` conflicting steps, one-sided PCGrad yielded `−0.61 pp [−2.16, +0.99]` GSM8K at `1.98×` wall time.
7. **Adaptive Supervision (`C021`):** Failed strict Split-B validation selection (`random_var_matched` won validation); `adapt_disagree_density` (`74.60%` GSM8K) remains exploratory only.
8. **Fresh Answer Selection (`C005`):** `rankmix_fresh` and `top2_group_verifier` failed to beat `SC16`/`E7_16` on fresh streams (`top2` lost `−2.33 pp` on SVAMP, $p=0.0156$).
9. **78%+ Single-Pass Greedy Target (`C004`/`E23`):** Highest single-pass `0.6B` greedy reached `77.03%` (`E23`, `+0.83 pp` vs parent, $p=0.386$, did not win dev); original `C004` null (`+3` net, $p=0.857$) retained.
10. **Independent `Calc-MAWPS` (`C027`):** Clean null across all policies (`66.5%–70.5%`, `kl_prop − sparse = −0.38 pp`, `16/64 − 0/64 = −0.26 pp`), whereas `MultiArith` (`+5.56 pp`), `AMC23` (`+10.83 pp`), and `GSM-Symbolic` (`+20.27 pp`) strongly replicated.
11. **SmolLM2-360M (`E4`):** Baseline `6.97%` GSM8K too weak to test span/coverage effects (`9.70% → 9.40%`).

## 2. Engineering Failures Encountered & Resolved
- `parthasati12` v1 DNS failure → resolved via phone verification.
- `E24 v1` OOM (`model.eval()` disabled checkpointing) → fixed with `sub_bs=2` FP32 CPU accumulation.
- `E25 q17b v1` `SIGKILL: 9` (parallel FP32 eval RAM OOM) → fixed with FP16 merge + sequential eval.
- `E23 v1` `SIGKILL: 9` (two parallel FP16 `Qwen3-8B` copies > 30GB RAM) → fixed with single `device_map="auto"`.
- `E21 s1/s2` v1 CRLF patch bug (re-ran Seed 0) → fixed directly in `v2` (superseded v1 excluded from all summaries).
- `59-band-large-s0` transient Kaggle CDN download timeout → succeeded cleanly on retry.
- **Unresolved:** `E6` true online wall-clock latency benchmark not executed (pooled-batch estimates formally withdrawn).
