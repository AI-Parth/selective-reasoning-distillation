# Skeptical Reviewer Objections & Pre-Emptive Defenses (ICML)

1. **Objection 1 — "GSM8K test was evaluated repeatedly across exploratory cycles; could your gains be selection bias?"**
   - *Defense:* Every major finding is backed by **3 independent training seeds** AND confirmed on our **frozen, dated, zero-overlap untouched suite (`C027`)**: `E5 kl_prop − sparse` replicates on `GSM-Symbolic` (`+20.27 pp`), independent `MultiArith` (`+5.56 pp`), and independent `AMC23` (`+10.83 pp`), and the full inverted-U replicates on `GSM-Symbolic` (`+3.40 pp` at `32/64`, `−6.20 pp` at `64/64`). We explicitly disclose repeated GSM8K usage and report `Calc-MAWPS` as an honest null.

2. **Objection 2 — "Maybe `64/64` only looks worse on GSM8K because it's better on MATH?"**
   - *Defense:* Directly refuted by **C029** exact single-trajectory nested decoding (`0` prefix drift). The apparent `+0.84 pp` MATH advantage of `64/64` at `1024` tokens was a truncation artifact of shorter outputs; at `2048` and `4096` tokens, `64/64 − 48/64` flips to `−1.26 pp` and **`−3.36 pp`** while `16/64` reaches **`78.15%`**.

3. **Objection 3 — "Isn't your coverage effect just spatial spacing across the 256-token window?"**
   - *Defense:* Directly tested and **falsified** by 3-seed **C025** (`57-spacing`, 9 models): changing max gap `2.25×` (`12.78` vs `28.69`) at fixed band composition gave `+0.23 pp [−0.83, +1.29]` GSM8K and `0.00 pp` MATH. Instead, **C026** (3 seeds) and **C028 `notch`** (3 seeds) isolate **composition** — a small strong-disagreement core (`4–8+` tokens, `p<0.1`) paired with teacher-aligned coverage (`p≥0.5`) while discarding noisy moderate tokens (`0.1≤p<0.5`).

4. **Objection 4 — "You didn't beat fixed coverage with a fancy adaptive algorithm (`C021`) or PCGrad (`C020`). Where is the algorithmic contribution?"**
   - *Defense:* We frame the paper honestly as a **mechanistic discovery + simple, zero-overhead supervision rule**. Showing that PCGrad (`1.98×` cost, `−0.61 pp`) and complex consequence-guided allocators (`E13B`, `C021`) lose to simple **Bimodal Strong+Aligned (`notch`) Supervision** (`74.27% ± 0.12%`, `4.5%` of dense labels, `0` extra compute) is a *strength* for ICML reviewers who value simplicity and falsification over over-engineered methods.

5. **Objection 5 — "Why didn't `Qwen3-1.7B` show the same gain?"**
   - *Defense:* We explicitly retract any monotonic scaling law or reversal claim (`Qwen3-1.7B` 3-seed `32/64 − 0/64 = −0.25 pp`). We show that `Qwen3-1.7B` already has **`48.62%`** realized teacher-aligned coverage inside its `0/64` mask (vs `33.9%` for `Qwen3-0.6B` and `32.8%` for `Llama-3.2-1B`), placing it on the flat plateau from the start.

6. **Objection 6 — "Numerical mentions in `C024` are only proxies for state propagation."**
   - *Defense:* Explicitly acknowledged. We pair numerical-mention proxies with exact `D`, `E`, `omit`, and `equiv` accuracy contrasts (`+17.80 pp` pooled `D−E` gap), repetition-loop counts, synthetic addition-chain depth controls, and a **blinded 60-item qualitative sample** (`blinded_qualitative_sample_60.jsonl`) ready for human verification.
