# 13 — Complete Registry of Negative, Null & Failed-Replication Findings (2026-12-18 03:40 IST)

1. **Original Consequence-Horizon-Predicts-Learning-Horizon Hypothesis (`E13B`, `E5 CGD`):** Counterfactual predictor failed to predict optimal span (`-1.21 pp [-4.32,+1.90]`) and lost to `kl_prop`.
2. **Pure Token Spacing (`C025`, 3 seeds):** `spread − cluster = +0.23 pp [-0.83,+1.29]` — spacing alone does not drive execution.
3. **Qwen3-1.7B Coverage Reversal (`E25`, 3 seeds):** Seed-0 `-2.20 pp` reversal failed replication (`-0.25 pp [-1.09,+0.56]`).
4. **E22 MATH Advantage (`E22`, 3 seeds):** Seed-0 `+7.14 pp` MATH jump failed replication (`+1.26 pp`, SD `5.16`).
5. **PCGrad Gradient-Conflict Mitigation (`C020`, 2 seeds):** `-0.61 pp` at `1.97×` compute — clean null.
6. **C033 Clean Discordant Paired Continuation:** `75.59%` vs unchanged dense parent `76.04%` (`-0.45 pp`, $p=0.68$).
7. **Notch Universality (`C038`, `C043`, `C046`):** `notch − retain` is null on `Qwen3-1.7B` (`+0.40 pp`), `Llama-3.2-1B` (`-0.30 pp`), `C036` equal-weight macro (`+1.73 [-0.59,+3.98]`), and `C046` Official-Test macro (`-0.32 [-1.97,+1.24]`).
8. **C045 Interior Plateau Factorial (3 seeds):** `ME_S = -0.16`, `ME_A = -0.32`, `S×A = +0.08` — no effect inside `S ∈ [4,10] × A ∈ [42,52]`, proving moderate tokens are not harmful inside the plateau.
9. **C046 Far-OOD Low-Competence STEM (`P1 strong_8 − strong_0`):** `-0.79 pp [-2.45,+0.76]` on `AQuA+TheoremQA+AIME` official test macro (base `TheoremQA = 15.9%`, `AIME = 6.7%`).
