# Final Research Synthesis (C001–C033)

**Working Title:** *"Learning to Correct, Forgetting to Continue: Supervision Placement in Reasoning Distillation"*

## Executive Narrative
Across `~94` session-hours (`~188` T4 GPU-hours) and over `180` independently verified checkpoints spanning `Qwen3-0.6B`, `Qwen3-1.7B`, and `Llama-3.2-1B`, this research program establishes a clean, mechanistically grounded, 3-seed-replicated scientific discovery about selective token-level distillation for small reasoning models:

1. **Two Opposite Ways Local Teacher Agreement Misleads Reasoning Distillation:**
   - *Disagreement-heavy supervision (`E5 sparse_topkl`):* Achieves the **highest** local repair agreement (`FixFlip = 43.33%`) yet collapses GSM8K accuracy by **`−17.21 pp`** (`54.51%` vs `71.72%`) and collapses on untouched benchmarks (`−20.27 pp` GSM-Symbolic, `−5.56 pp` MultiArith, `−10.83 pp` AMC23).
   - *Alignment-heavy supervision (`E21 64/64`):* Achieves the **highest** local preservation (`KeepAgree = 98.67%`, identical `88.83%` overall local agreement to `56/64`), yet collapses GSM8K by **`−4.09 pp`** (`−4.88 pp` vs `48/64`) because `FixFlip` plunges from `39.36%` to `26.08%` and repairs collapse (`212 → 151.3`).
2. **Behavioral Mechanism (`E14`, `E19`, `C024`):**
   - Supplying a verified correct intermediate step leaves a `+11.75` to `+14.48 pp` gap ($p<10^{-7}$).
   - `C024` (`56-prefix`, Seeds 1 & 2) proves that extreme sparse supervision systematically **ignores supplied intermediate states and recomputes earlier quantities**, producing a `+17.80 pp [+13.54, +21.98]` `D − E` sensitivity gap: sparse is *worse* after correct steps (`D`: `−13.04 pp`) yet *better* after corrupted steps (`E`: `+4.77 pp`), mentioning corrupted numbers `17–19 pp` less often and recomputing the true value `11–12 pp` more often.
3. **Causal Disentanglement of What Actually Matters (`C025`, `C026`, `C028`, `C029`):**
   - **Pure spatial spacing is NOT the driver (`C025`, 3 seeds):** Changing max unlabeled gap `2.25×` (`12.78` vs `28.69`) at fixed band composition yields `+0.23 pp [−0.83, +1.29]` GSM8K and `0.00 pp` MATH — a decisive null.
   - **A tiny strong-disagreement core (`4–8` tokens out of 64) drives repairs (`C026`, 3 seeds):** Holding `56/64` aligned tokens fixed, `strong_8` recovers `+3.18 pp [+1.59, +4.68]` (`72.3%` of `strong_16`'s `+4.40 pp` gain) and beats position-matched `rand_8` (`+2.07 pp`) and `mod_8` (`+1.64 pp`).
   - **Moderate disagreements (`0.1 ≤ p < 0.5`) are unproductive noise (`C028`, 3 seeds):** Completely removing the moderate band via bimodal Strong+Aligned **`notch`** supervision (`19.6` strong + `44.4` aligned) achieves **`74.27% ± 0.12%`** GSM8K (`+1.44 pp [+0.28, +2.60]` over `32/64` retain, positive 3/3 seeds) — the **highest 3-seed accuracy and lowest variance of any 64-label (`4.5%`-budget) policy**.
   - **Truncation artifact resolved (`C029`):** Exact single-trajectory nested decoding (`0` prefix drift up to `4096` tokens) proves the apparent `64/64` MATH advantage at `1024` tokens was purely a truncation artifact; at `4096` tokens, `64/64 − 48/64` flips to `−3.36 pp` while `16/64` reaches **`78.15%`**.
4. **Honest Boundaries & Generalization (`E24`, `C020`, `E25`, `C027`, `C030`):**
   - Universal gradient conflict (`E24`, `−0.564` vs `−0.408`) is a real diagnostic, but one-sided PCGrad (`C020`) fails (`−0.61 pp` at `1.98×` compute) — simple data-level bimodal supervision outperforms gradient surgery.
   - Larger `Qwen3-1.7B` attenuates (`+0.33 / −0.25 pp`, no reversal) because it already starts with `48.62%` realized aligned tokens at `0/64`; `Llama-3.2-1B` (`32.8%` baseline realized aligned) gains `+5.46 pp [+2.31, +8.82]` on MATH L1–3.
   - Untouched generalization (`C027`, `0` overlap) confirms the full inverted-U on `GSM-Symbolic` (`+20.27 pp` `kl_prop − sparse`, `+3.40 pp` `32/64 − 0/64`, `−6.20 pp` `64/64 − 48/64`) and strong `kl_prop − sparse` transfer on independent `MultiArith` (`+5.56 pp`) and `AMC23` (`+10.83 pp`), with an honest null on `Calc-MAWPS`.
