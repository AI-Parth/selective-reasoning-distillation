# 09 — C048 Timing & Target-Source Mechanistic Interventions (3 Seeds, 9 Models)

- **Artifacts:** `results/icml_v5/C048_timing_target/c048_verified_stats.json` (`wall=9,316.6s` = `2.59` session-h / `5.18` T4-h).
- **Timing Intervention (identical 56 fixed aligned anchors + 8 strong disagreements, `1,950` traces, 3 seeds):**
  - `early_strong8` (`mean_rel_pos = 44.73`, `mean_nll = 0.737`): GSM8K **`70.86%`**
  - `topnll_strong8` (`C026 strong_8`): GSM8K **`72.86%`**
  - `late_strong8` (`mean_rel_pos = 175.48`, `mean_nll = 0.700`): GSM8K **`73.64%`**
  - **`late_strong8 − early_strong8 = +2.78 pp [+1.19, +4.37]`** (`ΔR = +3.67`, `ΔK = +2.28`)!
  - **`late_strong8 − strong_0 = +3.97 pp [+2.55, +5.43]`** (`ΔR = +8.83`, `ΔK = +1.26`)!
- **Target-Source Intervention (identical Notch mask `pos_mask_sha256`, `2,013` traces, 3 seeds):**
  - `notch_soft` (`C028` top-5 soft teacher): **`74.27%`** vs `notch_onehot` (hard top-1 teacher): **`73.01%`** → **`+1.26 pp [+0.05, +2.45]`** (`ΔR = +1.77`, `ΔK = +0.98`).
