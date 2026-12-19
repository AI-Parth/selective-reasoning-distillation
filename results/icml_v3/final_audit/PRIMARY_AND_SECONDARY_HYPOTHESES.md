# Primary and Secondary Hypotheses Ledger (C001–C033)

## 1. Primary Hypotheses — Final Verdicts

| ID | Hypothesis | Experiment(s) | Pre-Specified Primary Contrast | Verdict |
|---|---|---|---|---|
| **H1** | Local teacher imitation at repair forks can increase while end-to-end reasoning collapses (Local Repair Paradox). | E5 (3s), E8, C027 (3s) | `kl_prop − sparse_topkl` on GSM8K & untouched benchmarks | **CONFIRMED** (`+17.21 pp` GSM8K, `+20.27 pp` GSM-Symbolic, `+5.56 pp` MultiArith, `+10.83 pp` AMC23) |
| **H2** | Extreme sparse supervision damages prefix-conditioned state propagation, causing worse continuation after correct steps (`D`) yet better recovery after corrupted steps (`E`). | E14, E19, C024 (`56-prefix`) | `(D − E)_prop − (D − E)_sparse` on 587 GSM8K (Seeds 1 & 2) | **CONFIRMED** (`+17.80 pp [+13.54, +21.98]`; s1 `+16.52`, s2 `+19.08`) |
| **H3** | Balancing corrective and teacher-aligned supervision at fixed 64 labels produces an inverted-U trade-off between repair and preservation. | E20/E21 (21 models), C027, C029 | `16/64 − 0/64` and `64/64 − 48/64` on GSM8K (3 seeds) & MATH (`4096` exact) | **CONFIRMED** (`+2.60 pp` rise; `−4.88 pp` collapse at `64/64`; MATH reverses to `−3.36 pp` at `4096`) |
| **H4** | Pure spatial spacing (reducing max unlabeled gap) causally drives execution gains at fixed band composition. | C025 (`57-spacing`, 3 seeds) | `spread − cluster` on GSM8K & `gsm/D/correct` | **REJECTED** (`+0.23 pp [−0.83, +1.29]` GSM8K, `0.00 pp` MATH) |
| **H5** | A very small strong-disagreement core (`4–8` tokens out of 64) restores most repair capability while preserving execution, and outperforms moderate/random replacements at fixed spacing. | C026 (`63-min-corr`, 3 seeds) | `strong_{4,8,16} − strong_0`, `strong_8 − {mod_8, rand_8}` | **CONFIRMED** (`strong_8 − strong_0 = +3.18 pp [+1.59, +4.68]`; `strong_8 − rand_8 = +2.07 pp`; `strong_8 − mod_8 = +1.64 pp`) |
| **H6** | Moderate disagreements (`0.1 ≤ p < 0.5`) have opposite effects across `Qwen3-1.7B` vs `Qwen3-0.6B`. | C028 (`58` vs `59`, 3 seeds) | `(1.7B_swap − 1.7B_retain) − (0.6B_swap − 0.6B_retain)` | **NULL INTERACTION** (`+0.20 pp [−1.14, +1.57]`), **BUT** exploratory `0.6B notch` (`0` moderate) yields `+1.44 pp [+0.28, +2.60]` (`74.27% ± 0.12%`) |
| **H7** | Counterfactual consequence horizon (`H_C`) predicts optimal learning horizon (`H_L`). | E2, E13B, E5 | High-vs-Low consequence group span interaction | **REJECTED** (`−1.21 pp [−4.32, +1.97]`) |
| **H8** | Larger models reverse sign under aligned reservation (`∂H_L / ∂C < 0` scaling law). | E4B, E25 (3 seeds) | `Qwen3-1.7B` `32/64 − 0/64` & `1.7B − 0.6B` interaction | **REVERSAL REJECTED** (`1.7B` 3-seed `−0.25 pp`); **ATTENUATION CONFIRMED** (`0.6B` gained more in 6/6 cells, explained by `48.6%` baseline realized alignment) |
| **H9** | Explicit one-sided PCGrad projection resolves correction–preservation conflict better than joint balanced supervision. | E24, C020 (2 seeds) | `pcgrad_cov50 − std_cov50` on GSM8K | **REJECTED** (`−0.61 pp [−2.16, +0.99]` at `1.98×` compute) |

## 2. Secondary & Exploratory Hypotheses
- **E22 Target Source (`aligned_parent` vs `aligned_teacher`):** `+0.63 pp [−0.48, +1.69]` GSM8K, `+0.70 pp [−1.82, +3.22]` MATH on identical masks — compatible with similar performance (no equivalence claimed); Seed-0 MATH jump vs `random_posmatched` (`+7.14 pp`) failed to replicate (`+1.26 pp` 3-seed).
- **C030 Validation Objective Mismatch:** `-val_kd` has `rho = +0.8765` globally across 88 checkpoints, but only `27.8%` exact Top-1 hit rate within equal-budget experiments (`mean regret = 0.66 pp`).
- **C021 Adaptive Supervision:** Failed strict Split-B validation selection; `adapt_disagree_density` (`74.60%`) remains exploratory only.
- **C031 (`62-distance`):** Deprioritized per pre-specified rule after 3-seed `C025` rejected pure spacing.
- **C032 (`60-target`, `61-timing`):** Deprioritized P2 secondary experiments per Codex guidance.
