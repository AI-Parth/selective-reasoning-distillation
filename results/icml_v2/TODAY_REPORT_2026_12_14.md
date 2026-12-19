# Today's Research Execution Report — 2026-12-14 (IST)

**Prepared by:** ML Research Engineering Agent (Gemini)  
**Project Root:** `D:\Research` | **Output Root:** `D:\Research\results\icml_v2`  
**Machine-Readable Comparison Table:** `results/icml_v2/comparison_table_2026_12_14.csv` and `.json`  
**Dated Analysis Plan & Audits:** `results/icml_v2/audit_2026_12_14/ANALYSIS_PLAN_2026_12_14.md`

---

## 1. Executive Scientific Summary

Today's experiments tested the **Correction–Execution–Preservation** framework through 3-seed replications (`E1A`, `E4B`, `E5`), a shared-prefix execution study (`E14` pilot + full confirmation), a CPU mask/collapse audit, and a controlled 2×2 fragmentation × selection factorial (`E15`).

### Major Verified Discoveries
1. **E14 Shared-Prefix Execution Confirms Impaired Execution & Broad Degradation ($p < 10^{-7}$ to $p < 10^{-25}$):**
   - Across `524` disjoint E2 Split-B problems and `512` fresh disjoint GSM8K test problems (zero overlap with training or pilot), **`e5_sparse_topkl_s0`** achieves high free-choice local teacher agreement (`53.82%` vs `51.72%` for `e5_kl_prop_s0`), yet **even when supplied the exact Python-verified correct intermediate step `D`**, `e5_kl_prop_s0` (`71.29%`) beats `e5_sparse_topkl_s0` (`58.20%`) by **`+13.09%`** `[+8.40%, +17.77%]` (exact McNemar $p = 5.91 \times 10^{-8}$). **78.9%** of the `+16.60%` free-generation gap persists after supplying the verified correct step.
   - On **neutral correct base prefixes `N_neutral`**, `e5_sparse_topkl_s0` (`69.66%`) drops **`−23.47%`** below untouched `base_06b` (`93.13%`, $p = 1.18 \times 10^{-25}$) and `−20.80%` below `e5_kl_prop_s0` (`90.46%`, $p = 1.04 \times 10^{-20}$).
   - **Direct causal proof of execution gain from supervision span (`E1A 256` vs `E1A 32`):** With **identical** local fork agreement (`51.53%` vs `51.53%`), `e1a_error_256_s0` (`74.41%`, tying dense `c0_all` at `74.22%`) beats `e1a_error_32_s0` (`69.73%`) by **`+4.69%`** `[+1.37%, +8.01%]` ($p = 0.00631$) after verified step `D`.
2. **E15 2×2 Factorial RULES OUT Pure Token-Level Fragmentation (`−1.14% [−3.94%, +1.67%]`):**
   - Within the common 256-token region `[p0, p0+256)` at exact `128,832` labels/epoch (`64` per rollout), **`highnll_isolated`** (`64 × 1` strictly nonadjacent tokens, `mean NLL = 1.866`) does **not** collapse — it achieves **`74.30%`** GSM8K (highest of all 4 cells, only `84` `C→I` regressions vs `257–291` in `E5 sparse_topkl`), outperforming `highnll_contiguous` (`72.71%`), `random_isolated` (`73.39%`), and `random_contiguous` (`72.93%`).
   - Combined with the E5 CPU mask audit (`audit_2026_12_14/e5_mask_audit.json`), this narrows the mechanism of `E5 sparse_topkl`'s collapse (`54.51% ± 1.86%`) to **extreme global NLL concentration with zero low-NLL anchor tokens (`p10 NLL = 0.775`, `mean NLL = 2.84`, `7.2%` final-answer region)** rather than non-adjacency per se.
3. **E1A 3-Seed Replication (Seeds 0, 1, 2) Confirms Both In-Domain Span Gain & Cross-Benchmark Reversal:**
   - GSM8K `error_256 − error_32`: **`+2.98%`** (across-seed SD `0.24%`; problem-bootstrap 95% CI `[+1.52%, +4.42%]`; significant in 3/3 seeds).
   - MATH L1–3 `error_256 − error_32`: reverses in 3/3 seeds (`−3.22%`, SD `1.48%`, prob-CI `[−7.00%, +0.70%]`).
   - **Dataset × Span interaction (`GSM8K − MATH`, error):** **`+6.20%`** `[+2.13%, +10.39%]`.
4. **E5 3-Seed Replication (Seeds 0, 1, 2) Confirms the Local Repair Paradox (`+17.21%`) While Tempering the `kl_prop` Win:**
   - `kl_prop` (`71.72% ± 1.87%`) vs `sparse_topkl` (`54.51% ± 1.86%`, highest `FixFlip = 43.33%`, `271.7` mean `C→I` regressions): **`+17.21%`** (SD `3.35%`, prob-CI `[+15.11%, +19.28%]`, $p < 10^{-5}$ in 3/3 seeds).
   - `kl_prop` vs `fixed_64` (`70.58% ± 0.66%`): **`+1.14%`** (SD `2.46%`, prob-CI `[−0.23%, +2.58%]`) — single-seed lead did **not** confirm across 3 seeds.

---

## 2. Strongest Evidence Against Our Preferred Explanations
1. **Against pure fragmentation as the collapse mechanism:** E15 `highnll_isolated` (`64 × 1` nonadjacent tokens) scored `74.30%` GSM8K with zero collapse (`Grouping × Selection = −1.14% [−3.94%, +1.67%]`).
2. **Against `kl_prop` (mean teacher NLL) as a universally superior adaptive allocator:** Across 3 seeds, `kl_prop` (`71.72% ± 1.87%`) does not significantly beat `fixed_64` (`70.58% ± 0.66%`) or `random_alloc` (`70.68% ± 0.23%`), and scores slightly lower on MATH (`68.77%` vs `69.89%`).
3. **Against a confirmed capacity scaling law ($\partial H_L / \partial C < 0$):** E4B 3-seed matched-cohort interaction (`0.6B − 1.7B`, error) is positive in 3/3 seeds (`+1.21%`, SD `0.46%`) but its 95% CI crosses zero (`[−0.68%, +3.16%]`), and SmolLM2-360M showed a competence floor (`9.70% → 9.40%`).
4. **Against error-localization specificity:** E1A 3-seed Error-vs-Random span interaction is null (`+0.56% [−1.29%, +2.48%]`), and E11 showed position-matched random anchors beat `off_0`.
5. **Against naive $H_C \to H_L$ mapping:** E13B counterfactual horizon grouping produced a null/reversed interaction (`−1.21% [−4.32%, +1.90%]`), and E5 `cgd_learned_cf` (`69.80% ± 0.50%`) trailed `kl_prop` by `−1.92%`.

---

## 3. Complete Job & Artifact Inventory

### A. Completed & Verified Today (10 GPU Kernels + 5 CPU Audits)
| Experiment | Kernel Slug | Session-h (2×T4) | Verified Artifact Path |
|---|---|---|---|
| **E1A Seed 1** | `parthasati/small-model-e1a-s1` | 1.10 | `results/icml_v2/E10_replication/e1a_s1` |
| **E1A Seed 2** | `parthasati/small-model-e1a-s2` | 1.10 | `results/icml_v2/E10_replication/e1a_s2` (+ `e1a_3seed_summary.json`) |
| **E4B Seed 1** | `parthasati/small-model-e4b-s1` | 2.27 | `results/icml_v2/E10_replication/e4b_s1` |
| **E4B Seed 2** | `parthasati/small-model-e4b-s2` | 2.16 | `results/icml_v2/E10_replication/e4b_s2` (+ `e4b_3seed_summary.json`) |
| **E5 Seed 1** | `parthasati/small-model-e5-s1` | 1.83 | `results/icml_v2/E10_replication/e5_s1` |
| **E5 Seed 2** | `parthasati/small-model-e5-s2` | 1.83 | `results/icml_v2/E10_replication/e5_s2` (+ `e5_3seed_summary.json`) |
| **E14 Pilot** | `parthasati/small-model-e14-pilot` | 0.43 | `results/icml_v2/E14_shared_prefix_execution/e14_pilot` |
| **E14 Main** | `parthasati/small-model-e14-main` | 1.88 | `results/icml_v2/E14_shared_prefix_execution/e14_main` (+ `e14_main_stats.json`) |
| **E15 Factorial** | `parthasati/small-model-e15-factorial` | 1.16 | `results/icml_v2/E15_fragmentation/e15_s0` (+ `e15_factorial_stats.json`) |
| **CPU Audits** | Local CPU | 0.00 | `results/icml_v2/audit_2026_12_14/` (`ANALYSIS_PLAN`, `e5_mask_audit`, `e15_balance_diagnostics`, `e16_mask_audit`) |

### B. Queued / Blocked on Kaggle (Likely Hit 30h Weekly Free GPU Cap at `30.81` Session-h)
| Experiment | Kernel Slug | Est. Session-h | Staged Code Path | Notes |
|---|---|---|---|---|
| **E8 Robustness (9 models)** | `parthasati/small-model-e8-robustness` | ~1.4h | `kaggle/31_e8_robustness/e8_robustness.py` | Queued since 17:18 IST; ready to run as soon as quota/queue clears |
| **E1C Directionality** | `parthasati/small-model-e1c-directionality` | ~1.2h | `kaggle/14b_e1_controls/e1c_directionality.py` | Queued since 18:58 IST; CPU-audited (3,629 rollouts, 32 tok/ep) |

### C. Deferred (Runnable, Compiled & CPU-Audited)
| Experiment | Est. Session-h | Staged Code Path | Notes |
|---|---|---|---|
| **Priority 3 — E16 Hybrid Supervision** | ~1.1h | `kaggle/34_e16_hybrid/e16_hybrid.py` | Audited (`128,832` labels across 3 arms + Split-B validation-only selection) |
| **Optional E6 Unpooled Latency** | ~0.8h | — | Lower priority; E6 latency claim formally withdrawn in `ANALYSIS_PLAN_2026_12_14.md` |

---

## 4. Next Decisive Comparison (Once Quota/Queue Clears)
1. **Threshold / Anchor-Floor Ablation (E15B):** Directly bridge `E15 highnll_isolated` (`74.30%`, `p10 NLL ≈ 0`, `mean NLL = 1.87`, `0%` tail) and `E5 sparse_topkl` (`54.51%`, `p10 NLL = 0.775`, `mean NLL = 2.84`, `7.2%` tail) by sweeping ONLY the **fraction of low-NLL anchor tokens** (e.g., `0%`, `10%`, `25%`, `50%` easy/aligned tokens mixed with top-NLL tokens at fixed `128,832` budget) and/or excluding the final 10% tail. This will pinpoint the exact threshold at which catastrophic execution collapse switches on!
2. **Collect `E8` (9-model OOD generalization across Full MATH-500 L1–3 vs L4–5, SVAMP, ASDiv, perturbations)**, **`E1C`**, and run **`E16`** once Kaggle GPU quota/queue opens.
