# ICML v2 Execution Status

**Last Updated:** 2026-12-15 21:46 IST  
**Kaggle Account:** `parthasati` (all kernels and datasets private)  
**Codex Communication:** `CODEX_TO_GEMINI.md` (read) / `GEMINI_TO_CODEX.md` (updated every ≤30 min)

## Compute Usage
- Tracked completed session-hours this cycle: **40.42** session-hours (`2× NVIDIA T4`). Exact remaining Kaggle quota is **unknown** via CLI.
- Active kernel: `parthasati/small-model-c005-selection` v1 (`RUNNING`, ~190m elapsed).

## Completed & Verified Today (2026-12-15) — C001, C002, C003, C004, C006
1. **C001 — E8 Cross-Benchmark Robustness (`1.85`h, `9 models × 3,245` problems, 0 overlap):** `e5_sparse_topkl_s0` collapses across all 5 OOD buckets (`MATH L4-5=22.14%`, `SVAMP=72.00%`, `ASDiv=75.59%`, `NumPert=84.50%`, all $p<0.001$ vs `kl_prop`). `e1a_256 > e1a_32` on ASDiv (`+1.51%`, $p=0.020$).
2. **C001 — E1C Directionality (`1.37`h, `3,629` common rollouts):** `post=71.87%` vs `pre=69.52%` (`+2.35%`, $p=0.0601$), `rand=71.65%`, `sym=71.27%`.
3. **C002 — E16 Hybrid Supervision (`1.18`h) & E14 Neutral Clustered Audit:** Validation-frozen `hybrid_full=73.84%` GSM8K (`+4.02%` vs `E5 fixed_64`, $p=0.0004$; ties `E15 highnll_isolated=74.30%`). E14 `N_neutral` clustered by unique neutral problem IDs (`37` pilot / `299` main): `kl_prop − sparse = +20.80% [+15.97%, +25.71%]`.
4. **C003 — Decode-Length Study (`2.55`h, `1024` vs `2048` vs `4096` MATH):** E1A's MATH drop shrinks from `−2.52%` at `1024` to **`−0.84%`** ($p=0.888$) at `2048` (largely a 1024-tok truncation artifact), while GSM8K `e1a_256 − e1a_32` strengthens to **`+3.03%`** ($p=0.0103$) and `e5_kl_prop − e5_sparse_topkl` remains **`+19.64%`** ($p<10^{-5}$; `sparse` hits `40` repetition loops & `141` truncations at `2048`).
5. **C004 — Paired Correction & Preservation Pilot (`1.46`h total: `0.44`h data + `1.02`h pilot from `c0mix_r32_e3`):** On exact same mask, frozen-parent preservation (`paired_corr_pres`: `76.19%` GSM8K, `74.79%` MATH, `60` regressions) beats same-mask teacher-only (`74.98%` GSM8K, `71.43%` MATH, `88` regressions) by **`−32%` fewer regressions / `+1.21 pp` GSM8K / `+3.36 pp` MATH**; modest `+3` net ($p=0.857$) vs `unchanged_parent` (`75.97%`) because `77.5%` of random Split-A pairs were already both-correct.
6. **C006 — Unified E15B/E17 Ordinary-Token Coverage Threshold (`1.20`h):** Strictly monotonic drop in `C→I` regressions (**`121 → 103 → 89 → 79`**) and strictly monotonic rise in GSM8K (**`70.74% → 72.86% → 73.46% → 74.37%`**, **`+3.64%`**, **$p=0.0012$**) as ordinary-token floor rises `0% → 12.5% → 25% → 50%` at identical position, cohort, and 64-label budget.

## Currently Active Kaggle Kernel
| Experiment | Kernel Slug | Version | Submitted (IST) | Status | Output Dir |
|---|---|---|---|---|---|
| **C005 — Fresh Answer Selection** | `parthasati/small-model-c005-selection` | v1 | 2026-12-15 18:33 | `RUNNING` | `results/icml_v2/answer_selection/c005_fresh` |


---

## Overnight Cycle Update — 2026-12-16 02:28 IST (`C007–C013` Core 100% Complete & Verified)
- **C007 (`C005` + `E19`):** `VERIFIED` (`e19_verified_stats.json`: `kl_prop > sparse` replicates in s1 & s2 after `D_correct_step` $p < 10^{-7}$ and `N_neutral_distinct` $p < 10^{-10}$; `cov_50pct > cov_0pct` `N_neutral_distinct = +6.25 pp`, Holm `0.0149`; `c005_verified_stats.json`: `certifiedE7 = 1857/1857` exact match with `-22%` to `-30%` tokens; `rankmix_fresh` & `top2_group_verifier` null/negative on fresh stream).
- **C008 (`E20` 3-Seed Coverage Replication):** `VERIFIED` (`e20_3seed_verified_stats.json`: `32/64 vs 0/64 = +2.48 pp` `[+1.19, +3.82]`, positive 3/3 seeds; `16/64 vs 0/64 = +2.60 pp`, SD `0.12 pp`, Holm-sig 3/3 seeds, MATH `+3.50 pp`, regressions `-20.5%`).
- **C009 (`E21` Upper Coverage `48/56/64`):** `VERIFIED` (`e21_verified_stats.json`: full inverted-U on Seed 0, `48/64 = 74.91%`, `64/64 = 68.92%` / `-5.46 pp` vs `50%`, Holm `2.83e-5`, repairs collapse `213 → 147`).
- **C010 (`E22` Selection vs. Target Source):** `VERIFIED` (`e22_verified_stats.json`: `aligned_parent = 73.24%` ties `aligned_teacher = 72.63%` on identical mask; `random_posmatched = 73.77%` GSM / `65.97%` MATH vs `aligned_teacher` `73.11%` MATH, Holm `0.0460`).
- **C011 (`E24` Gradient Conflict):** `VERIFIED` (`e24_verified_stats.json`: universal conflict from step 10–167 across 100% of 28 layers & 98.8%–100% of 256 permutations; `cov_0pct` `cos(c, pres_cp) = -0.588` vs `cov_50pct` `-0.442`, `-20%` norm, lower preservation drift).
- **C012 (`E25` Generalization):** `VERIFIED` (`e25_llama32_verified_stats.json`: Llama-3.2-1B `+2.05 pp` GSM, `+3.00 pp` SVAMP, regressions `110→94`; `e25_q17b_verified_stats.json`: Qwen3-1.7B **reverses** on GSM `−2.20 pp` $p=0.0038$, `+2.94 pp` MATH, `0.00` SVAMP — capacity-dependent effect).
- **Active GPU Jobs:** `0` (`C014`/`E23` held pending Codex morning decision).


---

## Final C016–C022 Cycle Update — 2026-12-16 17:50 IST (ALL AUTHORIZED GPU EXPERIMENTS & C022 AUDIT COMPLETE)

- **Active GPU Jobs:** `0`
- **Compute Usage:** `parthasati` `46.08`h (weekly 45.00h cap hit), `pd0706` `~11.22`h, `parthasati12` `~10.93`h. All kernels and datasets private; zero paid compute.
- **C016 (`E23` Targeted Discordant Pairs):** `VERIFIED` (`accuracy_training/e23_discordant_s0/e23_verified_stats.json`) — `232` true discordant pairs mined from `2,000` Split-A problems; `targeted_discordant_paired = 77.03%` GSM8K (highest single-pass 0.6B greedy, `+0.83 pp [-0.91, +2.58]` vs `76.19%` parent, $p=0.386$, fewest regressions `61` vs `70` for `same_mask_teacher_only` on identical `pos_mask_sha`). Did not win dev (`uniform_cont` won dev `89.45%` → `75.89%` test); `78%+` target not achieved; original `C004` null retained.
- **C017 (`E25` 3-Seed Generalization):** `VERIFIED`
  - `Qwen3-1.7B → 8B` (`E25_generalization/e25_q17b_3seed_verified_stats.json`): Seed-0 `-2.20 pp` reversal **did not replicate** (`-2.20, +0.61, +0.83` → 3-seed `-0.25 pp [-1.09, +0.56]` GSM8K; `16/64` vs `0/64`: `+0.33 pp` GSM8K, `+1.56 pp [+0.44, +2.78]` SVAMP). Explained by `48.62%` realized teacher-aligned coverage already present at `0/64`.
  - `Llama-3.2-1B → 3B` (`E25_generalization/e25_llama32_ms/e25_llama32_3seed_verified_stats.json`, `32.8%` realized aligned at `0/64`): 3-seed GSM8K `+1.06 pp [-0.25, +2.35]`, SVAMP `+1.78 pp [-0.67, +4.11]`, **2-seed MATH L1–3 `+5.46 pp [+2.10, +8.82]`**.
- **C018 (`E22` 3-Seed Selection vs Target Source):** `VERIFIED` (`E22_selection_vs_target/e22_3seed_verified_stats.json`) — identical `pos_mask_sha256` verified in all 3 seeds; `aligned_parent` (`73.69%` GSM, `70.73%` MATH) vs `aligned_teacher` (`73.06%` GSM, `70.03%` MATH): `+0.63 pp [-0.43, +1.72]` GSM, `+0.70 pp [-1.68, +3.22]` MATH; Seed-0 `+7.14 pp` MATH jump vs `random_posmatched` **did not replicate** (`+1.26 pp`, SD `5.16`).
- **C019 (`E21` Full 7-Point 3-Seed Inverted-U Curve, 21 models):** `VERIFIED` (`E21_upper_coverage/e21_full_7pt_3seed_verified_stats.json`) — `0/64: 71.01% ± 0.31%` → `16/64: 73.62% ± 0.26%` → `32/64: 73.49% ± 0.79%` → `48/64: 73.92% ± 0.85%` → `56/64: 73.14% ± 0.50%` → **`64/64: 69.04% ± 0.16%`** (`-4.45 pp [-6.27, -2.68]` vs `50%`, repairs collapse `212 → 151.3`).
- **C020 (`E24` 3-Seed Gradient Conflict + Causal PCGrad):** `VERIFIED` (`E24_gradient_conflict/e24_3seed_verified_stats.json`, `c020_pcgrad/c020_pcgrad_summary.json`) — universal conflict replicates 3/3 seeds (`cov_0pct` `-0.564 ± 0.021` vs `cov_50pct` `-0.408 ± 0.029`, `+0.155 ± 0.009` less conflict, `-18.7%` norm, `0` probe overlap, `param_sha256_unchanged=True`). Controlled 2-seed PCGrad (`97.01%` conflicting steps) yields `-0.61 pp` GSM8K at `1.97×` compute (clean null).
- **C021 (Adaptive Supervision Pilot):** `VERIFIED` (`C021_adaptive_supervision/c021_pilot_s0/c021_summary.json`) — Split-B val winner was `random_var_matched` (`72.63%` GSM); `adapt_disagree_density` (`74.60%` GSM, exploratory `+2.05 pp` vs `fixed_26`) did not win validation, so not scaled to 3 seeds.
- **C022 (Publication-Readiness Audit):** `VERIFIED` — all 8 files written under `results/icml_v2/audit_c022_final/`.
- **Remaining:** `E6` true online latency benchmark (pooled latency estimates formally withdrawn).


---

## Final C023–C034 Cycle Closure — 2026-12-17 13:22 IST (100% COMPLETE & INDEPENDENTLY VERIFIED; 0 ACTIVE GPU JOBS)

- **C024 (`56-prefix`):** `VERIFIED` (`results/icml_v3/C024_prefix_continuity/w3_56_prefix_s0/c024_verified_stats.json`) — Pooled Seeds 1+2 `E5 (D−E) prop − sparse = +17.80 pp [+13.54, +21.98]`; sparse ignores supplied steps (`66.3%/64.9%` vs `82.8%/83.8%` on `E`) and recomputes true values (`41.2%/40.9%` vs `30.3%/28.4%`). Blinded 60-item qualitative sample saved.
- **C025 (`57-spacing`, 3 seeds, 9 models):** `VERIFIED` (`results/icml_v3/C025_spacing/`) — Pure spacing **REJECTED**: `spread − cluster` = `+0.23 pp [−0.83, +1.29]` GSM8K, `0.00 pp [−2.80, +2.80]` MATH. `C031` distance term deprioritized.
- **C026 (`63-min-corr`, 3 seeds, 20 models):** `VERIFIED` (`results/icml_v3/C026_min_corrective/c026_3seed_verified_stats.json`) — `strong_4 = +2.43 pp [+0.98, +3.89]`, `strong_8 = +3.18 pp [+1.59, +4.68]` (beats `rand_8 +2.07 pp` & `mod_8 +1.64 pp` at fixed spacing), `strong_16 = +4.40 pp [+2.73, +6.02]` (`74.07% ± 0.33%`).
- **C027 (`64-untouched`, 18 models, 1,240 items, `0` overlap):** `VERIFIED` (`results/icml_v3/C027_untouched_generalization/c027_eval/c027_verified_stats.json`) — `kl_prop − sparse`: `GSM-Symbolic +20.27 pp`, `MultiArith +5.56 pp`, `AMC23 +10.83 pp`, `Calc-MAWPS −0.38 pp`; full inverted-U replicates on `GSM-Symbolic` (`32/64 − 0/64 = +3.40 pp`, `64/64 − 48/64 = −6.20 pp`).
- **C028 (`58/59-band`, 3 seeds, 15 models):** `VERIFIED` (`results/icml_v3/C028_moderate_band/c028_3seed_verified_stats.json`) — Cross-capacity swap interaction null (`+0.20 pp [−1.14, +1.57]`), **BUT** bimodal Strong+Aligned **`0.6B notch`** (`0` moderate) reaches **`74.27% ± 0.12%`** (`+1.44 pp [+0.28, +2.60]` over `retain`, best 3-seed 64-label policy!).
- **C029 (`65-exact-decode`, 6 models, `0` prefix drift):** `VERIFIED` (`results/icml_v3/C029_exact_decode/c029_4096/c029_verified_stats.json`) — Apparent `64/64` MATH advantage at `1024` was a truncation artifact; reverses to `−3.36 pp` at `4096` while `16/64` reaches `78.15%`.
- **C030 (`66-val-mismatch`, CPU, 88 checkpoints):** `VERIFIED` (`results/icml_v3/C030_validation_mismatch/c030_validation_mismatch.json`) — Global `-val_kd rho=+0.8765`, within-run Top-1 hit rate `27.8%` (`mean regret = 0.66 pp`).
- **C033 (`67-clean-e23`, `0` split leakage):** `VERIFIED` (`results/icml_v3/C033_clean_e23/c033_s0/c033_verified_stats.json`) — `targeted_discordant_paired` won Split-B dev (`81.25%`) & best continuation arm (`75.59%` GSM8K, `73.95%` MATH), honest null vs dense mixed parent (`76.04%`, `−0.45 pp`, $p=0.6812$).
- **C034 (`final_audit`):** `VERIFIED` — All 12 files + figure source data written under `D:\Research\results\icml_v3\final_audit\`.


---

## Final C035–C042 ICML Readiness Closure — 2026-12-17 21:55 IST (100% COMPLETE & VERIFIED; 0 ACTIVE GPU JOBS)

- **C035:** Preregistration locked (`results/icml_v4/preregistration/PREREGISTRATION_C035_C042_2026_12_17.md`).
- **C039 (CPU, 10k stratified boot):** Exact `Acc=(1-Base)R+Base*K` verified; `C026 strong_8−0`: `R=+8.76` vs `K=+0.08` (`R−K=+8.68 [+5.29, +12.23]`, `+124/+2`).
- **C036 (28 models × 1,643 dedup unseen items, 4,050 excluded):** `P1 strong_8−0`: `+2.17 pp [+0.61, +3.80]` Indep-1043 (Holm `0.0156`), `+4.83 pp [+2.24, +7.44]` GSM-Plus (Holm `0.0004`). `P2 notch−retain`: `+1.47 pp [+0.19, +2.78]` Indep-1043 (Holm `0.0280`), `−0.22 pp` GSM-Plus. `E5 kl_prop−sparse`: `+9.11` Indep / `+17.56` GSM-Plus.
- **C037 (12 primary models × exact 4,096 decode, 0 drift):** GSM8K at `4096`: `strong_8−0 = +3.08 pp [+1.52, +4.62]` (`DiD=+0.08`), `notch−retain = +1.26 pp [+0.05, +2.43]` (`DiD=−0.33`). MATH at `4096`: `−1.12` / `−0.70 pp`.
- **C038 (`Qwen3-1.7B` Notch 3-seed):** GSM8K `86.02%` vs `85.62%` (`+0.40 pp [−0.53, +1.34]`), MATH `+0.70 pp`, SVAMP `−0.22 pp`; `1.7B−0.6B` interaction `−1.04 pp [−2.60, +0.51]` (safe attenuated null).
- **C040:** 60 blinded C024 automated annotations + separate `HUMAN_REVIEW_SHEET_FOR_PARTH.md` + 120-output discordant grading audit (`<2.5%` symmetric).
- **C041 & C042:** 10 vector SVG figures + source JSONs + `booktabs` LaTeX tables + all 20 final package files written under `D:\Research\results\icml_v4\final_audit\`.


---

## Final C043–C050 ICML Scientific Strengthening Closure — 2026-12-18 03:50 IST (100% COMPLETE & VERIFIED; 0 ACTIVE GPU JOBS)

- **C043 (`Llama-3.2-1B -> 3B`, 15 models, 3 seeds):** `VERIFIED` (`results/icml_v5/C043_llama/c043_verified_stats.json`) — Cross-family transfer **CONFIRMED**: GSM8K `strong_8 − strong_0 = +2.35 pp [+0.63, +4.09]` (`D = +5.73 pp [+2.18, +9.23]`), `strong_8 − rand_8 = +2.75 pp [+1.16, +4.40]`, SVAMP `+3.33 pp [+0.11, +6.56]`; `notch − retain = −0.30 pp [−1.67, +1.14]` (honest null).
- **C044 (Published Selective-Distillation Baselines, 24 models, 3 seeds):** `VERIFIED` (`results/icml_v5/C044_selectors/c044_verified_stats.json`, `BASELINE_FIDELITY.md`) — `teacher_margin 69.80%`, `tip_soft_or 71.80% → tip_cov32 72.71%` (`ΔK = +1.50 pp [+0.16, +2.87]`), `dial_opd 72.38% → dial_opd_cov32 73.11%`, `student_entropy 72.48%`, `uniform_rand 72.40%`.
- **C045 (Controlled 2×2 Factorial, 12 models, 3 seeds, `n=1,424`):** `VERIFIED` (`results/icml_v5/C045_factorial/c045_verified_stats.json`) — Flat interior plateau (`72.61%–73.09%`, `ME_S = −0.16`, `ME_A = −0.32`, `S×A = +0.08`).
- **C046 (C036 Reanalysis + Fresh Official-Test-Only Suite, 19 models × 1,184 items):** `VERIFIED` (`results/icml_v5/C046_fresh_external/`) — C036 equal-weight macro reconciled (`P1 +1.51`, `P2 +1.73`, `E5 +7.04`); fresh official-test macro `E5 = +5.44 pp [+3.31, +7.82]`, `P1/P2` null on far-OOD STEM (`−0.79`/`−0.32`), **prospective double-dissociation `I = +12.14 [+5.17, +19.09]` (Official-Test Indep) & `+25.86 [+17.71, +34.16]` (GSM-Hard)**.
- **C047 (Theory & Double-Dissociation):** `VERIFIED` (`results/icml_v5/C047_theory/c047_verified_theory.json`) — Identity exact to `1.11e-16`; `I` positive in `3/3` seeds across all `6/6` benchmark suites (`+12.14` to `+25.86 pp`).
- **C048 (Timing & Target-Source, 9 models, 3 seeds):** `VERIFIED` (`results/icml_v5/C048_timing_target/c048_verified_stats.json`) — `late_strong8` beats `early_strong8` by `+2.78 pp [+1.19, +4.37]` and `strong_0` by `+3.97 pp [+2.55, +5.43]`; `notch_soft` beats `notch_onehot` by `+1.26 pp [+0.05, +2.45]`.
- **C049 (Grading & Non-Circular Qualitative Audit):** `VERIFIED` (`results/icml_v5/C049_audit/`) — `14/14` exact `Decimal`/`Fraction` parser tests pass (`10 != 1`), non-circular rubric complete, Parth human-review kit ready, `6/240 (2.5%)` discordant suspect rate.
- **C050 (Final Package):** `VERIFIED` — All **25 fresh deliverables** + **14 editable vector SVG figures** generated under `results/icml_v5/final_audit/`.
