# Preregistration — Final ICML Experimental Cycle (C035–C042)

**Preregistered At (IST):** `2026-12-17 14:08 IST` (LOCKED PRIOR TO ANY C036/C037/C038 GPU EVALUATION)  
**Working Paper Title:** *"Learning to Correct, Forgetting to Continue: Supervision Placement in Reasoning Distillation"*  
**Authoritative Qualifications Preserved:**
- `C028 notch` is currently an exploratory positive result and has **not** established superiority over `strong_16` or `E21 48/64`.
- Moderate disagreements have **not** been proven universally useless.
- `C025` constrains spacing effects within one composition regime.
- `C029` demonstrates decoding-budget sensitivity without proving truncation explains the entire MATH interaction.
- The original `Qwen3-1.7B` Seed-0 reversal failed replication.
- `C033` did not outperform its unchanged dense mixed parent; its 100 MultiArith transfer-dev items overlapped with `C027`.
- Supervised token counts are reported accurately: `C026` uses `124,800` labels/epoch (`1,950` traces); small-model `C028` uses `128,832` labels/epoch (`2,013` traces).

---

## 1. Primary & Secondary Hypotheses (Frozen)

### C036 — Genuinely Unseen External Generalization [P0]
- **Primary Family (2 contrasts, Holm-corrected across 3 seeds, `10,000`-draw question/template-clustered bootstrap):**
  1. `H_ext1`: `C026 strong_8 − C026 strong_0 > 0` on genuinely independent benchmarks (`Orca-Math-500`, `MathQA-Numeric-500`, `AIMO-AMC-83`) and related shift benchmark (`GSM-Plus-600`, template-clustered by `seed_question`).
  2. `H_ext2`: `C028 notch − C028 retain > 0` on the same frozen suite.
- **Secondary Comparisons (reported separately without claiming confirmatory status):**
  3. `C028 notch − C028 swap` (3 seeds)
  4. `C028 notch − C026 strong_16` (3 seeds)
  5. `C028 notch − E21 48/64` (Seed 0)
  6. `C026 strong_8 − C026 rand_8` (Seed 0 / 3 seeds where available)
  7. `C026 strong_8 − C026 mod_8` (Seed 0 / 3 seeds where available)
  8. `E5 kl_prop − E5 sparse_topkl` (3 seeds)
- **Baseline:** Unchanged `Qwen/Qwen3-0.6B` base.
- **Exclusion & Independence Criteria:** Exact normalized-text and 5-gram near-duplicate deduplication against ALL prior training, validation, development, mining, and evaluation datasets (`GSM8K` train/test, `MATH-500`, `SVAMP`, `ASDiv`, `MultiArith`, `Calc-MAWPS`, `AMC23`, `GSM-Symbolic`). `GSM-Plus` is explicitly classified as `related_gsm_derived` and clustered by source question; `Orca-Math`, `MathQA-Numeric`, and `AIMO-AMC` are independent non-GSM families.
- **Success / Failure Criteria:** A primary contrast is **confirmed** if its Holm-adjusted paired CI excludes zero with consistent sign across seeds on the independent macro-average and/or related shift suite; null or negative results are reported transparently without altering primary hypotheses.

### C037 — Exact Long-Decode Verification (`512, 1024, 2048, 4096`) [P0]
- **Primary Checkpoints (3 seeds = 12 models):** `C026 strong_0 (s0/1/2)`, `C026 strong_8 (s0/1/2)`, `C028 retain (s0/1/2)`, `C028 notch (s0/1/2)`.
- **Protocol:** Single greedy trajectory (`temperature=0.0`, `max_tokens=4096`, `max_model_len=8192`) per question on full `GSM8K` (`1,319`) and `MATH-500 L1–3` (`238`). Save raw `gen_token_ids` and `prompt_token_ids`. Exact nested prefix slicing at `512, 1024, 2048, 4096` (`0` prefix drift verified by assertion).
- **Primary Questions:**
  1. Does `C026 strong_8 − strong_0` on GSM8K survive at `4,096` tokens, and does `C026`'s MATH drop persist or shrink at `4,096` tokens? (Difference-in-differences `Δ_4096 − Δ_1024` with 10,000-draw paired CI.)
  2. Does `C028 notch − retain` survive at `4,096` tokens on GSM8K and MATH L1–3?

### C038 — Cross-Capacity `Qwen3-1.7B` Notch Replication [P1]
- **Design:** Reuse verified 3-seed `59-band-large` `retain` & `swap` (`1,073` eligible traces, `68,672` labels/epoch, identical LoRA rank-8/alpha-16, optimizer, schedule, seeds `0, 1, 2`). Train `1.7B notch` (all strong disagreements `p<0.1` + evenly spaced aligned `p>=0.5`, `0` moderate) across Seeds `0, 1, 2`.
- **Primary Contrast:** `1.7B notch − 1.7B retain` on GSM8K (`n=1,319`), MATH L1–3 (`n=238`), SVAMP (`n=300`) across 3 seeds.
- **Secondary Contrast:** `(1.7B notch − 1.7B retain) − (0.6B notch − 0.6B retain)`. Explicitly disclose cohort size differences (`1,073` vs `2,013`).

### C039 — Repair–Retention Mechanism Verification [P0, CPU]
- Reproduce Codex's `C026 strong_8 vs strong_0` conditional repair (`+8.76 pp`) vs retention (`+0.08 pp`) interaction (`+8.68 pp`) with `10,000`-draw stratified bootstrap and extend across `E5`, `E20/E21`, `C025`, `C026`, `C028`, `C033`, `C036`, and `C038`.

## 2. Compute Budget & Stopping Conditions
- **Remaining free private Kaggle capacity:** `pd0706` `~5.7` session-h; `parthasati12` `~6.0` session-h (`~11.7` session-h / `~23.4` T4-h total).
- **Planned allocation:** `C036` primary + secondary (`~3.2` session-h on `parthasati12`), `C037` 12 primary models (`~3.6` session-h on `pd0706`), `C038` 3-seed `1.7B notch` (`~1.5` session-h on `pd0706`) = **`~8.3` session-h total**.
- **Stopping rule:** Primary contrasts run first; if either account approaches its weekly free cap, stop before secondary arms and document exact scope honestly. Zero paid compute. Zero new waves after `C042`.
