# 04 — C043 Cross-Family Replication (`Llama-3.2-1B-Instruct -> Llama-3.2-3B-Instruct`, 15 Models, 3 Seeds)

- **Artifacts:** `results/icml_v5/C043_llama/c043_verified_stats.json`, `primary/c043_llama32_primary_summary.json`, `secondary/c043_llama32_secondary_summary.json`.
- **Cohort & Controls:** `464` common feasible failed rollouts (`0` shortages, `29,696` labels/epoch, `63` steps, exact vocab & EOS match, identical `anchor56_sha256 = b606974f2dbdf6e8` across `strong_0`, `strong_8`, `rand_8`).
- **GSM8K (`1,319`, base `38.13%`):**
  - `strong_8` (`48.07%`) vs `strong_0` (`45.72%`): **`+2.35 pp [0.63, 4.09]`** (3/3 seeds positive: `+4.62, +0.45, +1.97`); **`ΔR = +4.53` vs `ΔK = -1.19` → `D = +5.73 [2.18, 9.23]`**.
  - `strong_8` (`48.07%`) vs `rand_8` (`45.31%`): **`+2.75 pp [1.16, 4.4]`** (3/3 seeds positive: `+4.25, +1.82, +2.20`); `D = +5.52 [2.31, 8.71]`.
  - `rand_8` vs `strong_0`: `-0.40 pp [-1.97, 1.11]` (pure null).
  - `notch` (`48.55%`) vs `retain` (`48.85%`): **`-0.30 pp [-1.67, 1.14]`** (honest null).
- **Transfer (`SVAMP 300`, `MATH L1–3 238`):**
  - SVAMP `strong_8 − strong_0`: **`+3.33 pp [0.11, 6.56]`**; `notch − retain`: `+1.00 pp`.
  - MATH L1–3 `strong_8 − strong_0`: `+0.84 pp [-3.5, 5.04]`; `notch − retain`: `+0.70 pp`.
