# 06 — Genuinely Unseen External Generalization (`C036`)

- **Suite SHA-256:** `3417af70cdd94e5365fb9a26ee17d5f52da0d09907a322423ccbf8b79cfc270e` (`1,643` unique items; **`4,050`** prior-overlapping items excluded via exact & 5-gram deduplication against GSM8K train/test, MATH-500, SVAMP, MultiArith, Calc-MAWPS, AMC23, GSM-Symbolic).
- **Independent Non-GSM Benchmarks (`n=1,043`):** `Orca-Math-500` (MIT, `4,010` excluded), `AQuA-Num-500` (Apache-2.0, `0` excluded), `AIMO-AMC-43` (Apache-2.0, `40` excluded).
- **Related Distribution-Shift Benchmark (`n=600`):** `GSM-Plus-600` (CC-BY-SA-4.0, `490` unique `seed_question` templates — template-clustered bootstrap).
- **Primary P1 (`C026 strong_8 − strong_0`, 3 seeds):**
  - Pooled Independent (`1,043`): **`+2.17 pp [+0.61, +3.80]`** (**Holm `p = 0.0156`**) — `Orca +3.27 pp` (`Holm p=0.0020`), `AQuA +1.27 pp`, `AMC 0.00 pp`.
  - `GSM-Plus-600` (template-clustered): **`+4.83 pp [+2.24, +7.44]`** (**Holm `p = 0.0004`**).
  - External Repair–Retention asymmetry: `GSM-Plus` `R = +8.42 pp` vs `K = +1.23 pp` (`R−K = +7.19 pp`); Pooled Indep `R = +3.15 pp` vs `K = +0.99 pp` (`R−K = +2.16 pp`).
- **Primary P2 (`C028 notch − retain`, 3 seeds):**
  - Pooled Independent (`1,043`): **`+1.47 pp [+0.19, +2.78]`** (**Holm `p = 0.0280`**) — `AQuA +2.60 pp` (`Holm p=0.0268`), `AMC +2.33 pp`, `Orca +0.27 pp`.
  - `GSM-Plus-600`: `−0.22 pp [−2.19, +1.75]` (`Holm p = 0.84`, honest null on related shift).
- **Secondary:** `E5 kl_prop − sparse` = **`+9.11 pp [+7.19, +11.06]`** Indep / **`+17.56 pp [+14.25, +20.87]`** `GSM-Plus`; `strong_8 − rand_8` (s0) = **`+2.78 pp [+0.67, +5.08]`** Indep; `notch` vs `{swap, strong_16, 48/64}` are `+1.02 / +0.77 / +1.53 pp` (all CIs cross zero).
