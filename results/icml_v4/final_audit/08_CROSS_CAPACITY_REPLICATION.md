# 08 — Cross-Capacity & Cross-Family Replication (`E25`, `C028`, `C038`)

- **`Qwen3-1.7B` Coverage Attenuation (`E25`, 3 seeds):** Original Seed-0 reversal (`−2.20 pp`) did **not** replicate (`−0.25 pp [−1.09, +0.61]` across 3 seeds). Attenuation survived (`0.6B` gained more in 6/6 matched seed-by-coverage cells), consistent with `1.7B` already starting at `48.62%` realized aligned tokens at `0/64`.
- **`Llama-3.2-1B` Cross-Family (`E25`):** `32/64 − 0/64` = `+5.46 pp [+2.31, +8.82]` on MATH L1–3 (2 matched seeds), `+1.06 pp [−0.25, +2.35]` GSM8K (3 seeds), `+1.78 pp [−0.56, +4.11]` SVAMP (3 seeds).
- **`C028` Moderate-Swap Interaction (`58` vs `59`, 3 seeds):** `(1.7B_swap − 1.7B_retain) − (0.6B_swap − 0.6B_retain) = +0.20 pp [−1.14, +1.57]` GSM8K, `−0.56 pp [−3.78, +2.66]` MATH (clean null).
- **`C038` `Qwen3-1.7B` Notch 3-Seed Replication (`results/icml_v4/C038_q17b_notch/q17b_notch_3s/c038_verified_stats.json`, `wall = 6,528.8s` = `1.81` session-h, `1,073` traces, `68,672` labels/ep, `mask_sha = a2d750734514`):**
  - **GSM8K (`n=1,319`):** `1.7B notch = 86.02% ± 0.75%` (`[85.52, 86.88, 85.67]`) vs `retain = 85.62% ± 0.87%` (`+0.40 pp [−0.53, +1.34]`) and `swap = 86.13% ± 0.08%` (`−0.10 pp [−1.06, +0.83]`).
  - **MATH L1–3 (`n=238`):** `1.7B notch = 82.21% ± 0.87%` vs `retain = 81.51% ± 0.73%` (`+0.70 pp [−1.54, +3.08]`).
  - **SVAMP (`n=300`):** `1.7B notch = 91.11% ± 2.04%` vs `retain = 91.33% ± 1.53%` (`−0.22 pp [−1.56, +1.11]`).
  - **Cross-Capacity Interaction `(1.7B notch − retain) − (0.6B notch − retain)`:** **`−1.04 pp [−2.60, +0.51]`** (attenuated positive point estimate on `1.7B`, non-significant standalone gain, zero harm across all 3 benchmarks). Cohort sizes (`1,073` vs `2,013`) and baseline competences (`82.26%` vs `64.22%`) differ; no universal capacity law is claimed.
