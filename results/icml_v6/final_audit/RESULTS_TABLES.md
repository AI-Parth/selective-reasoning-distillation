# Complete Experimental Results & Statistical Tables (`C051–C056`)

All statistics below were independently recomputed from saved per-question `.jsonl` prediction files (`90` files total across `results/icml_v6/`), using `10,000`-draw paired question bootstraps and `100,000`-draw two-sided paired sign randomization tests with Holm adjustment within prespecified primary families.

---

## Table 1: C051 — Deconfounded Global vs. Windowed Supervision (`23` Fits, Unified Cosine Trainer)

Frozen Qwen3-0.6B GSM8K Base = `64.22%` (`n=1,319`), MATH-500 L1–3 Base = `69.33%` (`n=238`). All arms use identical `2,013` Split-A traces, `128,832` supervised positions/epoch, `167` optimizer steps, `0` non-finite losses.

| Arm | Seeds | Aligned Share | GSM8K Acc (Mean ± SD) | GSM8K `R` | GSM8K `K` | `cf` Flip Imit. (s0–2) | `wt_ratio` (max/min) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `A_GlobalFull` | 5 (`0..4`) | `4.71%` | **`57.44% ± 1.95%`** | `30.81%` | `72.28%` | **`43.28%`** | `6.99` |
| `B_GlobalWindow` | 5 (`0..4`) | `32.86%` | **`66.90% ± 1.18%`** | `40.38%` | `81.68%` | `42.28%` | `17.75` |
| `C_WindowTop64` | 5 (`0..4`) | `33.92%` | **`70.80% ± 0.64%`** | **`41.69%`** | `87.01%` | `41.40%` | `17.00` |
| `D_Fixed64` | 5 (`0..4`) | `81.19%` | **`70.48% ± 0.45%`** | `38.14%` | **`88.50%`** | `39.65%` | `17.00` |
| `E_Span` | 3 (`0..2`) | — | **`70.89% ± 1.29%`** | `39.48%` | `88.39%` | — | — |

### C051 Primary Holm-Adjusted GSM8K Contrasts (5 Paired Seeds) & 16-Draw Sampled-Base Sensitivity

| Contrast | Mechanism Isolated | ΔAcc (95% CI) | Sign-Rand `p` | Holm `p` | Greedy `ΔR` / `ΔK` / `D` | 16-Draw Sampled `D` (95% CI) |
|---|---|---:|---:|---:|---:|---:|
| **`B − A`** | Candidate-window restriction (no quotas) | **`+9.46 pp [+7.91, +10.98]`** | `1e-5` | **`3e-5`** | `+9.58` / `+9.40` / `+0.18` | `-1.27 [-3.39, +0.96]` |
| **`C − B`** | Per-trace `64`-label quotas (`33.9%` vs `32.9%` al.) | **`+3.90 pp [+2.76, +5.05]`** | `1e-5` | **`3e-5`** | `+1.31` / **`+5.34`** / **`-4.02`** | **`-2.93 [-4.54, -1.29]`** |
| **`C − D`** | Within-window top-NLL ranking vs contiguous | `+0.32 pp [-1.12, +1.74]` | `0.677` | `0.677` | **`+3.56`** / `-1.49` / **`+5.05`** | **`+3.40 [+1.34, +5.48]`** |

---

## Table 2: C052 — Fresh 3-Archive Sampled-Only Replication (`18` Fits) & Random-LoRA Control (`3` Seeds)

Zero identical sequences vs. original archive or within archives. `Reserve56 == Strong8` verified exact on 100% of traces; `0` bin fallbacks across all 3 archives (`Arch1`: `2,033` traces / `130,112` labels; `Arch2`: `1,977` / `126,528`; `Arch3`: `1,995` / `127,680`).

| Archive / Control | `Strong8` GSM8K | `Random8` GSM8K | `Aligned8` GSM8K | `Strong8 − Random8` ΔAcc | `Strong8 − Random8` `D` |
|---|---:|---:|---:|---:|---:|
| **Arch 1** (`101/1010`, s11/s29) | `73.77%` (`74.00, 73.54`) | `69.98%` (`69.37, 70.58`) | `68.57%` (`67.48, 69.67`) | **`+3.79 pp`** (`+4.62, +2.96`) | `+4.65 pp` |
| **Arch 2** (`202/2020`, s11/s29) | `71.99%` (`72.18, 71.80`) | `70.24%` (`70.51, 69.98`) | `68.84%` (`68.54, 69.14`) | **`+1.74 pp`** (`+1.67, +1.82`) | `+5.04 pp` |
| **Arch 3** (`303/3030`, s11/s29) | `73.01%` (`72.63, 73.39`) | `69.14%` (`70.13, 68.16`) | `68.92%` (`69.37, 68.46`) | **`+3.87 pp`** (`+2.50, +5.23`) | `+5.36 pp` |
| **Equal-Archive Mean (GSM8K)** | **`72.92%`** | **`69.79%`** | **`68.78%`** | **`+3.13 pp [+2.05, +4.23]`** (`p_holm=2e-5`) | **`+5.02 pp [+2.52, +7.54]`** (`p_holm=0.00014`) |
| **16-Draw Sampled Base (GSM8K)** | — | — | — | `ΔR=+5.91`, `ΔK=+1.41` | **`+4.50 pp [+2.88, +6.10]`** |
| **Equal-Archive Mean (MATH L1–3)** | `71.15%` | `70.52%` | `70.45%` | `+0.63 pp [-1.61, +2.87]` (`p_holm=0.623`) | `+5.02 pp [-0.67, +10.70]` |
| **Norm-Matched Random LoRA (3s)** | — | — | — | GSM8K **`64.16%`** (`64.06, 64.06, 64.37` vs Base `64.22%`; `R=13.35%`, `K=92.48%`, noise churn `9.60%`) | MATH `67.51%` |

- **Dispersion & LOAO (`Strong8 − Random8`, GSM8K):** Archive SD = `1.21 pp`, all-seed SD = `1.48 pp`, LOAO ΔAcc = `[+2.77, +2.81, +3.83] pp`, LOAO `D` = `[+4.85, +5.01, +5.20] pp`.
- **Churn (`Strong8` vs `Random8`, GSM8K):** Cross-policy `17.13%` (`26.69%` base-wrong, `11.81%` base-right) vs same-policy seed churn `14.33%` (`Strong8`) and `13.42%` (`Random8`).

---

## Table 3: C056 — Prospective External Transfer (`31` Models × `970` Zero-Overlap Official-Test Items)

Frozen suite `SHA256 = 312a2af778a53f46`, `0` MC regrade mismatches across `21,700` answers. Base accuracies: `MinervaMath (270) = 10.37%`, `MMLU-Pro Math (400) = 41.00%`, `MMLU-Pro Physics (300) = 30.67%` (Macro `27.35%`, Pooled `29.28%`).

| Family & Contrast | Equal-Benchmark Macro ΔAcc (95% CI) | Macro `p` | Pooled ΔAcc (95% CI) | Pooled `ΔR` / `ΔK` | Pooled `D` (95% CI) | Minerva / MMLU-M / MMLU-P ΔAcc |
|---|---:|---:|---:|---:|---:|---:|
| **C052 `Strong8 − Random8` (PRIMARY, 18m)** | **`+0.79 pp [-0.30, +1.88]`** | `0.157` | `+0.91 pp [-0.19, +1.99]` | **`+1.43 [+0.17, +2.67]`** / `-0.35` | `+1.79 [-0.71, +4.27]` | `-0.74` / `+1.54` / `+1.56` |
| **C052 `Strong8 − Aligned8` (18m)** | **`+1.17 pp [0.00, +2.34]`** | **`0.048`** | **`+1.27 pp [+0.09, +2.44]`** | **`+2.26 [+0.87, +3.62]`** / `-1.12` | **`+3.37 [+0.85, +6.02]`** | `-0.19` / `+1.71` / `+2.00` |
| **C052 `Random8 − Aligned8` (18m)** | `+0.39 pp [-0.68, +1.46]` | `0.479` | `+0.36 pp` | `+0.83` / `-0.76` | `+1.59` | `+0.56` / `+0.17` / `+0.44` |
| **C051 `B − A` (Window Restriction, 6m)** | **`+3.08 pp [+1.60, +4.56]`** | **`7e-5`** | **`+3.37 pp [+1.82, +4.91]`** | `+1.41` / **`+8.10 [+4.69, +11.50]`** | **`-6.69 [-10.45, -2.92]`** | `+2.47` / **`+5.67`** / `+1.11` |
| **C051 `C − B` (Per-Trace Quotas, 6m)** | `+0.75 pp [-0.65, +2.15]` | `0.303` | `+0.58 pp [-0.86, +2.03]` | `+0.34` / `+1.17` | `-0.83 [-4.33, +2.67]` | `+0.86` / `-0.83` / `+2.22` |
| **C051 `C − D` (Ranked vs Contig., 6m)** | `-1.11 pp [-2.91, +0.68]` | `0.230` | `-1.27 pp [-3.09, +0.55]` | `+0.49` / **`-5.52 [-9.62, -1.41]`** | **`+6.00 [+1.47, +10.55]`** | `-0.25` / `-2.42` / `-0.67` |

---

## Table 4: C054 — Two-Round Trajectory Refresh (`2×2 × 3` Paired Seeds = `12` Models, `n_common_r2 = 1,500`)

| Contrast (GSM8K, Base `64.22%`) | ΔAcc (95% CI) | Sign-Rand `p` | `ΔR` / `ΔK` | `D` (95% CI) | Per-Seed Deltas |
|---|---:|---:|---:|---:|---|
| **`Strong8_static − Random8_static`** (`73.49%` vs `71.34%`) | **`+2.15 pp [+0.68, +3.59]`** | **`0.00466`** | `+5.65` / `+0.20` | **`+5.45 [+2.04, +8.82]`** | `+1.82, +2.12, +2.50` |
| **`Strong8_refresh − Strong8_static`** (`71.19%` vs `73.49%`) | **`-2.30 pp [-3.59, -1.01]`** | **`0.00064`** | **`-4.87`** / `-0.87` | **`-4.01 [-6.91, -1.07]`** | `-2.65, -1.52, -2.73` |
| **`Random8_refresh − Random8_static`** (`70.46%` vs `71.34%`) | `-0.88 pp [-1.97, +0.20]` | `0.119` | `-0.92` / `-0.87` | `-0.05 [-2.53, +2.40]` | `-0.76, -1.14, -0.76` |
| **`Strong8_refresh − Random8_refresh`** (`71.19%` vs `70.46%`) | `+0.73 pp [-0.51, +2.00]` | `0.266` | `+1.69` / `+0.20` | `+1.50 [-1.34, +4.44]` | `-0.08, +1.74, +0.53` |
| **Interaction (`Refresh × Selector`)** | `-1.42 pp [-3.08, +0.18]` | `0.097` | — | — | MATH interaction: `+0.70 pp` (`p=0.748`) |

- **Refresh Compute Overhead (per run):** `Strong8` refresh required `16,812` extra rollouts (`5,813s` mean gen) + `1.39M` extra teacher-scored tokens (`1,288s` mean score) = `~1.97h` extra wall time; `Random8` refresh required `16,812` extra rollouts (`5,143s`) + `1.27M` teacher tokens (`1,138s`) = `~1.74h`.

---

## Table 5: C055 — Thinking-Mode Single-Axis Generalization (`Qwen3-0.6B → 8B`, `enable_thinking=True`, 1-Seed Pilot)

Dev audit (`n=100` Split-B, `max_tokens=2048`): `mean_prompt=85.3`, `mean_gen=1,308.7`, `close_think=79.0%`, `trunc=24.0%`, `dev_acc=68.0%`. Training rollouts: `2,494` failed thinking traces (`3.67M` teacher-scored tokens, mean length `1,470.3/1,536` tokens). Seeds `1–2` terminated by Kaggle's 12h wall (`40,081.5s`).

| Benchmark (`max_tokens=2048`) | Think Base | `Strong8_s0` | `Random8_s0` | `Strong8 − Random8` ΔAcc (95% CI) | `p` | `ΔR` / `ΔK` / `D` |
|---|---:|---:|---:|---:|---:|---:|
| **GSM8K** (`n=1,319`) | `65.58%` (`trunc 26.6%`) | **`31.39%`** (`trunc 70.8%`) | **`35.86%`** (`trunc 65.5%`) | **`-4.47 pp [-6.82, -2.05]`** | **`0.00037`** | `-0.88` / **`-6.36`** / **`+5.48 [+1.41, +9.60]`** |
| **MATH L1–3** (`n=238`) | `50.84%` (`trunc 47.9%`) | `19.33%` (`trunc 82.4%`) | `21.01%` (`trunc 79.0%`) | `-1.68 pp [-5.88, +2.52]` | `0.567` | `+0.85` / `-4.13` / `+4.99 [-3.45, +13.42]` |
