# Compute and Efficiency Accounting (C001–C033)

**All compute used:** 100% private free Kaggle `2× NVIDIA T4` GPU kernels across authorized accounts (`parthasati`, `pd0706`, `parthasati12`). **Zero paid compute. Zero public notebooks/datasets.**  
**Convention:** `1 session-hour` on `2× NVIDIA T4` = `2.0 nominal T4 GPU-hours`. Reported separately below.

## 1. Cycle-by-Cycle Compute Ledger
| Cycle | Scope | Account(s) | Session-Hours | Nominal T4-Hours |
|---|---|---|---:|---:|
| **C001–C007** | E1–E19, C003–C006, E10 replications | `parthasati` | 46.08 | 92.16 |
| **C008–C021** | E20, E21, E22, E23, E24 (+PCGrad), E25 (1.7B + Llama), C021 | `pd0706`, `parthasati12` | 22.15 | 44.30 |
| **C024 (`56-prefix`)** | 8 E19 adapters × 3,116 prefix prompts + raw IDs | `pd0706` | 1.12 | 2.24 |
| **C025 (`57-spacing` s0–s2)** | 3 seeds × 3 arms (`spread/cluster/random`) + prefix eval | `parthasati12` | 4.80 | 9.60 |
| **C026 (`63-min-corr` s0–s2)** | s0 (8 arms) + s1/s2 (6 arms each) = 20 models | `pd0706`, `parthasati12` | 5.65 | 11.30 |
| **C027 (`64-untouched`)** | 18 models × 1,240 untouched problems | `pd0706` | 1.90 | 3.81 |
| **C028 (`58/59-band` s0–s2)** | 3 seeds × (`0.6B` 3 arms + `1.7B` 2 arms) = 15 models | `parthasati12`, `pd0706` | 8.28 | 16.56 |
| **C029 (`65-exact-decode`)** | 6 models × 1,557 prompts at exact `max_tokens=4096` | `pd0706` | 2.81 | 5.61 |
| **C033 (`67-clean-e23`)** | Split-hygiene-fixed discordant pairs (in final stage) | `pd0706` | ~1.40 | ~2.80 |
| **TOTAL (C001–C033)** | **All completed & verified runs** | **3 private accounts** | **~94.19** | **~188.38** |

## 2. Method-Level Efficiency Comparison (Qwen3-0.6B, GSM8K)
- **Dense on-policy distillation (`C0`):** `100%` of tokens (~`2.85M` labels/epoch) → `75.1%` GSM8K.
- **Bimodal `notch` (`C028`, 3 seeds) & `strong_16` (`C026`, 3 seeds):** Only **`64` labels/trace (`128,832` labels/epoch = `4.5%` of dense labels!)** → **`74.27% ± 0.12%` (`notch`) / `74.07% ± 0.33%` (`strong_16`)** — recovering **`~92%`** of the full dense gain (`+10.05 pp` vs `+10.88 pp`) at **`4.5%`** of the label budget and **zero extra teacher queries or gradient-surgery overhead** (unlike PCGrad's `1.98×` compute penalty).
- **Inference efficiency (`E6`/`C005`):** Certified E7 early stopping matches `1,857/1,857` full 16-sample decisions with `22%–30%` fewer generated tokens; adaptive voting cuts `11.3%` tokens vs `SC4` while gaining `+2.27 pp`. *True online wall-clock latency remains unmeasured and is not claimed.*
