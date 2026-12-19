# 12 — Complete Compute Accounting (Session-Hours & GPU-Hours Separate, 2026-12-18 03:40 IST)

All runs executed on free-tier private Kaggle `2× NVIDIA T4` kernels (`0` paid compute, `0` public artifacts):

| Cycle / Account | Tracked Session-Hours (2× T4) | Tracked T4 GPU-Hours | Major Completed Deliverables |
|---|---:|---:|---|
| `v2` (`parthasati` + `pd0706` + `parthasati12`) | `~68.2` h | `~136.4` h | E1–E25, C001–C022 |
| `v3` (`pd0706` + `parthasati12`) | `~21.5` h | `~43.0` h | C024–C033 (Wave 3) |
| `v4` (`pd0706` + `parthasati12`) | `~11.8` h | `~23.6` h | C036 (28 models), C037 (4096 decode), C038 (1.7B Notch 3s) |
| `v5` `C043 Primary` (`parthasati12`) | `1.31` h | `2.62` h | Llama-3.2-1B `strong_0/8/rand_8` × 3 seeds (9 models) |
| `v5` `C043 Secondary` (`aryad07`) | `~1.05` h | `~2.10` h | Llama-3.2-1B `retain/notch` × 3 seeds (6 models) |
| `v5` `C044 s0` (`pd0706`) | `2.18` h | `4.37` h | 8 selective-distillation baselines Seed 0 |
| `v5` `C044 s1s2` (`aryad07`) | `~4.40` h | `~8.80` h | 8 selective-distillation baselines Seeds 1 & 2 (16 models) |
| `v5` `C045 Factorial` (`pd0706`) | `2.67` h | `5.34` h | 3-seed `Alt-5` 2×2 Factorial (12 models) |
| `v5` `C046 Fresh Official-Test` (`parthasati12`) | `4.20` h | `8.40` h | 19 frozen adapters × 1,184 strictly official-test items |
| `v5` `C048 Timing & Target` (`aryad07`) | `2.59` h | `5.18` h | 3-seed `early_s8`, `late_s8`, `notch_onehot` (9 models) |
| **`v5` Cycle Total** | **`~18.40` h** | **`~36.81` h** | **7/7 kernels COMPLETE, 0 failures, 71 new models/evals** |
