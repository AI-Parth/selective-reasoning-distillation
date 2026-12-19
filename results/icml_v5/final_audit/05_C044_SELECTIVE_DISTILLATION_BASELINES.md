# 05 — C044 Matched Selective-Distillation Baselines & Literature Fidelity

- **Literature Verification:** `results/icml_v5/C044_selectors/BASELINE_FIDELITY.md` (`TIP arXiv:2604.14084`, `TA-OPD arXiv:2605.26844`, `DIAL-OPD arXiv:2610.11659`, `BinaryOPD`, `Extremely Sparse Supervision arXiv:2609.04565`).
- **Artifacts:** `results/icml_v5/C044_selectors/c044_verified_stats.json` (`2,013` Split-A traces, `64` labels/trace = `128,832`/epoch, `2` epochs, `r=8` LoRA, exact base-student $H(P_S)$ and $\log p_S(y_t)$).

| Selector | Seeds | GSM8K Acc | Repair $R$ | Retention $K$ | MATH L1–3 |
|---|---:|---:|---:|---:|---:|
| `uniform_rand` | 3 | 72.40% | 41.03% | 89.89% | 70.03% |
| `student_entropy` | 3 | 72.48% | 40.96% | 90.04% | 67.37% |
| `teacher_margin` | 3 | 69.80% | 40.82% | 85.95% | 65.55% |
| `dial_opd` | 3 | 72.38% | 44.21% | 88.08% | 69.05% |
| `tip_soft_or` | 3 | 71.80% | 41.95% | 88.43% | 66.53% |
| `entropy_cov32` | 3 | 71.57% | 39.34% | 89.53% | 70.03% |
| `dial_opd_cov32` | 3 | 73.11% | 45.34% | 88.59% | 67.51% |
| `tip_cov32` | 3 | 72.71% | 41.81% | 89.93% | 71.01% |

### Aligned-Coverage Generality (`+32` uniform aligned anchors)
- `entropy_cov32_vs_student_entropy`: `ΔAcc = -0.91 pp [-2.2, 0.35]` (`ΔR = -1.62`, `ΔK = -0.51 [-1.85, 0.79]`)
- `dial_opd_cov32_vs_dial_opd`: `ΔAcc = +0.73 pp [-0.48, 1.95]` (`ΔR = +1.13`, `ΔK = +0.51 [-0.83, 1.85]`)
- `tip_cov32_vs_tip_soft_or`: `ΔAcc = +0.91 pp [-0.38, 2.25]` (`ΔR = -0.14`, `ΔK = +1.50 [0.16, 2.87]`)

- **Key Takeaway:** All 5 pure offline published/matched selectors trail our `C028 notch` (`74.27%`), `C026 strong_16` (`74.07%`), and `E21 48/64` (`73.92%`) on GSM8K. Because `student_entropy` already naturally includes ~`48.5%` teacher-aligned tokens, forcing `32` aligned pushes it to `66.5%` (reducing strong tokens), whereas lower-alignment selectors (`tip_soft_or`, `dial_opd`, `teacher_margin`) suffer higher truncations and benefit from aligned coverage.
