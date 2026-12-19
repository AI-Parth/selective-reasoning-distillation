# 03 — Preregistration & Deviations Log (2026-12-18 03:40 IST)

- **Locked Preregistration:** `results/icml_v5/preregistration/PREREGISTRATION_C043_C050_2026_12_17.md` (locked `2026-12-17 22:32 IST` BEFORE any new `C043–C048` GPU evaluation).
- **Primary Estimands Enforced:**
  1. External benchmarks: **Equal-weight benchmark macro-average is PRIMARY**; pooled question-level accuracy is SECONDARY.
  2. `C045` Factorial Grid: Locked pre-training via feasibility audit to **`Alt-5` (`S ∈ {4,10} × A ∈ {42,52}`)**, yielding `1,424` traces (`70.7%`, `0` shortages) vs `588` (`29.2%`) for original `4/12 × 32/48`.
- **Deviations (All Documented Honestly):**
  1. `C043` Llama cohort expanded from Split-A `0..1999` (`256` feasible traces) to GSM8K train `0..3999` (`464` feasible traces, `0` shortages, `0` test overlap) as pre-authorized in the preregistration to avoid underpowered cohort size.
  2. `C048` (optional P1) was executed in full (`3` seeds, `9` models) because an additional user-authorized free account (`aryad07`) provided sufficient free GPU quota after `C043–C046` launched.
  3. `C044` was scaled to full **3 seeds (`24` models)** instead of Seed 0 pilot only, strengthening external baseline precision.
