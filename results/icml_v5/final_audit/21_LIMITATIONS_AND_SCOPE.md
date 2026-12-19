# 21 — Honest Scientific Limitations & Scope Boundaries (2026-12-18 03:40 IST)

1. **Offline Fixed-Trajectory Distillation:** All training uses offline fixed student rollouts with top-5 teacher KL and `r=8` LoRA; results do not refute online rollout-refresh OPD algorithms (`DIAL-OPD`, `TIP`, `Extremely Sparse Supervision`) in their native online settings.
2. **Far-OOD Low-Competence Ceiling:** GSM8K-trained corrective placement (`strong_8`, `notch`) does not lift equal-weight macro accuracy on low-competence university STEM/Olympiad official tests (`TheoremQA` `15.9%`, `AIME` `6.7%`), though execution preservation (`E5`) transfers universally (`+5.44 pp`).
3. **Notch Non-Universality:** `notch` improves over `retain` on `Qwen3-0.6B` GSM8K (`+1.44 pp`), but is null on `Qwen3-1.7B` (`+0.40 pp`) and `Llama-3.2-1B` (`-0.30 pp`).
4. **Cohort Differences Across Capacities/Families:** `Qwen3-0.6B` (`1,950–2,013`), `Qwen3-1.7B` (`1,073`), and `Llama-3.2-1B` (`464`) have student-specific failed rollout cohorts; cross-family transfer is established, not a universal causal capacity scaling law.
5. **Online Inference Latency:** Pooled E6 latency estimates remain withdrawn (unmeasured online serving wall-clock).
