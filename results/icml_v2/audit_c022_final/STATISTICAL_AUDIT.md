# Statistical Audit (C022 — Skeptical Reviewer Perspective)

## 1. Strengths Verified Across Core Claims
- **Paired exact testing & problem-clustered bootstrapping:** All primary binary contrasts use exact two-sided paired McNemar tests (`scipy.stats.binomtest`) and 5,000-resample problem-clustered bootstrap 95% CIs resampling problem IDs jointly across arms and seeds.
- **Seed variation separated from problem uncertainty:** Every 3-seed study (`E1A`, `E4B`, `E5`, `E20`, `E21`, `E22`, `E24`, `E25-Q17B`, `E25-Llama`) reports individual seed results, seed-level SD, and problem-clustered CIs separately. Repeated seeds are never treated as independent test problems.
- **Multiplicity control:** Holm-Bonferroni corrections applied within prespecified comparison families (`E19`, `E20`, `E21`, `E22`).

## 2. Single-Seed Anomalies Caught and Corrected by 3-Seed Replication
Three single-seed results that appeared statistically significant at `p < 0.02` in Seed 0 **failed to replicate** across Seeds 1 & 2, demonstrating why multi-seed replication was essential:
1. **`Qwen3-1.7B` GSM8K reversal (`E25`):** Seed 0 `−2.20 pp` ($p = 0.0038$) → Seed 1 `+0.61 pp`, Seed 2 `+0.83 pp` → **3-seed mean `−0.25 pp` (null)**.
2. **`E22` MATH transfer (`aligned_teacher > random_posmatched`):** Seed 0 `+7.14 pp` ($p = 0.0115$, Holm `0.0460`) → Seed 1 `−0.84 pp`, Seed 2 `−2.52 pp` → **3-seed mean `+1.26 pp` (SD `5.16`, null)**.
3. **Strict monotonicity of `0% → 50%` coverage (`E20`):** Seed 0 was strictly monotonic (`70.74 → 72.86 → 73.46 → 74.37%`), whereas Seeds 1 & 2 peaked at `25%` (`73.46%`, `73.92%`) and plateaued at `50%` (`73.24%`, `72.86%`).

## 3. Data Hygiene, Leakage & Methodological Issues Audited
- **Train/Val/Test Separation:** Split A (`5,604` pids) vs Split B (`1,869` pids) verified `0` overlap; E24 Split-B fail (`128`) vs correct (`128`) probes verified `0` intersection and `0` train overlap (`probe_sha = 507aaca068e46811`); E19 fresh GSM8K (`587`) verified `0` overlap with E14 pilot & main; C005 verifier train (`256`) vs test (`1,857`) verified `0` overlap.
- **Test-Set Reuse Disclosure:** Official GSM8K (`1,319`) and MATH L1–3 (`238`) test sets were evaluated across multiple exploratory and replication cycles; SVAMP (`300`) and ASDiv/NumPert served as cleaner transfer checks, and E19 used `587` disjoint fresh GSM8K prefixes. Any future final-method selection must preserve untouched held-out benchmarks.
- **Actual vs. Nominal Coverage Disclosed:** `0/64` nominal reservation yields `33.9%` realized aligned tokens on `Qwen3-0.6B`, `32.8%` on `Llama-3.2-1B`, and **`48.6%` on `Qwen3-1.7B`** — explaining the flat `Qwen3-1.7B` curve without invoking a speculative capacity reversal.
- **Flagged Historical Issues Preserved Transparently:**
  - `E4B` random-anchor arm used process-dependent `hash(key)` (error-anchored arms unaffected).
  - `E6` pooled latency claims withdrawn (estimated via fixed batch multipliers; online latency remains unmeasured).
  - `C003` decode-length study had vLLM FP16 batch-composition drift on non-truncated problems; pure truncation rescues separated explicitly.
  - `E25 Llama-3.2` Seed 0 had `346` eligible rollouts vs `340` in `e25_llama32_ms` due to vLLM `T=0.7` batch nondeterminism.
