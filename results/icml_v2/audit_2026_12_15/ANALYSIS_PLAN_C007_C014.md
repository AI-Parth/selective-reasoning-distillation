# Dated Analysis Plan — C007–C014 (2026-12-15 22:48 IST)

**Preservation Notice:** Supplements (never overwrites) prior preregistrations (`PREREGISTRATION.md`, `ANALYSIS_PLAN_2026_12_14.md`). Existing GSM8K (`1,319`) and MATH L1–3 (`238`) scores are known; all further runs on these sets are treated as replication/mechanistic exploration, reserving untouched benchmarks for any frozen final method.

## 1. Statistical & Reporting Protocol (All IDs)
- **Within-seed binary contrasts:** Exact two-sided paired McNemar test.
- **Differences & interactions:** Paired problem-clustered bootstrap 95% CIs (`5,000` resamples, resampling problem IDs jointly across arms and seeds).
- **Multiplicity:** Holm–Bonferroni correction within each prespecified comparison family below.
- **Seed reporting:** Always report individual seeds, across-seed mean, and across-seed SD separately from problem-level uncertainty. Never treat repeated seeds as independent questions.
- **Descriptive vs. causal accounting:** Report `net = repairs − regressions` with both counts explicitly; treat regression share as descriptive accounting, not causal mediation.

## 2. Prespecified Comparison Families
- **Family C008 (E20 — 3-Seed Coverage Replication, Seeds 0, 1, 2):**
  - Primary contrast: `cov_50pct` (`32/64` reserved) − `cov_0pct` (`0/64` reserved) on greedy GSM8K (`n=1,319`).
  - Direction replicated ONLY if BOTH Seed 1 and Seed 2 agree in sign with Seed 0.
  - Key secondary: regressions (`C→I`) on fixed base-correct set (`847` problems), repairs (`I→C`), `FixFlip` (`n=570`), truncation, repetition loops, mean length, MATH L1–3 (`238`), and monotonicity across `0, 8, 16, 32`.
- **Family C009 (E21 — Upper Range `48, 56, 64` Reserved, Seed 0):**
  - Compare `48, 56, 64` against `32` (`cov_50pct`) with Holm correction; report realized aligned coverage, shortages, and backfills explicitly (never label a backfilled arm `100%` aligned).
- **Family C010 (E22 — Selection vs. Target Source, Seed 0):**
  - Fixed `32` high-NLL core positions + `32` additional distinct positions from `[p0, p0+256)` under:
    1. `aligned_teacher` (teacher-aligned `p_T >= 0.5`, teacher targets)
    2. `random_teacher` (position-bin-matched random, teacher targets)
    3. `middle_nll_teacher` (middle-NLL tier, teacher targets)
    4. `aligned_parent` (exact same positions as `aligned_teacher`, frozen pre-training student/parent targets)
  - Primary contrasts (Holm-adjusted): `aligned_teacher − random_teacher`, `aligned_teacher − middle_nll_teacher`, `aligned_parent − aligned_teacher`.
- **Family C011 (E24 — Gradient Conflict):**
  - Disjoint training-only Split-B probe batch (`n=128` rollouts, zero Split-A overlap), FP32 reductions, dropout disabled, zero optimizer steps; measure cosine similarity, norms, negative-cosine frequency, and layerwise summaries between correction and preservation gradients at matched nonzero updates.
- **Family C012 (E25 — Generalization):**
  - Matched `0` vs `32` reserved endpoints on `Qwen3-1.7B` (reusing scored `Qwen3-1.7B` rollouts) and one accessible capable non-Qwen family (verifying license, tokenizer compatibility, and baseline competence first).
- **Family C013 (E26 — CPU Prefix-Exact Slicing):**
  - Slice longest saved trajectories (`@4096` MATH, `@2048` GSM8K) at `512, 1024, 2048, 4096` tokens respecting earlier EOS; document whether exact token IDs or tokenizer-reencoded text were used.
