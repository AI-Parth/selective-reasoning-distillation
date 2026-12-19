# Dated Analysis Plan — 2026-12-14 (IST)

**Preservation Notice:** This plan supplements (and does NOT overwrite) `D:\Research\results\icml_v2\PREREGISTRATION.md`. All prior exploratory findings (E1A s0–s1, E5 s0, E4B s0–s1, E13B) are treated strictly as hypotheses to replicate or test mechanistically — never as tuning targets.

## 1. Methodological Corrections & Audits Logged
1. **E5 `kl_prop` naming:** The implemented score is **mean teacher negative log-probability (NLL)** on student tokens (`-tok_lp`), not exact full-vocabulary KL divergence. Code identifiers (`kl_prop`) are preserved for backward compatibility with saved files, while all reports and tables label the method **Disagreement-proportional (mean teacher NLL)**.
2. **E4B random-anchor hashing:** `23_e4b_matched_cap`, `25_e10_e4b_s1`, and `27_e10_e4b_s2` used Python's process-dependent `hash(key)` for the `random` arm (`error` arm is strictly deterministic and unaffected). Historical `random` controls in E4B are flagged accordingly; any new random-anchor rerun will use SHA-256-derived deterministic seeds.
3. **E6 latency claim withdrawn:** E6 `sc_n4` and `adaptive_sc_m2` were evaluated over a shared `N=16` generation pool using proportional wall-clock multipliers. Measured latency savings are formally withdrawn; exact generated-token counts (`-11.3%` on GSM8K) and paired accuracy gains (`+2.27 pp`, $p \approx 2\times 10^{-5}$) remain valid.

## 2. Primary Confirmatory Contrasts & Statistical Protocol
- **Per-seed binary comparisons:** Exact two-sided paired McNemar test.
- **Differences & interactions:** Paired problem-clustered bootstrap 95% CIs (5,000 resamples).
- **Multiple-comparison control:** Holm–Bonferroni correction within each defined test family below.
- **Multi-seed reporting:** Report individual seed values, across-seed mean, and across-seed SD separately from problem-level uncertainty. Never treat repeated seeds of one problem as independent samples.

### Test Family A — E10 Multi-Seed Replication (Seeds 0, 1, 2)
- **E1A primary contrast:** `error_256 − error_32` on GSM8K (`n=1,319`). Secondary: `error_32 − random_32`, `random_256 − random_32`, and GSM8K-vs-MATH span interaction.
- **E4B primary contrast:** Capacity × span interaction `(Qwen3-0.6B error_256 − error_32) − (Qwen3-1.7B error_256 − error_32)` on GSM8K (`n=1,319`).
- **E5 primary contrast:** `disagreement_proportional (kl_prop) − sparse_topkl` and `disagreement_proportional − fixed_64` on GSM8K (`n=1,319`) at matched `128,832` supervised labels/epoch. Secondary: `cgd_learned_cf`, `random_alloc`, `heuristic_disagreement_persistence`, and `Repairs − Regressions` decomposition.

### Test Family B — E14 Shared-Prefix Execution (Priority 1)
- **Pilot:** 64 disjoint held-out problems to freeze decoding, step-verification, token boundaries, and grading before touching the main held-out set.
- **Conditions from exact identical prefix:** `A` free generation, `B` forced original student token, `C` forced teacher top-1 token, `D` verified correct complete reasoning step, `E` minimally altered incorrect step (matched format/length), plus `N` neutral correct prefix matched by position.
- **Primary contrast:** Paired difference in final-answer accuracy after verified correct step `D` between `disagreement_proportional` (`e5_kl_prop_s0`) and `sparse_topkl` (`e5_sparse_topkl_s0`).
- **Secondary contrasts:** `D − E` within each model, `(D − E)` difference between models, `C − B`, free-choice local agreement (`A`), and recovery after `E`.
- **Exclusions:** Reject any problem with training overlap, answer leakage in prefix, or unverified/ambiguous intermediate arithmetic step; log all exclusions before decoding.

### Test Family C — E15 Fragmentation × Token Selection 2×2 Factorial (Priority 2)
- **Design:** Common 256-token eligible region, exact `64` supervised labels/rollout across 4 cells:
  1. `random_isolated` (64 nonadjacent positions)
  2. `random_contiguous` (4 separated blocks of 16)
  3. `highnll_isolated` (64 nonadjacent high-NLL positions, position-bin matched)
  4. `highnll_contiguous` (4 separated blocks of 16, position-bin & NLL-tier matched)
- **Primary contrast:** Grouping × selection interaction on GSM8K accuracy:
  `(highnll_contiguous − highnll_isolated) − (random_contiguous − random_isolated)`.
- **Secondary:** Regressions (`C→I`), repairs (`I→C`), local fork agreement, E14 execution, MATH transfer, compute cost.
- **Stopping rule:** Run 1 full factorial seed first; only replicate if balance diagnostics pass and primary effect is non-trivial.

### Test Family D — E16 Hybrid Supervision (Priority 3)
- **Candidate:** `16` high-NLL anchors + `32` local continuation positions + `16` uniform positions = exact `64` labels/rollout (deterministic deduplication + backfill).
- **Protocol:** Select/verify via validation-only ablation (removing continuation or uniform coverage at fixed 64 labels) before evaluating frozen candidate on held-out GSM8K/MATH against `E15` controls, `fixed_64`, `disagreement_proportional`, and `c0_all`.

### Test Family E — E8 Robustness & E1C Directionality
- **E8:** Full MATH-500 (reporting L1–3 and L4–5 separately), SVAMP, ASDiv, and separately reported verified numerical perturbations (clustered by source template). Includes `e1a_error_32`, `e1a_error_256`, `e5_fixed_64`, `e5_kl_prop`, `e5_sparse_topkl`, `base`, `c0_all`, `c0mix_r32_e3`, `Qwen3-1.7B`. Never tune on these benchmarks.
- **E1C:** Exact 32 labels/rollout comparing `pre`, `post`, `sym`, `rand` on the common eligible cohort.

## 3. Compute Budget & Contingency Rule
- Recorded estimate before Seed 2: `~24.58` session-hours remaining (check actual session time after each run; reserve pending costs + 15% contingency).
- Priority order if quota tightens: Active Seed 2 jobs → E5 replication (Seeds 1 & 2) → E14 pilot & CPU audits → E8 paired & E1C → E14 main → E15 factorial → E16 hybrid → optional true unpooled E6 latency benchmark.
