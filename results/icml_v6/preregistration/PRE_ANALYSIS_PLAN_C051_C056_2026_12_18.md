# Internal Pre-Analysis Plan — ICML Experimental Campaign (`C051–C056`)

- **Timestamp (IST):** `2026-12-18 20:06 IST`
- **Status:** LOCKED INTERNAL PRE-ANALYSIS PLAN (not externally registered; locked prior to launching or inspecting any `C051–C056` GPU training or evaluation outputs).
- **Deviation Policy:** Any post-hoc modification after inspecting evaluation outcomes will be explicitly segregated as an exploratory branch in a versioned change log.

---

## 1. Shared Experimental Contract (Frozen Across C051–C056 Unless Explicitly Varied)

- **Student / Teacher:** `Qwen/Qwen3-0.6B` / `Qwen/Qwen3-8B` (non-thinking mode, `enable_thinking=False`).
- **Split & Hygiene:** Frozen GSM8K train Split-A (`5,604` questions via MD5 % 4 != 0); Split-B (`1,869` questions) diagnostic-only; official GSM8K test (`1,319`), MATH-500 L1–3 (`238`), and `C056` external benchmarks strictly excluded from training.
- **Disagreement Bands:** Observed student token under teacher forcing $q_t = P_T(y_t \mid x, y_{<t})$, surprise $s_t = -\log q_t$ (not full KL). Strong: $q_t < 0.1$; Moderate: $0.1 \le q_t < 0.5$; Aligned: $q_t \ge 0.5$.
- **Window:** 256-token window starting at the first strong disagreement $p_0$ (`L - p0 >= 256`).
- **Objective & Optimizer:** Renormalized top-5 teacher targets, full-vocabulary student cross-entropy at selected positions (original prefixes intact), LoRA rank `8`, $\alpha=16$, 7 projection types (`q,k,v,o,gate,up,down`), AdamW (`lr=2e-4`, `wd=0.0`), 2 epochs, cosine decay, `6,144`-token batching, `accum=2`, gradient clip `1.0`, fp16 AMP on T4.
- **Primary Evaluation:** Greedy (`T=0.0`), `max_tokens=1024`, pinned `baselines.grade` (`math-verify`), counting parse failures and truncations in full denominators (`1,319` GSM8K, `238` MATH L1–3).

---

## 2. Frozen Experiment Specifications, Primary Contrasts & Stopping Rules

### C051 — Deconfounding Global vs. Span Under One Shared Trainer [P0]
- **Archive & Budget:** Frozen `2,013` Split-A Qwen3-0.6B traces (`1,420` problems), exact `128,832` supervised positions/epoch (`2` epochs, `167` optimizer steps, zero partial accumulations).
- **Core Arms (`A–D`) + Optional `E`:**
  - `A (GlobalFull)`: Pool all emitted tokens across the `2,013` traces, select top `128,832` by $s_t$ (deterministic tie-break: `(tok_lp asc, trace_idx asc, pos asc)`). Verified CPU preflight: `38,320` labels outside windows, per-trace `15..235` (median `56`), `0` zero-label traces, `4.71%` aligned, `41` ties at cutoff (`13` selected).
  - `B (GlobalWindow)`: Restrict to the `2,013` anchored 256-token windows, pool globally, select top `128,832` (no per-trace quota). Verified CPU preflight: per-trace `17..132` (median `63`), `0` zero-label traces, `32.86%` aligned, `24` ties (`14` selected).
  - `C (WindowTop64)`: Top `64` by $s_t$ within each window (`64/trace`, `33.92%` aligned, `112,998` overlap with `B`).
  - `D (Fixed64)`: First `64` contiguous positions `[p0, p0+64)` in each window (`64/trace`, `81.19%` aligned).
  - `E (Span)`: Historical variable-span (`8..256`) allocation under the exact same cosine trainer (`seeds 0, 1, 2`).
- **Seeds:** Target **5 paired seeds (`0, 1, 2, 3, 4`)** for `A–D` (`20` fits) + **3 paired seeds (`0, 1, 2`)** for `E` (`3` fits), split into Core (`s0..2`, 12 fits) and Extension (`s3..4 + Span`, 11 fits).
- **Primary Family (GSM8K accuracy, Holm-Bonferroni adjusted across 3 contrasts, 10,000-draw paired bootstrap + 100,000-draw sign randomization):**
  1. `B − A` (candidate-support restriction under pooling)
  2. `C − B` (per-trace quotas inside windows)
  3. `C − D` (within-window ranking vs. contiguity at equal quotas)
- **Secondary Diagnostics:** `R`, `K`, `D = ΔR − ΔK`, churn vs. same-arm seed churn, teacher imitation separately on `cf.jsonl` `flip=True` and `flip=False` sites, per-trace exposure, effective microbatch token weights, EOS fraction, length correlation, MATH L1–3.

### C052 — Fresh-Archive Replication Across 3 New Sampled-Only Archives [P0]
- **Archive Refresh Choice (Frozen Pre-Run):** Generate **3 completely fresh sampled-only archives** on Split-A (`5,604` GSM8K train problems) using **two independent stochastic rollouts per question** (`T=0.7, top_p=0.95, max_tokens=768`) with distinct archive RNG seeds:
  - Archive 1: `(101, 1010)`
  - Archive 2: `(202, 2020)`
  - Archive 3: `(303, 3030)`
  *(Explicit disclosure: using two independent samples avoids a shared deterministic greedy half across archives; sampling-mix difference vs. the historical greedy+sampled archive is disclosed explicitly.)*
- **Cohort & Arms (per archive):** All failed traces with `L - p0 >= 256`, `>=8` strong, `>=8` moderate, `>=64` aligned. Hold identical `56` evenly spaced aligned anchors across all three arms:
  - `Strong8`: top-8 strongest disagreements (verified identical to `Reserve56` on `1,950/1,950` historical windows; no duplicate fit).
  - `Random8`: position-bin-matched (`32`-token bins) random unused positions with deterministic per-archive mask seed (`1001, 2002, 3003`, logged fallback, allowing accidental strong tokens). Fixed across paired training seeds within an archive; varied across archives.
  - `Aligned8`: nearest unused aligned positions in original Qwen order.
- **Seeds:** **2 paired optimizer seeds (`11, 29`) per archive** across all 3 archives × 3 arms = **18 fits** (saving ALL 18 LoRA adapters for `C056`).
- **Primary Family (GSM8K, equal archive weighting, Holm-Bonferroni across 2 endpoints, 10,000-draw paired bootstrap + 100,000-draw sign randomization):**
  1. `Strong8 − Random8` GSM8K accuracy
  2. `Strong8 − Random8` repair-minus-retention difference `D = ΔR − ΔK`
- **Secondary:** `Aligned8`, MATH L1–3, sampled-base sensitivity (reusing verified 16-sample Qwen base grades), archive vs. seed dispersion, leave-one-archive-out estimates, and exact cross-archive overlap/duplicate trajectory audit.

### C053 — Blinded Semantic Annotation of Actual Selected Training Sites [P0 CPU + Human Kit]
- **Sampling Frame:** Stratified probability sample of **`150` distinct training problems** from the `1,950`-trace Qwen `C026` cohort (sampling 1 eligible trace uniformly per sampled problem, then sampling 1 `Strong8` site and 1 `Random8` site uniformly from the 8 non-anchor positions on that trace, seed `20261218`). Record exact inclusion probabilities, preserve accidental overlaps explicitly, deduplicate identical `(trace, pos)` rating items.
- **Deliverables:** Offline standalone HTML/JS blinded annotation interface + exportable CSV/JSON, separate hidden key, detailed rating rubric (student choice & teacher top-1 rated independently across 5 categories: `new_math_error`, `valid_alt_or_wording`, `notation_or_formatting`, `propagated_earlier_error`, `insufficient_context_or_ambiguous`, plus `indeterminate_suffix`), inter-rater agreement script (Cohen's $\kappa$, Fleiss' $\kappa$, problem-clustered CIs), and separate automated token-type/position descriptive statistics (never presented as human labels).

### C056 — Prospective External Transfer on Frozen Text-Only Test Manifest [P1]
- **Manifest Frozen Before Seeing Any C052 Outputs:** Text-only mathematical reasoning test splits with required options preserved and image-dependent items excluded via source metadata before scoring (`deepmind/aqua_rat` official `test` preserving A–E options + `TIGER-Lab/TheoremQA` text-only numeric `test` excluding picture/image items + `SVAMP` official `test` or `math-ai/aime24+25` / `GSM-Symbolic` / `MATH-500 L4-5` — exact manifest & exclusion ledger frozen on CPU before GPU evaluation!).
- **Evaluated Checkpoints:** Frozen base + ALL 18 `C052` checkpoints (`Strong8`, `Random8`, `Aligned8` × 3 archives × 2 seeds) + `C051` core arms (`A, B, C, D` × 3 seeds where quota permits).
- **Primary Endpoint:** Equal-benchmark macro accuracy change `Strong8 − Random8` across frozen independent external sources (paired cluster bootstrap + sign randomization).

### C054 — Two-Round Trajectory Refresh (`2×2`: Selector × Refresh) [P1, After Core]
- **Design:** `Strong8` vs `Random8` × `Static Replay` vs `Single Refresh` after Round 1 on `Qwen3-0.6B -> 8B`, sharing the identical Round-1 checkpoint between Static and Refresh branches per seed (`3` paired seeds: `0, 1, 2`; common fixed trace count per round; log total teacher-scored tokens, generation time, and wall time separately).

### C055 — Generalization to Thinking Mode or Larger Compatible Student [P1, Last]
- **Design:** Select ONE feasible single-axis change on development evidence (`Qwen3-0.6B -> 8B` thinking mode with `enable_thinking=True` and adequate decoding cap verified on dev, OR `Qwen3-4B -> 8B` non-thinking mode if thinking-mode truncation/length exceeds T4 feasibility). Never change scale and mode simultaneously. Match `Strong8`, `Random8`, and frozen base (`3` seeds if quota permits, or explicitly labeled 1-seed pilot).

---

## 3. Compute Budget & Resource Allocation Tiers
- **Available Authorized Free Quota:** `aryad07` (`~22.0` session-h / `44` T4-h free now) + `parthasati` (`+30.0` session-h / `60` T4-h resetting `2026-12-19 05:30 IST`) + live check of `pd0706`/`parthasati12`.
- **Priority Tiers:** Tier 1 (`C051` 3-seed core + `C052` 3 archives `Strong8/Random8/Aligned8`) → Tier 2 (`C051` seeds 3–4 + `Span` + `C056` external eval on `C052` adapters) → Tier 3 (`C054` two-round refresh) → Tier 4 (`C055` thinking mode or scale).
- **Stop Rule:** Never stop early for significance; never substitute failed seeds silently; stop only on verified completion or verified quota exhaustion.
