# Preregistration — Final ICML Scientific Strengthening Cycle (`C043–C050`)

- **Timestamp (IST):** `2026-12-17 22:32 IST`
- **Status:** LOCKED prior to running any new GPU training/evaluation in `C043–C050`
- **Working Title:** *"Learning to Correct, Forgetting to Continue: Supervision Placement in Reasoning Distillation"*
- **Scope:** Resolve remaining ICML reviewer objections, test cross-family transfer (`Llama-3.2-1B`), compare against verified published selective-distillation baselines, disentangle Strong vs Aligned composition in a 2×2 factorial, fix C036/C040/C042 audit issues, and generate the full 25-file + 14-figure publication package (`results/icml_v5/final_audit/`).

---

## 1. Record Corrections from Independent Codex C042 Review (Enforced Throughout)

1. **`C036` Statistical Estimand:** The `C035` preregistration specified equal-weight independent benchmark macro-average as primary; pooled question-level accuracy was reported as Holm-significant. Going forward, **equal-weight benchmark macro-average is ALWAYS primary** and **pooled question-level accuracy is ALWAYS secondary**, reported side by side.
   - Equal-weight macro-average (`C036` independent): `strong_8 − strong_0 = +1.51 pp [−1.17, +4.28]`, `notch − retain = +1.73 pp [−0.56, +3.88]` (both CIs cross zero); `E5 kl_prop − sparse = +7.04 pp [+4.69, +9.38]`.
2. **`C036` Provenance:** `442/500` AQuA items came from train (`31` val, `27` test); Orca-Math was sampled from train; `orca-1927` and `orca-4952` are duplicate prompts (`1,642` unique prompts in `1,643` rows); prior overlap index omitted `ASDiv`. All fixed and reanalyzed in `C046`.
3. **Exploratory Repair–Retention Interaction (`I = D_C026 − D_E5`):** Marked strictly **exploratory** on `C036` (`+14.45 pp` independent, `+17.09 pp` GSM-Plus) until prospectively tested on new families (`C043` Llama) and fresh official-test-only suites (`C046`).
4. **`C040` Qualitative & Grading Audit:** Automated `correct_state_use` previously depended partially on final-answer correctness (circular) and `rstrip("0")` could conflate `10` with `1`. Both fixed in `C049`; `3/120 = 2.5%` exact.
5. **Stale Audit Files:** Zero files will be copied from `C034` or `C042`; all `25` files in `results/icml_v5/final_audit/` will be regenerated fresh from verified artifacts.

---

## 2. Experiment Preregistrations

### C043 — Cross-Family Replication (`Llama-3.2-1B-Instruct -> Llama-3.2-3B-Instruct`) [P0 GPU]
- **Infrastructure:** Reuses verified `E25` Llama-3.2 infrastructure (`unsloth/Llama-3.2-1B-Instruct` student, `unsloth/Llama-3.2-3B-Instruct` teacher, exact vocab & EOS assertion, `Split-A` GSM8K train, `r=8` LoRA, `2` epochs, identical optimizer/batch/seed/decoding).
- **Eligibility & Feasibility:** Standard `p0`-anchored 256-token window (`Strong: p_T < 0.1`, `Moderate: 0.1 <= p_T < 0.5`, `Aligned: p_T >= 0.5`).
  - To ensure a sufficiently large, well-powered common feasible cohort (`>= 500` traces with `>= 8` strong and `>= 64` aligned tokens in the 256-token window) while preserving strict zero-overlap with all test sets, we generate from GSM8K train `0..3999` (disjoint from all GSM8K test, MATH, SVAMP, and external benchmarks; Split-A `0..1999` subset also logged for exact E25 comparability).
  - If any trace in the eligible cohort has `< 64` aligned or `< 8` strong, it is excluded from the common feasible cohort BEFORE any mask construction or training; exact eligibility counts and shortages (`0` by construction) are logged.
- **Primary Arms (3 seeds: `0, 1, 2`):**
  - `strong_0`: `56` fixed aligned anchors + `8` aligned alternatives (`64` total).
  - `strong_8`: identical `56` fixed aligned anchors + `8` strongest disagreements (`p_T < 0.1`).
  - `rand_8`: identical `56` fixed aligned anchors + `8` position-bin-matched random alternatives.
- **Secondary Arms (3 seeds: `0, 1, 2`, subject to free GPU quota after primary):**
  - `retain`: `32` aligned floor + `32` highest-NLL (matched `C028` retain).
  - `notch`: all strong disagreements (`<=64`) + remaining filled by uniform aligned (`0` moderate).
- **Evaluations:** Full GSM8K test (`1,319`), MATH-500 L1–3 (`238`), SVAMP (`300`) at greedy `max_tokens=1024`.
- **Primary Contrasts (Holm-Bonferroni across 2 primary contrasts on GSM8K):**
  - `P1`: `strong_8 − strong_0` (accuracy + mechanistic `D = ΔR − ΔK`).
  - `P2`: `strong_8 − rand_8`.
  - Secondary: `notch − retain`, MATH L1–3, SVAMP, cross-family comparison vs `Qwen3-0.6B` & `Qwen3-1.7B` (explicitly noting cohort differences).
- **Success / Falsification Criteria:** Replicated positive `strong_8 − strong_0` and `ΔR > ΔK` on Llama supports cross-family transfer; null or negative `strong_8 − strong_0` or `ΔR <= ΔK` restricts the corrective-acquisition claim to Qwen3.

### C044 — Matched Selective-Distillation Baselines (`Qwen3-0.6B -> 8B`) [P0 GPU + Lit]
- **Literature Audit:** Verified in `results/icml_v5/C044_selectors/BASELINE_FIDELITY.md` (`TIP arXiv:2604.14084`, `TA-OPD arXiv:2605.26844`, `DIAL-OPD arXiv:2610.11659`, `BinaryOPD`, `Extremely Sparse Supervision arXiv:2609.04565`).
- **Cohort & Budget:** Identical `2,013` failed Split-A `Qwen3-0.6B` traces, `p0`-anchored 256-token window, `64` labels/trace (`128,832`/epoch), `2` epochs, `r=8` LoRA.
- **Arms (3 seeds if quota permits; Seed 0 pilot first if quota constrained):**
  - Pure 64-label selectors: `uniform_rand`, `student_entropy` (exact base $H(P_S)$), `teacher_margin` ($p_T(v^*_1) - p_T(y_t)$), `dial_opd` ($\beta=0.5$ exact formula), `tip_soft_or` (rank-normalized Soft-OR of $H(P_S)$ and $-\log p_T(y_t)$).
  - Aligned-coverage generality pairs (`32 aligned + 32 selector`): `entropy_cov32`, `dial_opd_cov32`, `tip_cov32`.
- **Primary Question:** Does adding `32` aligned anchors improve retention $K$ and net accuracy across distinct published selection criteria (DIAL-OPD, TIP, Student Entropy)?

### C045 — Controlled 2×2 Factorial Composition (`Qwen3-0.6B -> 8B`) [P0 GPU]
- **Pre-Training Feasibility Audit Result:** The originally sketched `(S:4/12, A:32/48)` grid retains only `588/2,013 (29.2%)` traces due to requiring `M>=28`. Using pre-training availability ONLY (zero accuracy inspection), we lock **`Alt-5: S ∈ {4, 10} × A ∈ {42, 52}`** (Moderate fills remainder `64 − S − A`):
  - `F1`: `4S / 42A / 18M`
  - `F2`: `4S / 52A / 8M`
  - `F3`: `10S / 42A / 12M`
  - `F4`: `10S / 52A / 2M`
  - **Common feasible cohort:** **`1,421 / 2,013 (70.6%)`** traces (`S>=10, M>=18, A>=52`, `0` shortages, `90,944` labels/epoch).
- **Contrasts (3 seeds if quota permits):**
  - Main effect of Strong: `((F3+F4) − (F1+F2))/2` (hypothesized to raise `R` primarily).
  - Main effect of Aligned (reducing Moderate): `((F2+F4) − (F1+F3))/2` (hypothesized to raise `K` primarily).
  - Interaction: `(F4 − F3) − (F2 − F1)`.

### C046 — Reanalysis of `C036` + Fresh Official-Test-Only External Suite [P0 CPU + GPU]
- **CPU Reanalysis (`C036`):** Equal-weight macro vs pooled, deduplicate `orca-4952`, `ASDiv` overlap audit, `AQuA` split sensitivity (`test`/`val`/`train`), leave-one-benchmark-out sensitivity.
- **Fresh Official-Test-Only Suite:** Strict official test splits ONLY, native Parquet (`datasets>=3.0` compatible), numeric/verifiable gold answers, zero normalized or near-duplicate overlap with any prior train/dev/eval set (including `ASDiv`). Primary estimand: **equal-weight benchmark macro-average**; secondary: pooled accuracy + per-benchmark breakdown + prospective replication of `I = D_C026 − D_E5`.

### C047 — Mathematical & Mechanistic Analysis [P0 CPU]
- Exact verification of $A = (1 - A_{\text{base}})R + A_{\text{base}}K$ and competence crossover $A_{\text{threshold}} = \Delta R / (\Delta R - \Delta K)$.
- Joint problem-clustered bootstrap (`10,000` draws) of Codex's interaction $I = D_{\text{C026}} - D_{\text{E5}}$ across GSM8K, MATH, C027, C036, and any new C043/C046 suites.
- Four-regime classification & non-circular dev-only predictive utility analysis.

### C048 — Timing & Target-Source Interventions [P1 Optional GPU]
- **Stopping Rule:** Execute ONLY if free GPU quota remains after `C043`, `C046`, `C044`, and `C045`. Otherwise explicitly mark `DEFERRED_QUOTA` and document cleanly.

### C049 — Qualitative, Statistical & Grading Corrections [P0 CPU]
- Replace `rstrip("0")` numeric comparator with exact canonical `Decimal`/`Fraction` equivalence (`10 != 1`, `100 != 1`, `1.0 == 1`, `0.50 == 0.5`, `1/2 == 0.5`) with passing unit test suite.
- Rebuild non-circular blinded qualitative rubric (strictly independent of final-answer correctness) + full human-review package for Parth (`blinded CSV`, `rubric`, `hidden key`, `Cohen's kappa` script).
- Blind answer-extraction audit on discordant outputs.

### C050 — Final Publication Package [P0 CPU]
- Regenerate ALL **25** required deliverables + **14** editable vector SVG figures + source data JSONs + subdirectories fresh under `results/icml_v5/final_audit/`.

---

## 3. Compute & Stopping Rules
- **Authorized free accounts ONLY:** `parthasati` (resets `2026-12-19 05:30 IST`), `pd0706`, `parthasati12`. Zero paid compute, zero public publishing, zero new accounts.
- **Priority Queue:** `C043 (Llama P0)` → `C046 (Fresh Official-Test P0)` → `C044 (Selectors P0)` → `C045 (2×2 Factorial P0)` → `C048 (Optional P1)`.
- **Quota Exhaustion Rule:** If weekly free GPU quota is exhausted on all 3 accounts before all GPU experiments finish, preserve all completed GPU outputs, stage remaining runnable kernels, complete 100% of CPU experiments (`C044 Lit`, `C046 Reanalysis`, `C047`, `C049`, `C050`), and report the exact blocker honestly.
