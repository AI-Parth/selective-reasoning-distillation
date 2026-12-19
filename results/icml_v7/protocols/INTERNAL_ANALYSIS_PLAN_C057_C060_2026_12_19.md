# Locked Internal Analysis Plan — ICML v7 (`C057–C060`)

**Frozen Timestamp (IST):** `2026-12-19 15:02 IST` (locked BEFORE launching any v7 GPU kernel or reading any v7 score)  
**Order Reference:** `D:\Research\GEMINI_C057_C060.md`  
**Audit Reference:** `D:\Research\analysis\independent_v6\ICML_C051_C056_Audit.md`  
**CPU Preflight Status:** `PASSED` (`analysis/icml_v7/execution/preflight.py` via Python 3.12)

---

## 1. Pinned Models, Datasets, Packages, and Notebook Digests

- **Student Model:** `Qwen/Qwen3-0.6B`, pinned HuggingFace commit `STUDENT_SHA = c1899de289a04d12100db370d81485cdf75e47ca`
- **Teacher Model:** `Qwen/Qwen3-8B`, pinned HuggingFace commit `TEACHER_SHA = b968826d9c46dd6066d109eabc6255188de91218`
- **Pinned Runtime Packages (inside Kaggle notebooks):** `vllm==0.35.0`, `math-verify[antlr4_13_2]==0.9.0`, `datasets`
- **Verified `small-model-rollouts` Input SHA-256 Digests** (`aryad07/small-model-rollouts`, `riyaas06/small-model-rollouts`, `parthasati/icml-v7-rollouts`):
  - `code/students_lib.py`: `42e15153b6e57fa83bb00ea0e0b4c9037390a7ff251607f46f51d2d24482f1a4`
  - `code/train_lora.py`: `1c1004e1e00f689a884471bc075bd745fa97a0cce9c94f637ea30c5497e27184`
  - `code/baselines.py`: `e16d75d7708cba82d436aa5675c85fe718d71cd35d8bd04c15c7667478fbebd1`
  - `gsm8k/student.jsonl`: `95d5d9fbb4ece018720bacb2eb78fb0ec47d224642fb1f7d3d60e5c9835cd502`
  - `gsm8k/student_lp.npz`: `c2acb3d4e75c966462da7390c84d076c8777c004aa7ce757ac16d55e1174ec08`
  - `gsm8k/teacher_lp.npz`: `3f8da582629816de520c9a8d987eec1c411575ca0667412882876ac9f97813c6`
- **Staged Notebook SHA-256 Digests:** Frozen in `results/icml_v7/protocols/staged_notebook_hashes.json` (all 9 notebooks have pinned `STUDENT_SHA` and `TEACHER_SHA` in Cell 1 `settings`).

---

## 2. Prespecified Primary & Secondary Estimands, Statistical Tests, and Stopping Rules

All primary and secondary inference will run via Codex's `analysis/icml_v7/execution/verify.py` PLUS independent recomputation from raw per-question `.jsonl` rows with **at least 10,000 paired question bootstrap draws** (averaging paired seeds within question before resampling; never treating question–seed rows as independent) and **two-sided paired sign randomization tests**. When both `C058` and `C059` complete, Holm-adjusted p-values will be reported across the two primary interaction tests (`C058` GSM8K refresh×selector interaction & `C059` GSM8K cap×selector interaction) alongside their separate planned experiment tests.

### C057 — Artifact Recovery Audit & Fallback Archive Reconstruction
- **Remote Recovery Verdict (Completed Pre-Launch):** Confirmed via Kaggle API (`kernels_list_files`) in `results/icml_v7/logs/c057_recovery_audit.json` that original `C052` scored archives, `C054` Round-1 states, and `C055` Seed-0 adapters were written to ephemeral `/kaggle/temp` and are absent from Kaggle persisted outputs and private datasets.
- **Fallback Priority:** Execute `C057_rebuild_1`, `C057_rebuild_2`, `C057_rebuild_3` **only after `C058` and `C059` are secure** and sufficient free quota remains. Label all outputs explicitly as **reconstructed** archives even if mask digests match original v6 summaries; never overwrite v6 files or claim zero duplication among unrecovered originals.

### C058 — Corrected Two-Round Trajectory Refresh (`C058_pair_0`, `C058_pair_1`, `C058_pair_2`)
- **Design:** 3 independent paired seeds (`0, 1, 2`), each producing 4 final adapters (`Strong8/Random8 × Static/Refresh`). Round 1: `1,950` original traces = `78` nonzero updates of `25` traces (`1,600` labels/update). Round 2: exact `1,500` traces = `60` nonzero updates of `25` traces (`1,600` labels/update). Total cosine horizon = `138` nonzero updates (`lr > 0` on every update, `abs(lr - expected) < 1e-12`, identical Round-1 weights/Adam/cosine/GradScaler shared between Static & Refresh branches).
- **Primary Endpoint:** Paired GSM8K (`n=1,319`) interaction: `(Strong8_refresh − Random8_refresh) − (Strong8_static − Random8_static)`.
- **Secondary Endpoints:** Both simple effects (`Strong8_refresh − Strong8_static`, `Random8_refresh − Random8_static`, `Strong8_static − Random8_static`, `Strong8_refresh − Random8_refresh`), per-seed deltas, Repair (`R`), Retention (`K`), `D = ΔR − ΔK`, correctness churn, MATH-500 L1–3 (`n=238`), and separate accounting of generation time, teacher-scored tokens, wall time, and actual GPU-hours.
- **Stopping / Failure Rules:** Fail and halt if non-finite loss occurs, update count ≠ `78/60`, target count per update ≠ `1,600`, `lr == 0`, or refreshed eligible trace count `< 1,500` (no test-data refilling or silent seed substitution). Verify `C058_pair_0` completes cleanly before scaling or simultaneously verifying runtime compatibility.

### C059 — Thinking-Mode 4,096-Token Paired Prefix Evaluation (`C059_archive → C059_train → C059_long`)
- **Design:** Because original `C055` Seed-0 adapters were not persisted remotely, execute the full 3-stage fresh one-seed replication (`C059_archive` → `C059_train` → `C059_long`) on `Qwen3-0.6B → Qwen3-8B` (`enable_thinking=True`), saving `c059_data`, both adapters (`c059_Strong8_s0`, `c059_Random8_s0`), full masks, and exact paired 4,096 / 2,048 nested prefix decodes on all `1,319` GSM8K + `238` MATH L1–3 questions. Verify context capacity (`prompt + 4096 <= 8192`), `</think>` closing-tag parsing, strict vs boxed grades, and truncation on fixed Split-B dev100 in `C059_archive` before interpreting test scores.
- **Primary Endpoint:** Change in `Strong8 − Random8` GSM8K accuracy gap from `2,048` to `4,096` tokens on paired nested prefixes, with question-paired 95% bootstrap CI and two-sided sign test.
- **Secondary Endpoints:** All three individual cap gains (`base`, `Strong8`, `Random8`), remaining gaps vs base, strict post-`</think>` grades, closing rates, recovered correct answers among 2,048-truncated prefixes, and MATH L1–3 results. If `4,096` remains censored, report residual censoring honestly without launching a new cap sweep.

### C060 — Independent Human Semantic Ratings
- **Status:** Offline standalone HTML files `analysis/icml_v7/ICML_Rater_A.html` and `ICML_Rater_B.html` are prepared for Parth to distribute to two independent human raters. Never simulate, infer, or invent human ratings. If `C060_A.json` and `C060_B.json` are absent, mark `PENDING_HUMAN_RATERS` and proceed with all GPU/CPU work without delay.

---

## 3. Authorized Free-Compute Ceiling & Account Allocation

- **Accounts Used (Zero paid compute; leaving `pd0706` and `parthasati12` untouched for the user's other project):**
  - `aryad07`: `6.00 h` free GPU (`isPayToScaleEnabled: false`) → `C058_pair_0` (`~3.1h`), then optional `C057_rebuild_1..2` (`~2.4h`)
  - `riyaas06`: `5.59 h` free GPU (`isPayToScaleEnabled: false`) → `C058_pair_1` (`~3.1h`), then optional `C057_rebuild_3` (`~1.2h`)
  - `parthasati`: `21.00 h` free weekly GPU allowance (`timeUsed = 0s`, strictly capped below `21.00h`, zero GCP/paid billing) → `C058_pair_2` (`~3.1h`) + `C059_archive` (`~7.3h`) → `C059_train` (`~1.5h`) → `C059_long` (`~3.5h`) = `~15.4h`
- **Hard Session-Hour Ceiling:** `26.0` session-hours (`52.0` T4-hours) total across all authorized free accounts; zero paid compute.

---

## 4. Documented Staging Modifications (vs. `analysis/icml_v7/execution/`)

1. Added pinned `STUDENT_SHA` and `TEACHER_SHA` into Cell 1 `settings` of every staged notebook (as instructed in `GEMINI_C057_C060.md` item 4).
2. Reassigned account ownership in `kernel-metadata.json` across our 3 active free accounts (`aryad07`, `riyaas06`, `parthasati`) so that `C059_archive` (`~7.3h`) runs on `parthasati` (`21.0h` free allowance) rather than exceeding `riyaas06`'s `5.59h` cap, while preserving identical private `small-model-rollouts` hashes (`parthasati/icml-v7-rollouts`) and private `kernel_sources` chaining.
3. Zero modifications to any `worker.py` scientific logic, training math, masks, seeds, or grading code.
