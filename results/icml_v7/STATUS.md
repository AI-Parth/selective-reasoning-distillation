# ICML v7 Execution Status (`C057–C060`)

**Last Updated:** 2026-12-19 15:19 IST  
**Locked Analysis Plan:** `results/icml_v7/protocols/INTERNAL_ANALYSIS_PLAN_C057_C060_2026_12_19.md`  
**Active GPU Jobs:** `4` concurrent `2× T4` jobs (`8 GPUs` total): `C058_pair_0` (`aryad07`), `C058_pair_1` (`riyaas06`), `C058_pair_2` (`parthasati`), `C059_archive` (`parthasati`).

| Exp | Priority | Status | Notes |
|---|---|---|---|
| **Preflight** | P0 | `VERIFIED` | `preflight.py` passed 100%; pinned `STUDENT_SHA` & `TEACHER_SHA` in all 9 staged notebooks; `small-model-rollouts` hashes verified. |
| **C057 (Audit)** | P0 | `VERIFIED` | Remote Kaggle API audit (`logs/c057_recovery_audit.json`) confirmed ephemeral `/kaggle/temp` artifacts unrecoverable; fallback rebuilds `C057_rebuild_1..3` queued after `C058` & `C059`. |
| **C058** | P0 (GPU #1) | `RUNNING` | All 3 independent paired seeds active concurrently: `aryad07/icml-c058-pair-0` (`RUNNING`), `riyaas06/icml-c058-pair-1` (v1 pushed), `parthasati/icml-c058-pair-2` (v1 pushed). Exact `78/60` nonzero 1,600-target updates. |
| **C059** | P1 (GPU #2) | `RUNNING` | Stage 1 `parthasati/icml-c059-archive` (v1 pushed) running on `parthasati`; `C059_train` → `C059_long` chained via private `kernel_sources` next. |
| **C060** | Independent Human | `PENDING_HUMAN_RATERS` | `ICML_Rater_A.html` and `ICML_Rater_B.html` ready; awaiting genuine independent `C060_A.json` and `C060_B.json`. |
