# 09 — Blinded Qualitative & Automatic-Grading Audit (`C040`)

- **Important Disclosure:** The 60-item `C024` annotations below are **automated rule-based qualitative annotations** applied strictly BEFORE unblinding, NOT independent human review. A separate blinded human-review sheet has been prepared for Parth at `results/icml_v4/C040_qualitative_audit/HUMAN_REVIEW_SHEET_FOR_PARTH.md`.
- **Unblinded Automated Counts (`60` discordant `C024` items, `e5_kl_prop_s1` vs `e5_sparse_topkl_s1`):**
  - `D` (correct step, `n=28`): `kl_prop` `1_correct_use_of_supplied_state = 21/28 (75%)` vs `sparse = 4/28 (14%)`; `sparse` has `7` ignored state, `5` truncated/loops, `12` arithmetic/logical errors.
  - `E` (corrupted step, `n=32`): `kl_prop` `5_propagated_incorrect_state = 14/32 (44%)` vs `sparse = 8/32 (25%)`.
- **Discordant Automatic-Grading Audit (`120` outputs across `C026` & `C028`):**
  - `C026 strong_8 vs strong_0` (`30` pairs / `60` outputs): `0` suspect false negatives, `1` suspect false positive.
  - `C028 notch vs retain` (`30` pairs / `60` outputs): `1` suspect false negative, `2` suspect false positives.
  - Automatic grading discrepancies are `<2.5%` and symmetric — they do **not** alter any primary conclusion.
