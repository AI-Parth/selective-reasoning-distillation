# Reproducibility Checklist (C022)

- [x] **Code & Scripts Archived:** Every experiment kernel is archived in `D:\Research\kaggle\<NN>_<name>\` with its exact `kernel-metadata.json` (`is_private: true`) and verification script in `D:\Research\analysis\`.
- [x] **Per-Problem Predictions Archived:** Raw `.jsonl` predictions (`1,319` GSM8K, `238` MATH L1–3, `300` SVAMP, `587` E19 fresh GSM, `256` E19 neutral, `1,857` C005 fresh) saved locally under `D:\Research\results\icml_v2\`.
- [x] **Deterministic Mask Hashing:** SHA-256 hashes logged for all coverage masks (`E20`, `E21`, `E25`), and separate `pos_mask_sha256` vs `target_source_sha256` verified for target-source comparisons (`E22`, `E23`).
- [x] **Seed Verification:** Actual `seed` fields verified in `train_log.json` and summary JSONs across all 3-seed replications (`E1A`, `E4B`, `E5`, `E20`, `E21`, `E22`, `E24`, `E25-Q17B`, `E25-Llama`).
- [x] **Probe Hygiene (`E24`):** Split-B probe IDs archived (`audit_2026_12_15/e24_probe_audit.json`), `0` fail/correct intersection, `0` train overlap, `dropout` disabled, FP32 reductions, `param_sha256_unchanged = True` asserted at every step.
- [x] **Tokenizer Compatibility:** Verified exact vocabulary & EOS equality before cross-family distillation (`Llama-3.2-1B-Instruct` ↔ `Llama-3.2-3B-Instruct`, 128k vocab; `Qwen3-0.6B/1.7B` ↔ `Qwen3-8B`).
- [x] **Privacy & Security:** All Kaggle datasets & kernels private; zero API tokens stored inside `D:\Research` or logs; manuscript (`paper/main.tex`, `paper/study.tex`) untouched.
- [ ] **Open Item:** E6 measured online latency (separate sequential wall-clock benchmark without pooled batch multipliers) remains unexecuted; pooled latency claims remain formally withdrawn.
