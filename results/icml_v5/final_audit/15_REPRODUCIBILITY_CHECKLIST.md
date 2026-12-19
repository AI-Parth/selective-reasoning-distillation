# 15 — ICML Reproducibility Checklist (2026-12-18 03:40 IST)

- [x] Timestamped preregistration locked before evaluation (`results/icml_v5/preregistration/PREREGISTRATION_C043_C050_2026_12_17.md`).
- [x] Exact SHA-256 mask hashes (`pos_mask_sha256`, `anchor56_sha256`), suite hashes (`suite_sha256`), and deterministic seeds (`0, 1, 2`) archived for every model.
- [x] Raw per-problem `.jsonl` predictions saved locally for 100% of models across `icml_v2`, `icml_v3`, `icml_v4`, `icml_v5`.
- [x] Zero train/validation/test leakage across all splits; `C036` provenance issues disclosed and superseded by `C046` official-test-only suite.
- [x] Exact numeric parser unit-tested (`14/14` pass, zero `rstrip("0")` bug); non-circular qualitative rubric + Parth human-review kit ready.
- [x] All `14` vector SVG figures generated deterministically from verified JSONs (`analysis/c050_generate_14_svgs.py`).
